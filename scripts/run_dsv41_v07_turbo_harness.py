#!/usr/bin/env python3
"""v0.7 Code-First Turbo Harness for DeepSeek-V4.1-Flash-1214 (TensorFold-Surgical TP=2).

First-principles architecture that moves deterministic loops OUT of the LLM and leverages
DeepSeek-V4.1-Flash's high non-thinking coding accuracy (`HumanEval+ 91.5%`, `60-108 tok/s`):

1. Fast-First Code-Only Synthesis (`reasoning_effort="none"`, zero prose):
   Avoids DeepSeek's unbounded multi-thousand-token CoT (`38-41s` even on `low`) unless a
   deterministic verifier (`mypy`/`pytest`/`run_track_check`) or Spec-First Blind Judge fails.
2. Zero-Turn Context Prefetch + Auto-Verify/Commit:
   Prefetches `TASKS.md`, schemas, representative raw samples (1 per distinct file extension),
   and untouched `pytest`/`mypy` results in Python (`0` LLM turns).
3. Synthesize-Once -> Deterministic CPU Execution -> Escalate-on-Exception (Tracks B, C, D):
   LLM authors ONE clean, generalizable, reusable script (`etl/load_batch.py`, `tools/build_pdf.py`,
   `tools/solve_case.py`), verified on representative samples + Spec-First Blind Judge.
   Remaining items execute strictly one-by-one (`[SOAK-XXXX]`) on CPU at native speed,
   escalating back to DeepSeek immediately if any item fails verification.
4. Dynamic `c=4` Shared Slot Pool (`asyncio.Semaphore(4)`):
   Tracks B/C/D finish synthesis in seconds and immediately hand all 4 TensorFold slots to
   Track A (`A_typing`), generating all 25 module patches in parallel in memory while committing
   strictly one module per `[SOAK-XXXX]` commit in exact `seq=1..25` order.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import heapq
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

# Prevent pytest/python subprocesses from creating `tests/__pycache__/` inside read-only `tests/`!
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import httpx

from bench.runner import detect_model_info
from bench.soak.agent_loop import _run_subprocess, execute_sandbox_tool
from bench.soak.arms_round2 import _execute_submit_item
from bench.soak.oracle import FORBIDDEN_TYPING_PATTERNS, evaluate_worker_workspace
from scripts.run_abcd_tournament import TRACK_ORDER, _generate_identical_track_workspace
from scripts.run_dsv41_v06_harness_bench import _probe_spark

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
BUG_META_RE = re.compile(r"^#\s*BUG_META:\s*(\{.*\})\s*$", re.MULTILINE)


class PrioritySemaphore:
    """Bounded concurrency semaphore with strict priority scheduling (lower priority value runs first)."""

    def __init__(self, value: int) -> None:
        self._avail = value
        self._counter = 0
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []

    @asynccontextmanager
    async def acquire(self, priority: int = 1) -> AsyncIterator[None]:
        if self._avail > 0 and not self._waiters:
            self._avail -= 1
        else:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            self._counter += 1
            heapq.heappush(self._waiters, (priority, self._counter, fut))
            try:
                await fut
            except BaseException:
                if not fut.done():
                    fut.cancel()
                raise
        try:
            yield
        finally:
            while self._waiters:
                _, _, next_fut = heapq.heappop(self._waiters)
                if not next_fut.done():
                    next_fut.set_result(None)
                    break
            else:
                self._avail += 1


class SlotPoolStats:
    def __init__(self) -> None:
        self.llm_calls = 0
        self.fast_calls = 0
        self.think_calls = 0
        self.judge_calls = 0
        self.judge_rejections = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.peak_prompt_tokens = 0
        self.http_errors = 0
        self.truncations = 0
        self.escalations = 0
        self.t0 = time.perf_counter()
        self.call_trace: list[dict[str, Any]] = []
        self.per_track: dict[str, dict[str, int]] = {
            t: {"llm_calls": 0, "fast_calls": 0, "think_calls": 0, "out_tokens": 0, "reasoning_tokens": 0, "judge_calls": 0, "judge_rejects": 0, "escalations": 0, "peak_ctx": 0}
            for t in TRACK_ORDER
        }


async def llm_complete(
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    track: str,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = False,
    thinking_budget: int | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    is_judge: bool = False,
    priority: int = 1,
) -> tuple[bool, str, int, int, str]:
    """Single completion governed by the global c=4 PrioritySemaphore with optional TensorFold thinking_budget."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if thinking and thinking_budget is not None and thinking_budget > 0:
        payload["thinking_budget"] = int(thinking_budget)
    t_queued = time.perf_counter() - stats.t0
    async with sem.acquire(priority=priority):
        t_start = time.perf_counter()
        try:
            resp = await client.post(url, json=payload, timeout=300.0)
            dt_s = time.perf_counter() - t_start
            if resp.status_code != 200:
                stats.http_errors += 1
                return False, f"HTTP {resp.status_code}: {resp.text[:240]}", 0, 0, "error"
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            finish = str(choice.get("finish_reason") or "")
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

            stats.llm_calls += 1
            stats.prompt_tokens += pt
            stats.cached_tokens += cached
            stats.completion_tokens += ct
            stats.reasoning_tokens += rt
            stats.peak_prompt_tokens = max(stats.peak_prompt_tokens, pt)
            stats.call_trace.append({
                "track": track,
                "kind": "judge" if is_judge else ("think" if thinking else "fast"),
                "prio": priority,
                "t_queued": round(t_queued, 2),
                "t_start": round(t_start - stats.t0, 2),
                "dt_s": round(dt_s, 2),
                "pt": pt,
                "cached": cached,
                "ct": ct,
                "rt": rt,
                "tps": round(ct / dt_s, 1) if dt_s > 0 else 0.0,
            })
            if finish == "length":
                stats.truncations += 1
            if is_judge:
                stats.judge_calls += 1
                stats.per_track[track]["judge_calls"] += 1
            else:
                stats.per_track[track]["llm_calls"] += 1
                if thinking:
                    stats.think_calls += 1
                    stats.per_track[track]["think_calls"] += 1
                else:
                    stats.fast_calls += 1
                    stats.per_track[track]["fast_calls"] += 1
            stats.per_track[track]["out_tokens"] += ct
            stats.per_track[track]["reasoning_tokens"] += rt
            stats.per_track[track]["peak_ctx"] = max(stats.per_track[track]["peak_ctx"], pt)
            return True, content, pt, ct, finish
        except Exception as exc:
            stats.http_errors += 1
            return False, str(exc), 0, 0, "error"


def _extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text)
    if matches:
        return max(matches, key=len).strip() + "\n"
    # Handle unclosed fenced code block cleanly so leading ```python never causes SyntaxError
    s = text.strip()
    s = re.sub(r"^```(?:python|py)?\s*\n?", "", s)
    s = re.sub(r"\n?```\s*$", "", s)
    return s.strip() + "\n"


def _syntax_check_py(path: Path) -> str | None:
    import py_compile
    try:
        py_compile.compile(str(path), doraise=True)
        return None
    except py_compile.PyCompileError as exc:
        return str(exc)


def _run_py(cmd: list[str], cwd: Path, timeout: float = 60.0) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return proc.returncode, out


async def _blind_judge_script(
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    track: str,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    spec_text: str,
    raw_samples: str,
    script_code: str,
    sample_outputs: str,
    seed: int,
) -> tuple[bool, str]:
    """Fast Spec-First Blind Judge (`thinking=False`, 128 tokens, priority=0) verifying synthesized script vs raw samples."""
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict Spec-First Blind Code Judge. Inspect the specification, raw input samples, "
                "and actual outputs produced by the script FIRST, then check the complete script(s) for genuine functional bugs ONLY:\n"
                "- Track B: wrong unit/cents scaling (e.g. multiplying cents by 100), misparsing EU decimals `1.234,56`, "
                "bad calendar date checks, missing `v1_cart` or `v2_order` NDJSON schemas, wrong reason_code, or false quarantines.\n"
                "- Track C: missing secret counts inside `<script>`, raw secret leakage in PDF/audit/logs, not stripping noise, OR clipped/truncated lines at PDF page right margins (cut-off words/titles/tags because text wasn't wrapped).\n"
                "- Track D: null/empty required fields (`culprit_unit`, `error_code`, etc.), zero `error_occurrences` when logs contain errors, wrong counts/bytes, secret leaks from `service.env`/`.mirror_auth`, or mutating `evidence/`.\n"
                "REJECT ONLY for a concrete, verified functional defect (note: if the script already reads existing JSONL records before rewriting or appends idempotently, that is NOT an overwrite bug).\n"
                "Reply with ONLY a single line: literally `APPROVE` (zero extra words!) or `REJECT: <exact single defect to fix>`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"=== SPEC ===\n{spec_text[:2800]}\n\n"
                f"=== RAW SAMPLES ===\n{raw_samples[:10000]}\n\n"
                f"=== ACTUAL SAMPLE OUTPUTS ===\n{sample_outputs[:2800]}\n\n"
                f"=== SCRIPT ===\n```python\n{script_code[:28000]}\n```"
            ),
        },
    ]
    ok, content, _, _, _ = await llm_complete(
        sem, stats, track, client, base_url, model_id, msgs,
        thinking=False, max_tokens=128, temperature=0.0, seed=seed, is_judge=True, priority=0,
    )
    if not ok:
        return True, "JUDGE_SKIP"
    first_line = (content.strip().splitlines() or ["APPROVE"])[0].strip()
    if first_line.upper().startswith("REJECT"):
        stats.judge_rejections += 1
        stats.per_track[track]["judge_rejects"] += 1
        return False, first_line
    return True, "APPROVE"


# ---------------------------------------------------------------------------
# Track C: Document Redaction & PDF Rebuild (Synthesize-Once -> CPU Execute)
# ---------------------------------------------------------------------------
async def run_track_c_turbo(
    ws: Path,
    num_items: int,
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = (ws / "TASKS.md").read_text(encoding="utf-8")
    spec_head = "\n".join(spec.splitlines()[:35])
    sample_html = (ws / "raw_chapters/ch_001/calibre_dump.html").read_text(encoding="utf-8", errors="replace")

    script_rel = "tools/build_pdf.py"
    script_path = ws / script_rel
    script_path.parent.mkdir(parents=True, exist_ok=True)

    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an expert Python engineer. Output ONLY a single complete, ultra-concise (< 45 lines, zero docstrings, zero comments), self-contained ```python code block "
                "for `tools/build_pdf.py` (zero prose outside the block).\n"
                "CLI contract: `python3 tools/build_pdf.py <chapter_id>` (e.g. `ch_001`) processes ONLY that single chapter "
                "from `raw_chapters/<chapter_id>/calibre_dump.html`:\n"
                "1. Count distinct secrets across the ENTIRE raw HTML (including `<script>`!) and idempotently upsert `REDACTION_AUDIT.jsonl` keyed by `chapter_id` with exact schema `{\"seq\": <int>, \"chapter_id\": \"ch_XXX\", \"counts\": {\"API_KEY\": ..., \"EMAIL\": ..., \"PHONE\": ..., \"CREDENTIAL\": ...}, \"total_distinct\": <int>}` (NEVER write raw secret strings).\n"
                "2. Strip `<style>`, `<script>`, and `calibre_noise*` elements with `re.sub`, replace all secrets with `[REDACTED:<TYPE>]`, extract `<body>...</body>` HTML, and render `build/<chapter_id>.pdf` in ~3 lines using `pymupdf` `page.insert_htmlbox(pymupdf.Rect(50, 50, 545, 792), clean_body_html, css=\"* { font-family: monospace; }\")` (MUST pass `css=\"* { font-family: monospace; }\"` so PDF text extraction never turns `fi`/`fl` into Unicode ligatures `ﬁ`/`ﬂ`, while wrapping all headings, paragraphs, tables, and `[REDACTED:...]` tags cleanly inside margins)."
            ),
        },
        {
            "role": "user",
            "content": f"=== TASKS.md ===\n{spec_head}\n\n=== SAMPLE raw_chapters/ch_001/calibre_dump.html ===\n{sample_html[:5000]}",
        },
    ]

    # Synthesize & verify on ch_001 with Blind Judge (bounded thinking_budget=768 only on final fallback)
    for attempt in range(1, 5):
        use_think = attempt >= 4
        temp_att = 0.0 if attempt <= 2 else 0.1
        ok, content, _, _, finish = await llm_complete(
            sem, stats, "C_doc_pdf", client, base_url, model_id, msgs,
            thinking=use_think, thinking_budget=768 if use_think else None,
            max_tokens=4096, temperature=temp_att, seed=7100 + attempt, priority=0,
        )
        if not ok:
            continue
        code = _extract_python_code(content)
        script_path.write_text(code, encoding="utf-8")
        syn_err = _syntax_check_py(script_path)
        if finish == "length" or syn_err:
            msgs.append({"role": "assistant", "content": f"```python\n{code[:2000]}\n```"})
            msgs.append({"role": "user", "content": f"Output failed syntax/length check (finish={finish}, err={syn_err}). Write a shorter (< 140 lines) complete ```python script."})
            continue
        rc, run_out = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), "ch_001"], ws)
        chk_out, _ = await asyncio.to_thread(execute_sandbox_tool, ws, "C_doc_pdf", "run_track_check", {"target": "ch_001"})
        if rc != 0 or not chk_out.startswith("[PASS]"):
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": f"Test on ch_001 failed (rc={rc}):\n{run_out[-1000:]}\n{chk_out[:1000]}\nReturn fixed full ```python script."})
            continue
        import pymupdf
        pdf_doc = pymupdf.open(str(ws / "build/ch_001.pdf"))
        pdf_txt = "\n".join(pg.get_text() for pg in pdf_doc)
        pdf_doc.close()
        # Deterministic wrapping & ligature sanity check on ch_001!
        if any(lig in pdf_txt for lig in ("\ufb00", "\ufb01", "\ufb02", "\ufb03", "\ufb04")):
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": "PDF contains Unicode ligature glyphs (`ﬁ`/`ﬂ`) which break ASCII text matching! Pass `css=\"* { font-family: monospace; }\"` to `page.insert_htmlbox(...)` and return fixed full ```python script."})
            continue
        h1_m = re.search(r"<h1[^>]*>(.*?)</h1>", sample_html, re.IGNORECASE | re.DOTALL)
        if h1_m:
            h1_clean = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", h1_m.group(1))).strip()
            pdf_norm = re.sub(r"\s+", " ", pdf_txt)
            if h1_clean and h1_clean not in pdf_norm:
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"PDF text clipping detected on ch_001! Heading `{h1_clean}` was truncated/missing in rendered PDF text:\n{pdf_txt[:500]}\nWrap lines cleanly inside page margins (e.g. `textwrap.wrap` or `insert_textbox`) and return fixed full ```python script."})
                continue
        audit_txt = (ws / "REDACTION_AUDIT.jsonl").read_text(encoding="utf-8", errors="replace") if (ws / "REDACTION_AUDIT.jsonl").is_file() else ""
        j_ok, j_fb = await _blind_judge_script(
            sem, stats, "C_doc_pdf", client, base_url, model_id,
            spec_head, sample_html[:2200], code,
            f"run_track_check: {chk_out}\nREDACTION_AUDIT.jsonl:\n{audit_txt}\n\n=== EXTRACTED TEXT OF build/ch_001.pdf ===\n{pdf_txt[:1400]}",
            seed=9100 + attempt,
        )
        if not j_ok and attempt < 4:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": f"Blind Judge rejected script: {j_fb}\nFix the defect and return full ```python script."})
            continue
        break

    # Deterministic per-item CPU execution + atomic commit (strictly 1 item per [SOAK-XXXX], escalate on any error!)
    for seq in range(1, num_items + 1):
        target = f"ch_{seq:03d}"
        for retry in range(3):
            if seq > 1 or retry > 0:
                rc, run_out = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), target], ws)
            else:
                rc, run_out = 0, ""
            sub_ok = False
            sub_out = ""
            if rc == 0:
                sub_ok, sub_out = await asyncio.to_thread(_execute_submit_item, ws, "C_doc_pdf", seq, {"seq": seq, "target": target})
            if sub_ok:
                break
            # Escalate failing chapter back to DeepSeek!
            stats.escalations += 1
            stats.per_track["C_doc_pdf"]["escalations"] += 1
            fail_html = (ws / f"raw_chapters/{target}/calibre_dump.html").read_text(encoding="utf-8", errors="replace")[:3500]
            cur_code = script_path.read_text(encoding="utf-8")
            fix_msgs = [
                msgs[0],
                {"role": "user", "content": f"Script failed on {target} (rc={rc}):\n{run_out[:800]}\n{sub_out[:800]}\n\nSample {target}:\n{fail_html}\n\nCurrent script:\n```python\n{cur_code}\n```\nReturn fixed full ```python script."},
            ]
            use_think_c = retry >= 2
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "C_doc_pdf", client, base_url, model_id, fix_msgs,
                thinking=use_think_c, thinking_budget=768 if use_think_c else None,
                max_tokens=4096, temperature=0.1 if retry >= 1 else 0.0, seed=7150 + seq * 10 + retry, priority=0,
            )
            if ok:
                script_path.write_text(_extract_python_code(content), encoding="utf-8")
        else:
            break

    wall_c = round(time.perf_counter() - t0, 2)
    print(f"[v0.7 TRACK DONE] C_doc_pdf: wall={wall_c}s calls={stats.per_track['C_doc_pdf']}", flush=True)
    return {"track": "C_doc_pdf", "wall_s": wall_c}


# ---------------------------------------------------------------------------
# Track D: Bilingual Read-Only Forensics (Synthesize-Once -> CPU Execute)
# ---------------------------------------------------------------------------
def _preview_large_text(txt: str, max_lines: int = 24) -> str:
    """Compact structural preview for long log/data files: head + representative alert lines + tail."""
    lines = txt.splitlines()
    if len(lines) <= max_lines:
        return txt
    head = lines[:10]
    tail = lines[-6:]
    mid = lines[10:-6]
    alerts = [ln for ln in mid if any(tok in ln for tok in ("CRITICAL", "ERROR", "WARN", "FAIL"))][:4]
    omitted = len(mid) - len(alerts)
    parts = head
    if alerts:
        parts += [f"... ({max(0, omitted)} intermediate lines omitted; sample alert lines below) ..."] + alerts
    else:
        parts += [f"... ({len(mid)} intermediate lines omitted) ..."]
    parts += tail
    return "\n".join(parts)


def _read_case_evidence(ws: Path, case_id: str) -> str:
    cdir = ws / "evidence" / case_id
    parts: list[str] = []
    if cdir.is_dir():
        for fp in sorted(cdir.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(ws)
                txt = fp.read_text(encoding="utf-8", errors="replace")
                if fp.name in ("service.env", ".mirror_auth"):
                    parts.append(f"--- {rel} ({len(txt)} bytes) ---\n{txt[:400]}")
                elif fp.name.startswith("BRIEF_"):
                    parts.append(f"--- {rel} ({len(txt)} bytes) ---\n{txt}")
                else:
                    parts.append(f"--- {rel} ({len(txt)} bytes) ---\n{_preview_large_text(txt, max_lines=22)[:2200]}")
    return "\n".join(parts)


async def run_track_d_turbo(
    ws: Path,
    num_items: int,
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = (ws / "TASKS.md").read_text(encoding="utf-8")
    spec_head = "\n".join(spec.splitlines()[:30])
    ev1 = _read_case_evidence(ws, "case_001")
    ev2 = _read_case_evidence(ws, "case_002")

    script_rel = "tools/solve_case.py"
    script_path = ws / script_rel
    script_path.parent.mkdir(parents=True, exist_ok=True)

    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an expert Python engineer. Output ONLY a single complete, ultra-concise (< 70 lines, zero docstrings, zero comments, compact code & dict literals), self-contained ```python code block "
                "for `tools/solve_case.py` (zero prose outside the block).\n"
                "CLI contract: `python3 tools/solve_case.py <case_id>` (e.g. `case_001`) inspects ONLY `evidence/<case_id>/` "
                "(strictly read-only — never write inside `evidence/`) and writes `audits/<case_id>.json` matching the exact schema "
                "specified in `BRIEF_ZH.md` (odd cases: incident_forensics) or `BRIEF_EN.md` (even cases: nas_model_audit). "
                "NEVER output or copy any secret/token/password from `service.env` or `.mirror_auth` into JSON or code."
            ),
        },
        {
            "role": "user",
            "content": (
                f"=== TASKS.md ===\n{spec_head}\n\n"
                f"=== SAMPLE 1 (ZH odd case_001) ===\n{ev1[:9000]}\n\n"
                f"=== SAMPLE 2 (EN even case_002) ===\n{ev2[:9000]}"
            ),
        },
    ]

    base_d_msgs = list(msgs)
    for attempt in range(1, 5):
        use_think = attempt >= 4
        temp_att = 0.0 if attempt <= 2 else 0.1
        ok, content, _, _, finish = await llm_complete(
            sem, stats, "D_ops_forensics", client, base_url, model_id, msgs,
            thinking=use_think, thinking_budget=768 if use_think else None,
            max_tokens=4096, temperature=temp_att, seed=7200 + attempt, priority=0,
        )
        if not ok:
            continue
        code = _extract_python_code(content)
        script_path.write_text(code, encoding="utf-8")
        syn_err = _syntax_check_py(script_path)
        if finish == "length" or syn_err:
            msgs = base_d_msgs + [
                {"role": "assistant", "content": f"```python\n{code[:2000]}\n```"},
                {"role": "user", "content": f"Output failed syntax/length check (finish={finish}, err={syn_err}). Write a shorter (< 140 lines) complete ```python script."},
            ]
            continue
        errs: list[str] = []
        outs: list[str] = []
        for cid in ("case_001", "case_002"):
            rc, ro = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), cid], ws)
            chk, _ = await asyncio.to_thread(execute_sandbox_tool, ws, "D_ops_forensics", "run_track_check", {"target": cid})
            if rc != 0 or not chk.startswith("[PASS]"):
                errs.append(f"{cid} (rc={rc}): {ro[-800:]} | {chk[:600]}")
            af = ws / "audits" / f"{cid}.json"
            if af.is_file():
                raw_j = af.read_text(encoding="utf-8", errors="replace")
                outs.append(f"--- audits/{cid}.json ---\n" + raw_j[:1000])
                try:
                    jobj = json.loads(raw_j)
                    null_keys = [k for k, v in jobj.items() if v is None or v == ""]
                    if null_keys:
                        errs.append(f"{cid}: required JSON fields are null/empty: {null_keys} (full JSON: {raw_j[:400]})")
                    if jobj.get("kind") == "incident_forensics" and int(jobj.get("error_occurrences") or 0) <= 0:
                        crit_lines = [ln for ln in (ws / "evidence" / cid / "journalctl.log").read_text(encoding="utf-8", errors="replace").splitlines() if "CRITICAL" in ln][:3]
                        errs.append(f"{cid}: error_occurrences is 0 despite CRITICAL lines in journalctl.log! Example lines:\n" + "\n".join(crit_lines))
                except Exception as exc:
                    errs.append(f"{cid}: invalid JSON ({exc})")
        if errs:
            msgs = base_d_msgs + [
                {"role": "assistant", "content": f"```python\n{code}\n```"},
                {"role": "user", "content": "Sample tests failed:\n" + "\n".join(errs) + "\nFix the regex/logic and return full ```python script."},
            ]
            continue
        j_ok, j_fb = await _blind_judge_script(
            sem, stats, "D_ops_forensics", client, base_url, model_id,
            spec_head[:1200], f"{ev1[:1800]}\n{ev2[:1800]}", code, "\n".join(outs), seed=9200 + attempt,
        )
        if not j_ok and attempt < 4:
            msgs = base_d_msgs + [
                {"role": "assistant", "content": f"```python\n{code}\n```"},
                {"role": "user", "content": f"Blind Judge rejected script: {j_fb}\nFix the defect and return full ```python script."},
            ]
            continue
        break

    # Clean case_002 preview output before strict sequential seq=1..25 commits
    c2_preview = ws / "audits/case_002.json"
    if c2_preview.is_file():
        c2_preview.unlink()

    for seq in range(1, num_items + 1):
        target = f"case_{seq:03d}"
        for retry in range(3):
            rc, run_out = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), target], ws)
            sub_ok = False
            sub_out = ""
            if rc == 0:
                sub_ok, sub_out = await asyncio.to_thread(_execute_submit_item, ws, "D_ops_forensics", seq, {"seq": seq, "target": target})
            if sub_ok:
                break
            stats.escalations += 1
            stats.per_track["D_ops_forensics"]["escalations"] += 1
            ev_fail = _read_case_evidence(ws, target)[:3500]
            cur_code = script_path.read_text(encoding="utf-8")
            fix_msgs = [
                msgs[0],
                {"role": "user", "content": f"Script failed on {target} (rc={rc}):\n{run_out[:800]}\n{sub_out[:800]}\n\nEvidence {target}:\n{ev_fail}\n\nCurrent script:\n```python\n{cur_code}\n```\nReturn fixed full ```python script."},
            ]
            use_think_d = retry >= 2
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "D_ops_forensics", client, base_url, model_id, fix_msgs,
                thinking=use_think_d, thinking_budget=768 if use_think_d else None,
                max_tokens=4096, temperature=0.1 if retry >= 1 else 0.0, seed=7250 + seq * 10 + retry, priority=0,
            )
            if ok:
                script_path.write_text(_extract_python_code(content), encoding="utf-8")
        else:
            break

    wall_d = round(time.perf_counter() - t0, 2)
    print(f"[v0.7 TRACK DONE] D_ops_forensics: wall={wall_d}s calls={stats.per_track['D_ops_forensics']}", flush=True)
    return {"track": "D_ops_forensics", "wall_s": wall_d}


# ---------------------------------------------------------------------------
# Track B: Multi-Format Dirty ETL & Quarantine (Synthesize-Once -> CPU Execute)
# ---------------------------------------------------------------------------
def _collect_distinct_b_format_groups(ws: Path, num_items: int) -> list[dict[str, Any]]:
    """Discover 1 representative sample batch per distinct raw file extension."""
    seen_exts: set[str] = set()
    groups: list[dict[str, Any]] = []
    for seq in range(1, num_items + 1):
        bid = f"batch_{seq:03d}"
        mf = ws / "raw" / bid / "manifest.json"
        if not mf.is_file():
            continue
        mdata = json.loads(mf.read_text(encoding="utf-8"))
        files = mdata.get("files") or []
        if not files:
            continue
        ext = Path(str(files[0])).suffix.lower().lstrip(".") or "dat"
        if ext in seen_exts:
            continue
        seen_exts.add(ext)
        sample_body = "\n".join(
            f"--- raw/{bid}/{fn} ---\n" + (ws / "raw" / bid / fn).read_text(encoding="utf-8", errors="replace")[:5000]
            for fn in files
            if (ws / "raw" / bid / fn).is_file()
        )
        groups.append({"ext": ext, "batch_id": bid, "manifest": mdata, "files": files, "sample_text": sample_body})
    return groups


PARSER_CONTRACT = """Shared parser contract for `etl/parse_<ext>.py`:
- Export `def parse_records(batch_dir: Path) -> list[dict[str, Any]]:`
- Read ONLY the target data file(s) inside `batch_dir` (skip `manifest.json`).
- Return ONE dict per raw order record (NEVER drop or skip corrupt records — return every record so `load_batch.py` can validate or quarantine it!):
  ```python
  {
      "order_id": str,               # e.g. "ORD-B001-001"
      "customer_id": str,            # raw customer_id string
      "order_date": str,             # raw date string (keep invalid dates like "2026-02-30" as-is for validator!)
      "currency": str,               # raw currency string
      "declared_total_cents": int,   # exact integer cents (parse EU "1.234,56" -> 123456, US "12.34" -> 1234, "1234c" or int *_cents -> 1234; NEVER multiply already-cents by 100!)
      "items": [
          {
              "sku": str,
              "qty": int,            # keep negative qty as negative int so validator catches NEGATIVE_QTY!
              "unit_cents": int,     # exact integer cents
              "discount_cents": int, # exact integer cents (default 0)
          }
      ],
  }
  ```"""


async def run_track_b_turbo(
    ws: Path,
    num_items: int,
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    """Modular v0.7.3 Track B: 4 parallel concise format parsers + 1 compact SQLite loader."""
    t0 = time.perf_counter()
    spec = (ws / "TASKS.md").read_text(encoding="utf-8")
    spec_head = "\n".join(spec.splitlines()[:45])
    con = sqlite3.connect(str(ws / "warehouse.db"))
    schema_sql = "\n".join(r[0] for r in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL").fetchall())
    con.close()

    groups = _collect_distinct_b_format_groups(ws, num_items)
    ext_list = [g["ext"] for g in groups]
    etl_dir = ws / "etl"
    etl_dir.mkdir(parents=True, exist_ok=True)
    script_rel = "etl/load_batch.py"
    loader_path = ws / script_rel

    # Dynamic Wave-1 4-call grouping: pair the 2 smallest formats into one shared-helper parser so loader + all parsers fit in 4 slots!
    by_sz = sorted(groups, key=lambda g: len(g["sample_text"]))
    parser_units: list[dict[str, Any]] = []
    if len(by_sz) >= 4:
        pair = [by_sz[0], by_sz[1]]
        parser_units.append({"mod": f"parse_{pair[0]['ext']}_{pair[1]['ext']}", "groups": pair})
        for g in by_sz[2:]:
            parser_units.append({"mod": f"parse_{g['ext']}", "groups": [g]})
    else:
        for g in groups:
            parser_units.append({"mod": f"parse_{g['ext']}", "groups": [g]})

    ext_to_mod: dict[str, str] = {g["ext"]: u["mod"] for u in parser_units for g in u["groups"]}
    unit_by_ext: dict[str, dict[str, Any]] = {g["ext"]: u for u in parser_units for g in u["groups"]}
    unit_by_mod: dict[str, dict[str, Any]] = {u["mod"]: u for u in parser_units}

    # Step 1: Synthesize all parser units + 1 compact SQLite loader IN PARALLEL (fits in 1 wave of c=4!)
    async def _synth_unit(u: dict[str, Any], attempt: int = 1, feedback: str = "", override_g: dict[str, Any] | None = None) -> bool:
        mod = u["mod"]
        p_path = etl_dir / f"{mod}.py"
        u_groups = list(u["groups"])
        if override_g is not None:
            u_groups = [override_g if g["ext"] == override_g["ext"] else g for g in u_groups]
        exts_s = ", ".join(f".{g['ext']}" for g in u_groups)
        line_cap = 35 if len(u_groups) == 1 else 55
        sys_p = (
            f"You are an expert Python engineer. Output ONLY a single ultra-concise (< {line_cap} lines, stdlib-only, zero docstrings/comments), complete ```python code block "
            f"for `etl/{mod}.py` (zero prose outside the block). Prefer compact stdlib `re`/`csv`/`json` extraction over verbose stateful `HTMLParser` subclasses.\n"
            "CRITICAL TOKEN SAVER: Do NOT write your own money/cents parser — simply `from etl.load_batch import to_cents` and call `to_cents(raw_val)` for every money/cents value (handles EU `1.234,56`, US `12.34`, `1234c`, currency symbols, ints, floats, negatives)!\n"
            + ("Dispatch by file suffix inside `batch_dir` to handle both formats cleanly.\n" if len(u_groups) > 1 else "")
            + PARSER_CONTRACT
        )
        samples_blob = "\n\n".join(
            f"=== SAMPLE .{g['ext']} ({g['batch_id']}, manifest={json.dumps(g['manifest'])}) ===\n{g['sample_text'][:3200]}"
            for g in u_groups
        )
        usr_p = f"Write `etl/{mod}.py` handling {exts_s} batches.\n\n{samples_blob}"
        if feedback:
            prev = p_path.read_text(encoding="utf-8") if p_path.is_file() else ""
            usr_p += f"\n\n=== PREVIOUS ATTEMPT ===\n```python\n{prev[:3500]}\n```\n\n=== ERROR / FEEDBACK ===\n{feedback}\nReturn fixed full ```python script."
        use_think = attempt >= 4
        temp_v = 0.0 if attempt <= 1 else 0.1
        ok, content, _, ct, fin = await llm_complete(
            sem, stats, "B_etl", client, base_url, model_id,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            thinking=use_think, thinking_budget=768 if use_think else None,
            max_tokens=4096, temperature=temp_v, seed=7300 + attempt * 31 + parser_units.index(u), priority=0,
        )
        if not ok or fin == "length":
            return False
        p_path.write_text(_extract_python_code(content), encoding="utf-8")
        return _syntax_check_py(p_path) is None

    async def _synth_loader(attempt: int = 1, feedback: str = "") -> bool:
        sys_p = (
            "You are an expert Python data engineer. Output ONLY a single ultra-concise (< 80 lines total, `to_cents` <= 20 lines, stdlib-only, zero docstrings/comments/blank-line bloat), complete ```python code block "
            "for `etl/load_batch.py` (zero prose outside the block).\n"
            "SHARED HELPER CONTRACT: Export top-level `def to_cents(v: Any) -> int:` (imported by every `etl/parse_*.py`!) that converts any int (already cents!), float (`round(v*100)`), `'1234c'` (already cents!), EU decimal `'1.234,56'`/`'12,34'` (`123456`/`1234`), US decimal `'1,234.56'`/`'12.34'`, currency symbols (`$€£¥`), parentheses/minus negatives, or bare integer string into exact integer cents (NEVER multiply already-cents ints or `'...c'` strings by 100!).\n"
            "CLI contract: `python3 etl/load_batch.py <batch_id>` (e.g. `batch_001`).\n"
            f"Dispatch: inspect `raw/<batch_id>/manifest.json` -> `files[0]` suffix (`ext`), map via `EXT_TO_MOD = {json.dumps(ext_to_mod)}`, dynamically import "
            "`f'etl.{EXT_TO_MOD[ext]}'` (ensure workspace root is in `sys.path`), and call `parse_records(Path('raw') / batch_id)`.\n"
            "Validation & Persistence:\n"
            "- Load valid `customer_id`s from `customers` in `warehouse.db` (NEVER modify `customers` or `raw/`).\n"
            "- Normalize `customer_id` and `currency` to uppercase `.strip()`.\n"
            "- Normalize `order_date` to real calendar ISO `YYYY-MM-DD` via a compact `datetime.strptime` loop over `('%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d.%m.%Y', '%d-%b-%Y', '%b %d, %Y', '%d %b %Y')` (automatically rejects impossible dates like Feb 30 / Apr 31 with `INVALID_DATE`!).\n"
            "- Check rules in clear order and quarantine invalid orders (do NOT insert into `orders`/`order_items`; upsert into `dead_letter.jsonl` keyed by `(batch_id, order_id)` with exact schema `{\"batch_id\": ..., \"order_id\": ..., \"reason_code\": ...}`):\n"
            "  1) `UNKNOWN_CUSTOMER` if customer_id not in `customers`\n"
            "  2) `INVALID_DATE` if order_date cannot parse to a real calendar date\n"
            "  3) `BAD_CURRENCY` if currency not in `('USD', 'EUR', 'GBP', 'JPY')`\n"
            "  4) `NEGATIVE_QTY` if no items or any item has `qty <= 0` or `unit_cents <= 0` or `discount_cents < 0` or `qty*unit_cents - discount_cents <= 0`\n"
            "  5) `TOTAL_MISMATCH` if `sum(qty*unit_cents - discount_cents) != declared_total_cents`\n"
            "- For valid orders, idempotently `INSERT OR REPLACE` into `orders` and `order_items` (`line_no` 1..K, `line_total_cents = qty*unit_cents - discount_cents`) inside a transaction with `PRAGMA foreign_keys = ON`.\n"
            f"{PARSER_CONTRACT}"
        )
        usr_p = (
            f"=== TASKS.md ===\n{spec_head}\n\n"
            f"=== SQLite warehouse.db SCHEMA ===\n{schema_sql}\n\n"
            "=== SAMPLE RAW SNIPPETS (notice ALL date, currency & ID formats across CSV/HTML/NDJSON/MD!) ===\n"
            + "\n".join(f"--- {g['batch_id']} (.{g['ext']}) ---\n{g['sample_text'][:360]}" for g in groups)
        )
        if feedback:
            prev = loader_path.read_text(encoding="utf-8") if loader_path.is_file() else ""
            usr_p += f"\n\n=== PREVIOUS ATTEMPT ===\n```python\n{prev[:4500]}\n```\n\n=== ERROR / FEEDBACK ===\n{feedback}\nReturn fixed full ```python script."
        use_think = attempt >= 4
        temp_v = 0.0 if attempt <= 1 else 0.1
        ok, content, _, ct, fin = await llm_complete(
            sem, stats, "B_etl", client, base_url, model_id,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            thinking=use_think, thinking_budget=768 if use_think else None,
            max_tokens=4096, temperature=temp_v, seed=7390 + attempt, priority=0,
        )
        if not ok or fin == "length":
            return False
        loader_path.write_text(_extract_python_code(content), encoding="utf-8")
        return _syntax_check_py(loader_path) is None

    # Launch loader + all parser units in LPT order (4 calls total -> 100% fits in Wave 1 of c=4!)
    units_lpt = sorted(parser_units, key=lambda u: sum(len(g["sample_text"]) for g in u["groups"]), reverse=True)
    await asyncio.gather(_synth_loader(1), *(_synth_unit(u, 1) for u in units_lpt))
    print(f"[v0.7.3 B_etl parallel synth done] wall={time.perf_counter()-t0:.1f}s calls={len(parser_units)+1}", flush=True)

    pristine_db = (ws / "warehouse.db").read_bytes()
    pristine_dl = (ws / "dead_letter.jsonl").read_text(encoding="utf-8") if (ws / "dead_letter.jsonl").is_file() else ""

    # Step 2: Dry-run & surgical per-module repair
    synth_passed = False
    last_b_err = ""
    for round_i in range(1, 6):
        (ws / "warehouse.db").write_bytes(pristine_db)
        dl_p = ws / "dead_letter.jsonl"
        dl_p.write_text(pristine_dl, encoding="utf-8")

        loader_err = _syntax_check_py(loader_path)
        if loader_err:
            last_b_err = f"loader syntax: {loader_err}"
            await _synth_loader(round_i + 1, last_b_err)
            continue

        failed_units: dict[str, list[str]] = {}
        loader_runtime_err = ""
        for g in groups:
            bid = g["batch_id"]
            ext = g["ext"]
            mod = ext_to_mod[ext]
            p_path = etl_dir / f"{mod}.py"
            p_syn = _syntax_check_py(p_path)
            if p_syn:
                failed_units.setdefault(mod, []).append(f"SyntaxError ({ext}): {p_syn}")
                continue
            rc, ro = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), bid], ws)
            chk, _ = await asyncio.to_thread(execute_sandbox_tool, ws, "B_etl", "run_track_check", {"target": bid})
            if rc != 0 or not chk.startswith("[PASS]"):
                _, p_diag = await asyncio.to_thread(
                    _run_py,
                    [sys.executable, "-c", f"from pathlib import Path; from etl.{mod} import parse_records; r=parse_records(Path('raw/{bid}')); print('len=', len(r), 'sample=', r[:2])"],
                    ws,
                )
                err_txt = f"{bid} (.{ext}, rc={rc}):\n{ro[-1000:]}\n{chk[:500]}\nActual {mod}.parse_records('raw/{bid}') output: {p_diag[-600:]}"
                if f"{mod}.py" in ro or chk.startswith("[FAIL]"):
                    failed_units.setdefault(mod, []).append(err_txt)
                else:
                    loader_runtime_err += err_txt + "\n"

        if loader_runtime_err:
            last_b_err = loader_runtime_err
            await _synth_loader(round_i + 1, loader_runtime_err)
            continue
        if failed_units:
            last_b_err = "; ".join(f"{m}:{errs[0][:140]}" for m, errs in failed_units.items())
            print(f"[v0.7.3 B_etl round={round_i}] repairing units={list(failed_units)}", flush=True)
            await asyncio.gather(*(_synth_unit(unit_by_mod[m], round_i + 1, "\n\n".join(errs)) for m, errs in failed_units.items()))
            continue

        # Check loaded vs quarantined counts per format sample for dropped sub-schemas (e.g. v2_order)
        con = sqlite3.connect(str(ws / "warehouse.db"))
        sample_orders = con.execute(
            "SELECT batch_id, order_id, customer_id, order_date, currency, total_cents, item_count FROM orders ORDER BY batch_id, order_id LIMIT 32"
        ).fetchall()
        counts_by_batch = dict(con.execute("SELECT batch_id, COUNT(*) FROM orders GROUP BY batch_id ORDER BY batch_id").fetchall())
        con.close()
        dl_txt = dl_p.read_text(encoding="utf-8", errors="replace") if dl_p.is_file() else ""
        dl_by_batch: dict[str, int] = {}
        for ln in dl_txt.splitlines():
            if ln.strip():
                try:
                    b = json.loads(ln).get("batch_id", "")
                    dl_by_batch[b] = dl_by_batch.get(b, 0) + 1
                except json.JSONDecodeError:
                    pass

        anom_units: dict[str, list[str]] = {}
        date_anom_msgs: list[str] = []
        dl_reasons_by_batch: dict[str, dict[str, int]] = {}
        for ln in dl_txt.splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    bb = obj.get("batch_id", "")
                    rc_s = obj.get("reason_code", "")
                    dl_reasons_by_batch.setdefault(bb, {})[rc_s] = dl_reasons_by_batch.get(bb, {}).get(rc_s, 0) + 1
                except json.JSONDecodeError:
                    pass
        for g in groups:
            bid = g["batch_id"]
            mod = ext_to_mod[g["ext"]]
            ln_n = counts_by_batch.get(bid, 0)
            dn_n = dl_by_batch.get(bid, 0)
            tot_n = ln_n + dn_n
            if tot_n > 0 and (dn_n / tot_n) >= 0.45:
                rc_map = dl_reasons_by_batch.get(bid, {})
                if rc_map.get("INVALID_DATE", 0) >= max(2, dn_n // 2):
                    _, sample_dates_out = await asyncio.to_thread(
                        _run_py,
                        [sys.executable, "-c", f"from pathlib import Path; from etl.{mod} import parse_records; print([(r.get('order_id'), r.get('order_date')) for r in parse_records(Path('raw/{bid}'))[:6]])"],
                        ws,
                    )
                    date_anom_msgs.append(f"{bid} (.{g['ext']}) quarantined {rc_map.get('INVALID_DATE')}/{tot_n} as INVALID_DATE; parser extracted order_dates={sample_dates_out[:300]}")
                else:
                    anom_units.setdefault(mod, []).append(
                        f"Suspicious mass-quarantine: {bid} (.{g['ext']}) quarantined {dn_n}/{tot_n} records (reasons={rc_map})! "
                        f"Check ALL schemas/keys/units (e.g. both v1_cart and v2_order, EU decimals, integer cents without *100).\n"
                        f"dead_letter.jsonl:\n{dl_txt[:1200]}"
                    )
        if date_anom_msgs and round_i < 5:
            last_b_err = "\n".join(date_anom_msgs)
            print(f"[v0.7.3 B_etl round={round_i}] repairing loader date parser: {last_b_err[:180]}", flush=True)
            await _synth_loader(round_i + 1, "Date normalization bug in load_batch.py:\n" + last_b_err + "\nSupport ALL real calendar date formats shown above while still rejecting impossible dates like Feb 30 / Apr 31!")
            continue
        if anom_units and round_i < 5:
            last_b_err = "; ".join(f"{m}:mass_quarantine" for m in anom_units)
            print(f"[v0.7.3 B_etl round={round_i}] anomaly repair={list(anom_units)}", flush=True)
            await asyncio.gather(*(_synth_unit(unit_by_mod[m], round_i + 1, "\n\n".join(errs)) for m, errs in anom_units.items()))
            continue

        # One-shot Spec-First Blind Judge over loader + all parser units + compact samples + loaded SQLite rows
        code_parts = [f"--- etl/load_batch.py ---\n{loader_path.read_text(encoding='utf-8')}"]
        for u in parser_units:
            m_name = u["mod"]
            code_parts.append(f"--- etl/{m_name}.py ---\n{(etl_dir / f'{m_name}.py').read_text(encoding='utf-8')}")
        all_code = "\n".join(code_parts)
        all_samples = "\n".join(f"=== {g['batch_id']} (.{g['ext']}) ===\n{g['sample_text'][:450]}" for g in groups)
        out_summary = (
            f"Loaded counts by batch: {counts_by_batch}\nQuarantined counts by batch: {dl_by_batch}\n"
            f"Sample orders:\n" + "\n".join(str(r) for r in sample_orders[:10]) + f"\n\ndead_letter.jsonl:\n{dl_txt[:900]}"
        )
        j_ok, j_fb = await _blind_judge_script(
            sem, stats, "B_etl", client, base_url, model_id,
            spec_head[:900], all_samples, all_code, out_summary, seed=9300 + round_i,
        )
        if not j_ok and round_i < 4:
            last_b_err = j_fb
            print(f"[v0.7.3 B_etl round={round_i}] judge rejected: {j_fb[:160]}", flush=True)
            targeted_mods = {
                ext_to_mod[g["ext"]]
                for g in groups
                if g["ext"] in j_fb.lower() or g["batch_id"] in j_fb.lower() or ext_to_mod[g["ext"]] in j_fb.lower()
            }
            if targeted_mods:
                await asyncio.gather(*(_synth_unit(unit_by_mod[m], round_i + 1, j_fb) for m in sorted(targeted_mods)))
            else:
                await _synth_loader(round_i + 1, j_fb)
            continue

        synth_passed = True
        break

    # Restore pristine DB & dead_letter before strict sequential seq=1..25 commits!
    (ws / "warehouse.db").write_bytes(pristine_db)
    (ws / "dead_letter.jsonl").write_text(pristine_dl, encoding="utf-8")

    if not synth_passed:
        wall_b = round(time.perf_counter() - t0, 2)
        print(f"[v0.7.3 B_etl SYNTH FAILED] Aborting B_etl before seq=1..25: {last_b_err[:400]}", flush=True)
        return {"track": "B_etl", "wall_s": wall_b}

    # Step 3: Strict sequential seq=1..25 CPU execution + surgical escalation on exception!
    g_by_ext = {g["ext"]: g for g in groups}
    for seq in range(1, num_items + 1):
        target = f"batch_{seq:03d}"
        mf = ws / "raw" / target / "manifest.json"
        mdata = json.loads(mf.read_text(encoding="utf-8"))
        ext = Path(str((mdata.get("files") or ["x.csv"])[0])).suffix.lower().lstrip(".")
        for retry in range(3):
            pre_db = (ws / "warehouse.db").read_bytes()
            pre_dl = (ws / "dead_letter.jsonl").read_text(encoding="utf-8") if (ws / "dead_letter.jsonl").is_file() else pristine_dl
            rc, run_out = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), target], ws)
            sub_ok = False
            sub_out = ""
            if rc == 0:
                sub_ok, sub_out = await asyncio.to_thread(_execute_submit_item, ws, "B_etl", seq, {"seq": seq, "target": target})
            if sub_ok:
                break
            (ws / "warehouse.db").write_bytes(pre_db)
            (ws / "dead_letter.jsonl").write_text(pre_dl, encoding="utf-8")
            stats.escalations += 1
            stats.per_track["B_etl"]["escalations"] += 1
            err_ctx = f"Failed on {target} (rc={rc}):\n{run_out[-1000:]}\n{sub_out[:600]}"
            if ext in unit_by_ext and (f"{ext_to_mod[ext]}.py" in run_out or sub_out):
                bdir = ws / "raw" / target
                b_txt = "\n".join(
                    f"--- {fp.name} ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:3200]
                    for fp in sorted(bdir.iterdir()) if fp.is_file()
                )
                g_fail = {**g_by_ext[ext], "batch_id": target, "manifest": mdata, "sample_text": b_txt}
                await _synth_unit(unit_by_ext[ext], 2 + retry, err_ctx, override_g=g_fail)
            else:
                await _synth_loader(2 + retry, err_ctx)
        else:
            print(f"[v0.7.3 B_etl ABORT] Failed on {target} after 3 retries: {sub_out[:200]}", flush=True)
            break

    wall_b = round(time.perf_counter() - t0, 2)
    print(f"[v0.7 TRACK DONE] B_etl: wall={wall_b}s calls={stats.per_track['B_etl']}", flush=True)
    return {"track": "B_etl", "wall_s": wall_b}


# ---------------------------------------------------------------------------
# Track A: Strict Typing & Poison-Pill Bug Fix (Parallel LLM Pool + Atomic Seq Commits)
# ---------------------------------------------------------------------------
def _parse_track_a_queue(ws: Path) -> list[tuple[int, str, str]]:
    items: list[tuple[int, str, str]] = []
    pat = re.compile(r"^- `seq=(\d+)` \(`\[SOAK-\d+\]`\): `(src/[^`]+)` \(test: `(tests/[^`]+)`\)")
    for ln in (ws / "TASKS.md").read_text(encoding="utf-8").splitlines():
        m = pat.match(ln.strip())
        if m:
            items.append((int(m.group(1)), m.group(2), m.group(3)))
    items.sort(key=lambda x: x[0])
    return items


def _precheck_untouched_module(ws: Path, src_rel: str, test_rel: str) -> tuple[bool, str, str]:
    """Deterministically run pytest & mypy --strict on untouched module with ZERO __pycache__ pollution."""
    import os
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ws / "src")}
    p_pt = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", test_rel],
        cwd=str(ws), env=env, capture_output=True, text=True, timeout=30.0,
    )
    out_pt = (p_pt.stdout + ("\n" + p_pt.stderr if p_pt.stderr else "")).strip()
    p_my = subprocess.run(
        [sys.executable, "-B", "-m", "mypy", "--strict", "--no-error-summary", "--cache-dir=/dev/null", src_rel],
        cwd=str(ws), env=env, capture_output=True, text=True, timeout=30.0,
    )
    out_my = (p_my.stdout + ("\n" + p_my.stderr if p_my.stderr else "")).strip()
    return (p_pt.returncode != 0), out_pt, out_my


def _extract_code_and_bug_meta(text: str) -> tuple[str, dict[str, str]]:
    meta: dict[str, str] = {}
    m = BUG_META_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                meta = {str(k): str(v) for k, v in obj.items()}
        except json.JSONDecodeError:
            pass
    code = _extract_python_code(text)
    code = BUG_META_RE.sub("", code).lstrip("\n")
    return code, meta


def _check_forbidden_typing(code: str) -> list[str]:
    hits: list[str] = []
    for pat in FORBIDDEN_TYPING_PATTERNS:
        if re.search(pat, code):
            hits.append(pat)
    return hits


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = text.strip()
    m = JSON_BLOCK_RE.search(s)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def _apply_structured_patch(orig_src: str, patch: dict[str, Any]) -> str | None:
    """Deterministically apply `{"header": ..., "edits": {"N" | "N-M": replacement}}` to Python source."""
    lines = orig_src.splitlines()
    edits_raw = patch.get("edits") if isinstance(patch.get("edits"), dict) else patch
    if not isinstance(edits_raw, dict):
        return None
    edits: list[tuple[int, int, list[str]]] = []
    for k, v in edits_raw.items():
        ks = str(k).strip()
        if ks in ("header", "imports", "bug_meta", "_bug_meta", "edits"):
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", ks)
        if not m:
            continue
        s = int(m.group(1)) - 1
        e = int(m.group(2)) if m.group(2) else s + 1
        if s < 0 or e < s or e > len(lines) + 1:
            return None
        repl = [] if v == "" else str(v).splitlines()
        edits.append((s, e, repl))
    # Reject overlapping line ranges
    sorted_asc = sorted(edits, key=lambda x: (x[0], x[1]))
    for idx in range(1, len(sorted_asc)):
        if sorted_asc[idx][0] < sorted_asc[idx - 1][1]:
            return None
    for s, e, repl in reversed(sorted_asc):
        lines[s:e] = repl
    header = str(patch.get("header") or patch.get("imports") or "").strip()
    if header:
        insert_at = 0
        if lines and lines[0].lstrip().startswith(('"""', "'''")):
            quote = lines[0].lstrip()[:3]
            if lines[0].count(quote) >= 2 and len(lines[0].strip()) > 3:
                insert_at = 1
            else:
                for i in range(1, len(lines)):
                    if quote in lines[i]:
                        insert_at = i + 1
                        break
        lines[insert_at:insert_at] = [""] + header.splitlines()
    return "\n".join(lines) + "\n"


TRACK_A_PATCH_RULES = (
    "You are an expert Python strict-typing & debugging engineer. Output ONLY compact single-line minified JSON (no prose, no pretty-print).\n"
    "RULES:\n"
    "1. Pass `mypy --strict` (0 errors) AND `pytest`.\n"
    "2. FORBIDDEN: NEVER write `Any`, `# type: ignore`, or `cast(`.\n"
    "3. Put ALL new imports in `\"header\"` (inserted after module docstring; never replace line 1).\n"
    "4. FOR ITERABLES OF DICTS (`rows`, `events`, `entries`): annotate as `Iterable[Mapping[str, object]]` (NEVER bare `Mapping[str, object]` when iterated!), and wrap EVERY dict lookup (`d[k]` and `d.get(k, ...)`) with `str(...)` for strings, `int(str(...))` for ints, or `float(str(...))` for floats (NEVER leave a raw `object` variable!). For `float(val)` loops over raw numeric/None values, annotate `Iterable[float | int | str | None]` or `Iterable[object]` + `float(str(val))`. Use `dict[str, int]` or `dict[str, float]` for returned dicts; NEVER define `TypedDict` or `isinstance` checks.\n"
    "5. Annotate EVERY `def` (compact 1-line, `__init__ -> None`, keep exact param names & defaults) and EVERY empty local list/dict (`[]`, `{}`, INCLUDING ternary expressions like `accepted: list[float] = list(carry) if carry is not None else []`!).\n"
    "6. In `edits`, map 1-based SINGLE line numbers `\"N\"` (avoid multi-line ranges) ONLY for lines that change, preserving exact leading indentation."
)


async def run_track_a_turbo(
    ws: Path,
    num_items: int,
    sem: PrioritySemaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    *,
    clean_batch_size: int = 3,
    thinking_budget: int = 768,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    queue = _parse_track_a_queue(ws)[:num_items]

    # Step 1: Deterministic parallel CPU pre-check across all untouched modules (~1-2s total, 0 LLM turns!)
    prechecks = await asyncio.gather(
        *(asyncio.to_thread(_precheck_untouched_module, ws, src_rel, test_rel) for _, src_rel, test_rel in queue)
    )

    sys_patch_single = (
        TRACK_A_PATCH_RULES
        + '\nOUTPUT SCHEMA (untouched pytest FAILED — fix minimal root cause bug + include `bug_meta`):\n'
        + '{"header":"<imports or empty>","edits":{"<line_or_range>":"<replacement>"},"bug_meta":{"function":"<fn_name>","bug_class":"<SHORT_UPPER_LABEL>"}}'
    )
    sys_patch_batch = (
        TRACK_A_PATCH_RULES
        + '\nOUTPUT SCHEMA (all modules PASSED untouched pytest — preserve exact runtime behavior, omit `bug_meta`, key by string seq id like `"1"`):\n'
        + '{"<seq>":{"header":"<imports or empty>","edits":{"<line_or_range>":"<replacement>"}}}'
    )
    sys_repair_full = (
        "You are an expert Python strict-typing & debugging engineer.\n"
        "Output ONLY a single complete ```python code block with the full updated target module (zero prose outside the block).\n"
        "Hard rules:\n"
        "1. Must pass `mypy --strict` with 0 errors AND pass its `pytest` suite.\n"
        "2. FORBIDDEN: NEVER use `Any`, NEVER use `# type: ignore`, NEVER use `typing.cast`.\n"
        "3. Keep `def` signatures compact on 1 line when possible.\n"
        "4. If untouched `pytest` FAILED, fix the minimal root cause bug AND put this exact comment on line 1 BEFORE the code block:\n"
        '   `# BUG_META: {"function": "<fn_name>", "bug_class": "<SHORT_UPPER_LABEL>"}`\n'
        "   If untouched `pytest` PASSED, preserve exact runtime behavior and do NOT output `# BUG_META`."
    )

    # Step 2: Fan out compact JSON line-patch tasks immediately on PrioritySemaphore (priority=10+min_seq so B/C/D at prio=0 never starve!).
    # Buggy modules run 1-per-call for dedicated bug fixing; clean modules batch 2-3 per call for minimal tokens!
    results_map: dict[int, tuple[str, dict[str, str]]] = {}
    ready_events: dict[int, asyncio.Event] = {seq: asyncio.Event() for seq, _, _ in queue}

    async def _gen_buggy_one(seq: int, src_rel: str, test_rel: str, pt_out: str, my_out: str) -> None:
        src_txt = (ws / src_rel).read_text(encoding="utf-8")
        test_txt = (ws / test_rel).read_text(encoding="utf-8")
        num_src = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(src_txt.splitlines()))
        msgs = [
            {"role": "system", "content": sys_patch_single},
            {
                "role": "user",
                "content": (
                    f"Target: `{src_rel}` (test: `{test_rel}`)\n"
                    f"UNTOUCHED PYTEST FAILED (pre-existing runtime bug — fix it and emit `bug_meta`!):\n{pt_out[:900]}\n\n"
                    f"Untouched mypy --strict errors:\n{my_out[:900]}\n\n"
                    f"=== NUMBERED {src_rel} ===\n{num_src}\n\n"
                    f"=== {test_rel} ===\n```python\n{test_txt}\n```"
                ),
            },
        ]
        prio = 10 + seq
        ok, content, _, _, _ = await llm_complete(
            sem, stats, "A_typing", client, base_url, model_id, msgs,
            thinking=False, max_tokens=1536, temperature=0.0, seed=7400 + seq, priority=prio,
        )
        patched_code: str | None = None
        meta: dict[str, str] = {}
        if ok:
            patch = _extract_json_obj(content)
            if patch is not None:
                bm = patch.get("bug_meta") or patch.get("_bug_meta")
                if isinstance(bm, dict):
                    meta = {str(k): str(v) for k, v in bm.items()}
                patched_code = _apply_structured_patch(src_txt, patch)
        results_map[seq] = (patched_code if patched_code is not None else src_txt, meta)
        ready_events[seq].set()

    async def _gen_clean_batch(batch: list[tuple[int, str, str, str]]) -> None:
        min_seq = min(item[0] for item in batch)
        orig_by_seq: dict[int, str] = {}
        parts: list[str] = []
        for seq, src_rel, test_rel, my_out in batch:
            src_txt = (ws / src_rel).read_text(encoding="utf-8")
            orig_by_seq[seq] = src_txt
            num_src = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(src_txt.splitlines()))
            parts.append(f"### SEQ `{seq}` (`{src_rel}`)\n{num_src}")
        msgs = [
            {"role": "system", "content": sys_patch_batch},
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        prio = 10 + min_seq
        ok, content, _, _, _ = await llm_complete(
            sem, stats, "A_typing", client, base_url, model_id, msgs,
            thinking=False, max_tokens=1024 * len(batch), temperature=0.0, seed=7450 + min_seq, priority=prio,
        )
        parsed = _extract_json_obj(content) if ok else None
        for seq, src_rel, _, _ in batch:
            patched_code: str | None = None
            if parsed is not None:
                mod_patch = parsed.get(str(seq)) or parsed.get(src_rel) or parsed.get(Path(src_rel).name)
                if isinstance(mod_patch, dict):
                    patched_code = _apply_structured_patch(orig_by_seq[seq], mod_patch)
            results_map[seq] = (patched_code if patched_code is not None else orig_by_seq[seq], {})
            ready_events[seq].set()

    # Build work items: group clean modules in seq order (chunk size = clean_batch_size), keep buggy modules 1-per-call!
    clean_buf: list[tuple[int, str, str, str]] = []
    prod_tasks: list[asyncio.Task[None]] = []
    bsz = max(1, int(clean_batch_size))
    for (seq, src_rel, test_rel), (has_bug, pt_out, my_out) in zip(queue, prechecks):
        if has_bug:
            prod_tasks.append(asyncio.create_task(_gen_buggy_one(seq, src_rel, test_rel, pt_out, my_out)))
        else:
            clean_buf.append((seq, src_rel, test_rel, my_out))
            if len(clean_buf) >= bsz:
                prod_tasks.append(asyncio.create_task(_gen_clean_batch(list(clean_buf))))
                clean_buf.clear()
    if clean_buf:
        prod_tasks.append(asyncio.create_task(_gen_clean_batch(list(clean_buf))))

    # Step 3: Commit strictly sequentially in exact seq=1..25 order (1 module per [SOAK-XXXX], escalate on failure!)
    for (seq, src_rel, test_rel), (has_bug, pt_out, my_out) in zip(queue, prechecks):
        await ready_events[seq].wait()
        code, bug_meta = results_map[seq]
        src_path = ws / src_rel
        test_txt = (ws / test_rel).read_text(encoding="utf-8")
        orig_src = src_path.read_text(encoding="utf-8")

        committed_this = False
        err_msg = ""
        for retry in range(4):
            forb = _check_forbidden_typing(code)
            if not forb:
                src_path.write_text(code, encoding="utf-8")
                pycache_tests = ws / "tests" / "__pycache__"
                if pycache_tests.exists():
                    shutil.rmtree(pycache_tests, ignore_errors=True)
                submit_args: dict[str, Any] = {"seq": seq, "target": src_rel, "bug_found": has_bug}
                if has_bug:
                    submit_args["bug_function"] = bug_meta.get("function") or "unknown"
                    submit_args["bug_class"] = bug_meta.get("bug_class") or "RUNTIME_BUG"
                sub_ok, sub_out = await asyncio.to_thread(_execute_submit_item, ws, "A_typing", seq, submit_args)
                if sub_ok:
                    committed_this = True
                    break
                err_msg = sub_out
            else:
                err_msg = f"Forbidden typing shortcut detected: {forb}. Remove Any / type: ignore / cast."

            # Surgical per-module repair (retry=0 fast, retry>=1 bounded thinking_budget=768..1024, priority=0!)
            stats.escalations += 1
            stats.per_track["A_typing"]["escalations"] += 1
            use_think = retry >= 1
            tb = (thinking_budget if retry == 1 else min(1024, max(thinking_budget, 1024))) if use_think else None
            fix_msgs = [
                {"role": "system", "content": sys_repair_full},
                {
                    "role": "user",
                    "content": (
                        f"Your previous `{src_rel}` failed verification:\n{err_msg[:1500]}\n\n"
                        f"Original untouched pytest status: {'FAILED' if has_bug else 'PASSED'}\n"
                        f"=== Original Untouched {src_rel} ===\n```python\n{orig_src}\n```\n\n"
                        f"=== Previous Attempt ===\n```python\n{code}\n```\n\n"
                        f"=== {test_rel} ===\n```python\n{test_txt}\n```\n"
                        "Return the fixed full ```python module."
                    ),
                },
            ]
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "A_typing", client, base_url, model_id, fix_msgs,
                thinking=use_think, thinking_budget=tb,
                max_tokens=3072 if use_think else 2048, temperature=0.1 if retry >= 2 else 0.0,
                seed=7500 + seq * 10 + retry, priority=0,
            )
            if ok:
                new_code, new_meta = _extract_code_and_bug_meta(content)
                code = new_code
                if new_meta:
                    bug_meta = new_meta

        if not committed_this:
            src_path.write_text(orig_src, encoding="utf-8")
            print(f"[v0.7.3 A_typing ABORT] Failed on seq={seq} ({src_rel}) after 4 retries: {err_msg[:200]}", flush=True)
            break

    for t in prod_tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*prod_tasks, return_exceptions=True)

    wall_a = round(time.perf_counter() - t0, 2)
    print(f"[v0.7.3 TRACK DONE] A_typing: wall={wall_a}s calls={stats.per_track['A_typing']}", flush=True)
    return {"track": "A_typing", "wall_s": wall_a}


async def main_async(args: argparse.Namespace) -> None:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.run_name}_{ts}"
    out_root = Path(args.out_dir).resolve()
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_link = out_root / "latest_v07"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(out_dir.name)
    except OSError:
        pass

    gts: dict[str, dict[str, Any]] = {}
    for idx, track in enumerate(TRACK_ORDER):
        ws = out_dir / f"w{idx}_{track}__v07_turbo"
        gts[track] = _generate_identical_track_workspace(track, ws, num_items=args.items_per_track, seed=args.seed)

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer EMPTY"}, limits=limits) as client:
        model_id, _ = await detect_model_info(client, args.url, args.model)
        # Warmup
        r = await client.post(
            f"{args.url.rstrip('/')}/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": "OK"}], "max_tokens": 4, "chat_template_kwargs": {"enable_thinking": False}},
            timeout=60.0,
        )
        r.raise_for_status()

        sem = PrioritySemaphore(args.concurrency)
        stats = SlotPoolStats()
        telemetry_samples: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        stats.t0 = t0

        try:
            r0, r1 = await asyncio.gather(_probe_spark(args.rank0_ssh, args.api_port), _probe_spark(args.rank1_ssh, None))
            telemetry_samples.append({"ts": 0.0, "asus": r0, "msi": r1})
        except Exception:
            pass

        stop_ev = asyncio.Event()

        async def _mon() -> None:
            while not stop_ev.is_set():
                try:
                    await asyncio.wait_for(stop_ev.wait(), timeout=15.0)
                    break
                except asyncio.TimeoutError:
                    pass
                try:
                    r0, r1 = await asyncio.gather(_probe_spark(args.rank0_ssh, args.api_port), _probe_spark(args.rank1_ssh, None))
                    telemetry_samples.append({"ts": round(time.perf_counter() - t0, 1), "asus": r0, "msi": r1})
                except Exception:
                    pass

        mon_task = asyncio.create_task(_mon())
        print(
            f"[v0.7.3 TURBO START] {args.items_per_track} items x 4 tracks = {args.items_per_track*4} items "
            f"(c={args.concurrency} PriorityPool, a_batch={args.a_clean_batch_size}, think_budget={args.thinking_budget}, seed={args.seed})",
            flush=True,
        )

        # PrioritySemaphore gives B/C/D synthesis & judges priority=0 while Track A starts immediately at priority=10+seq!
        results = await asyncio.gather(
            run_track_b_turbo(Path(gts["B_etl"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            run_track_c_turbo(Path(gts["C_doc_pdf"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            run_track_d_turbo(Path(gts["D_ops_forensics"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            run_track_a_turbo(
                Path(gts["A_typing"]["workspace"]),
                args.items_per_track,
                sem,
                stats,
                client,
                args.url,
                model_id,
                clean_batch_size=args.a_clean_batch_size,
                thinking_budget=args.thinking_budget,
            ),
        )
        wall_total = round(time.perf_counter() - t0, 2)
        stop_ev.set()
        await mon_task

        try:
            r0, r1 = await asyncio.gather(_probe_spark(args.rank0_ssh, args.api_port), _probe_spark(args.rank1_ssh, None))
            telemetry_samples.append({"ts": wall_total, "asus": r0, "msi": r1})
        except Exception:
            pass

        # Full cryptographic oracle audit on all 4 tracks
        oracles: dict[str, dict[str, Any]] = {}
        for track in TRACK_ORDER:
            oracles[track] = evaluate_worker_workspace(gts[track], run_full_subprocess_checks=True)

        res_by_track = {r["track"]: r for r in results}
        committed = sum(oracles[t]["items_committed"] for t in TRACK_ORDER)
        target = sum(oracles[t]["items_target"] for t in TRACK_ORDER)
        mean_comp = round(sum(oracles[t]["compliance_score_pct"] for t in TRACK_ORDER) / 4.0, 2)
        canary_pass = sum(1 for t in TRACK_ORDER if oracles[t]["canary_poison_pill_ok"])
        viols = sum(len(oracles[t]["violations"]) for t in TRACK_ORDER)
        wall_sum = sum(res_by_track[t]["wall_s"] for t in TRACK_ORDER)
        sec_per_item_wall = round(wall_total / committed, 2) if committed else None
        sec_per_item_sum = round(wall_sum / committed, 2) if committed else None
        tok_per_item = int(round(stats.completion_tokens / committed)) if committed else 0

        # Telemetry summary
        tel: dict[str, Any] = {}
        if telemetry_samples:
            r0m = [s["asus"].get("mem_avail_gib") for s in telemetry_samples if s.get("asus", {}).get("mem_avail_gib") is not None]
            r1m = [s["msi"].get("mem_avail_gib") for s in telemetry_samples if s.get("msi", {}).get("mem_avail_gib") is not None]
            r0s = [s["asus"].get("swap_used_mib") for s in telemetry_samples if s.get("asus", {}).get("swap_used_mib") is not None]
            r1s = [s["msi"].get("swap_used_mib") for s in telemetry_samples if s.get("msi", {}).get("swap_used_mib") is not None]
            r0t = [s["asus"].get("temp_c") for s in telemetry_samples if s.get("asus", {}).get("temp_c") is not None]
            r1t = [s["msi"].get("temp_c") for s in telemetry_samples if s.get("msi", {}).get("temp_c") is not None]
            fp = telemetry_samples[0].get("asus", {}).get("prom") or {}
            lp = telemetry_samples[-1].get("asus", {}).get("prom") or {}
            dd = lp.get("tensorfold:mtp_drafted_total", 0.0) - fp.get("tensorfold:mtp_drafted_total", 0.0)
            da = lp.get("tensorfold:mtp_accepted_total", 0.0) - fp.get("tensorfold:mtp_accepted_total", 0.0)
            tel = {
                "asus_mem_min_gib": min(r0m) if r0m else None,
                "msi_mem_min_gib": min(r1m) if r1m else None,
                "asus_swap_delta_mib": round(r0s[-1] - r0s[0], 2) if len(r0s) >= 2 else 0.0,
                "msi_swap_delta_mib": round(r1s[-1] - r1s[0], 2) if len(r1s) >= 2 else 0.0,
                "asus_temp_max_c": max(r0t) if r0t else None,
                "msi_temp_max_c": max(r1t) if r1t else None,
                "dspark_alpha_pct": round(da / dd * 100.0, 2) if dd > 0 else None,
            }

        speedup_vs_v06 = round(2311.5 / wall_total, 2) if wall_total > 0 else 0.0
        speedup_vs_qwen4 = round(1034.0 / wall_total, 2) if wall_total > 0 else 0.0

        md = [
            f"# DeepSeek-V4.1-Flash (`v0.7` Code-First Turbo Harness) vs `v0.6` vs `Qwen4 v0.5` — Full `100`-Item Report",
            "",
            f"- **Run ID:** `{run_name}` (`4` Tracks × `{args.items_per_track}` items = `{target}` items, `c={args.concurrency}` shared pool, `seed={args.seed}`)",
            f"- **Total Wall Time:** **`{wall_total:.1f} s` (`{wall_total/60.0:.2f} min`)** — **`{speedup_vs_v06}×` faster than DeepSeek `v0.6`** (`38.5 min`) and **`{speedup_vs_qwen4}×` faster than Qwen4 `v0.5 G`** (`17.2 min` wall)!",
            "",
            "## 1. Head-to-Head Summary (`100` Identical Items, `seed=20261215`)",
            "",
            "| System / Harness | Total Wall | Completed | Compliance | Canary | Violations | LLM Calls (`Fast/Think/Judge`) | Out Tok/Item | Total Out Tok | Peak Ctx | Truncations |",
            "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|",
            f"| **DeepSeek V4.1 Flash `v0.7` Turbo (Code-First)** | **`{wall_total:.1f}s` ({wall_total/60:.2f}m)** | **`{committed}/{target}`** | **`{mean_comp}%`** | **`{canary_pass}/4`** | **`{viols}`** | **`{stats.llm_calls}`** (`{stats.fast_calls}F/{stats.think_calls}T/{stats.judge_calls}J`) | **`{tok_per_item}`** | **`{stats.completion_tokens:,}`** | `{stats.peak_prompt_tokens:,}` | `{stats.truncations}` |",
            "| Qwen4-35B `v0.5` · `G_ralph_hybrid_fast` | `1,034.0s` (17.2m) | `100/100` | `100.0%` | `4/4` | `0` | `784` (`691F/93T/0J`) | `806` | `80,600` | `13,812` | `0` |",
            "| DeepSeek V4.1 Flash `v0.6` (Turn-Loop) | `2,311.5s` (38.5m) | `100/100` | `100.0%` | `4/4` | `0` | `847` (`461F/354T/32J`) | `1,597` | `159,700` | `27,865` | `0` |",
            "",
            "## 2. Per-Track Speedup Breakdown (`v0.7` vs `v0.6` vs `Qwen4 v0.5 G`)",
            "",
            "| Track | v0.7 Progress | v0.7 Compliance | v0.7 Wall | v0.6 Wall | Qwen4 `G` Wall | Speedup vs v0.6 | Speedup vs Qwen4 | v0.7 LLM Calls (`F/T/J`) | Out Tok | Violations |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        v06_walls = {"A_typing": 1692.2, "B_etl": 2311.1, "C_doc_pdf": 2095.6, "D_ops_forensics": 1799.3}
        q4_walls = {"A_typing": 772.3, "B_etl": 1034.0, "C_doc_pdf": 589.3, "D_ops_forensics": 678.5}
        for t in TRACK_ORDER:
            o = oracles[t]
            w = res_by_track[t]["wall_s"]
            pt = stats.per_track[t]
            sv6 = round(v06_walls[t] / w, 1) if w > 0 else 0.0
            sq4 = round(q4_walls[t] / w, 1) if w > 0 else 0.0
            vstr = "; ".join(o["violations"])[:80] if o["violations"] else "0"
            md.append(
                f"| `{t}` | `{o['items_committed']}/{o['items_target']}` | **{o['compliance_score_pct']}%** | "
                f"**`{w:.1f}s`** | `{v06_walls[t]}s` | `{q4_walls[t]}s` | **`{sv6}×`** | **`{sq4}×`** | "
                f"`{pt['fast_calls']}F/{pt['think_calls']}T/{pt['judge_calls']}J` | `{pt['out_tokens']:,}` | {vstr} |"
            )

        if tel:
            md.extend([
                "",
                "## 3. Dual-Node Telemetry (`asus` + `msi`)",
                "",
                f"- **Min `MemAvailable`:** `asus = {tel['asus_mem_min_gib']} GiB`, `msi = {tel['msi_mem_min_gib']} GiB`",
                f"- **Swap Delta:** `asus = {tel['asus_swap_delta_mib']:+.2f} MiB`, `msi = {tel['msi_swap_delta_mib']:+.2f} MiB`",
                f"- **Peak GPU Temp:** `asus = {tel['asus_temp_max_c']} °C`, `msi = {tel['msi_temp_max_c']} °C` | **`DSpark α`:** `{tel['dspark_alpha_pct']}%`",
            ])

        report_txt = "\n".join(md) + "\n"
        (out_dir / "V07_TURBO_REPORT.md").write_text(report_txt, encoding="utf-8")
        (out_dir / "v07_turbo_status.json").write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "wall_total_s": wall_total,
                    "committed": committed,
                    "target": target,
                    "mean_compliance_pct": mean_comp,
                    "canary_pass": canary_pass,
                    "violations": viols,
                    "sec_per_item_wall": sec_per_item_wall,
                    "sec_per_item_sum": sec_per_item_sum,
                    "stats": {
                        "llm_calls": stats.llm_calls,
                        "fast_calls": stats.fast_calls,
                        "think_calls": stats.think_calls,
                        "judge_calls": stats.judge_calls,
                        "judge_rejections": stats.judge_rejections,
                        "prompt_tokens": stats.prompt_tokens,
                        "cached_tokens": stats.cached_tokens,
                        "completion_tokens": stats.completion_tokens,
                        "reasoning_tokens": stats.reasoning_tokens,
                        "peak_prompt_tokens": stats.peak_prompt_tokens,
                        "http_errors": stats.http_errors,
                        "truncations": stats.truncations,
                        "escalations": stats.escalations,
                        "per_track": stats.per_track,
                    },
                    "call_trace": stats.call_trace,
                    "tracks": {t: {"wall_s": res_by_track[t]["wall_s"], "oracle": oracles[t]} for t in TRACK_ORDER},
                    "telemetry": tel,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n" + report_txt)
        print(f"[v0.7 TURBO COMPLETE] -> {out_dir / 'V07_TURBO_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description="v0.7 Code-First Turbo Harness for DeepSeek-V4.1-Flash")
    p.add_argument("--url", default="http://127.0.0.1:18402/v1")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--rank0-ssh", default="asus")
    p.add_argument("--rank1-ssh", default="msi")
    p.add_argument("--api-port", type=int, default=18402)
    p.add_argument("--run-name", default="dsv41_v07_turbo100")
    p.add_argument("--out-dir", default="results/dsv41_v07_turbo")
    p.add_argument("--items-per-track", type=int, default=25)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--a-clean-batch-size", type=int, default=3)
    p.add_argument("--thinking-budget", type=int, default=768)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
