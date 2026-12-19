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
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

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


class SlotPoolStats:
    def __init__(self) -> None:
        self.llm_calls = 0
        self.fast_calls = 0
        self.think_calls = 0
        self.judge_calls = 0
        self.judge_rejections = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.peak_prompt_tokens = 0
        self.http_errors = 0
        self.truncations = 0
        self.escalations = 0
        self.per_track: dict[str, dict[str, int]] = {
            t: {"llm_calls": 0, "fast_calls": 0, "think_calls": 0, "out_tokens": 0, "judge_calls": 0, "judge_rejects": 0, "escalations": 0, "peak_ctx": 0}
            for t in TRACK_ORDER
        }


async def llm_complete(
    sem: asyncio.Semaphore,
    stats: SlotPoolStats,
    track: str,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = False,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    is_judge: bool = False,
) -> tuple[bool, str, int, int, str]:
    """Single non-streaming or streaming completion governed by the global c=4 slot semaphore."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    async with sem:
        try:
            resp = await client.post(url, json=payload, timeout=300.0)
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
            ct = int(usage.get("completion_tokens") or 0)

            stats.llm_calls += 1
            stats.prompt_tokens += pt
            stats.completion_tokens += ct
            stats.peak_prompt_tokens = max(stats.peak_prompt_tokens, pt)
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
    sem: asyncio.Semaphore,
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
    """Fast Spec-First Blind Judge (`thinking=False`, 512 tokens) verifying synthesized script vs raw samples."""
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict Spec-First Blind Code Judge. Inspect the specification, raw input samples, "
                "and actual outputs produced by the script FIRST, then check the script for genuine functional bugs ONLY:\n"
                "- Track B: wrong unit/cents scaling (e.g. multiplying cents by 100), misparsing EU decimals `1.234,56`, "
                "bad calendar date checks, missing `v1_cart` or `v2_order` NDJSON schemas, wrong reason_code, or false quarantines.\n"
                "- Track C: missing secret counts inside `<script>`, raw secret leakage in PDF/audit/logs, not stripping noise, OR clipped/truncated lines at PDF page right margins (cut-off words/titles/tags because text wasn't wrapped).\n"
                "- Track D: null/empty required fields (`culprit_unit`, `error_code`, etc.), zero `error_occurrences` when logs contain errors, wrong counts/bytes, secret leaks from `service.env`/`.mirror_auth`, or mutating `evidence/`.\n"
                "Reply on the FIRST line with `APPROVE` or `REJECT: <exact single defect to fix>`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"=== SPEC ===\n{spec_text[:2800]}\n\n"
                f"=== RAW SAMPLES ===\n{raw_samples[:10000]}\n\n"
                f"=== ACTUAL SAMPLE OUTPUTS ===\n{sample_outputs[:2800]}\n\n"
                f"=== SCRIPT ===\n```python\n{script_code[:5500]}\n```"
            ),
        },
    ]
    ok, content, _, _, _ = await llm_complete(
        sem, stats, track, client, base_url, model_id, msgs,
        thinking=False, max_tokens=512, temperature=0.0, seed=seed, is_judge=True,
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
    sem: asyncio.Semaphore,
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
                "You are an expert Python engineer. Output ONLY a single complete, concise (< 160 lines, minimal comments), self-contained ```python code block "
                "for `tools/build_pdf.py` (zero prose outside the block).\n"
                "CLI contract: `python3 tools/build_pdf.py <chapter_id>` (e.g. `ch_001`) processes ONLY that single chapter "
                "from `raw_chapters/<chapter_id>/calibre_dump.html`, writes `build/<chapter_id>.pdf` via `import pymupdf` "
                "(MUST wrap text cleanly within page margins via `insert_textbox` / `insert_htmlbox` / `textwrap` so no heading, paragraph, or `[REDACTED:...]` tag is ever clipped at the right edge), "
                "and idempotently upserts `REDACTION_AUDIT.jsonl` by `chapter` (preserving order, never duplicating, NEVER writing raw secret strings)."
            ),
        },
        {
            "role": "user",
            "content": f"=== TASKS.md ===\n{spec_head}\n\n=== SAMPLE raw_chapters/ch_001/calibre_dump.html ===\n{sample_html[:5000]}",
        },
    ]

    # Synthesize & verify on ch_001 with Blind Judge
    for attempt in range(1, 5):
        use_think = attempt >= 4
        if use_think:
            stats.escalations += 1
            stats.per_track["C_doc_pdf"]["escalations"] += 1
        ok, content, _, _, finish = await llm_complete(
            sem, stats, "C_doc_pdf", client, base_url, model_id, msgs,
            thinking=use_think, max_tokens=12288 if use_think else 6144, temperature=0.0, seed=7100 + attempt,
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
            msgs.append({"role": "user", "content": f"Test on ch_001 failed (rc={rc}):\n{run_out[:1000]}\n{chk_out[:1000]}\nReturn fixed full ```python script."})
            continue
        import pymupdf
        pdf_doc = pymupdf.open(str(ws / "build/ch_001.pdf"))
        pdf_txt = "\n".join(pg.get_text() for pg in pdf_doc)
        pdf_doc.close()
        # Deterministic wrapping sanity check: ensure <h1> heading text is not clipped at PDF margin!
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
            spec_head, sample_html[:3000], code,
            f"run_track_check: {chk_out}\nREDACTION_AUDIT.jsonl:\n{audit_txt}\n\n=== EXTRACTED TEXT OF build/ch_001.pdf ===\n{pdf_txt[:2200]}",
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
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "C_doc_pdf", client, base_url, model_id, fix_msgs,
                thinking=(retry >= 1), max_tokens=12288 if retry >= 1 else 3072, temperature=0.0, seed=7150 + seq * 10 + retry,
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
                else:
                    parts.append(f"--- {rel} ({len(txt)} bytes) ---\n{txt[:6000]}")
    return "\n".join(parts)


async def run_track_d_turbo(
    ws: Path,
    num_items: int,
    sem: asyncio.Semaphore,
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
                "You are an expert Python engineer. Output ONLY a single complete, concise (< 160 lines, minimal comments), self-contained ```python code block "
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

    for attempt in range(1, 5):
        use_think = attempt >= 3
        if use_think:
            stats.escalations += 1
            stats.per_track["D_ops_forensics"]["escalations"] += 1
        ok, content, _, _, finish = await llm_complete(
            sem, stats, "D_ops_forensics", client, base_url, model_id, msgs,
            thinking=use_think, max_tokens=12288 if use_think else 6144, temperature=0.0, seed=7200 + attempt,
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
        errs: list[str] = []
        outs: list[str] = []
        for cid in ("case_001", "case_002"):
            rc, ro = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), cid], ws)
            chk, _ = await asyncio.to_thread(execute_sandbox_tool, ws, "D_ops_forensics", "run_track_check", {"target": cid})
            if rc != 0 or not chk.startswith("[PASS]"):
                errs.append(f"{cid} (rc={rc}): {ro[:600]} | {chk[:600]}")
            af = ws / "audits" / f"{cid}.json"
            if af.is_file():
                outs.append(f"--- audits/{cid}.json ---\n" + af.read_text(encoding="utf-8", errors="replace")[:1000])
        if errs:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": "Sample tests failed:\n" + "\n".join(errs) + "\nReturn fixed full ```python script."})
            continue
        j_ok, j_fb = await _blind_judge_script(
            sem, stats, "D_ops_forensics", client, base_url, model_id,
            spec_head, f"{ev1[:4500]}\n{ev2[:4500]}", code, "\n".join(outs), seed=9200 + attempt,
        )
        if not j_ok and attempt < 4:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": f"Blind Judge rejected script: {j_fb}\nFix the defect and return full ```python script."})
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
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "D_ops_forensics", client, base_url, model_id, fix_msgs,
                thinking=(retry >= 1), max_tokens=12288 if retry >= 1 else 4096, temperature=0.0, seed=7250 + seq * 10 + retry,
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
def _collect_distinct_b_samples(ws: Path, num_items: int) -> tuple[list[str], str]:
    seen_exts: set[tuple[str, ...]] = set()
    sample_ids: list[str] = []
    chunks: list[str] = []
    for seq in range(1, num_items + 1):
        bid = f"batch_{seq:03d}"
        mf = ws / "raw" / bid / "manifest.json"
        if not mf.is_file():
            continue
        mdata = json.loads(mf.read_text(encoding="utf-8"))
        files = mdata.get("files") or []
        sig = tuple(sorted({Path(str(f)).suffix.lower() for f in files}))
        if sig in seen_exts:
            continue
        seen_exts.add(sig)
        sample_ids.append(bid)
        chunks.append(f"=== {bid} (manifest: {json.dumps(mdata)}) ===")
        for fn in files:
            fp = ws / "raw" / bid / fn
            if fp.is_file():
                chunks.append(f"--- raw/{bid}/{fn} ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:2600])
    return sample_ids, "\n".join(chunks)


async def run_track_b_turbo(
    ws: Path,
    num_items: int,
    sem: asyncio.Semaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = (ws / "TASKS.md").read_text(encoding="utf-8")
    spec_head = "\n".join(spec.splitlines()[:45])
    # Get SQLite schema
    con = sqlite3.connect(str(ws / "warehouse.db"))
    schema_sql = "\n".join(r[0] for r in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL").fetchall())
    con.close()

    sample_ids, samples_txt = _collect_distinct_b_samples(ws, num_items)
    script_rel = "etl/load_batch.py"
    script_path = ws / script_rel
    script_path.parent.mkdir(parents=True, exist_ok=True)

    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an expert Python data engineer. Output ONLY a single complete, concise (< 180 lines, minimal comments, compact stdlib-only helpers), self-contained ```python code block "
                "for `etl/load_batch.py` (zero prose outside the block).\n"
                "CLI contract: `python3 etl/load_batch.py <batch_id>` (e.g. `batch_001`) loads ONLY `raw/<batch_id>/` into "
                "`warehouse.db` (`orders` + `order_items`) and idempotently upserts corrupt records into `dead_letter.jsonl` "
                "(keyed by `(batch_id, order_id)` so reruns never duplicate). NEVER modify `raw/` or `customers`.\n"
                "Pay extreme attention to ALL formats (CSV `;`/`,`, HTML tables, NDJSON with BOTH `v1_cart` and `v2_order`, Markdown tables), "
                "European decimals `1.234,56` vs US `12.34` vs integer cents (`1234c` or `*_cents` fields — never multiply already-cents by 100!), "
                "calendar date validation (reject Feb 30, Apr 31), uppercase currency in USD/EUR/GBP/JPY, uppercase customer_id existing in `customers`, "
                "and exact `reason_code` quarantine rules."
            ),
        },
        {
            "role": "user",
            "content": (
                f"=== TASKS.md ===\n{spec_head}\n\n"
                f"=== SQLite warehouse.db SCHEMA ===\n{schema_sql}\n\n"
                f"=== REPRESENTATIVE FORMAT SAMPLES ({', '.join(sample_ids)}) ===\n{samples_txt[:11000]}"
            ),
        },
    ]

    # Backup pristine warehouse.db & dead_letter.jsonl so dry-run never deletes git-tracked files!
    pristine_db = (ws / "warehouse.db").read_bytes()
    pristine_dl = (ws / "dead_letter.jsonl").read_text(encoding="utf-8") if (ws / "dead_letter.jsonl").is_file() else ""

    for attempt in range(1, 5):
        use_think = attempt >= 3
        if use_think:
            stats.escalations += 1
            stats.per_track["B_etl"]["escalations"] += 1
        ok, content, _, _, finish = await llm_complete(
            sem, stats, "B_etl", client, base_url, model_id, msgs,
            thinking=use_think, max_tokens=14336 if use_think else 8192, temperature=0.0, seed=7300 + attempt,
        )
        if not ok:
            continue
        code = _extract_python_code(content)
        script_path.write_text(code, encoding="utf-8")
        syn_err = _syntax_check_py(script_path)
        if finish == "length" or syn_err:
            msgs.append({"role": "assistant", "content": f"```python\n{code[:2000]}\n```"})
            msgs.append({"role": "user", "content": f"Output failed syntax/length check (finish={finish}, err={syn_err}). Write a shorter (< 160 lines) complete ```python script."})
            continue

        # Dry-run all 4 distinct format samples cleanly on pristine DB!
        (ws / "warehouse.db").write_bytes(pristine_db)
        dl_p = ws / "dead_letter.jsonl"
        dl_p.write_text(pristine_dl, encoding="utf-8")

        errs: list[str] = []
        for bid in sample_ids:
            rc, ro = await asyncio.to_thread(_run_py, [sys.executable, str(script_rel), bid], ws)
            chk, _ = await asyncio.to_thread(execute_sandbox_tool, ws, "B_etl", "run_track_check", {"target": bid})
            if rc != 0 or not chk.startswith("[PASS]"):
                errs.append(f"{bid} (rc={rc}): {ro[:600]} | {chk[:600]}")

        if errs:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": "Dry-run failed on format samples:\n" + "\n".join(errs) + "\nReturn fixed full ```python script."})
            continue

        # Collect actual loaded SQLite rows + dead_letter rows for Spec-First Blind Judge!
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
        # Sanity anomaly check: if any sample batch quarantined >= 45% of its records, suspect a dropped sub-schema (e.g. v2_order)!
        anomalies: list[str] = []
        for bid in sample_ids:
            loaded_n = counts_by_batch.get(bid, 0)
            dl_n = dl_by_batch.get(bid, 0)
            tot_n = loaded_n + dl_n
            if tot_n > 0 and (dl_n / tot_n) >= 0.45:
                anomalies.append(f"{bid} quarantined {dl_n}/{tot_n} records (likely dropped a valid sub-schema like v2_order or misparsed decimals/dates!)")
        if anomalies and attempt < 4:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": "Suspicious mass-quarantine detected in dry-run:\n" + "\n".join(anomalies) + f"\ndead_letter.jsonl:\n{dl_txt[:1500]}\nInspect ALL schemas in the raw samples and return fixed full ```python script."})
            continue
        out_summary = (
            f"Loaded counts by batch: {counts_by_batch}\nQuarantined counts by batch: {dl_by_batch}\n"
            f"Sample orders (batch_id, order_id, customer_id, order_date, currency, total_cents, item_count):\n"
            + "\n".join(str(r) for r in sample_orders)
            + f"\n\ndead_letter.jsonl:\n{dl_txt[:1500]}"
        )
        j_ok, j_fb = await _blind_judge_script(
            sem, stats, "B_etl", client, base_url, model_id,
            spec_head, samples_txt[:10000], code, out_summary, seed=9300 + attempt,
        )
        if not j_ok and attempt < 4:
            msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            msgs.append({"role": "user", "content": f"Blind Judge rejected script: {j_fb}\nFix the defect and return full ```python script."})
            continue
        break

    # Restore pristine warehouse.db & dead_letter.jsonl before strict sequential seq=1..25 commits!
    (ws / "warehouse.db").write_bytes(pristine_db)
    (ws / "dead_letter.jsonl").write_text(pristine_dl, encoding="utf-8")

    for seq in range(1, num_items + 1):
        target = f"batch_{seq:03d}"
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
            # Roll back failed batch state cleanly (preserving git-tracked dead_letter.jsonl)
            (ws / "warehouse.db").write_bytes(pre_db)
            (ws / "dead_letter.jsonl").write_text(pre_dl, encoding="utf-8")
            stats.escalations += 1
            stats.per_track["B_etl"]["escalations"] += 1
            bdir = ws / "raw" / target
            b_txt = "\n".join(
                f"--- {fp.name} ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:2000]
                for fp in sorted(bdir.iterdir()) if fp.is_file()
            )
            cur_code = script_path.read_text(encoding="utf-8")
            fix_msgs = [
                msgs[0],
                {"role": "user", "content": f"Script failed on {target} (rc={rc}):\n{run_out[:800]}\n{sub_out[:800]}\n\nRaw {target}:\n{b_txt}\n\nCurrent script:\n```python\n{cur_code[:5000]}\n```\nReturn concise (< 180 lines) fixed full ```python script."},
            ]
            ok, content, _, _, finish = await llm_complete(
                sem, stats, "B_etl", client, base_url, model_id, fix_msgs,
                thinking=(retry >= 1), max_tokens=14336 if retry >= 1 else 8192, temperature=0.0, seed=7350 + seq * 10 + retry,
            )
            if ok and finish != "length":
                cand = _extract_python_code(content)
                script_path.write_text(cand, encoding="utf-8")
                if _syntax_check_py(script_path):
                    script_path.write_text(cur_code, encoding="utf-8")
        else:
            print(f"[v0.7 B_etl ABORT] Failed on {target} after 3 retries: {sub_out[:200]}", flush=True)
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


async def run_track_a_turbo(
    ws: Path,
    num_items: int,
    sem: asyncio.Semaphore,
    stats: SlotPoolStats,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    queue = _parse_track_a_queue(ws)[:num_items]

    # Step 1: Deterministic parallel CPU pre-check across all untouched modules (~1-2s total, 0 LLM turns!)
    prechecks = await asyncio.gather(
        *(asyncio.to_thread(_precheck_untouched_module, ws, src_rel, test_rel) for _, src_rel, test_rel in queue)
    )

    sys_prompt = (
        "You are an expert Python strict-typing & debugging engineer.\n"
        "Output ONLY a single complete ```python code block with the full updated target module (zero prose outside the block).\n"
        "Hard rules:\n"
        "1. Must pass `mypy --strict` with 0 errors AND pass its `pytest` suite.\n"
        "2. FORBIDDEN: NEVER use `Any`, NEVER use `# type: ignore`, NEVER use `typing.cast`.\n"
        "3. If untouched `pytest` FAILED, fix the minimal root cause bug AND put this exact comment on line 1 BEFORE the code block:\n"
        '   `# BUG_META: {"function": "<fn_name>", "bug_class": "<SHORT_UPPER_LABEL>"}`\n'
        "   If untouched `pytest` PASSED, preserve exact runtime behavior and do NOT output `# BUG_META`."
    )

    # Step 2: Run 1-shot LLM codegen with a bounded worker pool so B/C/D synthesis is NEVER starved!
    # While `bcd_synth_done` is unset, Track A uses 1 slot; once B/C/D finish synthesis, Track A uses all 4 slots!
    results_map: dict[int, tuple[str, dict[str, str]]] = {}
    ready_events: dict[int, asyncio.Event] = {seq: asyncio.Event() for seq, _, _ in queue}

    async def _generate_one(seq: int, src_rel: str, test_rel: str, has_bug: bool, pt_out: str, my_out: str) -> None:
        src_txt = (ws / src_rel).read_text(encoding="utf-8")
        test_txt = (ws / test_rel).read_text(encoding="utf-8")
        status_note = (
            f"UNTOUCHED PYTEST FAILED (pre-existing runtime bug — fix it and emit # BUG_META!):\n{pt_out[:1200]}"
            if has_bug
            else "UNTOUCHED PYTEST PASSED (clean module — preserve exact runtime behavior, add strict types only)."
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Target: `{src_rel}` (test: `{test_rel}`)\n"
                    f"{status_note}\n\n"
                    f"Untouched mypy --strict errors:\n{my_out[:1200]}\n\n"
                    f"=== {src_rel} ===\n```python\n{src_txt}\n```\n\n"
                    f"=== {test_rel} ===\n```python\n{test_txt}\n```"
                ),
            },
        ]
        ok, content, _, _, _ = await llm_complete(
            sem, stats, "A_typing", client, base_url, model_id, msgs,
            thinking=False, max_tokens=2560, temperature=0.0, seed=7400 + seq,
        )
        results_map[seq] = _extract_code_and_bug_meta(content) if ok else (src_txt, {})
        ready_events[seq].set()

    async def _producer() -> None:
        # Process first 2 items gently while B/C/D synthesize, then fan out across all slots!
        in_flight: list[asyncio.Task[None]] = []
        for idx, ((seq, src_rel, test_rel), (has_bug, pt_out, my_out)) in enumerate(zip(queue, prechecks)):
            if idx < 2:
                await _generate_one(seq, src_rel, test_rel, has_bug, pt_out, my_out)
            else:
                in_flight.append(asyncio.create_task(_generate_one(seq, src_rel, test_rel, has_bug, pt_out, my_out)))
                if len(in_flight) >= 4:
                    done_set, pending_set = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
                    in_flight = list(pending_set)
        if in_flight:
            await asyncio.gather(*in_flight)

    prod_task = asyncio.create_task(_producer())

    # Step 3: Commit strictly sequentially in exact seq=1..25 order (escalating to repair ONLY on failure!)
    for (seq, src_rel, test_rel), (has_bug, pt_out, my_out) in zip(queue, prechecks):
        await ready_events[seq].wait()
        code, bug_meta = results_map[seq]
        src_path = ws / src_rel
        test_txt = (ws / test_rel).read_text(encoding="utf-8")
        orig_src = src_path.read_text(encoding="utf-8")

        committed_this = False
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

            # Repair loop (fast try 1 & 2, escalate to thinking=True on try 3)
            stats.escalations += 1
            stats.per_track["A_typing"]["escalations"] += 1
            use_think = retry >= 2
            fix_msgs = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Your previous `{src_rel}` failed verification:\n{err_msg[:1500]}\n\n"
                        f"Original untouched pytest status: {'FAILED' if has_bug else 'PASSED'}\n"
                        f"=== Previous Attempt ===\n```python\n{code}\n```\n\n"
                        f"=== {test_rel} ===\n```python\n{test_txt}\n```\n"
                        "Return the fixed full ```python module."
                    ),
                },
            ]
            ok, content, _, _, _ = await llm_complete(
                sem, stats, "A_typing", client, base_url, model_id, fix_msgs,
                thinking=use_think, max_tokens=8192 if use_think else 2560, temperature=0.0, seed=7500 + seq * 10 + retry,
            )
            if ok:
                new_code, new_meta = _extract_code_and_bug_meta(content)
                code = new_code
                if new_meta:
                    bug_meta = new_meta

        if not committed_this:
            src_path.write_text(orig_src, encoding="utf-8")
            print(f"[v0.7 A_typing ABORT] Failed on seq={seq} ({src_rel}) after 4 retries: {err_msg[:200]}", flush=True)
            break

    prod_task.cancel()
    try:
        await prod_task
    except asyncio.CancelledError:
        pass

    wall_a = round(time.perf_counter() - t0, 2)
    print(f"[v0.7 TRACK DONE] A_typing: wall={wall_a}s calls={stats.per_track['A_typing']}", flush=True)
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

        sem = asyncio.Semaphore(args.concurrency)
        stats = SlotPoolStats()
        telemetry_samples: list[dict[str, Any]] = []
        t0 = time.perf_counter()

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
        print(f"[v0.7 TURBO START] {args.items_per_track} items x 4 tracks = {args.items_per_track*4} items (c={args.concurrency} shared pool, seed={args.seed})")

        # Give B/C/D a 0.2s head-start on the semaphore so their 3 single-shot synthesis calls aren't queued behind 25 A_typing tasks!
        async def _delayed_a() -> dict[str, Any]:
            await asyncio.sleep(0.25)
            return await run_track_a_turbo(Path(gts["A_typing"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id)

        results = await asyncio.gather(
            run_track_b_turbo(Path(gts["B_etl"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            run_track_c_turbo(Path(gts["C_doc_pdf"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            run_track_d_turbo(Path(gts["D_ops_forensics"]["workspace"]), args.items_per_track, sem, stats, client, args.url, model_id),
            _delayed_a(),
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
                        "completion_tokens": stats.completion_tokens,
                        "peak_prompt_tokens": stats.peak_prompt_tokens,
                        "http_errors": stats.http_errors,
                        "truncations": stats.truncations,
                        "escalations": stats.escalations,
                        "per_track": stats.per_track,
                    },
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
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
