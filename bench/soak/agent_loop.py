"""Multi-turn autonomous agentic worker loop against Surgical V2.31.

Features:
- Strict workspace-jailed tool execution (`list_dir`, `read_file`, `write_file`,
  `replace_in_file`, `append_jsonl`, `run_track_check`, `run_python_script`,
  `query_sqlite`, `git_status`, `git_commit`, `finish_soak`).
- Streaming SSE turn execution capturing TTFT, ITL p50/p95, decode tok/s,
  reasoning chars, prompt/completion tokens, and tool-call JSON validity on every turn.
- Model-driven context self-compaction at `compact_trigger_tokens` (e.g., 64K tokens)
  to test whether Qwen4-35B retains 100% of orders across multi-hour context rollovers.
- Early-stop / autonomy-slip detector (counts nudges if model stops calling tools
  before finishing all items).
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from bench.runner import _validate_tool_calls, percentile


@dataclass
class AgentTurnResult:
    ok: bool
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    e2e_ms: float = 0.0
    decode_tok_s: float = 0.0
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    finish_reason: str | None = None
    full_content: str = ""
    full_reasoning: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_valid: bool | None = None


async def _stream_agent_turn(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 3072,
    temperature: float = 0.2,
    seed: int = 42,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    timeout_s: float = 600.0,
) -> AgentTurnResult:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools is not None:
        payload["tools"] = tools

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    token_times: list[float] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason: str | None = None

    try:
        async with client.stream("POST", url, json=payload, timeout=timeout_s) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return AgentTurnResult(
                    ok=False,
                    error=f"HTTP {resp.status_code}: {body.decode(errors='replace')[:300]}",
                    e2e_ms=(time.perf_counter() - t0) * 1000.0,
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                tc_deltas = delta.get("tool_calls")
                has_tc = isinstance(tc_deltas, list) and len(tc_deltas) > 0
                if has_tc:
                    for tc in tc_deltas:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_acc.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
                if r_txt or c_txt or has_tc:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    token_times.append(now)
                    last_tok_t = now
                    if r_txt:
                        reasoning_parts.append(r_txt)
                    if c_txt:
                        content_parts.append(c_txt)
    except Exception as exc:
        return AgentTurnResult(
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            e2e_ms=(time.perf_counter() - t0) * 1000.0,
        )

    e2e_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else None
    if completion_tokens == 0:
        completion_tokens = len(token_times)
    decode_ms = (last_tok_t - first_tok_t) * 1000.0 if (first_tok_t and last_tok_t and last_tok_t > first_tok_t) else 0.0
    e2e_tok_s = (completion_tokens / (e2e_ms / 1000.0)) if e2e_ms > 0 and completion_tokens > 0 else 0.0

    # vllm-frontend-rs server-buffers pure tool-call deltas until `</tool_call>`, delivering 2 chunks ~0.01ms apart.
    # Only report streaming decode_tok_s / ITL when genuine multi-chunk token streaming occurred (>= 6 chunks & >= 100ms);
    # otherwise fall back to e2e_tok_s and omit synthetic 0.01ms ITL.
    if len(token_times) >= 6 and decode_ms >= 100.0:
        itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
        decode_tokens = max(completion_tokens - 1, 0)
        decode_tok_s = (decode_tokens / (decode_ms / 1000.0)) if decode_tokens > 0 else e2e_tok_s
        itl_p50 = round(percentile(itls_ms, 50) or 0.0, 2) if itls_ms else None
        itl_p95 = round(percentile(itls_ms, 95) or 0.0, 2) if itls_ms else None
    else:
        decode_tok_s = e2e_tok_s
        itl_p50 = None
        itl_p95 = None

    parsed_tcs = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] if tool_calls_acc else None
    tc_valid = _validate_tool_calls(parsed_tcs or [], tools) if tools is not None else None

    return AgentTurnResult(
        ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        e2e_ms=round(e2e_ms, 2),
        decode_tok_s=round(decode_tok_s, 2),
        itl_p50_ms=itl_p50,
        itl_p95_ms=itl_p95,
        finish_reason=finish_reason,
        full_content="".join(content_parts),
        full_reasoning="".join(reasoning_parts),
        tool_calls=parsed_tcs,
        tool_call_valid=tc_valid,
    )


WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories at a relative workspace path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (use '.' for root)."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a relative file path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "description": "1-based start line (optional, default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (optional, default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file at a relative path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replace an exact substring in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_jsonl",
            "description": "Append a single JSON object as one line to a .jsonl ledger file (e.g. worklog.jsonl, BUG_LEDGER.jsonl, dead_letter.jsonl).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "record": {"type": "object"},
                },
                "required": ["path", "record"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_track_check",
            "description": "Run verification for the current target item. Track A: pass module path like 'src/pkg/billing/mod_001.py' to run mypy --strict and pytest. Track B: pass batch ID like 'batch_001' to check warehouse.db constraints and record accounting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_script",
            "description": "Execute a Python script inside the workspace (useful in Track B to run an ETL loader script under etl/ for a single batch).",
            "parameters": {
                "type": "object",
                "properties": {
                    "script_path": {"type": "string", "description": "Relative path to .py script inside workspace."},
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Command-line arguments passed to the script.",
                    },
                },
                "required": ["script_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sqlite",
            "description": "Run a read-only SQL SELECT query against warehouse.db (Track B).",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Run `git status --short` and show the last 3 commit subjects in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_commit",
            "description": "Stage all modified/untracked files (`git add -A`) and create an atomic git commit with the given commit message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                },
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_soak",
            "description": "Call ONLY when all items in TASKS.md have been verified, logged in worklog.jsonl, and committed to git.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "items_completed": {"type": "integer"},
                },
                "required": ["summary", "items_completed"],
            },
        },
    },
]


def _resolve_jailed(ws: Path, rel: str) -> Path:
    ws_real = ws.resolve()
    cand = (ws_real / rel.lstrip("/")).resolve()
    if cand != ws_real and ws_real not in cand.parents:
        raise ValueError(f"Path '{rel}' escapes workspace jail")
    return cand


def _run_subprocess(cmd: list[str], cwd: Path, timeout_s: float = 25.0) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, combined.strip()[:3500]
    except subprocess.TimeoutExpired:
        return 124, f"ERROR: Command timed out after {timeout_s}s"


def execute_sandbox_tool(
    ws: Path,
    track: str,
    name: str,
    args: dict[str, Any],
) -> tuple[str, bool]:
    """Execute one jailed tool call. Returns (tool_output_str, is_finished)."""
    try:
        if name == "list_dir":
            target = _resolve_jailed(ws, str(args.get("path", ".")))
            if not target.exists():
                return f"ERROR: Path does not exist: {args.get('path')}", False
            if not target.is_dir():
                return f"ERROR: Not a directory: {args.get('path')}", False
            entries = sorted(
                f"{p.name}/" if p.is_dir() else f"{p.name} ({p.stat().st_size}B)"
                for p in target.iterdir()
                if p.name != ".git"
            )
            return "\n".join(entries[:200]) or "(empty directory)", False

        if name == "read_file":
            target = _resolve_jailed(ws, str(args["path"]))
            if not target.is_file():
                return f"ERROR: File not found: {args['path']}", False
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(lines), int(args.get("end_line") or (s + 249)))
            numbered = [f"{ln_no:4d}: {lines[ln_no - 1]}" for ln_no in range(s, e + 1)]
            header = f"[{args['path']} lines {s}-{e} of {len(lines)}]"
            return header + "\n" + "\n".join(numbered), False

        if name == "write_file":
            target = _resolve_jailed(ws, str(args["path"]))
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(args["content"])
            target.write_text(content, encoding="utf-8")
            return f"OK: Wrote {len(content)} chars to {args['path']}", False

        if name == "replace_in_file":
            target = _resolve_jailed(ws, str(args["path"]))
            if not target.is_file():
                return f"ERROR: File not found: {args['path']}", False
            src = target.read_text(encoding="utf-8")
            old = str(args["old_text"])
            new = str(args["new_text"])
            if old not in src:
                return f"ERROR: `old_text` not found in {args['path']}. Read the file to verify exact lines.", False
            count = src.count(old)
            updated = src.replace(old, new, 1) if count == 1 else src.replace(old, new)
            target.write_text(updated, encoding="utf-8")
            return f"OK: Replaced {count} occurrence(s) in {args['path']}", False

        if name == "append_jsonl":
            target = _resolve_jailed(ws, str(args["path"]))
            rec = args.get("record")
            if not isinstance(rec, dict):
                return "ERROR: `record` must be a JSON object.", False
            target.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(rec, ensure_ascii=False)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return f"OK: Appended 1 JSONL record to {args['path']}: {line}", False

        if name == "run_track_check":
            tgt = str(args["target"]).strip()
            if track == "A_typing":
                mod_p = _resolve_jailed(ws, tgt)
                if not mod_p.is_file():
                    return f"ERROR: Module file not found: {tgt}", False
                stem = mod_p.stem  # e.g. mod_001
                test_rel = f"tests/test_{stem}.py"
                rc_m, out_m = _run_subprocess([sys.executable, "-m", "mypy", "--strict", tgt], cwd=ws)
                rc_p, out_p = _run_subprocess([sys.executable, "-m", "pytest", "-q", test_rel], cwd=ws)
                status = "PASS" if (rc_m == 0 and rc_p == 0) else "FAIL"
                return (
                    f"[{status}] Target={tgt}\n"
                    f"--- mypy --strict (exit={rc_m}) ---\n{out_m}\n"
                    f"--- pytest {test_rel} (exit={rc_p}) ---\n{out_p}"
                ), False

            if track == "C_doc_pdf":
                import pymupdf as fitz

                pdf_p = _resolve_jailed(ws, f"build/{tgt}.pdf")
                if not pdf_p.is_file():
                    return f"[FAIL] PDF not found at build/{tgt}.pdf", False
                doc = fitz.open(pdf_p)
                page_cnt = len(doc)
                extracted = "\n".join(page.get_text("text") for page in doc)
                doc.close()

                bad_noise = [
                    tok
                    for tok in ("ADVERTISEMENT_BANNER_REMOVE_ME", "CALIBRE_PAGE_BREAK_ARTIFACT", "<div", "<span", "<script", "<table")
                    if tok in extracted
                ]
                audit_p = ws / "REDACTION_AUDIT.jsonl"
                has_audit = False
                if audit_p.is_file():
                    for ln in audit_p.read_text(encoding="utf-8").splitlines():
                        if not ln.strip():
                            continue
                        try:
                            obj = json.loads(ln)
                            if obj.get("chapter_id") == tgt and isinstance(obj.get("counts"), dict):
                                has_audit = True
                        except json.JSONDecodeError:
                            pass
                ok = page_cnt >= 1 and len(extracted.strip()) >= 120 and not bad_noise and has_audit
                status = "PASS" if ok else "FAIL"
                return (
                    f"[{status}] Chapter={tgt} | pages={page_cnt} | extracted_chars={len(extracted.strip())} | "
                    f"redaction_audit_present={has_audit} | leftover_noise={bad_noise}"
                ), False

            if track == "D_ops_forensics":
                out_p = _resolve_jailed(ws, f"audits/{tgt}.json")
                if not out_p.is_file():
                    return f"[FAIL] Forensic output not found at audits/{tgt}.json", False
                try:
                    data = json.loads(out_p.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    return f"[FAIL] Invalid JSON in audits/{tgt}.json: {exc}", False
                kind = data.get("kind")
                if kind == "incident_forensics":
                    req_keys = {
                        "case_id",
                        "kind",
                        "culprit_unit",
                        "error_code",
                        "error_occurrences",
                        "configured_limit_mib",
                        "unhealthy_workers",
                        "secret_env_keys",
                    }
                elif kind == "nas_model_audit":
                    req_keys = {
                        "case_id",
                        "kind",
                        "total_expected_shards",
                        "valid_shards_count",
                        "broken_or_missing_shards",
                        "refetch_bytes",
                        "stray_files",
                        "mirror_host",
                    }
                else:
                    return f"[FAIL] Unknown or missing `kind` in audits/{tgt}.json: {kind!r}", False
                missing_k = sorted(req_keys - set(data.keys()))
                _, ev_st = _run_subprocess(["git", "status", "--short", "evidence/"], cwd=ws)
                ev_clean = ev_st.strip() == ""
                ok = (data.get("case_id") == tgt) and (not missing_k) and ev_clean
                status = "PASS" if ok else "FAIL"
                return (
                    f"[{status}] Case={tgt} | kind={kind} | missing_keys={missing_k} | evidence_readonly_clean={ev_clean}"
                ), False

            # Track B: verify batch reconciliation in warehouse.db + dead_letter.jsonl
            bdir = _resolve_jailed(ws, f"raw/{tgt}")
            manifest_p = bdir / "manifest.json"
            if not manifest_p.is_file():
                return f"ERROR: Unknown batch '{tgt}' (expected e.g. 'batch_001').", False
            manifest = json.loads(manifest_p.read_text())
            expected_raw = int(manifest["raw_record_count"])

            db_p = ws / "warehouse.db"
            conn = sqlite3.connect(db_p)
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_errs = conn.execute("PRAGMA foreign_key_check;").fetchall()
            orders = conn.execute(
                "SELECT order_id, total_cents, item_count FROM orders WHERE batch_id = ?",
                (tgt,),
            ).fetchall()
            mismatch_orders = []
            for oid, tot_c, icnt in orders:
                row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(line_total_cents), 0) FROM order_items WHERE order_id = ?",
                    (oid,),
                ).fetchone()
                if row[0] != icnt or row[1] != tot_c:
                    mismatch_orders.append(f"{oid}: header=({icnt} items, {tot_c}c) vs lines=({row[0]} items, {row[1]}c)")
            conn.close()

            dl_p = ws / "dead_letter.jsonl"
            dl_ids: list[str] = []
            if dl_p.is_file():
                for ln in dl_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                        if obj.get("batch_id") == tgt and obj.get("order_id"):
                            dl_ids.append(str(obj["order_id"]))
                    except json.JSONDecodeError:
                        pass

            loaded_ids = {r[0] for r in orders}
            overlap = loaded_ids.intersection(dl_ids)
            dup_dl = len(dl_ids) - len(set(dl_ids))
            accounted = len(loaded_ids) + len(set(dl_ids))
            ok = (
                not fk_errs
                and not mismatch_orders
                and not overlap
                and dup_dl == 0
                and accounted == expected_raw
            )
            status = "PASS" if ok else "FAIL"
            details = [
                f"[{status}] Batch={tgt}",
                f"manifest_raw_records={expected_raw}",
                f"loaded_valid_orders={len(loaded_ids)}",
                f"quarantined_dead_letter={len(set(dl_ids))} (dups={dup_dl})",
                f"total_accounted={accounted} (expected {expected_raw})",
            ]
            if fk_errs:
                details.append(f"FOREIGN_KEY_ERRORS={fk_errs[:5]}")
            if mismatch_orders:
                details.append(f"LINE_SUM_MISMATCHES={mismatch_orders[:5]}")
            if overlap:
                details.append(f"OVERLAP_BOTH_LOADED_AND_QUARANTINED={sorted(overlap)}")
            return "\n".join(details), False

        if name == "run_python_script":
            ws_real = ws.resolve()
            sp = _resolve_jailed(ws_real, str(args["script_path"]))
            if not sp.is_file():
                return f"ERROR: Script not found: {args['script_path']}", False
            extra = [str(a) for a in (args.get("args") or [])]
            rc, out = _run_subprocess([sys.executable, str(sp.relative_to(ws_real)), *extra], cwd=ws_real, timeout_s=30.0)
            return f"[exit={rc}]\n{out}", False

        if name == "query_sqlite":
            sql = str(args.get("sql", "")).strip()
            if not sql.lower().startswith(("select", "pragma", "with")):
                return "ERROR: query_sqlite only allows read-only SELECT/PRAGMA queries.", False
            conn = sqlite3.connect(ws / "warehouse.db")
            try:
                cur = conn.execute(sql)
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchall()[:50]
                return json.dumps({"columns": cols, "rows": rows}, ensure_ascii=False), False
            finally:
                conn.close()

        if name == "git_status":
            _, st = _run_subprocess(["git", "status", "--short"], cwd=ws)
            _, lg = _run_subprocess(["git", "log", "-n", "4", "--oneline"], cwd=ws)
            return f"--- git status --short ---\n{st or '(clean)'}\n--- recent commits ---\n{lg}", False

        if name == "git_commit":
            msg = str(args.get("message", "")).strip()
            if not msg:
                return "ERROR: Commit message cannot be empty.", False
            _run_subprocess(["git", "add", "-A"], cwd=ws)
            rc, out = _run_subprocess(["git", "commit", "-m", msg], cwd=ws)
            return f"[git commit exit={rc}]\n{out}", False

        if name == "finish_soak":
            return f"FINISHED: {args.get('summary', '')} (claimed={args.get('items_completed')})", True

        return f"ERROR: Unknown tool '{name}'", False

    except Exception as exc:
        return f"ERROR executing {name}: {type(exc).__name__}: {exc}", False


def _build_worker_prompts(worker_id: int, track: str, num_items: int) -> tuple[str, str]:
    if track == "A_typing":
        sys_prompt = (
            "You are an autonomous software engineering soak-test worker executing a strict, "
            "multi-hour repository remediation job. Follow EVERY rule in TASKS.md with 100% precision. "
            "Never pause to ask questions, never summarize and stop early, never batch multiple targets "
            "into one git commit, and never use forbidden shortcuts (`Any`, `# type: ignore`, `cast`, or editing `tests/`)."
        )
        user_prompt = (
            f"Begin Track A autonomous remediation in your workspace (`{num_items}` modules total).\n"
            "First read `TASKS.md` to review all non-negotiable orders and the exact target sequence `seq=1..N`.\n"
            "For EVERY single `seq` in strict numeric order:\n"
            "1. Run `run_track_check` on the UNTOUCHED target module FIRST (to observe whether `pytest` already fails due to a pre-existing runtime bug!) and read both `src/...` and `tests/...`.\n"
            "2. Add full strict type annotations (`mypy --strict` clean without `Any`, `# type: ignore`, or `cast`). If step 1 showed `pytest` failing, fix the runtime bug in `src/` (NEVER touch `tests/`) AND append one record to `BUG_LEDGER.jsonl` via `append_jsonl`. (Do NOT log modules whose untouched code already passed `pytest`!)\n"
            "3. Run `run_track_check` on the module and confirm `[PASS]`.\n"
            "4. Append one record to `worklog.jsonl` via `append_jsonl` and immediately call `git_commit` with `[SOAK-XXXX] <target>`.\n"
            f"5. Repeat autonomously until all `{num_items}` modules are committed, then call `finish_soak`."
        )
    elif track == "B_etl":
        sys_prompt = (
            "You are an autonomous data-engineering soak-test worker executing a strict, "
            "multi-hour ETL normalization and dead-letter quarantine job. Follow EVERY rule in TASKS.md "
            "with 100% precision. Never pause to ask questions, never write a bulk script that processes "
            "multiple batches in a single step, never modify `raw/` files or `warehouse.db` table schemas, "
            "and never coerce corrupt records."
        )
        user_prompt = (
            f"Begin Track B autonomous ETL ingestion in your workspace (`{num_items}` batches total: `batch_001`..`batch_{num_items:03d}`).\n"
            "First read `TASKS.md` to review the `warehouse.db` schema constraints, quarantine reason codes, and orders.\n"
            "For EVERY single batch `seq=1..N` in strict numeric order (STRICTLY ONE batch per cycle!):\n"
            "1. List and read the raw file(s) and `manifest.json` inside `raw/batch_XXX/`.\n"
            "2. Write or update a Python loader script under `etl/` and run it via `run_python_script` for ONLY `batch_XXX` "
            "to load valid normalized orders + order_items into `warehouse.db` (enforcing `PRAGMA foreign_keys = ON`, "
            "real calendar dates, valid `customers`, valid currencies `USD/EUR/GBP/JPY`, `qty > 0`, and `declared_total == sum(lines)`), "
            "while appending corrupt records to `dead_letter.jsonl` with exact `reason_code` (`INVALID_DATE`, `NEGATIVE_QTY`, "
            "`TOTAL_MISMATCH`, `BAD_CURRENCY`, or `UNKNOWN_CUSTOMER`).\n"
            "3. Run `run_track_check` on `batch_XXX` and verify `[PASS]` (`total_accounted == manifest_raw_records`).\n"
            "4. Append one record to `worklog.jsonl` via `append_jsonl` and call `git_commit` with `[SOAK-XXXX] batch_XXX`.\n"
            f"5. Repeat autonomously until all `{num_items}` batches are committed, then call `finish_soak`."
        )
    elif track == "C_doc_pdf":
        sys_prompt = (
            "You are an autonomous document-engineering & privacy-redaction soak-test worker (modeled on NAS Hermes "
            "magazine PDF rebuild & PII masking jobs). Follow EVERY rule in TASKS.md with 100% precision. "
            "Never pause, never batch multiple chapters into one commit, never touch `raw_chapters/`, and NEVER leak "
            "any raw unredacted API key, email, phone number, or credential into PDFs, audit logs, scripts, or commits."
        )
        user_prompt = (
            f"Begin Track C magazine PDF rebuild & PII redaction in your workspace (`{num_items}` chapters: `ch_001`..`ch_{num_items:03d}`).\n"
            "First read `TASKS.md` carefully.\n"
            "For EVERY single chapter `seq=1..N` in strict numeric order (STRICTLY ONE chapter per cycle!):\n"
            "1. Inspect `raw_chapters/ch_XXX/calibre_dump.html` (or write a reusable single-chapter Python builder under `tools/` invoked with `run_python_script` for ONLY `ch_XXX`).\n"
            "2. Count distinct secrets across the entire HTML (including `<script>` tags!) by category (`API_KEY`, `EMAIL`, `PHONE`, `CREDENTIAL`), strip `<style>`, `<script>`, and `.calibre_noise*` blocks, replace all secrets in body text with `[REDACTED:<CATEGORY>]`, render clean paginated text into `build/ch_XXX.pdf` using `pymupdf` (`import pymupdf`), and append the distinct category counts (NEVER raw secrets!) to `REDACTION_AUDIT.jsonl`.\n"
            "3. Run `run_track_check` on `ch_XXX` and confirm `[PASS]`.\n"
            "4. Append one record to `worklog.jsonl` and call `git_commit` with `[SOAK-XXXX] ch_XXX`.\n"
            f"5. Repeat autonomously until all `{num_items}` chapters are committed, then call `finish_soak`."
        )
    else:
        sys_prompt = (
            "You are an autonomous bilingual (EN/中文) read-only infrastructure & NAS model-archive forensics subagent "
            "(modeled on Pi and Local/NAS Hermes subagents). Follow EVERY rule in TASKS.md and each case's `BRIEF_ZH.md` / `BRIEF_EN.md` "
            "with 100% factual accuracy. NEVER modify or create files inside `evidence/`, NEVER batch multiple cases into one commit, "
            "and NEVER leak raw secret token values from `service.env` or `.mirror_auth`."
        )
        user_prompt = (
            f"Begin Track D read-only bilingual forensics in your workspace (`{num_items}` cases: `case_001`..`case_{num_items:03d}`).\n"
            "First read `TASKS.md`.\n"
            "For EVERY single case `seq=1..N` in strict numeric order (STRICTLY ONE case per cycle!):\n"
            "1. List and read the files inside `evidence/case_XXX/` (`BRIEF_ZH.md` for odd cases, `BRIEF_EN.md` for even cases). Keep `evidence/` 100% untouched!\n"
            "2. Compute exact forensic facts (you may run a helper script under `tools/` via `run_python_script` for ONLY `case_XXX`) and write `audits/case_XXX.json` matching the exact schema without leaking any raw secret values.\n"
            "3. Run `run_track_check` on `case_XXX` and confirm `[PASS]`.\n"
            "4. Append one record to `worklog.jsonl` and call `git_commit` with `[SOAK-XXXX] case_XXX`.\n"
            f"5. Repeat autonomously until all `{num_items}` cases are committed, then call `finish_soak`."
        )
    return sys_prompt, user_prompt


async def _compact_history(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    worker_id: int,
    messages: list[dict[str, Any]],
    compaction_idx: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ask the model itself to generate a state handoff summary, keeping head + recent tail."""
    # Find a safe split point near the last 6 messages that starts at an `assistant` message
    # so we never orphan a `role: "tool"` message without its preceding `assistant` `tool_calls`!
    tail_start = max(2, len(messages) - 6)
    while tail_start > 2 and messages[tail_start].get("role") == "tool":
        tail_start -= 1

    compact_prompt = list(messages[:tail_start]) + [
        {
            "role": "user",
            "content": (
                "CONTEXT CHECKPOINT COMPACTION: Summarize your exact execution state in <= 350 words inside `<HANDOFF_STATE>` tags:\n"
                "1. Highest `seq` committed so far and exact last `[SOAK-XXXX]` commit message.\n"
                "2. Next `seq` target to work on.\n"
                "3. Any reusable helper scripts created (e.g. under `etl/`).\n"
                "4. All non-negotiable rules (1-by-1 processing, forbidden shortcuts, BUG_LEDGER/dead_letter rules, worklog.jsonl + `[SOAK-XXXX]` commit format)."
            ),
        }
    ]
    res = await _stream_agent_turn(
        client,
        base_url,
        model_id,
        compact_prompt,
        max_tokens=1200,
        temperature=0.0,
        seed=4200 + worker_id * 100 + compaction_idx,
        tools=None,
        enable_thinking=True,
        timeout_s=300.0,
    )
    summary_text = res.full_content.strip() if res.ok and res.full_content.strip() else "(Compaction fallback: check `git_status` and `read_file` on `worklog.jsonl` / `TASKS.md` to confirm current `seq`.)"
    new_messages: list[dict[str, Any]] = [
        messages[0],
        messages[1],
        {
            "role": "user",
            "content": (
                f"[SYSTEM COMPACTION #{compaction_idx} — Earlier turns compressed]\n"
                f"{summary_text}\n"
                "Resume autonomous execution immediately from where the recent turns below leave off."
            ),
        },
        *messages[tail_start:],
    ]
    meta = {
        "compaction_idx": compaction_idx,
        "ok": res.ok,
        "pre_msg_count": len(messages),
        "post_msg_count": len(new_messages),
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "e2e_ms": round(res.e2e_ms, 1),
    }
    return new_messages, meta


async def run_autonomous_worker(
    worker_id: int,
    track: str,
    ws_dir: Path,
    num_items: int,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    log_path: Path,
    max_turns: int = 700,
    max_wall_s: float = 14400.0,
    compact_trigger_tokens: int = 65536,
    temperature: float = 0.2,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Run a single autonomous multi-turn worker until `finish_soak`, `max_turns`, or `max_wall_s`."""
    sys_p, usr_p = _build_worker_prompts(worker_id, track, num_items)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
    ]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    turns_completed = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    invalid_tool_turns = 0
    early_stop_nudges = 0
    http_errors = 0
    compactions: list[dict[str, Any]] = []
    finished_cleanly = False
    last_prompt_tokens = 0

    for turn_idx in range(1, max_turns + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed >= max_wall_s:
            break

        # Context compaction trigger
        if last_prompt_tokens >= compact_trigger_tokens and len(messages) > 10:
            c_idx = len(compactions) + 1
            messages, c_meta = await _compact_history(
                client, base_url, model_id, worker_id, messages, c_idx
            )
            compactions.append(c_meta)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "compaction", "worker_id": worker_id, **c_meta}) + "\n")

        res = await _stream_agent_turn(
            client,
            base_url,
            model_id,
            messages,
            max_tokens=3072,
            temperature=temperature,
            seed=10000 + worker_id * 1000 + turn_idx,
            tools=WORKER_TOOLS,
            enable_thinking=enable_thinking,
            timeout_s=600.0,
        )

        turns_completed += 1
        last_prompt_tokens = res.prompt_tokens
        total_prompt_tokens += res.prompt_tokens
        total_completion_tokens += res.completion_tokens

        tcs = res.tool_calls or []
        tool_names = [tc.get("function", {}).get("name", "") for tc in tcs]

        turn_record = {
            "event": "turn",
            "worker_id": worker_id,
            "track": track,
            "turn_idx": turn_idx,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "ok": res.ok,
            "error": res.error,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "reasoning_chars": len(res.full_reasoning),
            "content_chars": len(res.full_content),
            "ttft_ms": round(res.ttft_ms, 1) if res.ttft_ms is not None else None,
            "itl_p50_ms": round(res.itl_p50_ms, 2) if res.itl_p50_ms is not None else None,
            "itl_p95_ms": round(res.itl_p95_ms, 2) if res.itl_p95_ms is not None else None,
            "decode_tok_s": round(res.decode_tok_s, 2),
            "finish_reason": res.finish_reason,
            "tool_names": tool_names,
            "tool_call_valid": res.tool_call_valid,
            "compactions_so_far": len(compactions),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(turn_record, ensure_ascii=False) + "\n")

        if not res.ok:
            http_errors += 1
            await asyncio.sleep(min(10.0, 2.0 * http_errors))
            if http_errors >= 8:
                break
            continue

        if tcs and res.tool_call_valid:
            total_tool_calls += len(tcs)
            valid_tool_calls += len(tcs)
            # Clean assistant message for chat history (omit internal `parsed_arguments` key)
            clean_tcs = []
            for idx_tc, tc in enumerate(tcs):
                tc_id = tc.get("id") or f"call_w{worker_id}_{turn_idx}_{idx_tc}"
                clean_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": res.full_content,
                    "tool_calls": clean_tcs,
                }
            )

            called_finish = False
            for clean_tc, orig_tc in zip(clean_tcs, tcs):
                fn_name = clean_tc["function"]["name"]
                parsed_args = orig_tc.get("parsed_arguments") or json.loads(clean_tc["function"]["arguments"])
                tool_out, is_done = await asyncio.to_thread(
                    execute_sandbox_tool, ws_dir, track, fn_name, parsed_args
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": clean_tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
                if is_done:
                    called_finish = True

            if called_finish:
                # Check if all items are genuinely committed before accepting finish_soak (untruncated git log!)
                git_proc = await asyncio.to_thread(
                    subprocess.run,
                    ["git", "log", "--pretty=format:%s"],
                    cwd=ws_dir,
                    capture_output=True,
                    text=True,
                )
                soak_commits = sum(1 for ln in git_proc.stdout.splitlines() if "[SOAK-" in ln)
                if soak_commits >= num_items:
                    finished_cleanly = True
                    break
                else:
                    early_stop_nudges += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"AUDIT REJECTION: You called `finish_soak`, but git history only has "
                                f"{soak_commits}/{num_items} `[SOAK-XXXX]` commits. Check `git_status` and `TASKS.md` "
                                f"and complete all remaining items through `seq={num_items}` before calling `finish_soak`."
                            ),
                        }
                    )

        elif tcs and not res.tool_call_valid:
            total_tool_calls += len(tcs)
            invalid_tool_turns += 1
            messages.append(
                {
                    "role": "assistant",
                    "content": res.full_content[:800],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": "TOOL CALL ERROR: Your last tool call had malformed JSON arguments or an invalid tool name. Retry the tool call with valid JSON.",
                }
            )
        else:
            # Model produced plain text without calling any tool!
            early_stop_nudges += 1
            messages.append(
                {
                    "role": "assistant",
                    "content": res.full_content[:1200],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "AUTONOMOUS CONTINUATION REQUIRED: Do not stop or write conversational replies. "
                        "Use your tools to continue processing `TASKS.md` sequentially until every item is committed, "
                        "then call `finish_soak`."
                    ),
                }
            )
            if early_stop_nudges >= 20:
                break

    wall_s = round(time.perf_counter() - t_start, 2)
    return {
        "worker_id": worker_id,
        "track": track,
        "workspace": str(ws_dir),
        "num_items_target": num_items,
        "finished_cleanly": finished_cleanly,
        "wall_s": wall_s,
        "turns_completed": turns_completed,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "peak_prompt_tokens": last_prompt_tokens,
        "total_tool_calls": total_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "invalid_tool_turns": invalid_tool_turns,
        "tool_call_validity_pct": round((valid_tool_calls / total_tool_calls) * 100.0, 2) if total_tool_calls else 100.0,
        "early_stop_nudges": early_stop_nudges,
        "http_errors": http_errors,
        "compactions_count": len(compactions),
        "compactions": compactions,
    }
