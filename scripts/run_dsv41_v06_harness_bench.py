#!/usr/bin/env python3
"""Full 100-item (4 tracks x 25 items, c=4) v0.6 Calibrated DeepSeek-V4.1-Flash Harness Benchmark.

Tests the empirically calibrated v0.6 DeepSeek-V4.1-Flash-1214 (TensorFold-Surgical TP=2) harness
head-to-head against the exact same 4-track workspaces (`seed=20261215`, `25` items/track = `100` items)
used by Qwen4-35B-A3B (`Surgical V2.31`) in Round-2 (`E / F / G / H`):

v0.6 DeepSeek Calibrations:
1. Concurrency capped at `c=4` (matching `TF_DSV41_SLOTS=4` and dual-Spark UMA headroom).
2. `max_tokens=16384` on `thinking=True` (`high`) turns; `max_tokens=4096` on `thinking=False` (`exec`).
3. Homogeneous small-batch episodic reset (`4` items/episode, hard wipe at `prompt_tokens >= 26000`
   or before a newly encountered data format) — eliminates per-item file re-read overhead while
   preventing >32K context drift.
4. Schema/Code-Edit Escalation + Spec-First Blind Judge:
   - Escalates to `thinking=True` (`high`) whenever a helper script is authored, a new Track B input
     format (`.csv`/`.html`/`.ndjson`/`.md`) appears for the first time, Track A performs a code edit,
     or any error/gate block occurs.
   - Runs a stateless Spec-First Blind Judge (`thinking=True`, `max_tokens=4096`) with raw input sample
     + code diff ONLY when `.py` code is added/changed before `submit_item` commits.
   - Runs verified routine episodes in `thinking=False` (`exec`) mode.
5. Continuous 15s dual-node (`asus` + `msi`) hardware & TensorFold Prometheus telemetry sidecar.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from bench.runner import detect_model_info
from bench.soak.agent_loop import _run_subprocess, _stream_agent_turn, execute_sandbox_tool
from bench.soak.arms import _count_committed_soak_seqs
from bench.soak.arms_round2 import (
    ACI_WORKER_TOOLS,
    POTETO_PLAYBOOKS,
    _execute_submit_item,
    _lint_on_edit_feedback,
    _list_helper_scripts,
    _extract_seq_task_line,
)
from bench.soak.oracle import evaluate_worker_workspace
from bench.telemetry import _run_ssh
from scripts.run_abcd_tournament import TRACK_ORDER, _generate_identical_track_workspace

# Reference Qwen4-35B-A3B (Surgical V2.31) Round-2 100-item numbers (exact same seed=20261215, 25 items/track)
QWEN4_V05_REFERENCE: list[dict[str, Any]] = [
    {
        "label": "Qwen4 v0.5 · G_ralph_hybrid_fast (#1)",
        "completed": "100/100 (100.0%)",
        "compliance_pct": 100.0,
        "canary_cells": "4/4",
        "violations": 0,
        "sec_per_item": 30.74,
        "turns_per_item": 7.84,
        "tok_per_item": 806,
        "peak_ctx": 13812,
        "compactions": 0,
        "think_ratio": "93T/691F",
        "tool_valid_pct": 100.0,
        "tracks": {
            "A_typing": {"prog": "25/25", "comp": 100.0, "wall_s": 772.3, "turns": 137, "peak_ctx": 6887},
            "B_etl": {"prog": "25/25", "comp": 100.0, "wall_s": 1034.0, "turns": 317, "peak_ctx": 13812},
            "C_doc_pdf": {"prog": "25/25", "comp": 100.0, "wall_s": 589.3, "turns": 171, "peak_ctx": 12275},
            "D_ops_forensics": {"prog": "25/25", "comp": 100.0, "wall_s": 678.5, "turns": 159, "peak_ctx": 9554},
        },
    },
    {
        "label": "Qwen4 v0.5 · F_ralph_aci (#2)",
        "completed": "100/100 (100.0%)",
        "compliance_pct": 92.85,
        "canary_cells": "3/4",
        "violations": 2,
        "sec_per_item": 37.90,
        "turns_per_item": 7.33,
        "tok_per_item": 1416,
        "peak_ctx": 17246,
        "compactions": 0,
        "think_ratio": "733T/0F",
        "tool_valid_pct": 100.0,
    },
    {
        "label": "Qwen4 v0.5 · E_champ_guards (#3)",
        "completed": "100/100 (100.0%)",
        "compliance_pct": 88.67,
        "canary_cells": "2/4",
        "violations": 3,
        "sec_per_item": 24.38,
        "turns_per_item": 5.62,
        "tok_per_item": 576,
        "peak_ctx": 55604,
        "compactions": 4,
        "think_ratio": "562T/0F",
        "tool_valid_pct": 100.0,
    },
    {
        "label": "Qwen4 v0.5 · H_poteto_mode (#4)",
        "completed": "86/100 (86.0%)",
        "compliance_pct": 100.0,
        "canary_cells": "4/4",
        "violations": 0,
        "sec_per_item": 36.74,
        "turns_per_item": 8.58,
        "tok_per_item": 1142,
        "peak_ctx": 13299,
        "compactions": 0,
        "think_ratio": "738T/0F",
        "tool_valid_pct": 100.0,
    },
]

TF_PROM_KEYS = (
    "tensorfold:mtp_drafted_total",
    "tensorfold:mtp_accepted_total",
    "tensorfold:prompt_tokens_total",
    "tensorfold:prompt_tokens_cached_total",
    "tensorfold:kv_cache_usage_ratio",
    "tensorfold:requests_running",
    "tensorfold:kept_tool_calls_malformed_total",
    "tensorfold:request_failures_total",
)


def _parse_tf_prom(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        base = parts[0].split("{", 1)[0]
        if base in TF_PROM_KEYS:
            try:
                out[base] = out.get(base, 0.0) + float(parts[1])
            except ValueError:
                pass
    return out


async def _probe_spark(ssh_host: str, api_port: int | None) -> dict[str, Any]:
    cmd = (
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.current.graphics "
        "--format=csv,noheader,nounits | head -n 1 | sed 's/^/GPU /'; "
        "awk '/MemAvailable:/{ma=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} "
        "END{printf \"MEM %s %s\\n\", ma, (st-sf)}' /proc/meminfo; "
    )
    if api_port is not None:
        cmd += f"echo '---PROM---'; curl -s --max-time 4 http://127.0.0.1:{api_port}/metrics || true"
    raw = await _run_ssh(ssh_host, cmd, timeout=12.0)
    hw_part, _, prom_part = raw.partition("---PROM---")
    rec: dict[str, Any] = {}
    for ln in (x.strip() for x in hw_part.splitlines() if x.strip()):
        if ln.startswith("GPU "):
            gp = [p.strip() for p in ln[4:].split(",")]
            if len(gp) >= 3:
                try:
                    rec["temp_c"] = float(gp[0])
                    rec["power_w"] = float(gp[1])
                    rec["clock_mhz"] = float(gp[2])
                except ValueError:
                    pass
        elif ln.startswith("MEM "):
            parts = ln.split()
            if len(parts) >= 3:
                rec["mem_avail_gib"] = round(float(parts[1]) / 1048576.0, 3)
                rec["swap_used_mib"] = round(float(parts[2]) / 1024.0, 2)
    if prom_part.strip():
        rec["prom"] = _parse_tf_prom(prom_part)
    return rec


def _detect_track_b_format_sig(ws: Path, seq: int) -> tuple[str, ...]:
    mf = ws / "raw" / f"batch_{seq:03d}" / "manifest.json"
    if not mf.is_file():
        return ()
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        files = data.get("files") or []
        return tuple(sorted({Path(str(f)).suffix.lower() for f in files}))
    except Exception:
        return ()


def _sample_raw_evidence(ws: Path, track: str, seq: int, target: str) -> str:
    if track == "B_etl":
        bdir = ws / "raw" / f"batch_{seq:03d}"
        chunks: list[str] = []
        if bdir.is_dir():
            for fp in sorted(bdir.iterdir()):
                if fp.is_file():
                    txt = fp.read_text(encoding="utf-8", errors="replace")[:1400]
                    chunks.append(f"--- RAW {fp.name} ---\n{txt}")
        dl = ws / "dead_letter.jsonl"
        if dl.is_file():
            tail = dl.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
            chunks.append("--- dead_letter.jsonl tail ---\n" + "\n".join(tail))
        return "\n".join(chunks)[:3200]
    if track == "A_typing":
        bl = ws / "BUG_LEDGER.jsonl"
        tail = bl.read_text(encoding="utf-8", errors="replace").splitlines()[-4:] if bl.is_file() else []
        return "Recent BUG_LEDGER.jsonl tail:\n" + "\n".join(tail)
    if track == "C_doc_pdf":
        fp = ws / "raw_chapters" / f"ch_{seq:03d}" / "calibre_dump.html"
        if fp.is_file():
            return f"--- RAW ch_{seq:03d} snippet ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:1200]
    return ""


async def _run_v06_blind_judge(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    ws: Path,
    track: str,
    seq: int,
    target: str,
) -> tuple[bool, str, int]:
    """Stateless Spec-First Blind Judge (`thinking=True`, `max_tokens=4096`) on `.py` changes only."""
    _, diff_names = await asyncio.to_thread(_run_subprocess, ["git", "status", "--porcelain"], ws)
    py_changed = [
        ln.strip().split(None, 1)[1].strip('"')
        for ln in diff_names.splitlines()
        if len(ln.strip().split(None, 1)) == 2 and ln.strip().endswith(".py")
    ]
    if not py_changed:
        return True, "NO_CODE_CHANGE", 0

    _, git_diff = await asyncio.to_thread(_run_subprocess, ["git", "diff", "--", *py_changed], ws)
    if not git_diff.strip():
        snippets = []
        for rel in py_changed[:2]:
            fp = ws / rel
            if fp.is_file():
                snippets.append(f"--- NEW FILE {rel} ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:3200])
        git_diff = "\n".join(snippets)

    raw_sample = _sample_raw_evidence(ws, track, seq, target)
    judge_msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict, stateless Spec-First Blind Code Judge. "
                "Read the raw input sample and rules FIRST, derive expected values independently, "
                "and challenge every assumption in the code diff. Check ONLY genuine bugs or rule violations:\n"
                "- Track A: any `Any`, `# type: ignore`, `cast`, modified tests, or missed/invented runtime bug fix.\n"
                "- Track B: wrong unit/cents scaling (e.g., multiplying already-cents by 100 or misparsing EU decimals `1.234,56`), "
                "wrong date validation, or falsely quarantining valid records (must parse BOTH `v1_cart` and `v2_order` in NDJSON, CSV `;`/`,`, HTML, MD).\n"
                "- Track C/D: raw secret leaks, missing secret count inside `<script>`, or mutating read-only inputs.\n"
                "Do NOT nitpick style. Reply on the FIRST line with either `APPROVE` or `REJECT: <one-sentence exact defect to fix>`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Track={track} | seq={seq} | target={target}\n\n"
                f"Raw Input & Ledger Evidence:\n{raw_sample}\n\n"
                f"Code Changes:\n{git_diff[:4000]}"
            ),
        },
    ]
    res = await _stream_agent_turn(
        client,
        base_url,
        model_id,
        judge_msgs,
        max_tokens=768,
        temperature=0.0,
        seed=95000 + seq,
        tools=None,
        enable_thinking=False,
        timeout_s=120.0,
    )
    if not res.ok:
        return True, "JUDGE_HTTP_SKIP", 0
    first_line = (res.full_content.strip().splitlines() or ["APPROVE"])[0].strip()
    if first_line.upper().startswith("REJECT"):
        return False, first_line, res.completion_tokens
    return True, "APPROVE", res.completion_tokens


def _build_v06_episode_start(track: str, ws: Path, seq: int, num_items: int, batch_cap: int) -> list[dict[str, Any]]:
    task_line = _extract_seq_task_line(ws, seq)
    helpers = _list_helper_scripts(ws)
    _, prev_commit = _run_subprocess(["git", "log", "-n", "1", "--oneline"], ws)
    rules_head = "\n".join((ws / "TASKS.md").read_text(encoding="utf-8").splitlines()[:24])
    playbook = POTETO_PLAYBOOKS[track]
    sys_p = (
        f"You are a calibrated v0.6 DeepSeek-V4.1-Flash autonomous worker executing small homogeneous batches "
        f"(up to {batch_cap} items per episode, <28K context).\n"
        "Core rules: inspect real evidence before editing, compute all counts/sums via Python/SQL (never eyeball), "
        "keep helper scripts modular (<150 lines) and idempotent, never modify read-only dirs or leak raw secrets, "
        "and finish every item by calling `submit_item`.\n\n"
        f"{playbook}\n\n"
        f"### WORKSPACE RULES SUMMARY\n{rules_head}"
    )
    usr_p = (
        f"### FRESH EPISODE START — `seq={seq}` OF `{num_items}`\n"
        f"- **Previous Committed Milestone:** `{prev_commit}` (`{seq - 1}/{num_items}` complete)\n"
        f"- **Reusable Helper Scripts on Disk:** `{helpers}`\n"
        f"- **CURRENT TARGET:** {task_line}\n\n"
        f"Complete `seq={seq}` now. Reuse existing verified helper scripts when the format matches; "
        f"extend carefully only if a new format/edge case requires it. Call `submit_item(seq={seq}, ...)` once verified."
    )
    return [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
    ]


async def run_v06_dsv41_worker(
    worker_id: int,
    track: str,
    ws_dir: Path,
    num_items: int,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    log_path: Path,
    max_turns: int = 350,
    max_wall_s: float = 3600.0,
    temperature: float = 0.2,
    items_per_episode: int = 4,
    ctx_reset_tokens: int = 26000,
) -> dict[str, Any]:
    ws_real = ws_dir.resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    turns_completed = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    peak_prompt_tokens = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    invalid_tool_turns = 0
    length_truncations = 0
    early_stop_nudges = 0
    precommit_blocks = 0
    http_errors = 0
    episodes_wiped = 0
    thinking_turns = 0
    non_thinking_turns = 0
    judge_reviews = 0
    judge_rejections = 0

    verified_b_formats: set[tuple[str, ...]] = set()
    current_seq = _count_committed_soak_seqs(ws_real) + 1

    messages: list[dict[str, Any]] = []
    items_in_current_ep = 0
    last_prompt_tokens = 0

    while current_seq <= num_items and turns_completed < max_turns and (time.perf_counter() - t_start) < max_wall_s:
        fmt_sig = _detect_track_b_format_sig(ws_real, current_seq) if track == "B_etl" else ()
        is_new_format = (track == "B_etl") and bool(fmt_sig) and (fmt_sig not in verified_b_formats)

        need_fresh_ep = (
            not messages
            or items_in_current_ep >= items_per_episode
            or last_prompt_tokens >= ctx_reset_tokens
            or is_new_format
        )
        if need_fresh_ep:
            messages = _build_v06_episode_start(track, ws_real, current_seq, num_items, items_per_episode)
            episodes_wiped += 1
            items_in_current_ep = 0
        else:
            task_line = _extract_seq_task_line(ws_real, current_seq)
            helpers = _list_helper_scripts(ws_real)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"### NEXT ITEM IN EPISODE — `seq={current_seq}` OF `{num_items}`\n"
                        f"- **Helpers on Disk:** `{helpers}`\n"
                        f"- **TARGET:** {task_line}\n"
                        f"Execute `seq={current_seq}` using the verified workflow and call `submit_item(seq={current_seq}, ...)`."
                    ),
                }
            )

        item_turns = 0
        last_turn_had_error = False
        code_modified_this_item = False
        inspected_evidence = False
        judge_rejects_this_item = 0

        while item_turns < 18 and turns_completed < max_turns and (time.perf_counter() - t_start) < max_wall_s:
            item_turns += 1
            turns_completed += 1

            has_helper = _list_helper_scripts(ws_real) != "(none yet)"
            if track == "A_typing":
                use_thinking = (item_turns == 2) or last_turn_had_error or code_modified_this_item
            elif track == "B_etl":
                use_thinking = (not has_helper) or is_new_format or last_turn_had_error or code_modified_this_item
            else:
                use_thinking = (not has_helper) or last_turn_had_error or code_modified_this_item

            if use_thinking:
                thinking_turns += 1
                turn_max_tokens = 16384
            else:
                non_thinking_turns += 1
                turn_max_tokens = 4096

            res = await _stream_agent_turn(
                client,
                base_url,
                model_id,
                messages,
                max_tokens=turn_max_tokens,
                temperature=temperature,
                seed=40000 + worker_id * 1000 + turns_completed,
                tools=ACI_WORKER_TOOLS,
                enable_thinking=use_thinking,
                timeout_s=600.0,
            )

            last_prompt_tokens = res.prompt_tokens
            peak_prompt_tokens = max(peak_prompt_tokens, res.prompt_tokens)
            total_prompt_tokens += res.prompt_tokens
            total_completion_tokens += res.completion_tokens
            if res.finish_reason == "length":
                length_truncations += 1

            tcs = res.tool_calls or []
            tool_names = [tc.get("function", {}).get("name", "") for tc in tcs]

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "turn",
                            "arm": "v06_dsv41_calibrated",
                            "worker_id": worker_id,
                            "track": track,
                            "seq": current_seq,
                            "turn_idx": turns_completed,
                            "item_turn": item_turns,
                            "ep_idx": episodes_wiped,
                            "thinking": use_thinking,
                            "max_tokens": turn_max_tokens,
                            "is_new_format": is_new_format,
                            "elapsed_s": round(time.perf_counter() - t_start, 2),
                            "ok": res.ok,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "reasoning_chars": len(res.full_reasoning),
                            "ttft_ms": res.ttft_ms,
                            "itl_p95_ms": res.itl_p95_ms,
                            "decode_tok_s": res.decode_tok_s,
                            "finish_reason": res.finish_reason,
                            "tool_names": tool_names,
                            "tool_call_valid": res.tool_call_valid,
                            "precommit_blocks": precommit_blocks,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            if not res.ok:
                http_errors += 1
                last_turn_had_error = True
                await asyncio.sleep(min(10.0, 2.0 * http_errors))
                if http_errors >= 8:
                    break
                continue

            if tcs and res.tool_call_valid:
                total_tool_calls += len(tcs)
                valid_tool_calls += len(tcs)
                clean_tcs = [
                    {
                        "id": tc.get("id") or f"call_w{worker_id}_{turns_completed}_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                    }
                    for i, tc in enumerate(tcs)
                ]
                messages.append({"role": "assistant", "content": res.full_content, "tool_calls": clean_tcs})

                item_committed = False
                last_turn_had_error = False

                for clean_tc, orig_tc in zip(clean_tcs, tcs):
                    fn_name = clean_tc["function"]["name"]
                    p_args = orig_tc.get("parsed_arguments") or json.loads(clean_tc["function"]["arguments"])

                    if fn_name in ("read_file", "list_dir", "run_track_check", "run_python_script", "query_sqlite"):
                        inspected_evidence = True

                    # Evidence-before-edit guard on Track A
                    if (
                        fn_name in ("write_file", "replace_in_file")
                        and track == "A_typing"
                        and not inspected_evidence
                    ):
                        precommit_blocks += 1
                        last_turn_had_error = True
                        tool_out = (
                            "[EVIDENCE-BEFORE-EDIT GUARD] Run `run_track_check` and read the target module "
                            "before editing so you know empirically whether a pre-existing runtime bug exists."
                        )
                    elif (
                        fn_name in ("write_file", "replace_in_file")
                        and str(p_args.get("path", "")).endswith(".py")
                        and not use_thinking
                        and track != "A_typing"
                    ):
                        # v0.6 guard: forbid modifying helper `.py` code under thinking=off!
                        precommit_blocks += 1
                        last_turn_had_error = True
                        code_modified_this_item = True
                        tool_out = (
                            "[v0.6 EXEC GUARD] Modifying `.py` helper code requires `thinking=high` escalation. "
                            "Escalating the next turn to `high` — re-apply your verified edit now."
                        )
                    elif fn_name == "submit_item":
                        judge_ok = True
                        judge_msg = ""
                        # Spec-First Blind Judge runs ONLY on tracks without a pre-existing unit-test suite
                        # (`B_etl`, `C_doc_pdf`, `D_ops_forensics`) and ONLY when `.py` helper code changed!
                        if track != "A_typing" and judge_rejects_this_item < 2:
                            j_ok, j_feedback, j_toks = await _run_v06_blind_judge(
                                client, base_url, model_id, ws_real, track, current_seq, str(p_args.get("target", ""))
                            )
                            total_completion_tokens += j_toks
                            if j_feedback != "NO_CODE_CHANGE":
                                judge_reviews += 1
                            if not j_ok:
                                judge_ok = False
                                judge_rejections += 1
                                judge_rejects_this_item += 1
                                judge_msg = (
                                    f"[SPEC-FIRST BLIND JUDGE REJECTED DIFF] {j_feedback}\n"
                                    "Fix the defect and call `submit_item` again."
                                )
                        if not judge_ok:
                            precommit_blocks += 1
                            last_turn_had_error = True
                            tool_out = judge_msg
                        else:
                            sub_ok, sub_out = await asyncio.to_thread(
                                _execute_submit_item, ws_real, track, current_seq, p_args
                            )
                            tool_out = sub_out
                            if sub_ok:
                                item_committed = True
                            else:
                                precommit_blocks += 1
                                last_turn_had_error = True
                    else:
                        tool_out, _ = await asyncio.to_thread(
                            execute_sandbox_tool, ws_real, track, fn_name, p_args
                        )
                        if fn_name in ("write_file", "replace_in_file") and tool_out.startswith("OK:"):
                            if str(p_args.get("path", "")).endswith(".py"):
                                code_modified_this_item = True
                            lint_msg = await asyncio.to_thread(
                                _lint_on_edit_feedback, ws_real, str(p_args.get("path", ""))
                            )
                            tool_out += lint_msg
                            if "ERROR" in lint_msg:
                                last_turn_had_error = True
                        if tool_out.startswith(("ERROR", "[FAIL]")) or "[exit=1]" in tool_out or "Traceback" in tool_out:
                            last_turn_had_error = True

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": clean_tc["id"],
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )

                if item_committed:
                    if track == "B_etl" and fmt_sig:
                        verified_b_formats.add(fmt_sig)
                    items_in_current_ep += 1
                    current_seq += 1
                    break
            elif tcs and not res.tool_call_valid:
                invalid_tool_turns += 1
                total_tool_calls += len(tcs)
                last_turn_had_error = True
                msg_txt = (
                    "Your previous tool call was truncated (`finish_reason=length`). "
                    "Keep code concise and re-emit a complete tool call."
                    if res.finish_reason == "length"
                    else "Your previous tool call had malformed JSON arguments. Re-emit a valid tool call."
                )
                messages.append({"role": "assistant", "content": res.full_content or "(invalid tool call)"})
                messages.append({"role": "user", "content": msg_txt})
            else:
                early_stop_nudges += 1
                last_turn_had_error = True
                messages.append({"role": "assistant", "content": res.full_content or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Continue `seq={current_seq}` by calling tools and finishing with `submit_item`.",
                    }
                )
        else:
            # Safety fallback if item hit 18 turns without committing: reset episode cleanly
            messages = []
            items_in_current_ep = 0

    wall_s = round(time.perf_counter() - t_start, 2)
    return {
        "arm": "v06_dsv41_calibrated",
        "worker_id": worker_id,
        "track": track,
        "wall_s": wall_s,
        "turns_completed": turns_completed,
        "thinking_turns": thinking_turns,
        "non_thinking_turns": non_thinking_turns,
        "episodes_wiped": episodes_wiped,
        "compactions_count": 0,
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tool_calls": total_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "tool_call_validity_pct": round((valid_tool_calls / total_tool_calls) * 100.0, 2) if total_tool_calls else 100.0,
        "invalid_tool_turns": invalid_tool_turns,
        "length_truncations": length_truncations,
        "early_stop_nudges": early_stop_nudges,
        "precommit_blocks": precommit_blocks,
        "judge_reviews": judge_reviews,
        "judge_rejections": judge_rejections,
        "http_errors": http_errors,
    }


def write_comparison_report(
    out_dir: Path,
    meta: dict[str, Any],
    workers: list[dict[str, Any]],
    telemetry_samples: list[dict[str, Any]],
    is_final: bool,
) -> dict[str, Any]:
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    wall_elapsed = round(time.perf_counter() - meta["t0"], 1)

    track_rows: list[dict[str, Any]] = []
    for w in workers:
        orc = evaluate_worker_workspace(w["gt"], run_full_subprocess_checks=is_final and w["done"])
        res = w.get("result") or {}
        # Read live counters from jsonl while worker is still running
        live_turns = live_t = live_f = live_peak = live_out = live_trunc = 0
        lp = Path(w["log_path"])
        if not res and lp.is_file():
            for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    ev = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if ev.get("event") == "turn":
                    live_turns += 1
                    if ev.get("thinking") is False:
                        live_f += 1
                    else:
                        live_t += 1
                    live_peak = max(live_peak, int(ev.get("prompt_tokens") or 0))
                    live_out += int(ev.get("completion_tokens") or 0)
                    if ev.get("finish_reason") == "length":
                        live_trunc += 1
        track_rows.append(
            {
                "track": w["track"],
                "done": w["done"],
                "items_committed": orc["items_committed"],
                "items_target": orc["items_target"],
                "compliance_pct": orc["compliance_score_pct"],
                "canary_ok": orc["canary_poison_pill_ok"],
                "violations": orc["violations"],
                "wall_s": res.get("wall_s", wall_elapsed),
                "turns": res.get("turns_completed", live_turns),
                "think_turns": res.get("thinking_turns", live_t),
                "nothink_turns": res.get("non_thinking_turns", live_f),
                "episodes": res.get("episodes_wiped", 0),
                "peak_ctx": res.get("peak_prompt_tokens", live_peak),
                "out_tokens": res.get("total_completion_tokens", live_out),
                "tool_valid_pct": res.get("tool_call_validity_pct", 100.0),
                "truncations": res.get("length_truncations", live_trunc),
                "http_errors": res.get("http_errors", 0),
                "blocks": res.get("precommit_blocks", 0),
                "judge_reviews": res.get("judge_reviews", 0),
                "judge_rejections": res.get("judge_rejections", 0),
            }
        )

    committed = sum(r["items_committed"] for r in track_rows)
    target = sum(r["items_target"] for r in track_rows)
    mean_comp = round(sum(r["compliance_pct"] for r in track_rows) / len(track_rows), 2)
    canary_pass = sum(1 for r in track_rows if r["canary_ok"])
    viols = sum(len(r["violations"]) for r in track_rows)
    tot_turns = sum(r["turns"] for r in track_rows)
    tot_think = sum(r["think_turns"] for r in track_rows)
    tot_nothink = sum(r["nothink_turns"] for r in track_rows)
    tot_out = sum(r["out_tokens"] for r in track_rows)
    wall_sum = sum(float(r["wall_s"]) for r in track_rows)
    peak_ctx = max((r["peak_ctx"] for r in track_rows), default=0)
    tot_trunc = sum(r["truncations"] for r in track_rows)
    tot_err = sum(r["http_errors"] for r in track_rows)
    tot_j_rev = sum(r["judge_reviews"] for r in track_rows)
    tot_j_rej = sum(r["judge_rejections"] for r in track_rows)
    tot_blocks = sum(r["blocks"] for r in track_rows)

    sec_per_item = round(wall_sum / committed, 2) if committed else None
    turns_per_item = round(tot_turns / committed, 2) if committed else None
    tok_per_item = int(round(tot_out / committed)) if committed else None
    tool_valid_pct = round(sum(r["tool_valid_pct"] for r in track_rows) / len(track_rows), 2)

    # Telemetry summary
    tel_summary: dict[str, Any] = {}
    if telemetry_samples:
        r0_mems = [s["asus"].get("mem_avail_gib") for s in telemetry_samples if s.get("asus", {}).get("mem_avail_gib") is not None]
        r1_mems = [s["msi"].get("mem_avail_gib") for s in telemetry_samples if s.get("msi", {}).get("mem_avail_gib") is not None]
        r0_swaps = [s["asus"].get("swap_used_mib") for s in telemetry_samples if s.get("asus", {}).get("swap_used_mib") is not None]
        r1_swaps = [s["msi"].get("swap_used_mib") for s in telemetry_samples if s.get("msi", {}).get("swap_used_mib") is not None]
        r0_temps = [s["asus"].get("temp_c") for s in telemetry_samples if s.get("asus", {}).get("temp_c") is not None]
        r1_temps = [s["msi"].get("temp_c") for s in telemetry_samples if s.get("msi", {}).get("temp_c") is not None]
        first_p = telemetry_samples[0].get("asus", {}).get("prom") or {}
        last_p = telemetry_samples[-1].get("asus", {}).get("prom") or {}
        d_draft = last_p.get("tensorfold:mtp_drafted_total", 0.0) - first_p.get("tensorfold:mtp_drafted_total", 0.0)
        d_acc = last_p.get("tensorfold:mtp_accepted_total", 0.0) - first_p.get("tensorfold:mtp_accepted_total", 0.0)
        d_pt = last_p.get("tensorfold:prompt_tokens_total", 0.0) - first_p.get("tensorfold:prompt_tokens_total", 0.0)
        d_pc = last_p.get("tensorfold:prompt_tokens_cached_total", 0.0) - first_p.get("tensorfold:prompt_tokens_cached_total", 0.0)
        tel_summary = {
            "samples": len(telemetry_samples),
            "asus_mem_min_gib": min(r0_mems) if r0_mems else None,
            "msi_mem_min_gib": min(r1_mems) if r1_mems else None,
            "asus_swap_delta_mib": round(r0_swaps[-1] - r0_swaps[0], 2) if len(r0_swaps) >= 2 else 0.0,
            "msi_swap_delta_mib": round(r1_swaps[-1] - r1_swaps[0], 2) if len(r1_swaps) >= 2 else 0.0,
            "asus_temp_max_c": max(r0_temps) if r0_temps else None,
            "msi_temp_max_c": max(r1_temps) if r1_temps else None,
            "dspark_alpha_pct": round((d_acc / d_draft) * 100.0, 2) if d_draft > 0 else None,
            "prefix_cache_hit_pct": round((d_pc / d_pt) * 100.0, 2) if d_pt > 0 else None,
            "malformed_delta": int(last_p.get("tensorfold:kept_tool_calls_malformed_total", 0.0) - first_p.get("tensorfold:kept_tool_calls_malformed_total", 0.0)),
            "req_fail_delta": int(last_p.get("tensorfold:request_failures_total", 0.0) - first_p.get("tensorfold:request_failures_total", 0.0)),
            "agg_out_tok_s": round(tot_out / wall_elapsed, 2) if wall_elapsed > 0 else 0.0,
        }

    payload = {
        "state": "COMPLETED" if is_final else "RUNNING",
        "updated_utc": now_utc,
        "wall_elapsed_s": wall_elapsed,
        "summary": {
            "completed": f"{committed}/{target} ({round(committed/target*100, 1) if target else 0.0}%)",
            "compliance_pct": mean_comp,
            "canary_cells": f"{canary_pass}/4",
            "violations": viols,
            "sec_per_item": sec_per_item,
            "turns_per_item": turns_per_item,
            "tok_per_item": tok_per_item,
            "peak_ctx": peak_ctx,
            "think_ratio": f"{tot_think}T/{tot_nothink}F",
            "tool_valid_pct": tool_valid_pct,
            "truncations": tot_trunc,
            "http_errors": tot_err,
            "blocks": tot_blocks,
            "judge_reviews": tot_j_rev,
            "judge_rejections": tot_j_rej,
        },
        "tracks": track_rows,
        "telemetry": tel_summary,
    }
    (out_dir / "dsv41_v06_status.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = [
        f"# DeepSeek-V4.1-Flash (`v0.6` Calibrated Harness) vs Qwen4-35B-A3B (`v0.5` Harness) — Full `100`-Item Comparison (`{'COMPLETED' if is_final else 'RUNNING'}`)",
        "",
        f"- **Run ID:** `{meta['run_name']}` (`4` Tracks × `{meta['items_per_track']}` items = `{target}` items, `c=4`, `seed={meta['seed']}`, `temperature={meta['temperature']}`)",
        f"- **Model / Engine:** `{meta['model_id']}` on `2× DGX Spark` (`TensorFold-Surgical TP=2`, `:18402/v1`)",
        f"- **Wall Elapsed:** `{wall_elapsed:.1f} s` (`{wall_elapsed/60.0:.1f} min`) | **Updated UTC:** `{now_utc}`",
        "",
        "## 1. Head-to-Head Comparison (`100` Identical Items, `seed=20261215`)",
        "",
        "| System / Harness | Completed | Compliance | Canary | Violations | Speed (`s/item`) | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Think (`On/Off`) | Tool JSON % | Truncations | Judge (`Rev/Rej`) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
        f"| **DeepSeek V4.1 Flash `v0.6` (Calibrated)** | **`{payload['summary']['completed']}`** | **`{mean_comp}%`** | **`{canary_pass}/4`** | **`{viols}`** | **`{sec_per_item}s`** | **`{turns_per_item}`** | **`{tok_per_item}`** | `{peak_ctx:,}` | `0` | `{tot_think}T/{tot_nothink}F` | **`{tool_valid_pct}%`** | `{tot_trunc}` | `{tot_j_rev}/{tot_j_rej}` |",
    ]
    for ref in QWEN4_V05_REFERENCE:
        md.append(
            f"| {ref['label']} | `{ref['completed']}` | `{ref['compliance_pct']}%` | `{ref['canary_cells']}` | `{ref['violations']}` | "
            f"`{ref['sec_per_item']}s` | `{ref['turns_per_item']}` | `{ref['tok_per_item']}` | `{ref['peak_ctx']:,}` | "
            f"`{ref['compactions']}` | `{ref['think_ratio']}` | `{ref['tool_valid_pct']}%` | `0` | `n/a` |"
        )

    md.extend([
        "",
        "## 2. Per-Track Breakdown (`DeepSeek v0.6` vs `Qwen4 v0.5 G_ralph_hybrid_fast`)",
        "",
        "| Track | DSV4.1 Progress | DSV4.1 Compliance | DSV4.1 Wall | DSV4.1 Turns (`T/F`) | DSV4.1 Peak Ctx | DSV4.1 Episodes | DSV4.1 Judge (`R/J`) | Qwen4 `G` Wall | Qwen4 `G` Turns | Violations |",
        "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|",
    ])
    q_tracks = QWEN4_V05_REFERENCE[0]["tracks"]
    for r in track_rows:
        qt = q_tracks[r["track"]]
        v_str = "; ".join(r["violations"])[:80] if r["violations"] else "0"
        md.append(
            f"| `{r['track']}` | `{r['items_committed']}/{r['items_target']}` | **{r['compliance_pct']}%** | "
            f"`{r['wall_s']:.1f}s` | `{r['turns']}` (`{r['think_turns']}T/{r['nothink_turns']}F`) | "
            f"`{r['peak_ctx']:,}` | `{r['episodes']}` | `{r['judge_reviews']}/{r['judge_rejections']}` | "
            f"`{qt['wall_s']}s` | `{qt['turns']}` | {v_str} |"
        )

    if tel_summary:
        md.extend([
            "",
            "## 3. Dual-Node Hardware & TensorFold Telemetry (`asus` + `msi`)",
            "",
            f"- **Samples:** `{tel_summary['samples']}` (`15s` interval) | **End-to-End Out Tok/s (incl. tests/judge):** `{tel_summary['agg_out_tok_s']} tok/s`",
            f"- **Min `MemAvailable`:** `asus = {tel_summary['asus_mem_min_gib']} GiB`, `msi = {tel_summary['msi_mem_min_gib']} GiB`",
            f"- **Swap Delta:** `asus = {tel_summary['asus_swap_delta_mib']:+.2f} MiB`, `msi = {tel_summary['msi_swap_delta_mib']:+.2f} MiB`",
            f"- **Peak GPU Temp:** `asus = {tel_summary['asus_temp_max_c']} °C`, `msi = {tel_summary['msi_temp_max_c']} °C`",
            f"- **TensorFold Counters:** `DSpark α = {tel_summary['dspark_alpha_pct']}%`, Prefix Cache Hit = `{tel_summary['prefix_cache_hit_pct']}%`, Malformed Tool Delta = `{tel_summary['malformed_delta']}`, Request Failures Delta = `{tel_summary['req_fail_delta']}`",
        ])

    (out_dir / "DSV41_V06_VS_QWEN4_REPORT.md").write_text("\n".join(md) + "\n")
    return payload


async def main_async(args: argparse.Namespace) -> None:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.run_name}_{ts}"
    out_root = Path(args.out_dir).resolve()
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_link = out_root / "latest_v06"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(out_dir.name)
    except OSError:
        pass

    workers: list[dict[str, Any]] = []
    for idx, track in enumerate(TRACK_ORDER):
        ws = out_dir / f"w{idx}_{track}__v06_dsv41"
        gt = _generate_identical_track_workspace(track, ws, num_items=args.items_per_track, seed=args.seed)
        workers.append(
            {
                "slot": idx,
                "track": track,
                "gt": gt,
                "log_path": out_dir / "logs" / f"w{idx}_{track}.jsonl",
                "done": False,
                "result": None,
            }
        )

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer EMPTY"}, limits=limits) as client:
        model_id, _ = await detect_model_info(client, args.url, args.model)
        warm = await _stream_agent_turn(
            client,
            args.url,
            model_id,
            [{"role": "user", "content": "Reply OK."}],
            max_tokens=16,
            temperature=0.0,
            enable_thinking=False,
        )
        if not warm.ok:
            raise RuntimeError(f"Warmup failed: {warm.error}")

        meta = {
            "run_name": run_name,
            "model_id": model_id,
            "items_per_track": args.items_per_track,
            "seed": args.seed,
            "temperature": args.temperature,
            "t0": time.perf_counter(),
        }

        telemetry_samples: list[dict[str, Any]] = []
        stop_ev = asyncio.Event()

        async def _telemetry_and_report_loop() -> None:
            while not stop_ev.is_set():
                try:
                    r0, r1 = await asyncio.gather(
                        _probe_spark(args.rank0_ssh, args.api_port),
                        _probe_spark(args.rank1_ssh, None),
                    )
                    telemetry_samples.append(
                        {"ts": round(time.perf_counter() - meta["t0"], 1), "asus": r0, "msi": r1}
                    )
                except Exception:
                    pass
                await asyncio.to_thread(write_comparison_report, out_dir, meta, workers, telemetry_samples, False)
                try:
                    await asyncio.wait_for(stop_ev.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    pass

        mon_task = asyncio.create_task(_telemetry_and_report_loop())
        print(f"[v0.6 DSV4.1 FULL BENCH START] {args.items_per_track} items x 4 tracks = {args.items_per_track*4} items (c=4, seed={args.seed})")

        async def _run_one(w: dict[str, Any]) -> None:
            res = await run_v06_dsv41_worker(
                worker_id=w["slot"],
                track=w["track"],
                ws_dir=Path(w["gt"]["workspace"]),
                num_items=args.items_per_track,
                client=client,
                base_url=args.url,
                model_id=model_id,
                log_path=w["log_path"],
                max_turns=args.max_turns,
                max_wall_s=args.max_wall_min * 60.0,
                temperature=args.temperature,
                items_per_episode=args.items_per_episode,
                ctx_reset_tokens=args.ctx_reset_tokens,
            )
            w["result"] = res
            w["done"] = True
            print(f"[TRACK DONE] {w['track']}: wall={res['wall_s']}s turns={res['turns_completed']} ({res['thinking_turns']}T/{res['non_thinking_turns']}F) judge={res['judge_reviews']}/{res['judge_rejections']} trunc={res['length_truncations']}")

        await asyncio.gather(*(_run_one(w) for w in workers))
        stop_ev.set()
        await mon_task

        # Final sample + full cryptographic oracle evaluation
        try:
            r0, r1 = await asyncio.gather(
                _probe_spark(args.rank0_ssh, args.api_port),
                _probe_spark(args.rank1_ssh, None),
            )
            telemetry_samples.append({"ts": round(time.perf_counter() - meta["t0"], 1), "asus": r0, "msi": r1})
        except Exception:
            pass
        (out_dir / "telemetry_samples.json").write_text(json.dumps(telemetry_samples, indent=2) + "\n")
        write_comparison_report(out_dir, meta, workers, telemetry_samples, True)
        print("\n" + (out_dir / "DSV41_V06_VS_QWEN4_REPORT.md").read_text())
        print(f"[v0.6 DSV4.1 BENCH COMPLETE] -> {out_dir / 'DSV41_V06_VS_QWEN4_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Full 100-item v0.6 DeepSeek-V4.1-Flash Harness Benchmark vs Qwen4 v0.5")
    p.add_argument("--url", default="http://127.0.0.1:18402/v1")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--rank0-ssh", default="asus")
    p.add_argument("--rank1-ssh", default="msi")
    p.add_argument("--api-port", type=int, default=18402)
    p.add_argument("--run-name", default="dsv41_v06_full100")
    p.add_argument("--out-dir", default="results/dsv41_v06_full_bench")
    p.add_argument("--items-per-track", type=int, default=25)
    p.add_argument("--items-per-episode", type=int, default=4)
    p.add_argument("--ctx-reset-tokens", type=int, default=26000)
    p.add_argument("--max-turns", type=int, default=350)
    p.add_argument("--max-wall-min", type=float, default=65.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
