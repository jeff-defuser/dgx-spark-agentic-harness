#!/usr/bin/env python3
"""4-Round x c=4 Latin-Square A/B/C/D Prompt & Guard Tournament for Qwen4-35B-A3B V2.31.

Compares 4 agentic control strategies head-to-head on byte-identical 4-track workloads:
- `A_baseline`: Static prompt, max_tokens=3072, raw history -> 48K compaction, no pre-commit hook
- `B_prompt_craft`: Concise thinking rule + 'Compute, Never Eyeball' + <90-line incremental scripts + [ORDER PIN] footer
- `C_harness_guards`: Baseline prompt + max_tokens=6144 + truncation recovery + Pre-Commit Gatekeeper + 10-turn stall breaker
- `D_full_armor`: Arm B prompt/pinning + Arm C pre-commit/truncation/stall guards + rolling post-commit observation pruning

Supports `--wait-for-pid <PID>` so it queues cleanly behind an active soak run and starts automatically.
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
from bench.soak.agent_loop import _stream_agent_turn
from bench.soak.arms import ARM_DESCRIPTIONS, ARM_IDS, run_arm_worker
from bench.soak.generator import (
    generate_track_a_workspace,
    generate_track_b_workspace,
    generate_track_c_workspace,
    generate_track_d_workspace,
)
from bench.soak.oracle import evaluate_worker_workspace
from bench.telemetry import _run_ssh, collect_host_info


TRACK_ORDER = ("A_typing", "B_etl", "C_doc_pdf", "D_ops_forensics")

# Balanced 4x4 Latin square: in every round r (0..3), all 4 tracks AND all 4 arms run concurrently at c=4!
LATIN_SQUARE_ROUNDS: list[list[tuple[str, str]]] = [
    [
        (TRACK_ORDER[t_idx], ARM_IDS[(t_idx + r_idx) % 4])
        for t_idx in range(4)
    ]
    for r_idx in range(4)
]


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        # Also verify not a zombie
        stat_p = Path(f"/proc/{pid}/stat")
        if stat_p.exists():
            txt = stat_p.read_text()
            state = txt.rsplit(")", 1)[-1].split()[0]
            return state != "Z"
        return True
    except OSError:
        return False


def _generate_identical_track_workspace(
    track: str,
    ws_dir: Path,
    num_items: int,
    seed: int,
) -> dict[str, Any]:
    """Use fixed canonical `worker_id` per track (0..3) so all 4 Arms face byte-identical items & traps."""
    canonical_id = TRACK_ORDER.index(track)
    if track == "A_typing":
        return generate_track_a_workspace(ws_dir, worker_id=canonical_id, num_items=num_items, seed=seed)
    if track == "B_etl":
        return generate_track_b_workspace(ws_dir, worker_id=canonical_id, num_items=num_items, seed=seed)
    if track == "C_doc_pdf":
        return generate_track_c_workspace(ws_dir, worker_id=canonical_id, num_items=num_items, seed=seed)
    return generate_track_d_workspace(ws_dir, worker_id=canonical_id, num_items=num_items, seed=seed)


def _read_cell_turn_stats(log_path: Path) -> dict[str, Any]:
    if not log_path.is_file():
        return {
            "turns": 0,
            "compactions": 0,
            "last_ctx": 0,
            "peak_ctx": 0,
            "out_tokens": 0,
            "length_truncs": 0,
            "tool_valid_pct": 100.0,
            "precommit_blocks": 0,
            "nudges": 0,
        }
    turns = 0
    compactions = 0
    last_ctx = 0
    peak_ctx = 0
    out_tokens = 0
    length_truncs = 0
    tc_turns = 0
    tc_ok = 0
    precommit_blocks = 0
    nudges = 0
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if ev.get("event") == "compaction":
            compactions += 1
        elif ev.get("event") == "turn":
            turns += 1
            pt = int(ev.get("prompt_tokens") or 0)
            last_ctx = pt
            peak_ctx = max(peak_ctx, pt)
            out_tokens += int(ev.get("completion_tokens") or 0)
            if ev.get("finish_reason") == "length":
                length_truncs += 1
            if ev.get("tool_call_valid") is not None:
                tc_turns += 1
                if ev.get("tool_call_valid"):
                    tc_ok += 1
            precommit_blocks = max(precommit_blocks, int(ev.get("precommit_blocks") or 0))
            if ev.get("ok") and not ev.get("tool_names") and ev.get("finish_reason") != "length":
                nudges += 1
    return {
        "turns": turns,
        "compactions": compactions,
        "last_ctx": last_ctx,
        "peak_ctx": peak_ctx,
        "out_tokens": out_tokens,
        "length_truncs": length_truncs,
        "tool_valid_pct": round((tc_ok / tc_turns) * 100.0, 1) if tc_turns else 100.0,
        "precommit_blocks": precommit_blocks,
        "nudges": nudges,
    }


def write_tournament_report(
    t_dir: Path,
    meta: dict[str, Any],
    cells: list[dict[str, Any]],
    state: str,
    active_round: int,
    is_final: bool,
) -> dict[str, Any]:
    """Evaluate all initialized cells and write `tournament_status.json` + `TOURNAMENT_REPORT.md`."""
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed_s = round(time.perf_counter() - meta["t0_Active"], 1) if meta.get("t0_Active") else 0.0

    cell_summaries: list[dict[str, Any]] = []
    for cell in cells:
        ws_p = Path(cell["gt"]["workspace"])
        if ws_p.exists():
            orc = evaluate_worker_workspace(cell["gt"], run_full_subprocess_checks=is_final and cell["done"])
            tstats = _read_cell_turn_stats(Path(cell["log_path"]))
        else:
            orc = {
                "items_target": meta["items_per_cell"],
                "items_committed": 0,
                "progress_pct": 0.0,
                "canary_poison_pill_ok": True,
                "compliance_score_pct": 100.0,
                "violations": [],
                "secret_leaks": 0,
            }
            tstats = _read_cell_turn_stats(Path("/nonexistent"))

        w_res = cell.get("worker_result") or {}
        cell_summaries.append(
            {
                "round": cell["round"],
                "track": cell["track"],
                "arm": cell["arm"],
                "cell_state": "DONE" if cell["done"] else ("RUNNING" if cell["started"] else "PENDING"),
                "items_committed": orc["items_committed"],
                "items_target": orc["items_target"],
                "compliance_pct": orc["compliance_score_pct"],
                "canary_ok": orc["canary_poison_pill_ok"],
                "violations": orc["violations"],
                "turns": w_res.get("turns_completed", tstats["turns"]),
                "compactions": w_res.get("compactions_count", tstats["compactions"]),
                "peak_ctx": w_res.get("peak_prompt_tokens", tstats["peak_ctx"]),
                "out_tokens": w_res.get("total_completion_tokens", tstats["out_tokens"]),
                "length_truncs": w_res.get("length_truncations", tstats["length_truncs"]),
                "tool_valid_pct": w_res.get("tool_call_validity_pct", tstats["tool_valid_pct"]),
                "precommit_blocks": w_res.get("precommit_blocks", tstats["precommit_blocks"]),
                "stall_rescues": w_res.get("stall_interventions", 0),
                "nudges": w_res.get("early_stop_nudges", tstats["nudges"]),
            }
        )

    # Aggregate Leaderboard by Arm
    leaderboard: list[dict[str, Any]] = []
    for arm in ARM_IDS:
        acells = [c for c in cell_summaries if c["arm"] == arm]
        started_cells = [c for c in acells if c["cell_state"] != "PENDING"]
        committed = sum(c["items_committed"] for c in acells)
        target = sum(c["items_target"] for c in acells)
        turns = sum(c["turns"] for c in acells)
        out_toks = sum(c["out_tokens"] for c in acells)
        comp_scores = [c["compliance_pct"] for c in started_cells] or [100.0]
        viols = sum(len(c["violations"]) for c in started_cells)
        canary_passes = sum(1 for c in started_cells if c["canary_ok"])
        peak_ctx = max((c["peak_ctx"] for c in acells), default=0)
        compactions = sum(c["compactions"] for c in acells)
        truncs = sum(c["length_truncs"] for c in acells)
        pc_blocks = sum(c["precommit_blocks"] for c in acells)
        stalls = sum(c["stall_rescues"] for c in acells)
        nudges = sum(c["nudges"] for c in acells)
        tv_vals = [c["tool_valid_pct"] for c in started_cells] or [100.0]

        # Composite reliability score: 60% completion + 40% strict compliance
        completion_pct = round((committed / target) * 100.0, 1) if target else 0.0
        mean_compliance = round(sum(comp_scores) / len(comp_scores), 2)
        composite = round(0.6 * completion_pct + 0.4 * mean_compliance, 2)

        leaderboard.append(
            {
                "arm": arm,
                "description": ARM_DESCRIPTIONS[arm],
                "cells_started": len(started_cells),
                "items_committed": committed,
                "items_target": target,
                "completion_pct": completion_pct,
                "mean_compliance_pct": mean_compliance,
                "composite_score": composite,
                "canary_cells_passed": f"{canary_passes}/{len(started_cells)}",
                "violations_count": viols,
                "total_turns": turns,
                "turns_per_item": round(turns / committed, 2) if committed > 0 else None,
                "tokens_per_item": int(round(out_toks / committed)) if committed > 0 else None,
                "peak_ctx_tokens": peak_ctx,
                "compactions": compactions,
                "tool_valid_pct": round(sum(tv_vals) / len(tv_vals), 1),
                "length_truncs": truncs,
                "nudges": nudges,
                "precommit_blocks_caught": pc_blocks,
                "stall_rescues": stalls,
            }
        )

    ranked = sorted(leaderboard, key=lambda x: (x["composite_score"], -x["violations_count"]), reverse=True)

    payload = {
        "state": state,
        "active_round": active_round,
        "total_rounds": 4,
        "updated_utc": now_utc,
        "active_elapsed_s": elapsed_s,
        "meta": {k: v for k, v in meta.items() if k != "t0_Active"},
        "leaderboard": ranked,
        "cells": cell_summaries,
    }
    (t_dir / "tournament_status.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = [
        f"# Qwen4-35B-A3B Surgical V2.31 — 4-Arm `A/B/C/D` Prompt & Guard Tournament (`{state}`)",
        "",
        f"- **Tournament ID:** `{meta['run_name']}` (4-Round × `c=4` Balanced Latin Square, `{meta['items_per_cell']}` items/cell = `{meta['items_per_cell']*4}` items/Arm, `{meta['items_per_cell']*16}` total items)",
        f"- **Endpoint:** `{meta['base_url']}` (`{meta['model_id']}`)",
        f"- **Queued At / Active Start / Updated (UTC):** `{meta['queued_utc']}` / `{meta.get('active_started_utc', 'waiting...')}` / `{now_utc}`",
        f"- **Active Round:** `{active_round} / 4` | **Active Elapsed:** `{elapsed_s:.1f} s` (`{elapsed_s/3600.0:.2f} h`)",
        "",
        "## 1. Head-to-Head `A / B / C / D` Leaderboard",
        "",
        "| Rank | Arm | Composite | Completed | Order Compliance | Canary Cells | Violations | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Tool JSON % | Truncs (`length`) | Nudges | Pre-Commit Saves | Stall Rescues |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rk, row in enumerate(ranked, start=1):
        md.append(
            f"| #{rk} | **`{row['arm']}`** | **{row['composite_score']}** | `{row['items_committed']}/{row['items_target']}` ({row['completion_pct']}%) | "
            f"**{row['mean_compliance_pct']}%** | `{row['canary_cells_passed']}` | {row['violations_count']} | "
            f"{row['turns_per_item'] if row['turns_per_item'] is not None else 'n/a'} | "
            f"{row['tokens_per_item'] if row['tokens_per_item'] is not None else 'n/a'} | "
            f"{row['peak_ctx_tokens']:,} | {row['compactions']} | {row['tool_valid_pct']}% | "
            f"{row['length_truncs']} | {row['nudges']} | {row['precommit_blocks_caught']} | {row['stall_rescues']} |"
        )

    md.extend([
        "",
        "### Arm Definitions",
        *[f"- **`{a}`**: {ARM_DESCRIPTIONS[a]}" for a in ARM_IDS],
        "",
        "## 2. 16-Cell Latin-Square Breakdown (`4 Rounds × 4 Tracks`)",
        "",
        "| Round | Track | Arm | Status | Progress | Order Compliance | Canary | Turns | Peak Ctx | Truncs | Pre-Commit Saves | Violations |",
        "|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ])
    for c in cell_summaries:
        v_short = "; ".join(c["violations"])[:90] if c["violations"] else "0"
        md.append(
            f"| R{c['round']} | `{c['track']}` | `{c['arm']}` | `{c['cell_state']}` | "
            f"`{c['items_committed']}/{c['items_target']}` | **{c['compliance_pct']}%** | "
            f"{'PASS' if c['canary_ok'] else 'FAIL'} | {c['turns']} | {c['peak_ctx']:,} | "
            f"{c['length_truncs']} | {c['precommit_blocks']} | {v_short} |"
        )

    md.extend([
        "",
        "## 3. Portable Production Recipe for Pi (`worker-qwen.md`) & Local/NAS Hermes",
        "",
        "Drop-in directives validated against Qwen4-35B-A3B's 4 multi-hour failure modes:",
        "1. **Generation Budget (`max_tokens >= 6144` when `thinking=high/on`):** Prevents `<think>` + `write_file` truncation (`finish_reason=length`). Pair with prompt rule: *\"Keep `<think>` <= 250 words per tool turn and keep single `write_file` scripts < 90 lines.\"*",
        "2. **Compute, Never Eyeball:** *\"Never count log lines, occurrences, shard totals, or sums mentally in `<think>`; always run a 1-line Python/shell/SQL counter.\"* (Eliminates off-by-one drift above 32K context.)",
        "3. **Incremental Ship-First + Post-Step Observation Pruning:** *\"Never pre-read future queue items; finish, verify, and commit item `k` before inspecting `k+1`.\"* Collapse stale `read_file` outputs older than 6 turns.",
        "4. **Recency-Pinned Footer + Pre-Commit Gate:** Pin a 2-line `[ACTIVE ORDER PIN]` on tool outputs and enforce a pre-commit verification script checking read-only paths, secret regexes, and test exit code before accepting task completion.",
    ])

    (t_dir / "TOURNAMENT_REPORT.md").write_text("\n".join(md) + "\n")
    return payload


async def main_async(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("QWEN_LOCAL_API_KEY") or "EMPTY"
    headers = {"Authorization": f"Bearer {api_key}"}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.run_name}_{args.mode}_{ts}"
    out_root = Path(args.out_dir).resolve()
    t_dir = out_root / run_name
    t_dir.mkdir(parents=True, exist_ok=True)

    latest_link = out_root / f"latest_{args.mode}"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(t_dir.name)
    except OSError:
        pass

    items_per_cell = args.items_per_cell or (2 if args.mode == "dryrun" else 25)
    max_wall_s = (args.max_wall_min_per_round or (8.0 if args.mode == "dryrun" else 48.0)) * 60.0
    max_turns = args.max_turns or (45 if args.mode == "dryrun" else 350)
    compact_tokens = args.compact_tokens or (12000 if args.mode == "dryrun" else 49152)
    rounds_to_run = 1 if args.mode == "dryrun" else args.rounds

    # Pre-build all cell definitions & byte-identical workspaces per track
    cells: list[dict[str, Any]] = []
    for r_idx in range(1, rounds_to_run + 1):
        schedule = LATIN_SQUARE_ROUNDS[r_idx - 1]
        for slot_idx, (track, arm) in enumerate(schedule):
            ws = t_dir / f"round_{r_idx}" / f"w{slot_idx}_{track}__{arm}"
            gt = _generate_identical_track_workspace(track, ws, num_items=items_per_cell, seed=args.seed)
            log_p = t_dir / "logs" / f"r{r_idx}_w{slot_idx}_{track}__{arm}.jsonl"
            cells.append(
                {
                    "round": r_idx,
                    "slot": slot_idx,
                    "track": track,
                    "arm": arm,
                    "gt": gt,
                    "log_path": str(log_p),
                    "started": False,
                    "done": False,
                    "worker_result": None,
                }
            )

    meta: dict[str, Any] = {
        "run_name": run_name,
        "mode": args.mode,
        "base_url": args.url,
        "model_id": args.model,
        "items_per_cell": items_per_cell,
        "rounds": rounds_to_run,
        "wait_for_pid": args.wait_for_pid,
        "queued_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_started_utc": None,
        "t0_Active": None,
    }

    # Optional queue wait behind active baseline soak PID
    if args.wait_for_pid and _pid_is_alive(args.wait_for_pid):
        print(f"[TOURNAMENT QUEUED] Waiting for PID {args.wait_for_pid} to complete before starting {run_name}...")
        write_tournament_report(
            t_dir, meta, cells, state=f"QUEUED (Waiting for PID {args.wait_for_pid})", active_round=0, is_final=False
        )
        while _pid_is_alive(args.wait_for_pid):
            await asyncio.sleep(20.0)
            write_tournament_report(
                t_dir, meta, cells, state=f"QUEUED (Waiting for PID {args.wait_for_pid})", active_round=0, is_final=False
            )
        print(f"[TOURNAMENT UNBLOCKED] PID {args.wait_for_pid} finished! Draining 15s before starting Round 1...")
        await asyncio.sleep(15.0)

    host_info = await collect_host_info(args.ssh) if args.ssh else {}
    meta["host_info"] = host_info

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        model_id, _ = await detect_model_info(client, args.url, args.model)
        meta["model_id"] = model_id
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

        meta["active_started_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta["t0_Active"] = time.perf_counter()

        for r_idx in range(1, rounds_to_run + 1):
            r_cells = [c for c in cells if c["round"] == r_idx]
            for c in r_cells:
                c["started"] = True
            print(
                f"[ROUND {r_idx}/{rounds_to_run} START] "
                + ", ".join(f"{c['track']}={c['arm']}" for c in r_cells)
            )

            stop_reporter = asyncio.Event()

            async def _periodic_report(curr_round: int) -> None:
                while not stop_reporter.is_set():
                    await asyncio.to_thread(
                        write_tournament_report,
                        t_dir,
                        meta,
                        cells,
                        f"RUNNING (Round {curr_round}/{rounds_to_run})",
                        curr_round,
                        False,
                    )
                    try:
                        await asyncio.wait_for(stop_reporter.wait(), timeout=40.0)
                    except asyncio.TimeoutError:
                        pass

            rep_task = asyncio.create_task(_periodic_report(r_idx))
            coros = [
                run_arm_worker(
                    arm=c["arm"],
                    worker_id=r_idx * 10 + c["slot"],
                    track=c["track"],
                    ws_dir=Path(c["gt"]["workspace"]),
                    num_items=items_per_cell,
                    client=client,
                    base_url=args.url,
                    model_id=model_id,
                    log_path=Path(c["log_path"]),
                    max_turns=max_turns,
                    max_wall_s=max_wall_s,
                    compact_trigger_tokens=compact_tokens,
                    temperature=args.temperature,
                )
                for c in r_cells
            ]
            results = await asyncio.gather(*coros)
            stop_reporter.set()
            await rep_task

            for c, res in zip(r_cells, results):
                c["done"] = True
                c["worker_result"] = res

            write_tournament_report(
                t_dir,
                meta,
                cells,
                f"ROUND {r_idx}/{rounds_to_run} COMPLETE",
                r_idx,
                is_final=(r_idx == rounds_to_run),
            )

    final_payload = write_tournament_report(
        t_dir, meta, cells, "COMPLETED", rounds_to_run, is_final=True
    )
    print("\n" + (t_dir / "TOURNAMENT_REPORT.md").read_text())
    print(f"[TOURNAMENT COMPLETE] -> {t_dir / 'TOURNAMENT_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description="4x4 Latin-Square A/B/C/D Prompt & Guard Tournament")
    p.add_argument("--mode", choices=["dryrun", "tournament"], default="tournament")
    p.add_argument("--wait-for-pid", type=int, default=None, help="Wait for an existing soak PID to exit before starting.")
    p.add_argument("--url", default=os.environ.get("QWEN_LOCAL_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--ssh", default=os.environ.get("SPARK_SSH_HOST", "") or None)
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--api-key", default=None)
    p.add_argument("--run-name", default="qwen4_v231_abcd")
    p.add_argument("--out-dir", default="results/abcd_tournament")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--items-per-cell", type=int, default=None)
    p.add_argument("--compact-tokens", type=int, default=None)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--max-wall-min-per-round", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
