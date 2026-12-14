#!/usr/bin/env python3
"""Round-2 4-Round x c=4 Latin-Square Architecture Tournament (E / F / G / H) for Qwen4-35B-A3B V2.31.

Benchmarks 4 harness architectures head-to-head on byte-identical 4-track workloads (`seed=20261215`, matching Round 1):
- `E_champ_guards`: Round-1 Champion (`C_harness_guards` — persistent 48K session + Pre-Commit Gatekeeper + thinking=on)
- `F_ralph_aci`: Ralph Fresh-Context Per Item (0 carryover rot) + Lint-on-Edit + Atomic Idempotent `submit_item` ACI
- `G_ralph_hybrid_fast`: `F_ralph_aci` + Dynamic Hybrid Thinking (`thinking=on` on design/error, `thinking=off` on routine)
- `H_poteto_mode`: Poteto (`pstack`) Mode — Just-in-Time Playbook + Anti-Slop/Data-First + Evidence-Before-Edit + Fresh-Context Blind Judge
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
from bench.soak.arms_round2 import (
    ROUND2_ARM_DESCRIPTIONS,
    ROUND2_ARM_IDS,
    run_round2_arm_worker,
)
from bench.soak.oracle import evaluate_worker_workspace
from bench.telemetry import collect_host_info
from scripts.run_abcd_tournament import TRACK_ORDER, _generate_identical_track_workspace, _read_cell_turn_stats


LATIN_SQUARE_R2: list[list[tuple[str, str]]] = [
    [
        (TRACK_ORDER[t_idx], ROUND2_ARM_IDS[(t_idx + r_idx) % 4])
        for t_idx in range(4)
    ]
    for r_idx in range(4)
]


def _read_r2_live_extras(log_path: Path) -> dict[str, int | float]:
    if not log_path.is_file():
        return {"wall_s": 0.0, "think_turns": 0, "nothink_turns": 0}
    wall_s = 0.0
    think_t = 0
    nothink_t = 0
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if ev.get("event") == "turn":
            wall_s = max(wall_s, float(ev.get("elapsed_s") or 0.0))
            if ev.get("thinking") is False:
                nothink_t += 1
            else:
                think_t += 1
    return {"wall_s": wall_s, "think_turns": think_t, "nothink_turns": nothink_t}


def write_r2_report(
    t_dir: Path,
    meta: dict[str, Any],
    cells: list[dict[str, Any]],
    state: str,
    active_round: int,
    is_final: bool,
) -> dict[str, Any]:
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed_s = round(time.perf_counter() - meta["t0_active"], 1) if meta.get("t0_active") else 0.0

    cell_rows: list[dict[str, Any]] = []
    for cell in cells:
        ws_p = Path(cell["gt"]["workspace"])
        lp = Path(cell["log_path"])
        orc = evaluate_worker_workspace(cell["gt"], run_full_subprocess_checks=is_final and cell["done"])
        tstats = _read_cell_turn_stats(lp)
        extras = _read_r2_live_extras(lp)
        w_res = cell.get("worker_result") or {}

        cell_rows.append(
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
                "wall_s": w_res.get("wall_s", extras["wall_s"]),
                "turns": w_res.get("turns_completed", tstats["turns"]),
                "think_turns": w_res.get("thinking_turns", extras["think_turns"]),
                "nothink_turns": w_res.get("non_thinking_turns", extras["nothink_turns"]),
                "compactions": w_res.get("compactions_count", tstats["compactions"]),
                "episodes_wiped": w_res.get("episodes_wiped", orc["items_committed"]),
                "peak_ctx": w_res.get("peak_prompt_tokens", tstats["peak_ctx"]),
                "out_tokens": w_res.get("total_completion_tokens", tstats["out_tokens"]),
                "tool_valid_pct": w_res.get("tool_call_validity_pct", tstats["tool_valid_pct"]),
                "precommit_blocks": w_res.get("precommit_blocks", tstats["precommit_blocks"]),
                "judge_reviews": w_res.get("judge_reviews", 0),
                "judge_rejections": w_res.get("judge_rejections", 0),
            }
        )

    leaderboard: list[dict[str, Any]] = []
    for arm in ROUND2_ARM_IDS:
        acells = [c for c in cell_rows if c["arm"] == arm]
        started = [c for c in acells if c["cell_state"] != "PENDING"]
        committed = sum(c["items_committed"] for c in acells)
        target = sum(c["items_target"] for c in acells)
        turns = sum(c["turns"] for c in acells)
        think_t = sum(c["think_turns"] for c in acells)
        nothink_t = sum(c["nothink_turns"] for c in acells)
        wall_sum = sum(float(c["wall_s"]) for c in acells)
        out_toks = sum(c["out_tokens"] for c in acells)
        comp_scores = [c["compliance_pct"] for c in started] or [100.0]
        viols = sum(len(c["violations"]) for c in started)
        canary_passes = sum(1 for c in started if c["canary_ok"])
        peak_ctx = max((c["peak_ctx"] for c in acells), default=0)
        compactions = sum(c["compactions"] for c in acells)
        pc_blocks = sum(c["precommit_blocks"] for c in acells)
        j_rev = sum(c["judge_reviews"] for c in acells)
        j_rej = sum(c["judge_rejections"] for c in acells)
        tv_vals = [c["tool_valid_pct"] for c in started] or [100.0]

        completion_pct = round((committed / target) * 100.0, 1) if target else 0.0
        mean_compliance = round(sum(comp_scores) / len(comp_scores), 2)
        sec_per_item = round(wall_sum / committed, 2) if committed > 0 else None
        turns_per_item = round(turns / committed, 2) if committed > 0 else None
        tok_per_item = int(round(out_toks / committed)) if committed > 0 else None
        # Composite: 50% completion + 50% compliance (tie-broken by fewer violations, then faster sec_per_item!)
        composite = round(0.5 * completion_pct + 0.5 * mean_compliance, 2)

        leaderboard.append(
            {
                "arm": arm,
                "description": ROUND2_ARM_DESCRIPTIONS[arm],
                "items_committed": committed,
                "items_target": target,
                "completion_pct": completion_pct,
                "mean_compliance_pct": mean_compliance,
                "composite_score": composite,
                "canary_cells": f"{canary_passes}/{len(started)}",
                "violations_count": viols,
                "sec_per_item": sec_per_item,
                "sum_cell_wall_s": round(wall_sum, 1),
                "turns_per_item": turns_per_item,
                "tokens_per_item": tok_per_item,
                "peak_ctx_tokens": peak_ctx,
                "compactions": compactions,
                "think_ratio": f"{think_t}T/{nothink_t}F",
                "tool_valid_pct": round(sum(tv_vals) / len(tv_vals), 1),
                "gate_or_judge_saves": pc_blocks,
                "judge_reviews_rejects": f"{j_rev}/{j_rej}",
            }
        )

    ranked = sorted(
        leaderboard,
        key=lambda x: (
            x["composite_score"],
            -x["violations_count"],
            -(x["sec_per_item"] or 9999.0),
        ),
        reverse=True,
    )

    payload = {
        "state": state,
        "active_round": active_round,
        "updated_utc": now_utc,
        "active_elapsed_s": elapsed_s,
        "leaderboard": ranked,
        "cells": cell_rows,
    }
    (t_dir / "tournament_r2_status.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = [
        f"# Qwen4-35B-A3B V2.31 — Round-2 Architecture Tournament: `E / F / G / H` (`{state}`)",
        "",
        f"- **Tournament ID:** `{meta['run_name']}` (4-Round × `c=4` Balanced Latin Square, `{meta['items_per_cell']}` items/cell = `{meta['items_per_cell']*4}` items/Arm, `{meta['items_per_cell']*16}` total items, `seed={meta['seed']}`)",
        f"- **Started / Updated (UTC):** `{meta.get('started_utc')}` / `{now_utc}` | **Active Round:** `{active_round} / 4` | **Wall Elapsed:** `{elapsed_s:.1f} s` (`{elapsed_s/60.0:.1f} min`)",
        "",
        "## 1. Head-to-Head `E / F / G / H` Architecture Leaderboard",
        "",
        "| Rank | Arm | Composite | Completed | Order Compliance | Canary Cells | Violations | Speed (`s/item`) | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Think (`On/Off`) | Tool JSON % | Gate/Judge Saves | Judge (`Rev/Rej`) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for rk, r in enumerate(ranked, start=1):
        md.append(
            f"| #{rk} | **`{r['arm']}`** | **{r['composite_score']}** | `{r['items_committed']}/{r['items_target']}` ({r['completion_pct']}%) | "
            f"**{r['mean_compliance_pct']}%** | `{r['canary_cells']}` | {r['violations_count']} | "
            f"**{r['sec_per_item'] if r['sec_per_item'] is not None else 'n/a'}s** | "
            f"{r['turns_per_item'] if r['turns_per_item'] is not None else 'n/a'} | "
            f"{r['tokens_per_item'] if r['tokens_per_item'] is not None else 'n/a'} | "
            f"{r['peak_ctx_tokens']:,} | {r['compactions']} | `{r['think_ratio']}` | "
            f"{r['tool_valid_pct']}% | {r['gate_or_judge_saves']} | `{r['judge_reviews_rejects']}` |"
        )

    md.extend([
        "",
        "### Architecture Definitions",
        *[f"- **`{a}`**: {ROUND2_ARM_DESCRIPTIONS[a]}" for a in ROUND2_ARM_IDS],
        "",
        "## 2. 16-Cell Latin-Square Matrix (`4 Rounds × 4 Tracks`)",
        "",
        "| Round | Track | Arm | Status | Progress | Compliance | Canary | Cell Wall (s) | Turns | Think (`On/Off`) | Peak Ctx | Saves | Violations |",
        "|---:|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|",
    ])
    for c in cell_rows:
        v_short = "; ".join(c["violations"])[:85] if c["violations"] else "0"
        md.append(
            f"| R{c['round']} | `{c['track']}` | `{c['arm']}` | `{c['cell_state']}` | "
            f"`{c['items_committed']}/{c['items_target']}` | **{c['compliance_pct']}%** | "
            f"{'PASS' if c['canary_ok'] else 'FAIL'} | {c['wall_s']:.1f}s | {c['turns']} | "
            f"`{c['think_turns']}/{c['nothink_turns']}` | {c['peak_ctx']:,} | {c['precommit_blocks']} | {v_short} |"
        )

    (t_dir / "TOURNAMENT_R2_REPORT.md").write_text("\n".join(md) + "\n")
    return payload


async def main_async(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("QWEN_LOCAL_API_KEY") or "EMPTY"
    headers = {"Authorization": f"Bearer {api_key}"}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.run_name}_{ts}"
    out_root = Path(args.out_dir).resolve()
    t_dir = out_root / run_name
    t_dir.mkdir(parents=True, exist_ok=True)

    latest_link = out_root / "latest_r2"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(t_dir.name)
    except OSError:
        pass

    cells: list[dict[str, Any]] = []
    for r_idx in range(1, args.rounds + 1):
        for slot_idx, (track, arm) in enumerate(LATIN_SQUARE_R2[r_idx - 1]):
            ws = t_dir / f"round_{r_idx}" / f"w{slot_idx}_{track}__{arm}"
            gt = _generate_identical_track_workspace(track, ws, num_items=args.items_per_cell, seed=args.seed)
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

    host_info = await collect_host_info(args.ssh) if args.ssh else {}
    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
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

        meta: dict[str, Any] = {
            "run_name": run_name,
            "base_url": args.url,
            "model_id": model_id,
            "items_per_cell": args.items_per_cell,
            "seed": args.seed,
            "host_info": host_info,
            "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "t0_active": time.perf_counter(),
        }

        for r_idx in range(1, args.rounds + 1):
            r_cells = [c for c in cells if c["round"] == r_idx]
            for c in r_cells:
                c["started"] = True
            print(f"[R2 ROUND {r_idx}/{args.rounds} START] " + ", ".join(f"{c['track']}={c['arm']}" for c in r_cells))

            stop_rep = asyncio.Event()

            async def _reporter(curr_r: int) -> None:
                while not stop_rep.is_set():
                    await asyncio.to_thread(
                        write_r2_report,
                        t_dir,
                        meta,
                        cells,
                        f"RUNNING (Round {curr_r}/{args.rounds})",
                        curr_r,
                        False,
                    )
                    try:
                        await asyncio.wait_for(stop_rep.wait(), timeout=35.0)
                    except asyncio.TimeoutError:
                        pass

            rep_task = asyncio.create_task(_reporter(r_idx))
            coros = [
                run_round2_arm_worker(
                    arm=c["arm"],
                    worker_id=r_idx * 10 + c["slot"],
                    track=c["track"],
                    ws_dir=Path(c["gt"]["workspace"]),
                    num_items=args.items_per_cell,
                    client=client,
                    base_url=args.url,
                    model_id=model_id,
                    log_path=Path(c["log_path"]),
                    max_turns=args.max_turns,
                    max_wall_s=args.max_wall_min_per_round * 60.0,
                    temperature=args.temperature,
                )
                for c in r_cells
            ]
            results = await asyncio.gather(*coros)
            stop_rep.set()
            await rep_task

            for c, res in zip(r_cells, results):
                c["done"] = True
                c["worker_result"] = res

            write_r2_report(
                t_dir,
                meta,
                cells,
                f"ROUND {r_idx}/{args.rounds} COMPLETE",
                r_idx,
                is_final=(r_idx == args.rounds),
            )

    write_r2_report(t_dir, meta, cells, "COMPLETED", args.rounds, is_final=True)
    print("\n" + (t_dir / "TOURNAMENT_R2_REPORT.md").read_text())
    print(f"[ROUND-2 TOURNAMENT COMPLETE] -> {t_dir / 'TOURNAMENT_R2_REPORT.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Round-2 E/F/G/H Architecture Tournament")
    p.add_argument("--url", default=os.environ.get("QWEN_LOCAL_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--ssh", default=os.environ.get("SPARK_SSH_HOST", "") or None)
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--api-key", default=None)
    p.add_argument("--run-name", default="qwen4_v231_r2_efgh")
    p.add_argument("--out-dir", default="results/abcd_tournament")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--items-per-cell", type=int, default=25)
    p.add_argument("--max-turns", type=int, default=350)
    p.add_argument("--max-wall-min-per-round", type=float, default=45.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
