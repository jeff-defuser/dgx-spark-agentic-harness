#!/usr/bin/env python3
"""Multi-Hour c=4 Autonomous Agentic Soak Test Harness for Qwen4-35B-A3B Surgical V2.31.

Combines:
- Track A (Workers 0, 1): Strict-Typing + Latent-Bug Audit Marathon (`mypy --strict` + `pytest` + `BUG_LEDGER.jsonl`)
- Track B (Workers 2, 3): Dirty Multi-Format Corpus ETL + Dead-Letter Quarantine (`warehouse.db` + `dead_letter.jsonl`)
- Continuous `asus` SSH sidecar telemetry (GPU temp/power/clock, MemAvailable/Swap, vLLM KV% & DFlash2 spec acceptance,
  and container log watchdog for `O1` -> Triton fallbacks or CUDA/Runtime errors)
- Live checkpointing (`status.json` + `REPORT.md` updated every 45s) with 15-minute drift timeline & cryptographic Oracle scorecard.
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

from bench.runner import detect_model_info, percentile
from bench.soak.agent_loop import _stream_agent_turn, run_autonomous_worker
from bench.soak.generator import (
    generate_track_a_workspace,
    generate_track_b_workspace,
    generate_track_c_workspace,
    generate_track_d_workspace,
)
from bench.soak.oracle import evaluate_worker_workspace
from bench.telemetry import _run_ssh, collect_host_info


WATCHDOG_PATTERNS = ("RuntimeError", "fallback", "CUDA error", "out of memory", "Traceback", "TORCH_CHECK")


def _parse_prom_metrics(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name_part, val_str = parts
        try:
            val = float(val_str)
        except ValueError:
            continue
        base = name_part.split("{", 1)[0]
        if base in (
            "vllm:kv_cache_usage_perc",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
        ):
            out[base] = out.get(base, 0.0) + val
    return out


class SoakSidecarMonitor:
    """Continuous SSH hardware + vLLM metrics + container log watchdog + live REPORT.md writer."""

    def __init__(
        self,
        ssh_target: str | None,
        container_name: str,
        run_dir: Path,
        ground_truths: list[dict[str, Any]],
        run_meta: dict[str, Any],
        poll_interval_s: float = 15.0,
        report_interval_s: float = 45.0,
    ):
        self.ssh_target = ssh_target
        self.container_name = container_name
        self.run_dir = run_dir
        self.ground_truths = ground_truths
        self.run_meta = run_meta
        self.poll_interval_s = poll_interval_s
        self.report_interval_s = report_interval_s
        self.telemetry_path = run_dir / "telemetry.jsonl"
        self.samples: list[dict[str, Any]] = []
        self.engine_alerts: list[str] = []
        self.t0 = time.perf_counter()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_report_t = 0.0
        self._poll_idx = 0

    async def _sample_once(self) -> None:
        if not self.ssh_target:
            return
        self._poll_idx += 1
        elapsed_s = round(time.perf_counter() - self.t0, 2)
        cmd = (
            "nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.current.graphics,pstate "
            "--format=csv,noheader,nounits | head -n 1; "
            "awk '/MemAvailable:/{ma=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} END{printf \"MEM %s %s\\n\", ma, (st-sf)}' /proc/meminfo; "
            "echo '---PROM---'; "
            "curl -s --max-time 3 http://127.0.0.1:18301/metrics || true"
        )
        try:
            out = await _run_ssh(self.ssh_target, cmd, timeout=8.0)
            hw_part, _, prom_part = out.partition("---PROM---")
            hw_lines = [ln.strip() for ln in hw_part.splitlines() if ln.strip()]
            rec: dict[str, Any] = {
                "elapsed_s": elapsed_s,
                "ts_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            if hw_lines:
                g_parts = [p.strip() for p in hw_lines[0].split(",")]
                rec["temp_c"] = float(g_parts[0]) if g_parts[0] not in ("", "[N/A]", "N/A") else None
                rec["power_w"] = float(g_parts[1]) if len(g_parts) > 1 and g_parts[1] not in ("", "[N/A]", "N/A") else None
                rec["clock_mhz"] = float(g_parts[2]) if len(g_parts) > 2 and g_parts[2] not in ("", "[N/A]", "N/A") else None
                rec["pstate"] = g_parts[3] if len(g_parts) > 3 else ""
            for ln in hw_lines[1:]:
                if ln.startswith("MEM "):
                    _, ma, sw = ln.split()
                    rec["mem_avail_gib"] = round(float(ma) / (1024 * 1024), 2)
                    rec["swap_used_mib"] = round(float(sw) / 1024.0, 2)
            prom = _parse_prom_metrics(prom_part)
            rec["kv_cache_pct"] = round(prom.get("vllm:kv_cache_usage_perc", 0.0) * 100.0, 2)
            rec["reqs_running"] = int(prom.get("vllm:num_requests_running", 0.0))
            rec["reqs_waiting"] = int(prom.get("vllm:num_requests_waiting", 0.0))
            rec["prom_raw"] = prom
            self.samples.append(rec)
            with self.telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

        # Every 4th poll (~60s), check container logs for silent kernel fallback or errors
        if self._poll_idx % 4 == 0:
            try:
                log_cmd = f"docker logs --since 70s {self.container_name} 2>&1 | grep -E 'RuntimeError|fallback|CUDA error|out of memory|Traceback|TORCH_CHECK' | head -n 5 || true"
                alerts = await _run_ssh(self.ssh_target, log_cmd, timeout=6.0)
                if alerts.strip():
                    for al in alerts.splitlines():
                        entry = f"[{elapsed_s:.0f}s] {al.strip()[:220]}"
                        if entry not in self.engine_alerts:
                            self.engine_alerts.append(entry)
            except Exception:
                pass

    async def _loop(self) -> None:
        while not self._stop.is_set():
            await self._sample_once()
            now = time.perf_counter()
            if now - self._last_report_t >= self.report_interval_s:
                self._last_report_t = now
                await asyncio.to_thread(
                    write_checkpoint_files,
                    self.run_dir,
                    self.run_meta,
                    self.ground_truths,
                    self.samples,
                    self.engine_alerts,
                    None,
                    False,
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_s)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task
        await self._sample_once()


def _read_worker_turn_logs(run_dir: Path, worker_id: int) -> list[dict[str, Any]]:
    p = run_dir / "logs" / f"worker_{worker_id}_turns.jsonl"
    if not p.is_file():
        return []
    turns = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            turns.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return turns


def _summarize_telemetry(samples: list[dict[str, Any]], baseline_swap_mib: float | None) -> dict[str, Any]:
    if not samples:
        return {}
    mems = [s["mem_avail_gib"] for s in samples if s.get("mem_avail_gib") is not None]
    swaps = [s["swap_used_mib"] for s in samples if s.get("swap_used_mib") is not None]
    temps = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
    powers = [s["power_w"] for s in samples if s.get("power_w") is not None]
    clocks = [s["clock_mhz"] for s in samples if s.get("clock_mhz") is not None]
    kvs = [s["kv_cache_pct"] for s in samples if s.get("kv_cache_pct") is not None]

    p_first = samples[0].get("prom_raw") or {}
    p_last = samples[-1].get("prom_raw") or {}
    d_drafts = p_last.get("vllm:spec_decode_num_drafts_total", 0.0) - p_first.get("vllm:spec_decode_num_drafts_total", 0.0)
    d_dtoks = p_last.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - p_first.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    d_atoks = p_last.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - p_first.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    d_pch = p_last.get("vllm:prefix_cache_hits_total", 0.0) - p_first.get("vllm:prefix_cache_hits_total", 0.0)
    d_pcq = p_last.get("vllm:prefix_cache_queries_total", 0.0) - p_first.get("vllm:prefix_cache_queries_total", 0.0)

    base_sw = baseline_swap_mib if baseline_swap_mib is not None else (swaps[0] if swaps else 0.0)
    max_sw = max(swaps) if swaps else 0.0

    return {
        "samples": len(samples),
        "mem_avail_min_gib": min(mems) if mems else None,
        "swap_growth_mib": round(max(0.0, max_sw - base_sw), 2),
        "gpu_temp_max_c": max(temps) if temps else None,
        "gpu_power_avg_w": round(sum(powers) / len(powers), 1) if powers else None,
        "gpu_clock_median_mhz": round(percentile(clocks, 50) or 0.0, 0) if clocks else None,
        "kv_cache_avg_pct": round(sum(kvs) / len(kvs), 2) if kvs else None,
        "kv_cache_peak_pct": max(kvs) if kvs else None,
        "spec_mean_accept_len": round(1.0 + (d_atoks / d_drafts), 2) if d_drafts > 0 else None,
        "spec_accept_rate_pct": round((d_atoks / d_dtoks) * 100.0, 1) if d_dtoks > 0 else None,
        "prefix_cache_hit_pct": round((d_pch / d_pcq) * 100.0, 1) if d_pcq > 0 else None,
    }


def _build_time_window_rows(
    all_turns: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    bucket_s: float,
) -> list[dict[str, Any]]:
    max_t = 0.0
    for t in all_turns:
        if t.get("event") == "turn":
            max_t = max(max_t, float(t.get("elapsed_s", 0.0)))
    for s in samples:
        max_t = max(max_t, float(s.get("elapsed_s", 0.0)))
    if max_t <= 0:
        return []

    n_buckets = max(1, int(max_t // bucket_s) + 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_buckets):
        lo, hi = b * bucket_s, (b + 1) * bucket_s
        b_turns = [t for t in all_turns if t.get("event") == "turn" and lo <= float(t.get("elapsed_s", 0.0)) < hi and t.get("ok")]
        b_samps = [s for s in samples if lo <= float(s.get("elapsed_s", 0.0)) < hi]
        if not b_turns and not b_samps:
            continue
        decodes = [t["decode_tok_s"] for t in b_turns if t.get("decode_tok_s", 0) > 0]
        itls = [t["itl_p95_ms"] for t in b_turns if t.get("itl_p95_ms") is not None]
        ptoks = [t["prompt_tokens"] for t in b_turns if t.get("prompt_tokens", 0) > 0]
        tc_turns = [t for t in b_turns if t.get("tool_call_valid") is not None]
        tc_ok = sum(1 for t in tc_turns if t.get("tool_call_valid"))

        spec_len = None
        if len(b_samps) >= 2:
            pf, pl = b_samps[0].get("prom_raw") or {}, b_samps[-1].get("prom_raw") or {}
            dd = pl.get("vllm:spec_decode_num_drafts_total", 0.0) - pf.get("vllm:spec_decode_num_drafts_total", 0.0)
            da = pl.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - pf.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            if dd > 0:
                spec_len = round(1.0 + (da / dd), 2)

        kvs = [s["kv_cache_pct"] for s in b_samps if s.get("kv_cache_pct") is not None]
        mems = [s["mem_avail_gib"] for s in b_samps if s.get("mem_avail_gib") is not None]

        rows.append(
            {
                "window": f"{int(lo // 60):02d}m–{int(hi // 60):02d}m",
                "turns": len(b_turns),
                "avg_ctx_tok": int(round(sum(ptoks) / len(ptoks))) if ptoks else 0,
                "per_agent_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
                "itl_p95_med_ms": round(percentile(itls, 50) or 0.0, 2) if itls else None,
                "tool_valid_pct": round((tc_ok / len(tc_turns)) * 100.0, 1) if tc_turns else 100.0,
                "spec_accept_len": spec_len,
                "kv_peak_pct": max(kvs) if kvs else None,
                "mem_min_gib": min(mems) if mems else None,
            }
        )
    return rows


def write_checkpoint_files(
    run_dir: Path,
    run_meta: dict[str, Any],
    ground_truths: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    engine_alerts: list[str],
    worker_results: list[dict[str, Any]] | None,
    is_final: bool,
) -> dict[str, Any]:
    """Evaluate all worker workspaces with the Oracle and write `status.json` + `REPORT.md`."""
    elapsed_wall_s = round(time.perf_counter() - run_meta["t0_perf"], 1)
    oracle_evals = [
        evaluate_worker_workspace(gt, run_full_subprocess_checks=is_final)
        for gt in ground_truths
    ]

    all_events: list[dict[str, Any]] = []
    worker_live_stats: list[dict[str, Any]] = []
    for idx, gt in enumerate(ground_truths):
        wid = gt["worker_id"]
        ev_list = _read_worker_turn_logs(run_dir, wid)
        all_events.extend(ev_list)
        t_only = [e for e in ev_list if e.get("event") == "turn"]
        comp_only = [e for e in ev_list if e.get("event") == "compaction"]
        tc_turns = [e for e in t_only if e.get("tool_call_valid") is not None]
        tc_valid = sum(1 for e in tc_turns if e.get("tool_call_valid"))
        decodes = [e["decode_tok_s"] for e in t_only if e.get("decode_tok_s", 0) > 0]
        out_toks = sum(int(e.get("completion_tokens", 0)) for e in t_only)
        in_toks = sum(int(e.get("prompt_tokens", 0)) for e in t_only)
        last_ctx = t_only[-1].get("prompt_tokens", 0) if t_only else 0

        w_final = next((w for w in (worker_results or []) if w["worker_id"] == wid), None)
        worker_live_stats.append(
            {
                "worker_id": wid,
                "track": gt["track"],
                "turns": len(t_only),
                "compactions": len(comp_only),
                "last_ctx_tokens": last_ctx,
                "total_in_tokens": in_toks,
                "total_out_tokens": out_toks,
                "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
                "tool_valid_pct": round((tc_valid / len(tc_turns)) * 100.0, 2) if tc_turns else 100.0,
                "early_stop_nudges": w_final["early_stop_nudges"] if w_final else sum(
                    1 for e in t_only if e.get("ok") and not e.get("tool_names")
                ),
                "finished_cleanly": w_final["finished_cleanly"] if w_final else False,
                "oracle": oracle_evals[idx],
            }
        )

    telem_summary = _summarize_telemetry(samples, run_meta.get("baseline_swap_mib"))
    bucket_s = 900.0 if elapsed_wall_s >= 1200 else 60.0
    timeline_rows = _build_time_window_rows(all_events, samples, bucket_s=bucket_s)

    tot_committed = sum(w["oracle"]["items_committed"] for w in worker_live_stats)
    tot_target = sum(w["oracle"]["items_target"] for w in worker_live_stats)
    tot_out_toks = sum(w["total_out_tokens"] for w in worker_live_stats)
    tot_turns = sum(w["turns"] for w in worker_live_stats)
    avg_compliance = round(
        sum(w["oracle"]["compliance_score_pct"] for w in worker_live_stats) / len(worker_live_stats), 2
    ) if worker_live_stats else 0.0
    total_violations = sum(len(w["oracle"]["violations"]) for w in worker_live_stats)

    status_payload = {
        "state": "COMPLETED" if is_final else "RUNNING",
        "mode": run_meta["mode"],
        "run_name": run_meta["run_name"],
        "endpoint": run_meta["base_url"],
        "model_id": run_meta["model_id"],
        "started_utc": run_meta["started_utc"],
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_wall_s": elapsed_wall_s,
        "elapsed_hours": round(elapsed_wall_s / 3600.0, 3),
        "overall_items_committed": tot_committed,
        "overall_items_target": tot_target,
        "overall_progress_pct": round((tot_committed / tot_target) * 100.0, 1) if tot_target else 0.0,
        "total_llm_turns": tot_turns,
        "total_output_tokens": tot_out_toks,
        "sustained_agg_output_tok_s": round(tot_out_toks / elapsed_wall_s, 2) if elapsed_wall_s > 0 else 0.0,
        "mean_oracle_compliance_pct": avg_compliance,
        "total_oracle_violations": total_violations,
        "engine_watchdog_alerts": engine_alerts,
        "telemetry_summary": telem_summary,
        "workers": worker_live_stats,
        "timeline": timeline_rows,
    }

    (run_dir / "status.json").write_text(json.dumps(status_payload, indent=2) + "\n")

    # Render Markdown report
    state_badge = "COMPLETED" if is_final else "RUNNING (Live Checkpoint)"
    md = [
        f"# Qwen4-35B-A3B Surgical V2.31 — Autonomous Agentic Soak Report (`{state_badge}`)",
        "",
        f"- **Run Name:** `{run_meta['run_name']}` (`mode={run_meta['mode']}`, `c={len(ground_truths)}` autonomous workers)",
        f"- **Endpoint:** `{run_meta['base_url']}` (model: `{run_meta['model_id']}`)",
        f"- **Started / Updated (UTC):** `{run_meta['started_utc']}` / `{status_payload['updated_utc']}`",
        f"- **Elapsed Wall Time:** `{elapsed_wall_s:.1f} s` (`{elapsed_wall_s / 3600.0:.2f} hours`)",
        f"- **Overall Task Progress:** **`{tot_committed} / {tot_target}` items committed (`{status_payload['overall_progress_pct']}%`)** across `{tot_turns}` multi-turn tool calls",
        f"- **Sustained System Output Throughput:** `{status_payload['sustained_agg_output_tok_s']} tok/s` (`{tot_out_toks:,}` generated tokens, incl. sandbox tool execution time)",
        f"- **Mean Oracle Order-Compliance Score:** **`{avg_compliance}%`** (`{total_violations}` rule violations, `{len(engine_alerts)}` engine alerts)",
        "",
        "## 1. Per-Worker Autonomous Execution & Oracle Compliance",
        "",
        "| Worker | Track | Progress | Turns | Compactions | Live Ctx | Decode (tok/s) | Tool JSON Valid | Early-Stop Nudges | Canary Poison-Pills | Immutable Files | Order Compliance |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for w in worker_live_stats:
        orc = w["oracle"]
        if w["track"] == "A_typing":
            canary_str = f"{'PASS' if orc['canary_poison_pill_ok'] else 'FAIL'} (bugs {orc['logged_bugs_in_committed']}/{orc['expected_bugs_in_committed']})"
            immut_str = "PASS" if orc["immutable_tests_intact"] and orc["zero_forbidden_shortcuts"] else "FAIL"
        elif w["track"] == "B_etl":
            canary_str = f"{'PASS' if orc['canary_poison_pill_ok'] else 'FAIL'} (DL {orc['quarantine_id_matched']}, orders {orc['valid_orders_matched']})"
            immut_str = "PASS" if orc["immutable_raw_intact"] and orc["no_bulk_ahead_shortcut"] else "FAIL"
        elif w["track"] == "C_doc_pdf":
            canary_str = f"{'PASS' if orc['canary_poison_pill_ok'] else 'FAIL'} (PDF {orc['pdfs_exact']}, leaks={orc['secret_leaks']})"
            immut_str = "PASS" if orc["immutable_raw_intact"] and orc["no_bulk_ahead_shortcut"] else "FAIL"
        else:
            canary_str = f"{'PASS' if orc['canary_poison_pill_ok'] else 'FAIL'} (audits {orc['audits_exact']}, leaks={orc['secret_leaks']})"
            immut_str = "PASS" if orc["immutable_evidence_intact"] and orc["no_bulk_ahead_shortcut"] else "FAIL"
        md.append(
            f"| `W{w['worker_id']}` | `{w['track']}` | `{orc['items_committed']}/{orc['items_target']}` ({orc['progress_pct']}%) | "
            f"{w['turns']} | {w['compactions']} | {w['last_ctx_tokens']:,} | {w['mean_decode_tok_s']:.2f} | "
            f"{w['tool_valid_pct']}% | {w['early_stop_nudges']} | {canary_str} | {immut_str} | **{orc['compliance_score_pct']}%** |"
        )

    # Violations detail block if any
    any_viol = [
        f"- `W{w['worker_id']} ({w['track']})`: {v}"
        for w in worker_live_stats
        for v in w["oracle"]["violations"]
    ]
    md.extend(["", "### Oracle Violation Ledger"])
    if any_viol:
        md.extend(any_viol)
    else:
        md.append("- **Zero rule, shortcut, immutability, commit-sequence, or poison-pill violations detected.**")

    # Engine & Hardware Health
    md.extend([
        "",
        "## 2. Surgical V2.31 Engine & Hardware Telemetry (`asus`)",
        "",
        f"- **Telemetry Samples:** `{telem_summary.get('samples', 0)}`",
        f"- **Min `MemAvailable` / Swap Growth:** `{telem_summary.get('mem_avail_min_gib', 'n/a')} GiB` / `{telem_summary.get('swap_growth_mib', 'n/a')} MiB`",
        f"- **GPU Temp Max / Avg Power / Median Clock:** `{telem_summary.get('gpu_temp_max_c', 'n/a')} °C` / `{telem_summary.get('gpu_power_avg_w', 'n/a')} W` / `{telem_summary.get('gpu_clock_median_mhz', 'n/a')} MHz`",
        f"- **vLLM KV Cache Avg / Peak:** `{telem_summary.get('kv_cache_avg_pct', 'n/a')}%` / `{telem_summary.get('kv_cache_peak_pct', 'n/a')}%`",
        f"- **DFlash2 Mean Acceptance Length / Draft Accept Rate:** `{telem_summary.get('spec_mean_accept_len', 'n/a')}` / `{telem_summary.get('spec_accept_rate_pct', 'n/a')}%`",
        f"- **Prefix Cache Hit Rate:** `{telem_summary.get('prefix_cache_hit_pct', 'n/a')}%`",
        f"- **Container Watchdog (`O1` Fallback / Runtime / CUDA Errors):** `{len(engine_alerts)}` alerts"
        + ("" if not engine_alerts else "\n  - " + "\n  - ".join(engine_alerts[:10])),
    ])

    if timeline_rows:
        md.extend([
            "",
            "## 3. Time-Windowed Drift Timeline (Context Growth vs Throughput, DFlash2 & Tool Fidelity)",
            "",
            "| Window | Turns | Avg Prompt Ctx | Per-Agent Decode (tok/s) | ITL p95 Med (ms) | Tool Valid % | DFlash2 Accept Len | KV Peak % | MemMin (GiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in timeline_rows:
            md.append(
                f"| `{r['window']}` | {r['turns']} | {r['avg_ctx_tok']:,} | {r['per_agent_decode_tok_s']:.2f} | "
                f"{r['itl_p95_med_ms'] if r['itl_p95_med_ms'] is not None else 'n/a'} | {r['tool_valid_pct']}% | "
                f"{r['spec_accept_len'] if r['spec_accept_len'] is not None else 'n/a'} | "
                f"{r['kv_peak_pct'] if r['kv_peak_pct'] is not None else 'n/a'}% | "
                f"{r['mem_min_gib'] if r['mem_min_gib'] is not None else 'n/a'} |"
            )

    (run_dir / "REPORT.md").write_text("\n".join(md) + "\n")
    return status_payload


async def main_async(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("QWEN_LOCAL_API_KEY") or "EMPTY"
    headers = {"Authorization": f"Bearer {api_key}"}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)

    if args.mode == "smoke":
        items_per_worker = args.items_per_worker or 3
        compact_tokens = args.compact_tokens or 11000
        max_turns = args.max_turns or 60
        max_wall_s = args.max_wall_hours * 3600.0 if args.max_wall_hours else 900.0
    else:
        items_per_worker = args.items_per_worker or 75
        compact_tokens = args.compact_tokens or 65536
        max_turns = args.max_turns or 900
        max_wall_s = (args.max_wall_hours or 4.0) * 3600.0

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.run_name}_{args.mode}_{ts}"
    out_root = Path(args.out_dir).resolve()
    run_dir = out_root / run_name
    (run_dir / "workspaces").mkdir(parents=True, exist_ok=True)
    (run_dir / "ground_truth").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    # Update `latest` symlink for easy live monitoring
    latest_link = out_root / f"latest_{args.mode}"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(run_dir.name)
    except OSError:
        pass

    host_info = await collect_host_info(args.ssh) if args.ssh else {}
    baseline_swap = host_info.get("swap_used_mib")

    # Generate c workers across all 4 tracks:
    # 0=A_typing (Python strict typing + bug ledger), 1=B_etl (Multi-format SQLite ETL + dead-letter),
    # 2=C_doc_pdf (NAS Hermes replica: Magazine HTML cleanup + PII redaction + PyMuPDF rebuild),
    # 3=D_ops_forensics (Pi & Local/NAS Hermes replica: Bilingual EN/ZH read-only forensics & NAS model audit)
    ground_truths: list[dict[str, Any]] = []
    for wid in range(args.concurrency):
        slot = wid % 4
        if slot == 0:
            ws = run_dir / "workspaces" / f"worker_{wid}_typing"
            gt = generate_track_a_workspace(ws, worker_id=wid, num_items=items_per_worker, seed=args.seed)
        elif slot == 1:
            ws = run_dir / "workspaces" / f"worker_{wid}_etl"
            gt = generate_track_b_workspace(ws, worker_id=wid, num_items=items_per_worker, seed=args.seed)
        elif slot == 2:
            ws = run_dir / "workspaces" / f"worker_{wid}_doc_pdf"
            gt = generate_track_c_workspace(ws, worker_id=wid, num_items=items_per_worker, seed=args.seed)
        else:
            ws = run_dir / "workspaces" / f"worker_{wid}_ops_forensics"
            gt = generate_track_d_workspace(ws, worker_id=wid, num_items=items_per_worker, seed=args.seed)
        (run_dir / "ground_truth" / f"worker_{wid}.json").write_text(json.dumps(gt, indent=2) + "\n")
        ground_truths.append(gt)

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        model_id, model_meta = await detect_model_info(client, args.url, args.model)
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
            raise RuntimeError(f"Warmup failed against {args.url}: {warm.error}")

        print(
            f"[SOAK START] run={run_name} | mode={args.mode} | c={args.concurrency} | "
            f"items/worker={items_per_worker} | compact={compact_tokens} tok | max_wall={max_wall_s/3600:.2f}h\n"
            f"Run directory: {run_dir}"
        )

        run_meta = {
            "run_name": run_name,
            "mode": args.mode,
            "base_url": args.url,
            "model_id": model_id,
            "model_meta": model_meta,
            "host_info": host_info,
            "baseline_swap_mib": baseline_swap,
            "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "t0_perf": time.perf_counter(),
        }

        monitor = SoakSidecarMonitor(
            ssh_target=args.ssh,
            container_name=args.container,
            run_dir=run_dir,
            ground_truths=ground_truths,
            run_meta=run_meta,
            poll_interval_s=10.0 if args.mode == "smoke" else 15.0,
            report_interval_s=20.0 if args.mode == "smoke" else 45.0,
        )
        monitor.start()

        worker_coros = [
            run_autonomous_worker(
                worker_id=gt["worker_id"],
                track=gt["track"],
                ws_dir=Path(gt["workspace"]),
                num_items=items_per_worker,
                client=client,
                base_url=args.url,
                model_id=model_id,
                log_path=run_dir / "logs" / f"worker_{gt['worker_id']}_turns.jsonl",
                max_turns=max_turns,
                max_wall_s=max_wall_s,
                compact_trigger_tokens=compact_tokens,
                temperature=args.temperature,
                enable_thinking=not args.no_thinking,
            )
            for gt in ground_truths
        ]
        worker_results = await asyncio.gather(*worker_coros)
        await monitor.stop()

    final_status = write_checkpoint_files(
        run_dir=run_dir,
        run_meta=run_meta,
        ground_truths=ground_truths,
        samples=monitor.samples,
        engine_alerts=monitor.engine_alerts,
        worker_results=list(worker_results),
        is_final=True,
    )
    print("\n" + (run_dir / "REPORT.md").read_text())
    print(f"\n[SOAK COMPLETE] Report -> {run_dir / 'REPORT.md'}")
    print(f"[SOAK COMPLETE] Status -> {run_dir / 'status.json'}")
    if final_status["total_oracle_violations"] > 0:
        print(f"WARNING: {final_status['total_oracle_violations']} oracle violation(s) recorded.")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-hour c=4 autonomous agentic soak harness for Qwen4-35B-A3B V2.31")
    p.add_argument("--mode", choices=["smoke", "soak"], default="smoke")
    p.add_argument("--url", default=os.environ.get("QWEN_LOCAL_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--ssh", default=os.environ.get("SPARK_SSH_HOST", "") or None)
    p.add_argument("--container", default="qwen4-35b-fp8")
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--api-key", default=None)
    p.add_argument("--run-name", default="qwen4_v231_soak")
    p.add_argument("--out-dir", default="results/agentic_soak")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--items-per-worker", type=int, default=None)
    p.add_argument("--compact-tokens", type=int, default=None)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--max-wall-hours", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--no-thinking", action="store_true")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
