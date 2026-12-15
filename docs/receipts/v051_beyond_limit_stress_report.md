# `v0.5.1` Production Pi & Hermes Live Validation and Beyond-Limit Stress Report

- **Date:** `2026-12-15`
- **Hardware:** `1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 sm_121a, 128 GB Unified Memory)`
- **Serving Stack:** [`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden) (`Qwen4-35B-A3B-FP8`, `k=12` experts, `DFlash2` `7 -> 4 -> 3` speculative decoding, `1,048,576` max context, `vllm-rs` `/v1/responses`)
- **Live Agent Clients Tested:** **Pi Coding Agent** (`worker-q4-high`, `worker-q4-judge`, `worker-q4-exec`), **Local Hermes Agent** (`model_map` routes `local` & `local-exec`), and **Remote Containerized NAS Hermes Agent** (over SSH port-forwarded tunnel)

---

## 1. Stage 1 — End-to-End Dirty Transaction Audit Across All 3 Clients (`8` Shards, `1,120` Unique Transactions)

Embedded traps: out-of-order stale `seq=1` replays arriving after `seq=2` amendments, mixed `"$1,240.50"` / decimal / integer-cent formats, `24` malformed/corrupt lines + blank lines, `144` fake `sk-live-...` & `Bearer eyJ...` secrets requiring `<redacted>` scrubbing, and `32` embedded prompt-injection override instructions.

| Client & Route Setup | Oracle Score | Output Token & Context Telemetry |
|---|---|---|
| **Local Pi** (`worker-q4-high` -> `worker-q4-judge` -> `worker-q4-exec`) | **`7/7` PASS (`100%`)** (`31,020,928` cents, `144/144` redacted, `86` + `66` line scripts) | `thinking: high` bootstrap/judge used `6,245` / `6,335` output tokens; all 8 `thinking: off` episodes stayed at **`6.1K–7.0K` context** and **`316–828` output tokens** (`~10×` reduction, `0` retries). |
| **Local Hermes** (`local` -> Blind Judge -> `c=4` `local-exec`) | **`7/7` PASS (`100%`)** (`31,020,928` cents, `144/144` redacted, `90` + `68` line scripts) | 4-way parallel `local-exec` (`reasoning: none`) wave completed in `109s` (`5.2s–7.4s`/turn at `c=4`, **`96%–99%` KV prefix-cache hit rate**). |
| **NAS Hermes** (`local` + `local-exec` over SSH tunnel) | **`7/7` PASS (`100%`)** (`7,701,545` cents on 2-shard subset, `36/36` redacted, `86` + `66` line scripts) | `local-exec` (`reasoning: none`) ran at **`1.2s–4.4s`/turn**, `43–278` output tokens/turn, `13.1K` context, **`94%–98%` KV cache hit rate**. |

**Config Limit Caught & Fixed (`delegation.oneshot_max_children`):** Hermes defaults `delegation.oneshot_max_children` to `2` for `--oneshot` and scheduled `cronjob` runs, blocking subagent #3 (`local-exec` batch fan-out) after bootstrap (#1) and Blind Judge (#2). Raising `delegation.oneshot_max_children: 64` in `config.yaml` unlocked full multi-wave episodic fan-out in scheduled/one-shot runs.

---

## 2. Stage 2 — Single-Subagent `504K`-Context Overload Probe vs. `v0.5.1` Harness (`40` Incident Logs)

To locate the true single-subagent breaking point on `Qwen4-35B-A3B` (`~3B` active parameters per token), we ran the exact same 40-file operational log audit (`exclude mode=DRY_RUN_SIMULATION`, sum `PRODUCTION_LIVE` `dropped=<int>`, and list all critical nodes `>= 600` dropped packets; Oracle = `26,831` packets, `23` critical nodes) in two modes simultaneously:

| Metric | Raw Single Subagent (`bash` disabled, forced single-window read) | `v0.5.1` Harnessed `worker-q4-exec` (*"Compute, Never Eyeball"*) |
|---|---:|---:|
| **Wall-Clock Time** | `212 s` | **`26 s` (`8.1×` faster)** |
| **Turns / Tool Calls** | `22` turns / `85` tool calls | **`4` turns / `3` tool calls** |
| **Peak Context Window** | **`504,117` tokens (`0.5M` ctx)** | **`6,085` tokens (`83×` smaller KV footprint)** |
| **Cumulative Prefix-Cache Read** | **`6,038,528` tokens** | `14,336` tokens |
| **Output Tokens** | `5,589` | **`560` (`10.0×` fewer)** |
| **V2.31 Engine / Tool JSON Errors** | **`0` errors** | **`0` errors** |
| **Critical Node Retrieval (`23` nodes)** | **`23/23` (`100%` exact, `0` false positives)** | **`23/23` (`100%` exact)** |
| **Exact Packet Sum (`26,831`)** | `16,042` (**FAIL — off by `10,789`**) | **`26,831` (`0` error — PASS)** |

**First-Principles Takeaway:** `Surgical V2.31` + `Qwen4-35B-A3B` sustained a half-million-token (`504,117`) agentic tool loop with `6.04M` cached tokens read and `100%` retrieval accuracy (`23/23` nodes), proving neither the engine nor long-context retrieval failed. What broke at `504K` context was **un-assisted `3B`-active mental summation** across 120 integers — confirming why *"Compute, Never Eyeball"* + `< 15K` episodic execution is mandatory.

---

## 3. Stage 3 — Simultaneous 3-Client `c=16` Concurrency Storm (`34 Minutes`, `120` Hardware Samples)

All three clients were launched concurrently against the single GB10 server:
1. **Local Pi (`c=8` parallel `worker-q4-exec` waves):** 16-shard adversarial poisoned ETL (`2,100` unique invoices, `84` corrupt records, UTF-8 BOM headers, nested `gzip+base64` batch envelopes with inner `NaN` corrupt items, terminal `"cancelled"` resurrection attacks, `292` secret redactions, bilingual EN/中文 prompt injections).
2. **Local Hermes (`3` parallel `local` module fixers + integration + Blind Diff Judge):** 6-module interdependent Python `billing_engine` codebase with 7 interacting bugs (`money.py`, `tz_window.py`, `state_machine.py`, `graph_deps.py`, `store.py`, `pipeline.py`), graded against both public `unittest` (`7` suites) and isolated hidden holdout tests (`3` suites).
3. **NAS Hermes (`c=4` parallel `local-exec` waves over SSH tunnel):** 8-shard adversarial poisoned ETL (`1,050` unique invoices, `42` corrupt records, `146` secrets).

### Hardware Telemetry Under Continuous Full Saturation (`120` samples @ `10s` interval)
- **GPU Utilization:** Sustained `94%–96%` (`96%` peak)
- **Peak GPU Temperature / Power:** **`62 °C`** / **`42.45 W`** (returned to `53 °C / 8.57 W` idle afterward)
- **Minimum Available Unified RAM / Swap Used:** **`22,849 MiB` (`22.3 GiB`) available** / **`0 MiB` Swap throughout**
- **HTTP / Engine / Tool-Parse Failures:** **`0`**

### Workload Outcomes & Two Subtle Edge Limits Hardened in `v0.5.1`
- **Local Hermes 6-Module Python Bugfix (`799s`):** **`100%` PASS** (`7/7` public unit tests + `3/3` hidden holdout Oracle tests).
- **NAS Hermes `c=4` 8-Shard Poisoned ETL (`2,058s`):** **`7/7` PASS (`100%` exact match:** `33,119,272` paid cents, `1,050` invoices, `42` corrupt records, `146/146` redacted memos, `86` + `57` line scripts).
- **Local Pi `c=8` 16-Shard Poisoned ETL (`937s`):** All `16` `c=8` parallel episodes succeeded (`6.4K–7.7K` ctx each), matching `100%` of financial & structural totals (`69,010,524` paid cents, `2,100` invoices, `84` corrupt records, `0` secret leaks), and `worker-q4-judge` caught an initial `108`-line `process_shard.py` (`> 90` lines) and forced a refactor down to `88` lines. However, `redacted_memo_count` reported `213` vs. `292`, exposing **Edge Limit #1**:
  1. **Edge Limit #1 — Code-Comment Anchoring (Fixed in `v0.5.1`):** `worker-q4-high` added an unrequested state filter (`if state in ("paid", "open"): # cancelled memos are never resolved`), and `worker-q4-judge` read the worker's code comment *before* writing its own check script, adopting the false assumption.
     - **`v0.5.1` Fix:** Added **Zero Invented Filters** to `worker-q4-high` and **Mandatory Spec-First Anti-Anchoring Order** to `worker-q4-judge` (*read spec + raw sample and write independent verification code BEFORE reading worker code; treat worker comments as untrusted claims*).
     - **Live Regression Proof:** Re-running the `v0.5.1` `worker-q4-judge` on the exact same workspace wrote its spec-only checker first and immediately flagged `VERDICT: FAIL` at `scripts/process_shard.py:71`, computing the exact missing `79` rows (`213` vs `292`).
  2. **Edge Limit #2 — Unquoted Bash Heredoc & `> 55K` Gold-Plating Spin (Fixed in `v0.5.1`):** On NAS Hermes, Phase 1 `reasoning: high` finished working scripts by Turn 10 but ran 24 extra turns (`70.5K` context) retrying unquoted `python3 - << EOF` bash heredocs (`$` variable expansion causing `KeyError: 0`).
     - **`v0.5.1` Fix:** Capped Phase 1 bootstrap to **1 representative unit (`<= 12` turns, stop immediately on `exit 0`)** and required saved `.py` files or single-quoted `<< 'PY'` heredocs across all worker/judge templates.
