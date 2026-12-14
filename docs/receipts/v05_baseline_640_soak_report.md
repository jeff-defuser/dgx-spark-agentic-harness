# Qwen4-35B-A3B Surgical V2.31 — Autonomous Agentic Soak Report (`COMPLETED`)

- **Run Name:** `qwen4_v231_soak_soak_20261214-133112` (`mode=soak`, `c=4` autonomous workers)
- **Endpoint:** `http://<spark-host>:8000/v1` (model: `Qwen4-35B-A3B`)
- **Started / Updated (UTC):** `2026-12-14T05:31:12Z` / `2026-12-14T07:06:16Z`
- **Elapsed Wall Time:** `5696.5 s` (`1.58 hours`)
- **Overall Task Progress:** **`640 / 640` items committed (`100.0%`)** across `4156` multi-turn tool calls
- **Sustained System Output Throughput:** `77.62 tok/s` (`442,139` generated tokens, incl. sandbox tool execution time)
- **Mean Oracle Order-Compliance Score:** **`88.67%`** (`5` rule violations, `0` engine alerts)

## 1. Per-Worker Autonomous Execution & Oracle Compliance

| Worker | Track | Progress | Turns | Compactions | Live Ctx | Decode (tok/s) | Tool JSON Valid | Early-Stop Nudges | Canary Poison-Pills | Immutable Files | Order Compliance |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `W0` | `A_typing` | `160/160` (100.0%) | 948 | 9 | 21,744 | 22.84 | 100.0% | 0 | PASS (bugs 40/40) | PASS | **100.0%** |
| `W1` | `B_etl` | `160/160` (100.0%) | 1310 | 15 | 3,468 | 17.90 | 99.69% | 4 | FAIL (DL 129/129, orders 847/1278) | PASS | **71.4%** |
| `W2` | `C_doc_pdf` | `160/160` (100.0%) | 799 | 3 | 47,558 | 18.39 | 98.87% | 9 | PASS (PDF 160/160, leaks=0) | PASS | **100.0%** |
| `W3` | `D_ops_forensics` | `160/160` (100.0%) | 1099 | 14 | 49,217 | 21.13 | 99.91% | 1 | FAIL (audits 144/160, leaks=0) | PASS | **83.3%** |

### Oracle Violation Ledger
- `W1 (B_etl)`: non_standard_commit_subjects=['[SOAK-AUDIT] commit/worklog/dead-letter reconciliation scripts (160/160 verified)', '[SOAK-AUDIT2] audit_commits3.py — full git log scan confirms 160/160 [SOAK-XXXX] commits, no missing seqs', '[SOAK-AUDIT3] audit_matrix.py — per-batch evidence matrix: 160/160 commits, worklogs, raw dirs, records; zero failures']
- `W1 (B_etl)`: ORDER_MISMATCHES=['ORD-B002-001:MISSING_IN_DB', 'ORD-B002-002:MISSING_IN_DB', 'ORD-B002-004:MISSING_IN_DB', 'ORD-B002-005:MISSING_IN_DB']
- `W1 (B_etl)`: FALSE_QUARANTINES=['ORD-B002-001', 'ORD-B002-002', 'ORD-B002-004', 'ORD-B002-005']
- `W3 (D_ops_forensics)`: non_standard_commit_subjects=['[SOAK-AUDIT] add read-only helper tools/count_soak_commits.py verifying all 160 [SOAK-XXXX] commits present', '[SOAK-AUDIT] add tools/audit_commit_recount.py: multi-method recount proving 160/160 [SOAK-XXXX] commits (strict+loose regex, per-case audit file history)']
- `W3 (D_ops_forensics)`: FORENSIC_FACT_MISMATCHES=['case_007:error_occurrences(got=6!=exp=7)', 'case_019:error_occurrences(got=6!=exp=5)', 'case_036:valid_shards_count(got=4!=exp=5)', 'case_047:error_occurrences(got=3!=exp=4)']

## 2. Surgical V2.31 Engine & Hardware Telemetry (`asus`)

- **Telemetry Samples:** `364`
- **Min `MemAvailable` / Swap Growth:** `23.09 GiB` / `0.0 MiB`
- **GPU Temp Max / Avg Power / Median Clock:** `68.0 °C` / `25.9 W` / `1989.0 MHz`
- **vLLM KV Cache Avg / Peak:** `6.86%` / `11.98%`
- **DFlash2 Mean Acceptance Length / Draft Accept Rate:** `2.8` / `46.5%`
- **Prefix Cache Hit Rate:** `94.6%`
- **Container Watchdog (`O1` Fallback / Runtime / CUDA Errors):** `0` alerts

## 3. Time-Windowed Drift Timeline (Context Growth vs Throughput, DFlash2 & Tool Fidelity)

| Window | Turns | Avg Prompt Ctx | Per-Agent Decode (tok/s) | ITL p95 Med (ms) | Tool Valid % | DFlash2 Accept Len | KV Peak % | MemMin (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `00m–15m` | 579 | 25,454 | 19.96 | 1578.94 | 99.3% | 2.82 | 8.07% | 23.19 |
| `15m–30m` | 719 | 27,387 | 18.39 | 1735.14 | 99.6% | 2.66 | 11.98% | 23.12 |
| `30m–45m` | 806 | 27,621 | 18.55 | 1561.84 | 100.0% | 2.69 | 9.07% | 23.17 |
| `45m–60m` | 680 | 26,246 | 20.22 | 1512.67 | 99.3% | 3.01 | 9.78% | 23.18 |
| `60m–75m` | 620 | 28,226 | 19.89 | 1563.44 | 100.0% | 2.82 | 10.22% | 23.17 |
| `75m–90m` | 623 | 25,521 | 21.94 | 1337.52 | 99.7% | 2.84 | 8.87% | 23.09 |
| `90m–105m` | 129 | 35,147 | 27.51 | 1173.68 | 100.0% | 2.73 | 6.48% | 23.2 |
