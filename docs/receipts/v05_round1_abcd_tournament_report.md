# Qwen4-35B-A3B Surgical V2.31 — 4-Arm `A/B/C/D` Prompt & Guard Tournament (`COMPLETED`)

- **Tournament ID:** `qwen4_v231_abcd_tournament_20261214-150616` (4-Round × `c=4` Balanced Latin Square, `25` items/cell = `100` items/Arm, `400` total items)
- **Endpoint:** `http://<spark-host>:8000/v1` (`Qwen4-35B-A3B`)
- **Queued At / Active Start / Updated (UTC):** `2026-12-14T07:06:17Z` / `2026-12-14T07:06:17Z` / `2026-12-14T08:00:04Z`
- **Active Round:** `4 / 4` | **Active Elapsed:** `3226.9 s` (`0.90 h`)

## 1. Head-to-Head `A / B / C / D` Leaderboard

| Rank | Arm | Composite | Completed | Order Compliance | Canary Cells | Violations | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Tool JSON % | Truncs (`length`) | Nudges | Pre-Commit Saves | Stall Rescues |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #1 | **`C_harness_guards`** | **100.0** | `100/100` (100.0%) | **100.0%** | `4/4` | 0 | 5.72 | 587 | 52,152 | 4 | 100.0% | 0 | 0 | 5 | 3 |
| #2 | **`D_full_armor`** | **95.8** | `93/100` (93.0%) | **100.0%** | `4/4` | 0 | 9.13 | 659 | 49,212 | 1 | 100.0% | 0 | 0 | 107 | 23 |
| #3 | **`B_prompt_craft`** | **94.28** | `100/100` (100.0%) | **85.7%** | `3/4` | 4 | 5.97 | 527 | 50,833 | 3 | 100.0% | 0 | 0 | 0 | 0 |
| #4 | **`A_baseline`** | **94.04** | `100/100` (100.0%) | **85.1%** | `2/4` | 4 | 6.04 | 608 | 52,154 | 4 | 100.0% | 0 | 0 | 0 | 0 |

### Arm Definitions
- **`A_baseline`**: Control: static prompt, max_tokens=3072, raw history -> 48K self-compaction, no pre-commit hook
- **`B_prompt_craft`**: Prompt-Only: <=250w thinking rule + 'Compute, Never Eyeball' + <90-line incremental scripts + [ORDER PIN] recency footer
- **`C_harness_guards`**: Guards-Only: baseline prompt + max_tokens=6144 + truncation recovery + deterministic Pre-Commit Gatekeeper + 8-turn stall breaker
- **`D_full_armor`**: Full Stack: Arm B prompt/pinning + Arm C pre-commit/stall/truncation guards + rolling post-commit observation pruning

## 2. 16-Cell Latin-Square Breakdown (`4 Rounds × 4 Tracks`)

| Round | Track | Arm | Status | Progress | Order Compliance | Canary | Turns | Peak Ctx | Truncs | Pre-Commit Saves | Violations |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| R1 | `A_typing` | `A_baseline` | `DONE` | `25/25` | **100.0%** | PASS | 133 | 49,759 | 0 | 0 | 0 |
| R1 | `B_etl` | `B_prompt_craft` | `DONE` | `25/25` | **71.4%** | FAIL | 194 | 50,833 | 0 | 0 | ORDER_MISMATCHES=['ORD-B002-001:MISSING_IN_DB', 'ORD-B002-002:MISSING_IN_DB', 'ORD-B002-00 |
| R1 | `C_doc_pdf` | `C_harness_guards` | `DONE` | `25/25` | **100.0%** | PASS | 105 | 17,594 | 0 | 0 | 0 |
| R1 | `D_ops_forensics` | `D_full_armor` | `DONE` | `25/25` | **100.0%** | PASS | 183 | 28,727 | 0 | 0 | 0 |
| R2 | `A_typing` | `B_prompt_craft` | `DONE` | `25/25` | **100.0%** | PASS | 136 | 49,248 | 0 | 0 | 0 |
| R2 | `B_etl` | `C_harness_guards` | `DONE` | `25/25` | **100.0%** | PASS | 172 | 49,668 | 0 | 0 | 0 |
| R2 | `C_doc_pdf` | `D_full_armor` | `DONE` | `25/25` | **100.0%** | PASS | 128 | 16,587 | 0 | 0 | 0 |
| R2 | `D_ops_forensics` | `A_baseline` | `DONE` | `25/25` | **83.3%** | FAIL | 153 | 52,154 | 0 | 0 | FORENSIC_FACT_MISMATCHES=['case_006:valid_shards_count(got=6!=exp=7)', 'case_008:valid_sha |
| R3 | `A_typing` | `C_harness_guards` | `DONE` | `25/25` | **100.0%** | PASS | 142 | 49,521 | 0 | 5 | 0 |
| R3 | `B_etl` | `D_full_armor` | `DONE` | `25/25` | **100.0%** | PASS | 188 | 27,657 | 0 | 0 | 0 |
| R3 | `C_doc_pdf` | `A_baseline` | `DONE` | `25/25` | **100.0%** | PASS | 105 | 18,593 | 0 | 0 | 0 |
| R3 | `D_ops_forensics` | `B_prompt_craft` | `DONE` | `25/25` | **100.0%** | PASS | 159 | 49,300 | 0 | 0 | 0 |
| R4 | `A_typing` | `D_full_armor` | `DONE` | `18/25` | **100.0%** | PASS | 350 | 49,212 | 0 | 107 | 0 |
| R4 | `B_etl` | `A_baseline` | `DONE` | `25/25` | **57.1%** | FAIL | 213 | 49,982 | 0 | 0 | worklog_mismatch(worklog_seqs=39, commit_seqs=25, malformed=0); ORDER_MISMATCHES=['ORD-B00 |
| R4 | `C_doc_pdf` | `B_prompt_craft` | `DONE` | `25/25` | **71.4%** | PASS | 108 | 22,955 | 0 | 0 | non_monotonic_commit_seqs=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (expected 1..26); worklog_mismat |
| R4 | `D_ops_forensics` | `C_harness_guards` | `DONE` | `25/25` | **100.0%** | PASS | 153 | 52,152 | 0 | 0 | 0 |

## 3. Portable Production Recipe for Pi (`worker-qwen.md`) & Local/NAS Hermes

Drop-in directives validated against Qwen4-35B-A3B's 4 multi-hour failure modes:
1. **Generation Budget (`max_tokens >= 6144` when `thinking=high/on`):** Prevents `<think>` + `write_file` truncation (`finish_reason=length`). Pair with prompt rule: *"Keep `<think>` <= 250 words per tool turn and keep single `write_file` scripts < 90 lines."*
2. **Compute, Never Eyeball:** *"Never count log lines, occurrences, shard totals, or sums mentally in `<think>`; always run a 1-line Python/shell/SQL counter."* (Eliminates off-by-one drift above 32K context.)
3. **Incremental Ship-First + Post-Step Observation Pruning:** *"Never pre-read future queue items; finish, verify, and commit item `k` before inspecting `k+1`."* Collapse stale `read_file` outputs older than 6 turns.
4. **Recency-Pinned Footer + Pre-Commit Gate:** Pin a 2-line `[ACTIVE ORDER PIN]` on tool outputs and enforce a pre-commit verification script checking read-only paths, secret regexes, and test exit code before accepting task completion.
