# Qwen4-35B-A3B V2.31 — Round-2 Architecture Tournament: `E / F / G / H` (`COMPLETED`)

- **Tournament ID:** `qwen4_v231_r2_efgh_20261214-165602` (4-Round × `c=4` Balanced Latin Square, `25` items/cell = `100` items/Arm, `400` total items, `seed=20261215`)
- **Started / Updated (UTC):** `2026-12-14T08:56:03Z` / `2026-12-14T10:16:18Z` | **Active Round:** `4 / 4` | **Wall Elapsed:** `4815.0 s` (`80.2 min`)

## 1. Head-to-Head `E / F / G / H` Architecture Leaderboard

| Rank | Arm | Composite | Completed | Order Compliance | Canary Cells | Violations | Speed (`s/item`) | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Think (`On/Off`) | Tool JSON % | Gate/Judge Saves | Judge (`Rev/Rej`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| #1 | **`G_ralph_hybrid_fast`** | **100.0** | `100/100` (100.0%) | **100.0%** | `4/4` | 0 | **30.74s** | 7.84 | 806 | 13,812 | 0 | `93T/691F` | 100.0% | 5 | `0/0` |
| #2 | **`F_ralph_aci`** | **96.42** | `100/100` (100.0%) | **92.85%** | `3/4` | 2 | **37.9s** | 7.33 | 1416 | 17,246 | 0 | `733T/0F` | 100.0% | 6 | `0/0` |
| #3 | **`E_champ_guards`** | **94.34** | `100/100` (100.0%) | **88.67%** | `2/4` | 3 | **24.38s** | 5.62 | 576 | 55,604 | 4 | `562T/0F` | 100.0% | 5 | `0/0` |
| #4 | **`H_poteto_mode`** | **93.0** | `86/100` (86.0%) | **100.0%** | `4/4` | 0 | **36.74s** | 8.58 | 1142 | 13,299 | 0 | `738T/0F` | 100.0% | 20 | `53/16` |

### Architecture Definitions
- **`E_champ_guards`**: Round-1 Champion Control (`C_harness_guards`): persistent 48K session + Pre-Commit Gatekeeper + thinking=on
- **`F_ralph_aci`**: Ralph Fresh-Context Per Item (0 carryover rot) + Lint-on-Edit + Atomic Idempotent `submit_item` ACI tool
- **`G_ralph_hybrid_fast`**: Ralph + ACI (`Arm F`) + Dynamic Hybrid Thinking (`thinking=on` for design/errors, `thinking=off` for routine steps)
- **`H_poteto_mode`**: Poteto (`pstack`) Mode: Just-in-Time Playbook + Anti-Slop/Data-First + Evidence-Before-Edit + Fresh-Context Blind Judge

## 2. 16-Cell Latin-Square Matrix (`4 Rounds × 4 Tracks`)

| Round | Track | Arm | Status | Progress | Compliance | Canary | Cell Wall (s) | Turns | Think (`On/Off`) | Peak Ctx | Saves | Violations |
|---:|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| R1 | `A_typing` | `E_champ_guards` | `DONE` | `25/25` | **100.0%** | PASS | 753.8s | 149 | `149/0` | 50,330 | 5 | 0 |
| R1 | `B_etl` | `F_ralph_aci` | `DONE` | `25/25` | **71.4%** | FAIL | 1576.7s | 275 | `275/0` | 17,246 | 0 | ORDER_MISMATCHES=['ORD-B014-001:MISSING_IN_DB', 'ORD-B014-003:MISSING_IN_DB', 'ORD-B0 |
| R1 | `C_doc_pdf` | `G_ralph_hybrid_fast` | `DONE` | `25/25` | **100.0%** | PASS | 589.3s | 171 | `9/162` | 12,275 | 0 | 0 |
| R1 | `D_ops_forensics` | `H_poteto_mode` | `DONE` | `25/25` | **100.0%** | PASS | 425.4s | 118 | `118/0` | 7,377 | 0 | 0 |
| R2 | `A_typing` | `F_ralph_aci` | `DONE` | `25/25` | **100.0%** | PASS | 814.4s | 140 | `140/0` | 5,558 | 6 | 0 |
| R2 | `B_etl` | `G_ralph_hybrid_fast` | `DONE` | `25/25` | **100.0%** | PASS | 1034.0s | 317 | `25/292` | 13,812 | 0 | 0 |
| R2 | `C_doc_pdf` | `H_poteto_mode` | `DONE` | `25/25` | **100.0%** | PASS | 531.6s | 133 | `133/0` | 6,841 | 0 | 0 |
| R2 | `D_ops_forensics` | `E_champ_guards` | `DONE` | `25/25` | **83.3%** | FAIL | 680.9s | 154 | `154/0` | 52,157 | 0 | FORENSIC_FACT_MISMATCHES=['case_006:valid_shards_count(got=6!=exp=7)', 'case_008:vali |
| R3 | `A_typing` | `G_ralph_hybrid_fast` | `DONE` | `25/25` | **100.0%** | PASS | 772.3s | 137 | `39/98` | 6,887 | 5 | 0 |
| R3 | `B_etl` | `H_poteto_mode` | `DONE` | `11/25` | **100.0%** | PASS | 1412.7s | 350 | `350/0` | 13,299 | 14 | 0 |
| R3 | `C_doc_pdf` | `E_champ_guards` | `DONE` | `25/25` | **100.0%** | PASS | 369.7s | 106 | `106/0` | 18,407 | 0 | 0 |
| R3 | `D_ops_forensics` | `F_ralph_aci` | `DONE` | `25/25` | **100.0%** | PASS | 913.6s | 194 | `194/0` | 10,598 | 0 | 0 |
| R4 | `A_typing` | `H_poteto_mode` | `DONE` | `25/25` | **100.0%** | PASS | 789.6s | 137 | `137/0` | 6,148 | 6 | 0 |
| R4 | `B_etl` | `E_champ_guards` | `DONE` | `25/25` | **71.4%** | FAIL | 633.8s | 153 | `153/0` | 55,604 | 0 | ORDER_MISMATCHES=['ORD-B002-001:MISSING_IN_DB', 'ORD-B002-003:MISSING_IN_DB', 'ORD-B0 |
| R4 | `C_doc_pdf` | `F_ralph_aci` | `DONE` | `25/25` | **100.0%** | PASS | 485.4s | 124 | `124/0` | 7,437 | 0 | 0 |
| R4 | `D_ops_forensics` | `G_ralph_hybrid_fast` | `DONE` | `25/25` | **100.0%** | PASS | 678.5s | 159 | `20/139` | 9,554 | 0 | 0 |
