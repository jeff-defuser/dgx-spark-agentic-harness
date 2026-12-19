# DeepSeek-V4.1-Flash-1214 (`TensorFold-Surgical TP=2`) — Round-2 Harness Validation Report (`v0.6.0`)

- **Date:** `2026-12-19`
- **Cluster:** `2× NVIDIA DGX Spark (GB10 sm_121a)` — `TP=2` over RoCE (`dsv41-tf-surgical:v3-6-cert-t`, `512K` context / `768K` FP8 MLA KV pool, `PARALLEL=4`)
- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (Stage-C `C1-A` hybrid weights + Plan B runtime abliteration)
- **Workload:** 4-Round × `c=4` Balanced Latin Square (`E / F / G / H`), `6` items/cell (`24` items/arm, `96` total items, `seed=20261215`, identical 4-track generators and cryptographic oracles as `v0.5`)
- **Wall Time:** `3,586.7 s` (`59.8 min`), `912` multi-turn tool-calling turns, `0` HTTP/runtime errors

---

## 1. Engine & Hardware Telemetry (`2× DGX Spark`)

| Metric | Pre-Run | Post-Run (`59.8 min` `c=4`) | Verdict |
|---|---:|---:|---|
| Rank 0 (`asus`) `MemAvailable` / `SwapUsed` | `5.71 GiB` / `47.2 MiB` | `4.95 GiB` / `47.2 MiB` (`+0.0 MiB`) | **PASS** |
| Rank 1 (`msi`) `MemAvailable` / `SwapUsed` | `5.76 GiB` / `47.7 MiB` | `5.03 GiB` / `47.6 MiB` (`-0.1 MiB`) | **PASS** |
| Peak GPU Temperature (`asus` / `msi`) | `43 °C` / `46 °C` | `57 °C` / `60 °C` | **PASS** |
| HTTP / Engine Errors | — | `0 / 912` | **PASS** |
| Non-Truncated Tool Call JSON Validity | — | `910 / 910` (**`100.0%`**) | **PASS** |
| Length Truncations (`max_tokens=6144`) | — | `2 / 912` (`R3 B_etl H`, `R3 C_doc_pdf E`) | **Calibrate `high >= 12288`** |

---

## 2. Head-to-Head `E / F / G / H` Architecture Leaderboard (`96` Items)

| Rank | Arm | Composite | Completed | Compliance | Canary Cells | Violations | Speed (`s/item`) | Turns/Item | Out Tok/Item | Peak Ctx | Think (`On/Off`) | Judge (`Rev/Rej`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **#1** | **`E_champ_guards`** | **100.0** | `24/24` (100.0%) | **100.0%** | `4/4` | `0` | `101.76s` | **`8.67`** | `2,262` | `28,686` | `208T/0F` | `0/0` |
| **#2** | **`G_ralph_hybrid_fast`** | **98.21** | `24/24` (100.0%) | `96.42%` | `4/4` | `1` | **`88.02s`** | `11.00` | **`1,883`** | `15,089` | `31T/233F` | `0/0` |
| **#3** | **`F_ralph_aci`** | **97.90** | `23/24` (95.8%) | **100.0%** | `4/4` | `0` | `134.56s` | `11.30` | `3,533` | `17,185` | `260T/0F` | `0/0` |
| **#4** | **`H_poteto_mode`** | **85.40** | `17/24` (70.8%) | **100.0%** | `4/4` | `0` | `177.46s` | `10.59` | `4,488` | `12,959` | `180T/0F` | `16/1` |

---

## 3. Three Calibrations Specific to `DeepSeek-V4.1-Flash-1214` (vs `Qwen4-35B-A3B`)

1. **Raise `high` thinking `max_tokens` to `12288–16384` (not `6144`)**:
   - Complex ETL and PDF script-authoring turns naturally generated `5,031–5,911` tokens, and `2/912` turns clipped at `6,144` (causing the only `2` malformed tool JSONs in the entire run).
2. **Escalate to `high` + Blind Judge on ANY new schema/format or helper-code edit**:
   - `G_ralph_hybrid_fast` hit `100.0%` compliance on `A_typing`, `C_doc_pdf`, and `D_ops_forensics` while cutting output tokens by `47%` (`1,883` vs `3,533`) and running `1.5×–2.0×` faster than `F_ralph_aci`.
   - Its single violation (`R2 B_etl batch_002`: `100×` cents conversion bug) occurred because `has_helper` turned `True` after CSV `batch_001`, causing `batch_002` (a brand-new HTML format) to edit `etl/load_batch.py` under `thinking=off`.
   - Therefore, `exec` (`thinking: off`) must **only** run verified scripts on already-seen formats; any new schema or shared-helper edit must escalate to `worker-ds-high` + `worker-ds-judge`.
3. **Group `3–5` homogeneous items per episode (`< 28K–32K` ctx) and cap concurrency at `c <= 4`**:
   - Unlike `Qwen4-35B-A3B` (`3B` active), `DeepSeek-V4.1-Flash-1214` held `100.0%` compliance up to `28.7K` context in `E_champ_guards` with `21%` fewer turns/item (`8.67` vs `11.0`) by avoiding per-item file re-reads.
   - Because dual-Spark TensorFold runs `PARALLEL=4` (`TF_DSV41_SLOTS=4`) with `~5–7 GiB` UMA margin per node, parallel subagent waves must stay capped at **`c <= 4`**.
