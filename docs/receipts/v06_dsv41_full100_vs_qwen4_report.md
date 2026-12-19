# DeepSeek-V4.1-Flash (`v0.6` Calibrated Harness) vs Qwen4-35B-A3B (`v0.5` Harness) — Full `100`-Item Comparison

- **Date:** `2026-12-19`
- **Run ID:** `dsv41_v06_full100_20261219-131401` (`4` Tracks × `25` items = `100` items, `c=4`, `seed=20261215`, `temperature=0.2` — byte-identical workspaces & cryptographic oracles to `Qwen4 v0.5` Round-2 `E / F / G / H`)
- **DeepSeek Cluster:** `2× NVIDIA DGX Spark (GB10 sm_121a)` — `TensorFold-Surgical TP=2` (`dsv41-tf-surgical:v3-6-cert-t`, `512K` ctx, `PARALLEL=4`)
- **Qwen4 Reference Cluster:** `1× NVIDIA DGX Spark (GB10 sm_121a)` — `Surgical V2.31 Golden` (`Qwen4-35B-A3B-FP8`, `1M` ctx)
- **Wall Elapsed:** `2,311.5 s` (`38.5 min`) across `815` multi-turn tool calls (`0` truncations, `0` HTTP errors)

---

## 1. Head-to-Head Comparison (`100` Identical Items, `seed=20261215`)

| System / Harness | Hardware | Completed | Compliance | Canary | Violations | Speed (`s/item`) | Turns/Item | Out Tok/Item | Peak Ctx | Compactions | Think (`On/Off`) | Tool JSON % | Truncations | Judge (`Rev/Rej`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **DeepSeek V4.1 Flash `v0.6` (Calibrated)** | `2× Spark TP=2` | **`100/100 (100.0%)`** | **`100.0%`** | **`4/4`** | **`0`** | `78.98s` | `8.15` | `1,597` | `27,865` | `0` | `354T/461F` | `99.91%` | **`0`** | `32/1` |
| **Qwen4 v0.5 · `G_ralph_hybrid_fast` (#1)** | `1× Spark` | **`100/100 (100.0%)`** | **`100.0%`** | **`4/4`** | **`0`** | **`30.74s`** | **`7.84`** | **`806`** | `13,812` | `0` | `93T/691F` | `100.0%` | `0` | `0/0` |
| Qwen4 v0.5 · `F_ralph_aci` (#2) | `1× Spark` | `100/100 (100.0%)` | `92.85%` | `3/4` | `2` | `37.90s` | `7.33` | `1,416` | `17,246` | `0` | `733T/0F` | `100.0%` | `0` | `0/0` |
| Qwen4 v0.5 · `E_champ_guards` (#3) | `1× Spark` | `100/100 (100.0%)` | `88.67%` | `2/4` | `3` | `24.38s` | `5.62` | `576` | `55,604` | `4` | `562T/0F` | `100.0%` | `0` | `0/0` |
| Qwen4 v0.5 · `H_poteto_mode` (#4) | `1× Spark` | `86/100 (86.0%)` | `100.0%` | `4/4` | `0` | `36.74s` | `8.58` | `1,142` | `13,299` | `0` | `738T/0F` | `100.0%` | `0` | `53/16` |

---

## 2. Per-Track Breakdown (`DeepSeek v0.6` vs `Qwen4 v0.5 G_ralph_hybrid_fast`)

| Track | DSV4.1 Progress | DSV4.1 Compliance | DSV4.1 Wall | DSV4.1 Turns (`T/F`) | DSV4.1 Peak Ctx | DSV4.1 Max Out | DSV4.1 Judge (`R/J`) | Qwen4 `G` Wall | Qwen4 `G` Turns | Violations |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| `A_typing` | `25/25` | **100.0%** | `1692.2s` | `143` (`101T/42F`) | `13,141` | `1,117` | `0/0` | `772.3s` | `137` | `0` |
| `B_etl` | `25/25` | **100.0%** | `2311.1s` | **`250`** (`106T/144F`) | `24,793` | `2,520` | **`10/1`** | `1034.0s` | `317` | `0` |
| `C_doc_pdf` | `25/25` | **100.0%** | `2095.6s` | `193` (`40T/153F`) | `23,475` | **`13,020`** | `3/0` | `589.3s` | `171` | `0` |
| `D_ops_forensics` | `25/25` | **100.0%** | `1799.3s` | `229` (`107T/122F`) | `27,865` | `1,439` | `19/0` | `678.5s` | `159` | `0` |

---

## 3. Dual-Node Hardware & TensorFold Telemetry (`151` Samples @ `15s`)

- **End-to-End Throughput (incl. local pytest/mypy/SQLite/PyMuPDF & Blind Judge):** `69.09 tok/s`
- **Min `MemAvailable`:** `asus = 4.892 GiB`, `msi = 4.945 GiB`
- **Swap Delta (`38.5 min` continuous `c=4`):** `asus = +0.00 MiB`, `msi = -0.02 MiB`
- **Peak GPU Temp:** `asus = 70.0 °C`, `msi = 72.0 °C`
- **TensorFold Counters:** `DSpark α = 78.91%`, Prefix Cache Hit = `92.1%`, Malformed Engine Tool Delta = `0`, Request Failures Delta = `0`

---

## 4. Key Takeaways (`DeepSeek v0.6` vs `Qwen4 v0.5`)

1. **Every `v0.6` calibration paid off directly:**
   - **`max_tokens=16384` on `high`**: `C_doc_pdf` produced a `13,020`-token deep reasoning + script turn without clipping (`0` truncations across all `815` turns).
   - **New-format escalation + Spec-First Blind Judge**: `B_etl` went from `85.7%` (uncalibrated pilot) to **`100.0%` (`25/25`, `0` violations)**, with the Blind Judge actively catching `1` defective script edit before commit — and DeepSeek needed **`21%` fewer turns (`250` vs `317`)** than Qwen4 `G` on `B_etl`.
   - **`4`-item episodic batching (`< 28K`)**: Reduced turns/item from `11.00` (1-item Ralph pilot) down to `8.15` while maintaining `100.0%` compliance and `0` compactions (`27.9K` peak ctx).
2. **When to pick `Qwen4-35B-A3B (v0.5)` vs `DeepSeek-V4.1-Flash (v0.6)`:**
   - **High-volume mechanical batch grind (`c=8..16`)**: `Qwen4-35B-A3B` on `1× Spark` is `~2.5×` faster per item (`30.74s` vs `78.98s`), uses `~50%` fewer output tokens (`806` vs `1,597`), leaves `23 GiB` free RAM, and matches `100.0%` compliance under `G_ralph_hybrid_fast`.
   - **Harder reasoning, multi-format coding, and `25K–32K` multi-step coherence (`c <= 4`)**: `DeepSeek-V4.1-Flash-1214` on `2× Spark` brings much higher single-step intelligence (`-21%` turns on `B_etl`, zero drift up to `28K`), and achieves **`100/100` (`100.0%`, `0` violations)** once calibrated with `v0.6`.
