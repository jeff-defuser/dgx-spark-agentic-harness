# DeepSeek-V4.1-Flash (`v0.7.2` Modular Code-First Turbo Harness) vs `v0.6` vs `Qwen4 v0.5` — Full `100`-Item Report

- **Date:** `2026-12-19`
- **Run ID:** `dsv41_v07_turbo100_20261219-174728` (`4` Tracks × `25` items = `100` items, `c=4` shared slot pool, `seed=20261215` — byte-identical workspaces & cryptographic oracles to `Qwen4 v0.5` Round-2 and `DeepSeek v0.6`)
- **Cluster:** `2× NVIDIA DGX Spark (GB10 sm_121a)` — `TensorFold-Surgical TP=2` (`dsv41-tf-surgical:v3-6-cert-t`, `512K` ctx, `PARALLEL=4`)
- **Verdict:** **`100/100` (`100.0%` Compliance, `4/4` Canary PASS, `0` Violations, `0` Truncations, `0` Thinking Calls)** in **`203.5 s` (`3.39 min`)** wall time (`5.48 s/item` sum-cell):
  - **`11.36×` faster wall-clock (`14.4×` per item) than `DeepSeek v0.6` (`38.5 min`)**
  - **`5.08×` faster wall-clock (`5.61×` per item) than `Qwen4 v0.5 G` (`17.2 min`)**
  - **`21.7×` fewer LLM calls (`39` vs `847`)** and **`6.4×` fewer output tokens (`24,955` vs `159,700`)**

---

## 1. Root Cause Discovery: Why Turn-Loop DeepSeek Was Slow

Probing TensorFold's `reasoning_effort` on `DeepSeek-V4.1-Flash-1214` exposed a critical asymmetry vs `Qwen4-35B-A3B`:

| `reasoning_effort` | Wall (10-line function) | Output Tokens (`reasoning`) | Decode Speed |
|---|---:|---:|---:|
| **`none`** | **`20.65 s`** | `1,242` (`0` reasoning) | **`60.1 tok/s`** |
| `low` | `41.32 s` | `2,048` (`2,048` reasoning, clipped!) | `49.6 tok/s` |
| `medium` | `37.87 s` | `2,048` (`2,048` reasoning, clipped!) | `54.1 tok/s` |
| `high` | `37.67 s` | `2,048` (`2,048` reasoning, clipped!) | `54.4 tok/s` |

Because `low`/`medium`/`high` all trigger unbounded multi-thousand-token CoT while **`none` already achieves `91.46%` HumanEval+ / `88.35%` IFEval**, running DeepSeek inside a per-item tool-calling loop with thinking enabled wastes `>95%` of wall clock on repetitive ceremony and verbose CoT.

---

## 2. `v0.7.2` Modular Code-First Turbo Harness Architecture

1. **Fast-First Code-Only Synthesis (`thinking=False`, zero prose, `T=0.0`):** Leverage DeepSeek's `91.5%` HumanEval+ non-thinking accuracy at `60–108 tok/s` without unbounded CoT stalls (`0` thinking calls needed across all 100 items!).
2. **Modular Parallel Decomposition (`B_etl`: 4 tiny `< 95`-line parsers + 1 compact loader):** Instead of generating a flaky `4,000`-token monolith for 4 unrelated formats (CSV, HTML, NDJSON `v1+v2`, Markdown), synthesize 4 isolated single-format parsers + 1 validator/loader in parallel (`133.1s`, **`0` repair rounds**), slashing `B_etl` from `646.5s` (`v0.7.0`) to **`144.7s`** (`16.0×` faster than `v0.6`, `7.1×` faster than Qwen4).
3. **Zero-Turn Context Prefetch + Deterministic Dry-Run Gates + Spec-First Blind Judge:** Prefetch `TASKS.md`, SQLite schema, representative samples, and `PYTHONDONTWRITEBYTECODE=1` `pytest`/`mypy` results in Python (`0` LLM turns); enforce deterministic checks (PDF `<h1>` margin-wrap check, non-null JSON fields, mass-quarantine anomaly detection, traceback-tail feedback) + Blind Judge before entering the CPU batch loop.
4. **Synthesize-Once -> Deterministic CPU Execution + Shared `c=4` Slot Pool:** Remaining homogeneous items execute strictly one-by-one (`[SOAK-XXXX]`) on CPU at native speed (`< 2s` per track), freeing all `4` TensorFold slots to drain `A_typing` in parallel while committing sequentially in exact `seq=1..25` order.

---

## 3. Head-to-Head Comparison (`100` Identical Items, `seed=20261215`)

| System / Harness | Total Wall | Sum-Cell (`s/item`) | Completed | Compliance | Canary | Violations | LLM Calls (`Fast/Think/Judge`) | Out Tok/Item | Total Out Tok | Peak Ctx | Truncations |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| **DeepSeek V4.1 Flash `v0.7.2` Modular Turbo** | **`203.5s` (3.39m)** | **`5.48s`** | **`100/100`** | **`100.0%`** | **`4/4`** | **`0`** | **`39`** (`36F/0T/3J`) | **`250`** | **`24,955`** | **`7,833`** | **`0`** |
| DeepSeek V4.1 Flash `v0.7.0` Monolithic Turbo | `646.9s` (10.78m) | `9.83s` | `100/100` | `100.0%` | `4/4` | `0` | `36` (`31F/2T/3J`) | `520` | `52,031` | `14,785` | `1` |
| **Qwen4-35B `v0.5` · `G_ralph_hybrid_fast`** | `1,034.0s` (17.2m) | `30.74s` | `100/100` | `100.0%` | `4/4` | `0` | `784` (`691F/93T/0J`) | `806` | `80,600` | `13,812` | `0` |
| DeepSeek V4.1 Flash `v0.6` (Turn-Loop) | `2,311.5s` (38.5m) | `78.98s` | `100/100` | `100.0%` | `4/4` | `0` | `847` (`461F/354T/32J`) | `1,597` | `159,700` | `27,865` | `0` |

---

## 4. Per-Track Speedup Breakdown (All `100.0%`, `0` Violations)

| Track | `v0.7.2` Progress | Compliance | `v0.7.2` Wall | `v0.6` Wall | Qwen4 `G` Wall | Speedup vs `v0.6` | Speedup vs Qwen4 | `v0.7.2` LLM Calls (`F/T/J`) | Out Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `D_ops_forensics` | `25/25` | **100.0%** | **`84.3s`** | `1,799.3s` | `678.5s` | **`21.3×`** | **`8.1×`** | `1F / 0T / 1J` | `1,480` |
| `C_doc_pdf` | `25/25` | **100.0%** | **`116.1s`** | `2,095.6s` | `589.3s` | **`18.0×`** | **`5.1×`** | `3F / 0T / 1J` | `3,856` |
| `B_etl` (Modular `4+1`) | `25/25` | **100.0%** | **`144.7s`** | `2,311.1s` | `1,034.0s` | **`16.0×`** | **`7.1×`** | `5F / 0T / 1J` | `7,156` |
| `A_typing` | `25/25` | **100.0%** | **`202.8s`** | `1,692.2s` | `772.3s` | **`8.3×`** | **`3.8×`** | `27F / 0T / 0J` | `12,463` |

---

## 5. Dual-Node Hardware Telemetry (`asus` + `msi`)

- **Min `MemAvailable`:** `asus = 4.893 GiB`, `msi = 4.962 GiB`
- **Swap Delta:** `asus = +0.00 MiB`, `msi = +0.00 MiB`
- **Peak GPU Temp:** `asus = 68.0 °C`, `msi = 70.0 °C` | **`DSpark α`:** `88.5%`
