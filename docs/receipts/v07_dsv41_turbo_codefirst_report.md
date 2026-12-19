# DeepSeek-V4.1-Flash (`v0.7` Code-First Turbo Harness) vs `v0.6` vs `Qwen4 v0.5` — Full `100`-Item Report

- **Date:** `2026-12-19`
- **Run ID:** `dsv41_v07_turbo100_20261219-155449` (`4` Tracks × `25` items = `100` items, `c=4` shared slot pool, `seed=20261215` — byte-identical workspaces & cryptographic oracles to `Qwen4 v0.5` Round-2 and `DeepSeek v0.6`)
- **Cluster:** `2× NVIDIA DGX Spark (GB10 sm_121a)` — `TensorFold-Surgical TP=2` (`dsv41-tf-surgical:v3-6-cert-t`, `512K` ctx, `PARALLEL=4`)
- **Verdict:** **`100/100` (`100.0%` Compliance, `4/4` Canary PASS, `0` Violations)** in **`646.9 s` (`10.78 min`)** wall time (`9.83 s/item` sum-cell) — **`3.13×` faster per item than `Qwen4 v0.5 G`**, **`8.03×` faster per item than `DeepSeek v0.6`**, and **`23.5×` fewer LLM calls (`36` vs `847`)**!

---

## 1. Root Cause Discovery: Why Turn-Loop DeepSeek Was Slow

Probing TensorFold's `reasoning_effort` on `DeepSeek-V4.1-Flash-1214` exposed a critical physical asymmetry vs `Qwen4-35B-A3B`:

| `reasoning_effort` | Wall (10-line function) | Output Tokens (`reasoning`) | Decode Speed |
|---|---:|---:|---:|
| **`none`** | **`20.65 s`** | `1,242` (`0` reasoning) | **`60.1 tok/s`** |
| `low` | `41.32 s` | `2,048` (`2,048` reasoning, clipped!) | `49.6 tok/s` |
| `medium` | `37.87 s` | `2,048` (`2,048` reasoning, clipped!) | `54.1 tok/s` |
| `high` | `37.67 s` | `2,048` (`2,048` reasoning, clipped!) | `54.4 tok/s` |

Because `low`/`medium`/`high` all trigger unbounded multi-thousand-token CoT while **`none` already achieves `91.46%` HumanEval+ / `88.35%` IFEval**, putting DeepSeek inside a per-item tool-calling loop with thinking enabled wastes **`>95%`** of wall clock on repetitive ceremony and verbose CoT.

---

## 2. `v0.7` Code-First Turbo Harness Architecture

1. **Fast-First Code-Only Synthesis (`reasoning_effort="none"`, raw code block, zero prose):** Run `thinking=False` first on both script synthesis and per-module strict typing; escalate to `thinking=True` **only** if deterministic checks or the Blind Judge reject 2–3 fast attempts.
2. **Zero-Turn Context Prefetch + Auto-Verify/Commit:** Prefetch `TASKS.md`, SQLite schema, 1 representative sample per distinct file extension, and untouched `pytest`/`mypy` results (`PYTHONDONTWRITEBYTECODE=1`) in Python (`0` LLM turns).
3. **Synthesize-Once -> Deterministic CPU Execution -> Escalate-on-Exception (`B/C/D`):** DeepSeek authors ONE reusable script (`etl/load_batch.py`, `tools/build_pdf.py`, `tools/solve_case.py`), verified via deterministic dry-run (including PDF heading-clip check and mass-quarantine anomaly check) + Spec-First Blind Judge. Remaining items execute strictly one-by-one (`[SOAK-XXXX]`) on CPU at native speed, escalating to DeepSeek only on exception.
4. **Dynamic `c=4` Shared Slot Pool:** Once `C_doc_pdf` (`88.3s`) and `D_ops_forensics` (`75.9s`) finish, freed TensorFold slots drain `A_typing` in parallel while committing strictly in `seq=1..25` order.

---

## 3. Head-to-Head Comparison (`100` Identical Items, `seed=20261215`)

| System / Harness | Total Wall | Sum-Cell (`s/item`) | Completed | Compliance | Canary | Violations | LLM Calls (`Fast/Think/Judge`) | Out Tok/Item | Total Out Tok | Peak Ctx |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| **DeepSeek V4.1 Flash `v0.7` Turbo (Code-First)** | **`646.9s` (10.8m)** | **`9.83s`** | **`100/100`** | **`100.0%`** | **`4/4`** | **`0`** | **`36`** (`31F/2T/3J`) | **`520`** | **`52,031`** | `14,785` |
| **Qwen4-35B `v0.5` · `G_ralph_hybrid_fast`** | `1,034.0s` (17.2m) | `30.74s` | `100/100` | `100.0%` | `4/4` | `0` | `784` (`691F/93T/0J`) | `806` | `80,600` | `13,812` |
| DeepSeek V4.1 Flash `v0.6` (Turn-Loop) | `2,311.5s` (38.5m) | `78.98s` | `100/100` | `100.0%` | `4/4` | `0` | `847` (`461F/354T/32J`) | `1,597` | `159,700` | `27,865` |

---

## 4. Per-Track Speedup Breakdown (All `100.0%`, `0` Violations)

| Track | v0.7 Progress | Compliance | v0.7 Wall | v0.6 Wall | Qwen4 `G` Wall | Speedup vs v0.6 | Speedup vs Qwen4 | v0.7 LLM Calls (`F/T/J`) | Out Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `D_ops_forensics` | `25/25` | **100.0%** | **`75.9s`** | `1,799.3s` | `678.5s` | **`23.7×`** | **`8.9×`** | `1F / 0T / 1J` | `1,437` |
| `C_doc_pdf` | `25/25` | **100.0%** | **`88.3s`** | `2,095.6s` | `589.3s` | **`23.7×`** | **`6.7×`** | `1F / 0T / 1J` | `1,869` |
| `A_typing` | `25/25` | **100.0%** | **`172.4s`** | `1,692.2s` | `772.3s` | **`9.8×`** | **`4.5×`** | `27F / 0T / 0J` | `12,480` |
| `B_etl` | `25/25` | **100.0%** | **`646.5s`** | `2,311.1s` | `1,034.0s` | **`3.6×`** | **`1.6×`** | `2F / 2T / 1J` | `36,245` |

---

## 5. Dual-Node Hardware Telemetry (`asus` + `msi`)

- **Min `MemAvailable`:** `asus = 4.894 GiB`, `msi = 4.959 GiB`
- **Swap Delta:** `asus = +0.00 MiB`, `msi = +0.00 MiB`
- **Peak GPU Temp:** `asus = 69.0 °C`, `msi = 71.0 °C` | **`DSpark α`:** `81.65%`
