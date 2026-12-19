# DeepSeek-V4.1-Flash (`v0.7.3` Sub-2-Min Turbo Harness) vs `v0.7.2` vs `v0.6` vs `Qwen4 v0.5` — Full `100`-Item Report

- **Date:** `2026-12-19`
- **Run ID:** `dsv41_v0710_turbo100_20261219-192441` (`4` Tracks × `25` items = `100` items, `c=4` `PrioritySemaphore` shared pool, `seed=20261215` — byte-identical workspaces & cryptographic oracles to `Qwen4 v0.5` Round-2, `DeepSeek v0.6`, and `v0.7.2`)
- **Cluster:** `2× NVIDIA DGX Spark (GB10 sm_121a)` — `TensorFold-Surgical TP=2` (`dsv41-tf-surgical:v3-6-cert-t`, `512K` ctx, `PARALLEL=4`)
- **Verdict:** **`100/100` (`100.0%` Compliance, `4/4` Canary PASS, `0` Violations, `0` Escalations, `0` Judge Rejections, `0` Truncations, `0` Thinking Calls)** in **`113.6 s` (`1.89 min`)** wall time (**`1.14 s/item` wall**, **`2.51 s/item` sum-cell**, **`94.3%` 4-slot utilization**):
  - **`1.79×` faster wall-clock (`2.18×` sum-cell) than `v0.7.2` (`203.5 s`)** with **`2.32×` fewer output tokens (`10,735` vs `24,955`)**
  - **`20.35×` faster wall-clock (`31.5×` per item) than `DeepSeek v0.6` (`38.5 min`)**
  - **`9.11×` faster wall-clock (`12.2×` per item) than `Qwen4 v0.5 G` (`17.2 min`)**
  - **`38.5×` fewer LLM calls (`22` vs `847`)** and **`14.9×` fewer output tokens (`10,735` vs `159,700`)** than `v0.6`

---

## 1. TensorFold `thinking_budget` & `reasoning_effort` Probe (`DeepSeek-V4.1-Flash-1214`)

Probing `/v1/chat/completions` on a hard divisibility proof prompt (which naturally triggers `>1,000` reasoning tokens) established which parameter TensorFold honors to hard-cap CoT without clipping the final answer:

| Request Parameter | `reasoning_tokens` | `completion_tokens` | `finish_reason` | Wall (`c=4`) | Verdict |
|---|---:|---:|---|---:|---|
| `chat_template_kwargs: {"enable_thinking": false}` | `0` | Answer only | `stop` | Fastest | Default fast path (`91.5%` HumanEval+) |
| **Top-level `"thinking_budget": 256`** | **`257`** (`256+1`) | `631` | **`stop`** | `17.99 s` | **Hard-caps CoT + clean transition to answer** |
| **Top-level `"thinking_budget": 512`** | **`513`** (`512+1`) | `853` | **`stop`** | `26.69 s` | **Hard-caps CoT + clean transition to answer** |
| **Top-level `"thinking_budget": 1024`** | **`1,025`** (`1024+1`) | `1,243` | **`stop`** | `43.30 s` | **Hard-caps CoT + clean transition to answer** |
| `reasoning_effort: "minimal"` | `1,070` | `1,373` | `stop` | `44.63 s` | Does **not** cap hard prompts |
| `reasoning_effort: "low"` | `1,038` | `1,307` | `stop` | `42.00 s` | Does **not** cap hard prompts |
| `thinking: {"type": "enabled", "budget_tokens": 256}` | `1,014` | `1,253` | `stop` | `38.16 s` | Ignored by TensorFold |
| `reasoning: {"enabled": true, "max_tokens": 256}` | `989` | `1,209` | `stop` | `36.76 s` | Ignored by TensorFold |

**Production Verification:** `scripts/run_dsv41_v07_turbo_harness.py` wires top-level `"thinking_budget": 768` (escalating to `1024` on final retry) on all thinking repair fallbacks. During an intermediate `v0.7.3` run where `B_etl` triggered 1 thinking fallback, TensorFold enforced the exact `768 + 1 = 769` `reasoning_tokens` cap and completed cleanly (`finish_reason="stop"`, `100/100` pass).

---

## 2. `v0.7.3` Sub-2-Minute Architecture Upgrades (Over `v0.7.2`)

1. **`A_typing` Structured Line-Patch + Clean 3-Module Batching (`202.8 s -> 113.2 s`, `27F -> 13F`, `12,463 -> 5,642` out tok, `0` escalations):**
   - Replaced full-file rewrites with compact single-line JSON `{"header": "<imports>", "edits": {"<line_no>": "<replacement>"}}` patches (single-line keys, `Mapping[str, object]` + explicit `str()`/`int(str())` narrowing, no redundant `TypedDict`/`isinstance` bloat).
   - Untouched `pytest` precheck splits modules cleanly: `18` clean modules batch `3`-per-call (`6` calls, omitting redundant `test_*.py` context -> `pt <= 2,035`) while `7` buggy modules stay `1`-per-call with full `pytest` trace + `bug_meta`.
   - Removed the first-2-items serial throttle and preserved strict 1-module-per-`[SOAK-XXXX]` atomic commit ordering overlapped with LLM generation.
2. **`PrioritySemaphore(4)` + Strict-Seq Overlap (`94.3%` 4-Slot Utilization):**
   - `B/C/D` synthesis and Blind Judge calls run at `priority=0`; `A_typing` tasks run immediately at `priority=10+min_seq` so `B/C/D` never starve and `seq=1..24` commit on CPU in parallel with remaining LLM waves (eliminating post-LLM commit backlog).
3. **`B_etl` Wave-1 4-Call Modular Synthesis + Shared `to_cents` (`144.7 s -> 67.0 s`, `7,156 -> 3,499` out tok):**
   - Dynamically pairs the two lightest discovered format samples into one parser module while keeping heavier formats isolated (`3` parser units + `1` `load_batch.py` = `4` calls fitting 100% into Wave 1).
   - `etl/load_batch.py` exports shared `to_cents(v)` imported by all parsers at runtime, removing 3 duplicated money parsers without adding any serial synthesis dependency.
   - Fixed `_blind_judge_script` truncation (`script_code[:5500] -> [:28000]`) and single-line `APPROVE` output (`4` tokens, `0.5–6.0 s`).
4. **`C_doc_pdf` Ligature-Free `insert_htmlbox` & `D_ops_forensics` Structural Log Preview (`116.1 s -> 34.4 s`, `84.3 s -> 35.9 s`):**
   - Fixed `C_doc_pdf` audit key prompt (`chapter -> chapter_id`) and switched PDF rendering to native PyMuPDF `page.insert_htmlbox(..., css="* { font-family: monospace; }")` with a deterministic Unicode ligature (`ﬁ`/`ﬂ`) gate (`30` lines, `611` out tok, `20.0 slot-s`).
   - Added generic head+alert+tail preview for long log/index files in `D_ops_forensics` (keeping `BRIEF_*.md` intact), cutting `D_ops_forensics` to `983` out tok (`34.6 slot-s`).

---

## 3. Head-to-Head Comparison (`100` Identical Items, `seed=20261215`)

| System / Harness | Total Wall | Sum-Cell (`s/item`) | Completed | Compliance | Canary | Violations | LLM Calls (`Fast/Think/Judge`) | Out Tok/Item | Total Out Tok | Peak Ctx | Truncations |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| **DeepSeek V4.1 Flash `v0.7.3` Sub-2-Min Turbo** | **`113.6s` (1.89m)** | **`2.51s`** | **`100/100`** | **`100.0%`** | **`4/4`** | **`0`** | **`22`** (`19F/0T/3J`) | **`107`** | **`10,735`** | **`5,494`** | **`0`** |
| DeepSeek V4.1 Flash `v0.7.2` Modular Turbo | `203.5s` (3.39m) | `5.48s` | `100/100` | `100.0%` | `4/4` | `0` | `39` (`36F/0T/3J`) | `250` | `24,955` | `7,833` | `0` |
| DeepSeek V4.1 Flash `v0.7.0` Monolithic Turbo | `646.9s` (10.78m) | `9.83s` | `100/100` | `100.0%` | `4/4` | `0` | `36` (`31F/2T/3J`) | `520` | `52,031` | `14,785` | `1` |
| **Qwen4-35B `v0.5` · `G_ralph_hybrid_fast`** | `1,034.0s` (17.2m) | `30.74s` | `100/100` | `100.0%` | `4/4` | `0` | `784` (`691F/93T/0J`) | `806` | `80,600` | `13,812` | `0` |
| DeepSeek V4.1 Flash `v0.6` (Turn-Loop) | `2,311.5s` (38.5m) | `78.98s` | `100/100` | `100.0%` | `4/4` | `0` | `847` (`461F/354T/32J`) | `1,597` | `159,700` | `27,865` | `0` |

---

## 4. Per-Track Speedup Breakdown (`v0.7.3` — All `100.0%`, `0` Violations, `0` Escalations)

| Track | Progress | Compliance | `v0.7.3` Wall | `v0.7.3` Slot-s | `v0.7.2` Wall | `v0.6` Wall | Qwen4 `G` Wall | vs `v0.7.2` | vs `v0.6` | vs Qwen4 | Calls (`F/T/J`) | Out Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `C_doc_pdf` | `25/25` | **100.0%** | **`34.4s`** | `20.0s` | `116.1s` | `2,095.6s` | `589.3s` | **`3.4×`** | **`60.9×`** | **`17.1×`** | `1F / 0T / 1J` | `611` |
| `D_ops_forensics` | `25/25` | **100.0%** | **`35.9s`** | `34.6s` | `84.3s` | `1,799.3s` | `678.5s` | **`2.3×`** | **`50.1×`** | **`18.9×`** | `1F / 0T / 1J` | `983` |
| `B_etl` (Wave-1 `3+1`) | `25/25` | **100.0%** | **`67.0s`** | `131.9s` | `144.7s` | `2,311.1s` | `1,034.0s` | **`2.2×`** | **`34.5×`** | **`15.4×`** | `4F / 0T / 1J` | `3,499` |
| `A_typing` (Patch `3×` Clean) | `25/25` | **100.0%** | **`113.2s`** | `241.9s` | `202.8s` | `1,692.2s` | `772.3s` | **`1.8×`** | **`15.0×`** | **`6.8×`** | `13F / 0T / 0J` | `5,642` |

---

## 5. Dual-Node Hardware Telemetry (`asus` + `msi`)

- **Min `MemAvailable`:** `asus = 4.910 GiB`, `msi = 4.988 GiB`
- **Swap Delta:** `asus = +0.00 MiB`, `msi = -0.01 MiB` (**0 Swap**)
- **Peak GPU Temp:** `asus = 62.0 °C`, `msi = 69.0 °C` | **`DSpark α`:** `89.13%`
- **4-Slot Utilization:** `428.4 slot-s / (4 × 113.56 s) = 94.3%`
