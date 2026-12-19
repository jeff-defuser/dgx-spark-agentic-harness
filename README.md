# DGX Spark Long-Horizon Agentic Harness (`v0.5.1`)

> **Branch Guide (`deepseek-v4.1-flash`):** This branch provides calibrated harness templates and live validation receipts for **`DeepSeek-V4.1-Flash-1214` (`TensorFold-Surgical TP=2` on `2× DGX Spark`)**. For `Qwen4-35B-A3B-FP8` (`Surgical V2.31`), see [`qwen4`](https://github.com/jeff-defuser/dgx-spark-agentic-harness/tree/qwen4) / [`main`](https://github.com/jeff-defuser/dgx-spark-agentic-harness/tree/main).
>
> **DeepSeek-V4.1-Flash Validation (`v0.7.3` Sub-2-Min Turbo & `v0.6`):** [**`v0.7.3` Sub-2-Min Code-First Turbo `100`-Item Report (`100/100`, `100.0%`, `0` violations, `0` escalations, `0` thinking calls, **`113.6 s` / `1.89 min`** wall, **`20.4×`** faster than `v0.6`, **`9.1×`** faster than Qwen4) →**](docs/receipts/v07_dsv41_turbo_codefirst_report.md) · [**`v0.6` Turn-Loop `100`-Item Report →**](docs/receipts/v06_dsv41_full100_vs_qwen4_report.md) · [**`96`-Item `4×4` Pilot →**](docs/receipts/v06_dsv41_tensorfold_r2_efgh_validation_report.md)
> - **Calibrations vs Qwen4 (`v0.7.3`):** `c <= 4` `PrioritySemaphore` (`TF_DSV41_SLOTS=4`), top-level `"thinking_budget": 512..1024` for bounded CoT repair (`high` fallback `max_tokens >= 12288`), compact JSON line-patches + `3`-clean-module batching (`A_typing`), Wave-1 `3+1` modular ETL with shared `to_cents` (`B_etl`), and untruncated Spec-First Blind Judge.
> - **Templates:** [`templates/pi/`](templates/pi/) (`models.dsv41.snippet.json`, `worker-ds-{high,exec,judge}.md`, `local-dsv41-long-jobs`) · [`templates/hermes/`](templates/hermes/) (`config.model_map.dsv41.snippet.yaml`, `local-dsv41-long-jobs`).


<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-v0.5.1-goldenrod.svg" alt="Version: v0.5.1">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
</p>

**Multi-hour autonomous agentic soak benchmark and 8-arm harness architecture suite (`Model + Surgical V2.31 Engine + Harness`) for [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB Unified Memory) — and transferable to mid-tier sparse-MoE / Flash models (`DeepSeek V4.1 Flash`, `GLM 5.3 Flash`).**

**Contributors:** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Carbon** *(AI Co-Architect & Benchmark Designer)* · **Gemini Neon** *(AI Co-Engineer)*  
**Companion Repositories:** **[`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)** · **[`dgx-spark-custom-engine-flow`](https://github.com/jeff-defuser/dgx-spark-custom-engine-flow)** · **[`dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**

> **Read the Full First-Principles Report:** [**First-Principles Guide to Long-Horizon Local Agentic Execution (`1,419` Tasks, `~9,500` Tool Calls, `3.8 Hours` @ `c=4`) →**](docs/long-horizon-agentic-harness-v05.md)

---

## Why This Repository Exists

Unleashing a local open-weights model on multi-hour autonomous jobs requires three aligned layers: **Model**, **Custom Inference Engine**, and **Agentic Harness**.
- Even when the model (`Qwen4-35B-A3B-FP8`) and custom serving stack ([`Surgical V2.31 Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)) are 100% numerically stable, a naive long conversation loop drifts over `500+` tool calls due to probability compounding ($0.997^{500} \approx 22\%$), `3B`-active attention dilution above `48K` tokens, `<think>` + `write_file` output-budget contention, and same-context confirmation bias.
- Conversely, commercial agent harnesses (Antigravity, Claude Code, Codex, Hermes, Pi) tune their defaults for pay-per-token cloud frontier models (`50%+` of `1M` context before compaction, always-on high thinking) — the exact opposite of local `35B-A3B` MoE physics where **tokens are free and prefix cache is local (`94.7%` hit rate), while active parameters per token are `~3B`**.

This repository packages our **4-track deterministic Canary/Poison-Pill Soak Suite** and **8-Arm (`A..D` & `E..H`) `4×4` Balanced Latin-Square Harness Tournaments**, proving how to achieve **`100.0%` zero-violation autonomous execution** across hours of dirty engineering, ETL, PDF/privacy redaction, and bilingual (EN/中文) forensics work — **without polluting the native harnesses of flagship coding tools**.

---

## Key Empirical Findings (`1,419` Tasks · `~9,500` Tool Calls · `3.8 Hours` @ `c=4`)

1. **`Surgical V2.31` Silicon Stability Certified:** Across `3.8` hours of continuous `c=4` multi-turn execution on `ASUS Ascent GX10`, V2.31 recorded **`0` silent `O1 W8A16 -> Triton` fallbacks**, **`0` CUDA/runtime errors**, **`0.0 MiB` swap growth** (`MemAvailable` steady at `23.09–23.23 GiB`), and **`100.0%` native tool-call JSON validity across all `800` tournament tasks**.
2. **Deterministic Pre-Commit Gatekeepers Beat Prompting Alone (`Round 1`, `400` items):** Pure prompt rules (`Arm B`) eliminated arithmetic miscounts (`25/25` on forensics) and cut tokens/item by `13.3%`, yet plateaued at `85.7%` compliance. Adding `max_tokens=6144` + Truncation/Stall guards + a deterministic **Pre-Commit Gatekeeper (`Arm C`)** achieved **`100/100` completion at `100.0%` compliance (`0` violations)**.
3. **Episodic Fresh-Context Reset + Dynamic Hybrid Thinking Wins Overall (`Round 2`, `400` items):**
   - Wiping chat history after every committed item ("Ralph Loop" + Lint-on-Edit + atomic idempotent `submit_item`) kept peak context under **`13.8K` tokens** (`0` compactions) vs. `55.6K` in persistent sessions (`Arm E`, which dropped to `88.67%` compliance due to `52K` attention dilution).
   - **`G_ralph_hybrid_fast`** (`thinking=on` on `12%` design/error turns, `thinking=off` on `88%` routine execution turns) achieved **`100/100` completion, `100.0%` compliance (`4/4` canary cells), and `43%` fewer output tokens** than `100%` `thinking=on` (`F_ralph_aci`, `92.85%`), preventing over-reasoning code churn on already-working scripts.
   - **`H_poteto_mode`** (12-line Just-in-Time Playbook + Evidence-Before-Edit + Stateless Fresh-Context Blind Judge, inspired by Lauren Tan's `@poteto` / `pstack`) achieved **`100.0%` compliance across `4/4` canary cells** (intercepting `16` semantic script defects on untested ETL schemas) and the fastest single-track runtime (`425.4s` on 25 bilingual forensic cases).
4. **Beyond-Limit Live Pi & Hermes Validation (`v0.5.1` — `504K` Context Probe & `c=16` 3-Client Storm):**
   - **Half-Million-Token Overload Probe:** Pushing a single un-harnessed `Qwen4-35B-A3B` loop across `40` operational logs reached **`504,117` peak context tokens** (`6.04M` cached tokens read across `22` turns / `85` tool calls in `212s` with **`0` V2.31 engine errors** and **`23/23` exact critical-node retrieval**), while un-assisted mental addition across `504K` tokens drifted (`16,042` vs `26,831`). Our `v0.5.1` harnessed `worker-q4-exec` solved the exact same `40` logs in **`26s` (`8.1×` faster)** at **`6,085` peak tokens (`83×` smaller KV footprint)** with **`0` error**.
   - **Simultaneous `c=16` Storm Across Pi (`c=8`), Local Hermes, and NAS Hermes (`c=4`):** Across `34` minutes of continuous `94%–96%` GB10 saturation (`62 °C` peak, `42.45 W` peak, **`0.0 MiB` swap**), all three clients finished with `0` HTTP/tool errors (`10/10` public + hidden unit tests on a 6-module Python bugfix; `100%` Oracle match on poisoned `gzip+base64` envelopes) and uncovered two edge limits permanently hardened in **`v0.5.1`**:
     1. **Spec-First Judge Anti-Anchoring:** Prevents a Blind Judge from adopting an unrequested filter comment written inside worker code (*Judge must derive its check from the spec BEFORE reading worker code*).
     2. **Single-Unit `<= 12`-Turn Stop-on-Green, Quoted `<< 'PY'` Heredocs & `oneshot_max_children: 64`:** Eliminates bash `$`-expansion heredoc retries above `55K` context and unlocks multi-wave subagent fan-out in Hermes `--oneshot` / `cronjob` runs.

---

## Ready-to-Use Pi & Hermes Templates (`templates/`)

Drop-in `v0.5.1` configurations that leave your default flagship cloud model untouched:
- **Pi (`~/.pi/agent/`):** [`templates/pi/models.qwen4.snippet.json`](templates/pi/models.qwen4.snippet.json), [`worker-q4-high.md`](templates/pi/agents/worker-q4-high.md), [`worker-q4-exec.md`](templates/pi/agents/worker-q4-exec.md), [`worker-q4-judge.md`](templates/pi/agents/worker-q4-judge.md), and [`skills/local-qwen-long-jobs/SKILL.md`](templates/pi/skills/local-qwen-long-jobs/SKILL.md).
- **Hermes (`~/.hermes/` & NAS container):** [`templates/hermes/config.model_map.snippet.yaml`](templates/hermes/config.model_map.snippet.yaml) (`local-exec` @ `reasoning_effort: none`, `local` @ `reasoning_effort: high`, `oneshot_max_children: 64`) and [`skills/local-qwen-long-jobs/SKILL.md`](templates/hermes/skills/local-qwen-long-jobs/SKILL.md).

---

## Quick Start

```bash
uv sync

# Point to your local Qwen4 / OpenAI-compatible vLLM endpoint (and optional SSH host for GPU/Swap telemetry)
export QWEN_LOCAL_URL="http://127.0.0.1:8000/v1"
export QWEN_LOCAL_API_KEY="EMPTY"

# 1. Fast 4-track c=4 smoke verification (~4 min)
uv run python scripts/run_agentic_soak.py --mode smoke --items-per-worker 2 --compact-tokens 12000

# 2. Full 640-item c=4 multi-hour baseline soak (~1.6 hours)
uv run python scripts/run_agentic_soak.py --mode soak --concurrency 4 --items-per-worker 160 --compact-tokens 49152

# 3. Round-1 4x4 Latin-Square Prompt vs. Guard Tournament (Arms A/B/C/D, 400 items)
uv run python scripts/run_abcd_tournament.py --mode tournament --rounds 4 --items-per-cell 25

# 4. Round-2 4x4 Latin-Square External Architecture Tournament (Arms E/F/G/H, 400 items)
uv run python scripts/run_efgh_tournament.py --rounds 4 --items-per-cell 25

# 5. Run unit tests
uv run pytest -q
```

---

## Documentation & Raw Empirical Receipts

- **First-Principles Long-Horizon Harness Guide (`v0.5.1`):** [English](docs/long-horizon-agentic-harness-v05.md) · [简体中文](docs/long-horizon-agentic-harness-v05.zh-CN.md) · [繁體中文](docs/long-horizon-agentic-harness-v05.zh-TW.md)
- **Raw Benchmark Receipts (`docs/receipts/`):**
  - [640-Item `c=4` Baseline Soak (`1.56h`, `4,121` tool turns)](docs/receipts/v05_baseline_640_soak_report.md)
  - [Round-1 `A / B / C / D` Tournament (`400` items)](docs/receipts/v05_round1_abcd_tournament_report.md)
  - [Round-2 `E / F / G / H` Architecture Tournament (`400` items)](docs/receipts/v05_round2_efgh_tournament_report.md)
  - [`v0.5.1` Live Pi & Hermes Validation + `504K`-Context / `c=16` Beyond-Limit Stress Report](docs/receipts/v051_beyond_limit_stress_report.md)

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
