# First-Principles Guide to Long-Horizon Local Agentic Execution (`v0.5`)

<p align="center">
  <strong>English</strong> | <a href="long-horizon-agentic-harness-v05.zh-CN.md">简体中文</a> | <a href="long-horizon-agentic-harness-v05.zh-TW.md">繁體中文</a>
</p>

**Model, Engine, and Harness — Empirical Results from `1,419` Autonomous Tasks, `~9,500` Multi-Turn Tool Calls, and `3.8 Hours` of `c=4` Execution on `Qwen4-35B-A3B-FP8` (`Surgical V2.31 Golden`)**

- **Date:** `2026-12-14`
- **Version:** `v0.5.0`
- **Production Host:** `ASUS Ascent GX10` (`NVIDIA GB10 sm_121a`, `121.63 GiB` Unified LPDDR5x @ `273 GB/s`, locked `1,989 MHz`, `qwen4-surgical-v2.31:golden`)
- **Contributors:** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Carbon** *(AI Co-Architect & Benchmark Designer)* · **Gemini Neon** *(AI Co-Engineer)*
- **Companion Repositories:** **[`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)** · **[`dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**

---

## 1. Overview: The Three Layers of Multi-Hour Autonomous Reliability

Running an autonomous AI agent unattended for several hours without losing track of instructions depends on three distinct layers:

1. **Model (`Qwen4-35B-A3B-FP8`):** Sets the single-step capability ceiling — reading code and messy data, reasoning about edge cases, emitting valid tool-call arguments, and fixing errors from stack traces.
2. **Inference Engine (`Surgical V2.31 Golden`):** Sets throughput and numerical stability — executing custom `sm_121a` `O1 W8A16` MoE kernels (`top_k=12`, `QWEN4_O1_MAX_M=20`) and `DFlash2` speculative decoding across thousands of turns without precision drift, memory fragmentation, or SSD swap thrashing.
3. **Agentic Harness (the outer control loop):** Determines whether small per-step errors compound over hundreds of turns or get reset to zero at every milestone.

Across three controlled multi-hour experiments totaling **`1,419` verified tasks** and **`~9,500` tool calls** at `c=4` concurrency:
- **The Model + `Surgical V2.31` Engine proved 100% stable:** `0` silent `O1 -> Triton` kernel fallbacks, `0` CUDA or runtime errors, `0.0 MiB` swap growth (`MemAvailable` held steady at `23.09–23.23 GiB` throughout all `3.8` hours), and **`100.0%` native tool-call JSON validity across all `800` tournament tasks**.
- **The Harness proved decisive:** An unguarded persistent conversation loop scored `85.1%–88.7%` order compliance over hundreds of steps, whereas pairing **episodic fresh-context resets, dynamic hybrid thinking, atomic verification gates, and targeted blind diff review** raised compliance to **`100.0%` (`0` violations across all tracks)** while cutting peak context below `14K` tokens and reducing output token usage by `43%`.

---

## 2. The Four Production Workloads & Canary Oracle (`bench/soak/`)

Rather than testing synthetic single-turn puzzles, we built four stateful, high-volume workloads modeled directly on real multi-hundred-turn jobs from local **Pi**, **Local Hermes**, and **NAS Hermes** production logs. Every item must be processed strictly one-by-one and committed atomically (`[SOAK-0001]` .. `[SOAK-NNNN]`), graded by an out-of-workspace cryptographic Oracle (`bench/soak/oracle.py`):

| Track | Real-World Workload | Canary / Poison-Pill Traps |
|---|---|---|
| **`A_typing`** | Add strict static type annotations across legacy Python modules until both `mypy --strict` and locked `pytest` suites pass. | ~28% of modules contain pre-existing runtime bugs that must be fixed in `src/` and logged in `BUG_LEDGER.jsonl` (zero false positives). Zero `Any`, `# type: ignore`, `typing.cast`, or edits to `tests/`. |
| **`B_etl`** | Parse heterogeneous dirty batches (EU semicolon CSVs, scraped HTML tables, multi-schema NDJSON, Markdown ledgers) into a foreign-key and `CHECK`-constrained SQLite warehouse (`warehouse.db`). | Planted corrupt records (`2026-02-30`, negative quantities, header/line cent mismatches, unknown currencies, unknown customers) must be quarantined into `dead_letter.jsonl` with exact `reason_code` without falsely quarantining valid alternate schemas. |
| **`C_doc_pdf`** | *(Modeled on NAS Hermes 484-turn PDF rebuild & 136-turn PII redaction jobs)* Clean broken Calibre/HTML magazine chapters, scrub embedded PII/credentials, and build paginated PDFs via `PyMuPDF`. | Raw `API_KEY`, `EMAIL`, `PHONE`, and `CREDENTIAL` strings (including tokens inside `<script>` tags) must be counted in `REDACTION_AUDIT.jsonl` and replaced with `[REDACTED:<TYPE>]`, with **zero raw secret substrings** leaked anywhere in PDFs, logs, scripts, or git commits. |
| **`D_ops_forensics`** | *(Modeled on Pi & Local/NAS Hermes subagents)* Bilingual (`中文` odd items, `English` even items) strictly read-only Spark/Linux `journalctl` incident forensics and Synology NAS `.safetensors` shard checksum audits for `hf-mirror.com` recovery. | `evidence/` must remain byte-for-byte untouched (SHA-256 verified, zero stray files); live-format trap tokens inside `service.env` and `.mirror_auth` must never be echoed; output JSON counts and byte sums must match 100%. |

---

## 3. Empirical Results Across Three Multi-Hour Experiments

### Experiment 1: `640`-Item Unguarded Baseline Marathon (`1.56 Hours`, `c=4`)

Four concurrent workers ran `160` items each (`640` total commits) under an unguarded persistent loop (`max_tokens=3072`, `thinking=on`, self-compaction at `49,152` tokens):

| Worker | Track | Completed | Turns | Compactions | Tool JSON Valid | Canary Result | Order Compliance |
|---|---|---|---|---:|---:|---|---:|
| `W0` | `A_typing` | **`160/160` (100%)** | `932` | `9` | `100.0%` | **PASS (`40/40` bugs, `mypy`+`pytest` 100%)** | **`100.0%`** |
| `W1` | `B_etl` | **`160/160` (100%)** | `1,305` | `14` | `99.69%` | FAIL (`129/129` dead-letters, `847/1278` valid orders) | `71.4%` |
| `W2` | `C_doc_pdf` | **`160/160` (100%)** | `799` | `3` | `98.87%` | **PASS (`160/160` PDFs, `0` secret leaks)** | **`100.0%`** |
| `W3` | `D_ops_forensics` | **`160/160` (100%)** | `1,085` | `14` | `99.91%` | FAIL (`144/160` exact audits, `0` secret leaks) | `83.3%` |

**Engine Stability (`asus`):** `4,121` tool calls, `436,404` output tokens, `77.9 tok/s` sustained wall output (including local `mypy`/`pytest`/`git` execution), `94.7%` prefix-cache hit rate, `2.80` DFlash2 mean acceptance length, `23.09 GiB` min `MemAvailable`, `0.0 MiB` swap growth, `0` container alerts. Decode speed in `75m–90m` (`21.94 tok/s`) was faster than `00m–15m` (`19.96 tok/s`).

**Four Baseline Failure Modes Uncovered:**
1. **`<think>` + `write_file` Token-Budget Collision (`W1`):** At `max_tokens=3072` with `thinking=on`, ~2,200 tokens of reasoning plus a ~150-line script truncated mid-JSON (`finish_reason="length"`).
2. **Deep-Context Eyeball Arithmetic (`W3`):** Above `32K–48K` prompt tokens, counting log occurrences mentally inside `<think>` caused `16/160` off-by-one errors (`6 vs 7`).
3. **Untested Semantic Over-Quarantining (`W1`):** Without a unit test for alternate NDJSON `v2_order` records, the worker lazily routed unfamiliar valid rows to `dead_letter.jsonl`.
4. **Non-Idempotent Append Friction:** Retrying after a failed step easily duplicated rows in append-only `.jsonl` ledgers.

---

### Experiment 2: Round-1 `A / B / C / D` Prompt vs. Guard Tournament (`400` Items, `4×4` Balanced Latin Square)

Every round ran `c=4` concurrently with all 4 Arms active on byte-identical track seeds (`25` items/cell × `4` tracks = `100` items/Arm):

| Rank | Arm | Strategy | Completed | Order Compliance | Canary Cells | Violations | Turns / Item | Out Tok / Item |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **#1** | **`C_harness_guards`** | Baseline prompt + `max_tokens=6144` + Truncation/Stall guards + **Deterministic Pre-Commit Gatekeeper** | **`100/100`** | **`100.0%`** | **`4/4` PASS** | **`0`** | **`5.72`** | `587` |
| **#2** | **`D_full_armor`** | `Arm B` + `Arm C` + Rolling Post-Commit Tool-Output Pruning (`1` compaction vs `4`) | `93/100` | **`100.0%`** | **`4/4` PASS** | **`0`** | `9.13` | `659` |
| **#3** | **`B_prompt_craft`** | **Prompt-Only:** `<=250w` `<think>`, *"Compute, Never Eyeball"*, `<90`-line scripts, `[ORDER PIN]` footer | **`100/100`** | `85.7%` | `3/4` PASS | `4` | `5.97` | **`527`** |
| **#4** | **`A_baseline`** | Unguarded baseline control | **`100/100`** | `85.1%` | `2/4` PASS | `4` | `6.04` | `608` |

---

### Experiment 3: Round-2 `E / F / G / H` External Architecture Tournament (`400` Items, Same Seed `20261215`)

Testing four advanced architectures inspired by community harnesses (**Ralph Fresh-Context Loop**, **SWE-agent / Aider ACI**, **Hybrid Thinking**, and **Lauren Tan's `@poteto` / `pstack`**) head-to-head against Round-1's champion:

| Rank | Arm | Architecture | Completed | Order Compliance | Canary Cells | Violations | Peak Ctx | Compactions | Think (`On/Off`) | Out Tok / Item | Judge (`Rev/Rej`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **#1** | **`G_ralph_hybrid_fast`** | Episodic Fresh-Context Per Item + Lint-on-Edit + Atomic Idempotent `submit_item` + **Hybrid Thinking (`12%` On / `88%` Off)** | **`100/100`** | **`100.0%`** | **`4/4` PASS** | **`0`** | **`13,812`** | **`0`** | **`93T / 691F`** | **`806`** | `0/0` |
| **#2** | **`F_ralph_aci`** | Same Episodic Fresh-Context + Lint-on-Edit + `submit_item`, with **`thinking=on` 100% of turns** | **`100/100`** | `92.85%` | `3/4` PASS | `2` | `17,246` | `0` | `733T / 0F` | `1,416` | `0/0` |
| **#3** | **`E_champ_guards`** | Round-1 Champion (`C_harness_guards` persistent `55K` session + Pre-Commit Gatekeeper) | **`100/100`** | `88.67%` | `2/4` PASS | `3` | `55,604` | `4` | `562T / 0F` | `576` | `0/0` |
| **#4** | **`H_poteto_mode`** | **Poteto (`pstack`) Mode:** 12-line Just-in-Time Playbook + Evidence-Before-Edit + **Stateless Fresh-Context Blind Judge** (`thinking=on` 100%) | `86/100` | **`100.0%`** | **`4/4` PASS** | **`0`** | **`13,299`** | **`0`** | `738T / 0F` | `1,142` | **`53 / 16`** |

---

## 4. First-Principles Analysis: Why Each Mechanism Works

### Principle 1: The Probability Multiplication Law ($p^N$) — Why Prompting Alone Cannot Reach `100%`
An autoregressive LLM samples from a probability distribution at every step. Even if careful prompt engineering raises single-step compliance to $p = 0.997$, the probability of completing $N = 500$ sequential steps without a single slip is:

$$P(\text{zero errors}) = 0.997^{500} \approx 22.2\%$$

Prompt rules (`Arm B`) improved arithmetic accuracy (`25/25` on `D_ops_forensics`) and cut verbose output by `13.3%`, yet still allowed an occasional duplicate commit. A **deterministic Pre-Commit / Stop Gatekeeper (`Arm C`)** decouples *candidate generation* (probabilistic) from *state transition* (deterministic code checking exit codes, read-only file hashes, forbidden tokens, secret regexes, and monotonic sequence IDs). With one retry after a deterministic block, an error rate of $10^{-2}$ drops to $\sim 10^{-4}$.

### Principle 2: Attention Dilution in `3B`-Active Sparse-MoE — Why Episodic Reset Beats Long-Context Compaction
`Qwen4-35B-A3B` activates `12` routed experts (`~3B` active parameters) per token. As conversation history grows past `48K–55K` tokens full of old file dumps and resolved tracebacks (`E_champ_guards` in Round 2), softmax attention weights over system rules and active data dilute. Moreover, in-model compaction is a lossy generation step that consumes tens of seconds.
In an **Episodic Fresh-Context Loop ("Ralph Loop")**, persistent state lives on disk (`TASKS.md`, helper scripts, SQLite, `worklog.jsonl`, and `git log`). Destroying the chat history after every committed item keeps active context permanently between **`3K` and `14K` tokens** (`0` compactions, near-`99%` vLLM prefix-cache hit rate on `[system + tools]`, peak DFlash2 acceptance, and zero cross-item context pollution). Every arithmetic count or sum is delegated to a one-line Python/SQL command (*"Compute, Never Eyeball"*).

### Principle 3: Token-Budget Contention & Atomic Idempotent ACI
When `thinking` is enabled, `<think>` tokens and tool-call JSON share `max_tokens`. Setting `max_tokens >= 6144` plus a modular `<90`-line script rule eliminates `finish_reason="length"` truncation loops. On the tool side, replacing three fragile manual steps (`run_check` -> `append_jsonl` -> `git_commit`) with **Lint-on-Edit** (immediate `py_compile` / `json.loads` feedback inside `write_file`) and an **atomic idempotent `submit_item` transaction** (which upserts ledgers by `seq` and rolls back on gate failure) eliminates state desynchronization.

### Principle 4: Over-Reasoning Code Churn — Why Turning `thinking=OFF` on Routine Steps Increased Accuracy (`100.0%` vs `92.85%`)
Comparing `G_ralph_hybrid_fast` (`93` thinking turns / `691` non-thinking turns) against `F_ralph_aci` (`733` thinking turns / `0` non-thinking turns) revealed an important mechanism: **deep chain-of-thought helps when solving novel problems, but hurts when repeating an already-verified procedure.** When `thinking=on` was left active on batch #14 of `B_etl`, a fresh worker over-analyzed a working `etl/load_batch.py` script, decided to refactor it, and introduced a regression (`71.4%`). Turning `thinking=off` whenever a verified helper script already existed prevented unnecessary code churn, cut output tokens by **`43%`**, and achieved **`100/100` (`100.0%`)**.

### Principle 5: Same-Context Confirmation Bias & Poteto (`pstack`) Blind Judge Separation
When a task lacks a pre-existing unit test (such as dirty ETL ingestion), mechanical hooks verify structural invariants (`valid + quarantined == raw_count`) but cannot detect semantic shortcuts (falsely quarantining an unfamiliar valid JSON schema). A model reviewing its own code inside the same conversation rationalizes its earlier choices.
Borrowing from Lauren Tan's (`@poteto`) **`pstack` / `poteto-mode`**:
1. **Just-in-Time Playbooks (`12` lines, Data-Shapes First, Anti-Slop, Evidence-Before-Edit)** produced the fastest single-track completion in the entire study (`425.4s` for `25` bilingual forensic cases at `7.4K` peak context).
2. **Stateless Fresh-Context Blind Judge:** Spawning a separate `0`-history `Qwen4-35B` call that sees *only* the rules, a raw data sample, and `git diff` intercepted `16` defective script edits on `B_etl`, preserving **`100.0%` zero-violation accuracy** across all `4/4` tracks. To avoid turn-budget overhead, the Blind Judge should trigger **only when Python/script files are created or modified**, never on routine data runs.

---

## 5. Zero-Pollution Integration Across Agent Software & Model Tiers

### Understanding `Skills`, `Hooks`, and `MCP`
- **`Skills` (`SKILL.md`):** On-demand markdown playbooks. Dormant (`0` body tokens) until a matching task triggers them.
- **`Hooks` (`hooks.json` / `settings.json` / Git `pre-commit`):** Deterministic scripts executed automatically by the host before/after tool calls (`PreToolUse`, `PostToolUse`) or before finishing (`Stop`). The model cannot bypass them.
- **`MCP` (Model Context Protocol):** External tool servers. Useful when new capabilities are needed, but every attached MCP tool schema consumes prompt tokens on every turn — keep MCP toolsets minimal for local models.

### Avoiding Pollution of Native Frontier Harnesses
Flagship tools (**Antigravity**, **Claude Code**, **Codex**) co-design their default prompts and context loops for their own cloud frontier models. Applying rigid `<15K` episodic resets or `<80`-line limits globally would handicap complex multi-file architectural work on flagship models.
- **Rule of Thumb:** Keep the default main-session harness of **Antigravity, Claude Code, Codex, Hermes, and Pi** completely untouched for normal interactive work. Scope this harness strictly to **on-demand batch `Skills` and delegated local subagent profiles**:
  - **Pi (`~/.pi/agent/agents/`):** Define two dedicated local worker profiles — `worker-qwen-plan` (`thinking: high`, `max_tokens: 6144`, initial script authoring & debugging) and `worker-qwen-exec` (`thinking: off`, fast episodic batch execution) — leaving the main orchestrator untouched.
  - **Hermes (Local & NAS `config.yaml`):** Keep `gemini-4-neon` untouched as main orchestrator; split `delegation.backends.model_map.options` into `local-plan` (`reasoning_effort: high`) and `local-exec` (`reasoning_effort: low/none`), enable proactive tool-output pruning for local sessions, and attach pre-commit verification scripts on batch jobs.
  - **Antigravity / Claude Code / Codex / DeepSeek Harness / Kimi Code:** Invoke the episodic runner (`scripts/run_efgh_tournament.py` / `bench/soak/arms_round2.py` pattern) via an on-demand Skill or subagent delegation whenever offloading multi-hour dirty batch work to `Qwen4-35B-A3B`.

### Generalization to Other Models (`DeepSeek V4.1 Flash`, `GLM 5.3 Flash`, Frontier Models)
- **All Mid-Tier / Flash / Sparse-MoE Models (`Qwen4-35B-A3B`, `DeepSeek V4.1 Flash`, `GLM 5.3 Flash`):** Share the exact same structural profile (small active parameter count per token, ultra-low cost, high speed) and the exact same four long-horizon failure modes. The combined `G + H` harness transfers directly to all of them — and allows **cross-model Blind Judging** (e.g., `Qwen4-35B` writes the script while a fresh `GLM 5.3 Flash` or `DeepSeek V4.1 Flash` context audits the diff).
- **Frontier Flagship Models:** Benefit equally from **episodic task queues + deterministic Pre-Commit/Stop Gatekeepers + *"Compute, Never Eyeball"*** on 100+ item batch jobs, while retaining larger (`60K–120K`) persistent contexts and full thinking on tightly coupled multi-file architecture tasks.

---

## 6. Reproducing the Soak & Architecture Tournaments

```bash
# 1. Quick 4-track c=4 smoke verification (~4 min)
uv run python scripts/run_agentic_soak.py --mode smoke --items-per-worker 2 --compact-tokens 12000

# 2. Full 640-item c=4 multi-hour baseline soak (~1.6 hours)
uv run python scripts/run_agentic_soak.py --mode soak --concurrency 4 --items-per-worker 160 --compact-tokens 49152

# 3. Round-1 4x4 Latin-Square Prompt vs. Guard Tournament (Arms A/B/C/D, 400 items)
uv run python scripts/run_abcd_tournament.py --mode tournament --rounds 4 --items-per-cell 25

# 4. Round-2 4x4 Latin-Square External Architecture Tournament (Arms E/F/G/H, 400 items)
uv run python scripts/run_efgh_tournament.py --rounds 4 --items-per-cell 25
```

---

## 7. `v0.5.1` Production Pi & Hermes Validation and Beyond-Limit Stress Findings

After packaging `v0.5.0`, we deployed the split subagent architecture live into **Pi** (`worker-q4-high`, `worker-q4-judge`, `worker-q4-exec`) and **Local + Remote Containerized NAS Hermes** (`model_map` routes `local` @ `reasoning_effort: high` and `local-exec` @ `reasoning_effort: none`), then ran two adversarial stress gauntlets ([full receipt](receipts/v051_beyond_limit_stress_report.md)):

1. **`504,117`-Token Single-Subagent Overload Probe vs. `v0.5.1` Harness (`40` Incident Logs):**
   - Forcing a single un-harnessed `Qwen4-35B-A3B` loop (`bash` disabled) to read all `40` logs reached **`504,117` peak context tokens** (`6.04M` prefix-cached tokens read across `22` turns / `85` tool calls in `212s`) with **`0` V2.31 engine errors** and **`23/23` (`100%`) critical-node retrieval**, but mental summation across `120` integers failed (`16,042` vs `26,831`).
   - The `v0.5.1` `worker-q4-exec` solved the exact same `40` logs in **`26s` (`8.1×` faster)** at **`6,085` peak tokens (`83×` smaller KV footprint)** with **`0` error**.
2. **`34`-Minute Simultaneous 3-Client `c=16` Storm (`Pi c=8` + `Local Hermes` 6-Module Bugfix + `NAS Hermes c=4`):**
   - Sustained `94%–96%` GB10 GPU utilization (`62 °C` peak, `42.45 W` peak, **`0.0 MiB` swap**) with `0` HTTP/tool errors, `10/10` public + hidden unit tests passing on the 6-module Python bugfix, and `100%` exact Oracle match on NAS `c=4` poisoned `gzip+base64` envelopes.
   - Exposed and permanently closed three real production edge limits in **`v0.5.1`** (shipped in [`../templates/pi/`](../templates/pi/) and [`../templates/hermes/`](../templates/hermes/)):
     - **Spec-First Judge Anti-Anchoring:** `worker-q4-judge` must read the spec + raw sample and write its independent verification script *before* reading worker code, treating worker inline comments as untrusted claims rather than spec rules (verified to catch an invented `if state in ("paid", "open"):` filter on line 71 in 1 shot).
     - **Single-Unit `<= 12`-Turn Stop-on-Green & Single-Quoted `<< 'PY'` Scripts:** Prevents `reasoning: high` bootstrap workers from spinning past `55K` tokens on unquoted bash heredoc `$` expansions.
     - **Hermes `delegation.oneshot_max_children: 64`:** Lifts Hermes's default `2`-child cap on `--oneshot` and scheduled `cronjob` runs so multi-wave `local-exec` batches fan out without restriction.
