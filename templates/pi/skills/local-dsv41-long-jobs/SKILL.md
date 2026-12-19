---
name: local-dsv41-long-jobs
description: Orchestrate multi-hour dirty work, batch extraction, file refactoring, and audit jobs on local DeepSeek-V4.1-Flash-1214 (2x DGX Spark TensorFold-Surgical TP=2) with 100% completion reliability using v0.7.3 Code-First Turbo patterns, hybrid thinking split (worker-ds-high vs worker-ds-exec), and stateless spec-first blind diff verification. Use whenever delegating long, multi-item, or autonomous batch jobs to local DeepSeek V4.1 Flash.
---

# Local DeepSeek V4.1 Flash Long-Horizon Job Harness (`v0.7.3`)

Use this workflow whenever running long, multi-file, or multi-hour jobs on local `DeepSeek-V4.1-Flash-1214` (2x DGX Spark `TensorFold-Surgical`, `:18402/v1`, `512K` context, `TF_DSV41_SLOTS=4`) while keeping the main Pi session clean.

## Engine-Calibrated Rules (`v0.7.3` Sub-2-Min Turbo · `TensorFold-Surgical TP=2`)

1. **Cap parallel concurrency at `c <= 4`**: TensorFold-Surgical runs dual-Spark `TP=2` with `PARALLEL=4` (`TF_DSV41_SLOTS=4`) and `~4.9–7.3 GiB` free UMA headroom per node. Never fan out above `4` simultaneous workers.
2. **Wave-1 Modular Synthesize-Once -> Deterministic CPU Execute -> Escalate-on-Exception (`38.5×` fewer LLM calls)**: Never invoke an LLM per item just to run a verified helper script in a loop, and never cram 4 unrelated file formats into one `4,000`-token monolith. Group compact parsers + 1 loader (exporting shared helpers like `to_cents`) into `<= 4` parallel calls fitting Wave 1, audit the **untruncated** code with `worker-ds-judge` + deterministic dry-run checks (non-null fields, PDF margin & ligature-free `css="* { font-family: monospace; }"` check, mass-quarantine anomaly `< 45%`), and execute remaining items in a deterministic Python/shell loop — waking DeepSeek **only** on exception (`100/100` in **`113.6s` / `1.89m`** vs `38.5m` turn-loop and `17.2m` Qwen4).
3. **Fast-First (`thinking: off`) + Bounded `thinking_budget` (`512–1024`) & Exception-Only `high` Escalation (`max_tokens >= 12288`)**:
   - On `DeepSeek-V4.1-Flash-1214`, `minimal`/`low`/`medium`/`high` all allow unbounded CoT (`>1,000` reasoning tokens on hard prompts), while `thinking: off` runs at `60–108 tok/s` with `91.5%` HumanEval+, and TensorFold's top-level `"thinking_budget": 512..1024` hard-caps reasoning tokens cleanly (`N+1`) in API harnesses.
   - Use `worker-ds-exec` (`thinking: off`) for clean code synthesis, minimal line-patch edits, and verified batch runs; use `worker-ds-high` (`thinking: high`, default main subagent, `max_tokens >= 12288` / `16384`) for complex planning, ambiguous root-cause debugging, new formats, or after deterministic verification / `worker-ds-judge` fails.
   - For multi-item episodes that genuinely require per-item LLM edits, prefer minimal line patches over full-file rewrites, group **`3–5` clean homogeneous items (`< 28K–32K` ctx)** per worker while isolating buggy items `1`-per-worker, and never let `worker-ds-exec` silently patch a shared helper script on an unseen format without running `worker-ds-judge`.
4. **Spec-First Stateless Blind Judge (`worker-ds-judge`)**: When no pre-existing test suite covers the task, audit the **complete untruncated** helper script(s) + Unit 1 output once with `worker-ds-judge` — reading the spec and writing independent invariants **before** reading worker code comments.

## Subagent Roster

| Subagent | Thinking | Role |
|---|---|---|
| `worker-ds-high` | `high` | Default main subagent: complex planning, initial helper-script authoring (`< 120` lines), new formats, and debugging failed batches (`<= 12` turns, zero invented filters). |
| `worker-ds-judge` | `high` (read-only) | One-shot spec-first stateless audit of untruncated helper scripts / `git diff` + Unit 1 output against raw input samples. |
| `worker-ds-exec` | `off` | High-throughput fast-first synthesis & episodic grind (`3–5` clean homogeneous items per fresh subagent `< 28K` ctx; safe parallel fan-out **`c <= 4`** on disjoint output paths). |

## Standard 4-Step Execution Loop

1. **Create on-disk manifest & acceptance check**
   - Enumerate all work units into a manifest/ledger file on disk (e.g. `work/manifest.json` or `work/ledger.jsonl`).
   - Define a deterministic shell/Python verification gate (row count, schema check, `unittest`/`pytest`, hash/diff check).

2. **Bootstrap & verify on Unit 1 ONLY (`worker-ds-exec` / `worker-ds-high` -> `worker-ds-judge`)**
   - Dispatch `worker-ds-exec` (for clean specs) or `worker-ds-high` (for complex/ambiguous specs) on **1 representative unit** (`< 32K` context, `<= 12` turns) to author compact `< 95`-line stdlib helpers + deterministic verifier script and produce Unit 1's output. Forbid invented filters not written in the spec.
   - If no pre-existing unit test covers the task, dispatch `worker-ds-judge` once with only: *(a)* task spec, *(b)* Unit 1 compact raw input + output path, and *(c)* **untruncated** helper script / diff. Fix any `FAIL` defect via `worker-ds-high` before scaling out.

3. **Grind remaining units deterministically or episodically (`worker-ds-exec`, `c <= 4`)**
   - Run verified deterministic scripts directly on CPU item-by-item; for LLM-required items, dispatch fresh `worker-ds-exec` calls (`thinking: off`), **`3–5` homogeneous items** (`< 28K` context) per subagent using minimal patches.
   - Enforce **strictly disjoint output files** per parallel worker and keep concurrent workers **`<= 4`**.
   - If any unit introduces a **new schema/format**, requires **editing the shared helper script**, or fails verification, escalate **that unit** to `worker-ds-high` (`max_tokens >= 12288`) + `worker-ds-judge`, verify, and then resume `worker-ds-exec`.

4. **Final deterministic gate (Orchestrator)**
   - Never trust subagent `STATUS: done` self-reports alone. Run the deterministic verification script across all outputs before reporting completion.
