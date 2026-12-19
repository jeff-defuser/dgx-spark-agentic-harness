---
name: local-dsv41-long-jobs
description: Orchestrate multi-hour dirty work, batch extraction, file refactoring, and audit jobs on local DeepSeek-V4.1-Flash-1214 (2x DGX Spark TensorFold-Surgical TP=2) with 100% completion reliability using episodic fresh-context subagents, hybrid thinking split (worker-ds-high vs worker-ds-exec), and stateless spec-first blind diff verification. Use whenever delegating long, multi-item, or autonomous batch jobs to local DeepSeek V4.1 Flash.
---

# Local DeepSeek V4.1 Flash Long-Horizon Job Harness

Use this workflow whenever running long, multi-file, or multi-hour jobs on local `DeepSeek-V4.1-Flash-1214` (2x DGX Spark `TensorFold-Surgical`, `:18402/v1`, `512K` context, `TF_DSV41_SLOTS=4`) while keeping the main Pi session clean.

## Engine-Calibrated Rules (`TensorFold-Surgical TP=2`)

1. **Cap parallel concurrency at `c <= 4`**: TensorFold-Surgical runs dual-Spark `TP=2` with `PARALLEL=4` (`TF_DSV41_SLOTS=4`) and `~4.1–7.3 GiB` free UMA headroom per node. Never fan out above `4` simultaneous workers.
2. **Small homogeneous episodes (`3–5` items, `< 28K–32K` ctx)**: Empirical 96-item validation on DeepSeek V4.1 Flash showed `100.0%` compliance up to `~29K` context with `21%` fewer turns/item than 1-item resets. Keep the master checklist on disk and group `3–5` homogeneous items per episode (resetting before `32K`) instead of wiping after every single item.
3. **Hybrid thinking split (`high` on design/new-schema/code-edit -> `off` on verified runs only)**:
   - `worker-ds-high` (`thinking: high`, **`max_tokens >= 12288`**, recommended `16384` — empirical `B_etl`/`C_doc_pdf` runs reached `5,911–6,144` CoT tokens) is required for **Phase 1 initial script authoring (`< 150` lines), ANY new input schema/format, ANY edit to shared helper code, and debugging**.
   - `worker-ds-exec` (`thinking: off`) runs **Phase 3 routine batch episodes ONLY on already-verified formats without modifying helper scripts**. Disabling thinking on verified runs cuts output tokens by `~47%` (`1,883` vs `3,533` tok/item) and reaches `1.5×–2.0×` faster wall speed (`100.0%` tool JSON validity).
   - **Never edit a shared helper script under `thinking: off` when a new input format appears** (96-item validation caught a `100×` unit-conversion bug on `batch_002` HTML when `exec` edited a CSV helper without escalating to `high`).
4. **Spec-First Stateless Blind Judge (`worker-ds-judge`)**: When no pre-existing test suite covers the task, audit the initial helper script + Unit 1 output once with `worker-ds-judge` — reading the spec and writing independent invariants **before** reading worker code comments.

## Subagent Roster

| Subagent | Thinking | Role |
|---|---|---|
| `worker-ds-high` | `high` | Phase 1: Inspect 1 representative input, write modular `< 150`-line helper + verifier script (`<= 12` turns, zero invented filters), or debug a failed batch. |
| `worker-ds-judge` | `high` (read-only) | Phase 2: One-shot spec-first stateless audit of helper script / `git diff` + Unit 1 output against raw input sample. |
| `worker-ds-exec` | `off` | Phase 3: High-throughput episodic grind (`3–5` homogeneous items per fresh subagent `< 28K` ctx on already-verified formats; safe parallel fan-out **`c <= 4`** on disjoint output paths). |

## Standard 4-Step Execution Loop

1. **Create on-disk manifest & acceptance check**
   - Enumerate all work units into a manifest/ledger file on disk (e.g. `work/manifest.json` or `work/ledger.jsonl`).
   - Define a deterministic shell/Python verification gate (row count, schema check, `unittest`/`pytest`, hash/diff check).

2. **Bootstrap & verify on Unit 1 ONLY (`worker-ds-high` -> `worker-ds-judge`)**
   - Dispatch `worker-ds-high` on **1 representative unit** (`< 32K` context, `<= 12` turns) to author a clean `< 150`-line stdlib helper script + deterministic verifier script and produce Unit 1's output. Forbid invented filters not written in the spec.
   - If no pre-existing unit test covers the task, dispatch `worker-ds-judge` once with only: *(a)* task spec, *(b)* Unit 1 raw input + output path, and *(c)* helper script / diff. Fix any `FAIL` defect via `worker-ds-high` before scaling out.

3. **Grind remaining units episodically (`worker-ds-exec`, `c <= 4`)**
   - Dispatch fresh `worker-ds-exec` calls (`thinking: off`), **`3–5` homogeneous items** (`< 28K` context) per subagent on already-verified schemas/formats.
   - Enforce **strictly disjoint output files** per parallel worker and keep concurrent workers **`<= 4`**.
   - If any unit introduces a **new schema/format**, requires **editing the shared helper script**, or fails verification, escalate **that unit** to `worker-ds-high` (`max_tokens >= 12288`) + `worker-ds-judge`, verify, and then resume `worker-ds-exec`.

4. **Final deterministic gate (Orchestrator)**
   - Never trust subagent `STATUS: done` self-reports alone. Run the deterministic verification script across all outputs before reporting completion.
