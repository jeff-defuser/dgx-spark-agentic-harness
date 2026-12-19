---
name: local-dsv41-long-jobs
description: Orchestrate multi-hour dirty work, batch extraction, file refactoring, and audit jobs on local DeepSeek-V4.1-Flash-1214 (2x DGX Spark TensorFold-Surgical TP=2) with 100% completion reliability using episodic fresh-context subagents, hybrid thinking split (worker-ds-high vs worker-ds-exec), and stateless spec-first blind diff verification. Use whenever delegating long, multi-item, or autonomous batch jobs to local DeepSeek V4.1 Flash.
---

# Local DeepSeek V4.1 Flash Long-Horizon Job Harness

Use this workflow whenever running long, multi-file, or multi-hour jobs on local `DeepSeek-V4.1-Flash-1214` (2x DGX Spark `TensorFold-Surgical`, `:18402/v1`, `512K` context, `TF_DSV41_SLOTS=4`) while keeping the main Pi session clean.

## Engine-Calibrated Rules (`v0.7` Code-First Turbo · `TensorFold-Surgical TP=2`)

1. **Cap parallel concurrency at `c <= 4`**: TensorFold-Surgical runs dual-Spark `TP=2` with `PARALLEL=4` (`TF_DSV41_SLOTS=4`) and `~4.9–7.3 GiB` free UMA headroom per node. Never fan out above `4` simultaneous workers.
2. **Modular Synthesize-Once -> Deterministic CPU Execute -> Escalate-on-Exception (`21.7×` fewer LLM calls)**: Never invoke an LLM per item just to run a verified helper script in a loop, and never cram 4 unrelated file formats into one `4,000`-token monolith. Decompose multi-format jobs into tiny `< 95`-line single-format parsers + 1 compact validator/loader synthesized in parallel, audit with `worker-ds-judge` + deterministic dry-run checks (non-null fields, PDF margin wrapping, mass-quarantine anomaly `< 45%`, traceback-tail diagnostics), and execute all remaining items in a deterministic Python/shell loop — waking DeepSeek **only** on exception (`100/100` in **`3.39m`** vs `38.5m` turn-loop and `17.2m` Qwen4).
3. **Fast-First (`thinking: off`) + Exception-Only `high` Escalation (`max_tokens >= 12288`)**:
   - On `DeepSeek-V4.1-Flash-1214`, `low`/`medium`/`high` all trigger unbounded multi-thousand-token CoT (`38–41s` even on 10-line helpers), while `thinking: off` runs at `60–108 tok/s` with `91.5%` HumanEval+.
   - Default to `worker-ds-exec` (`thinking: off`) for **both** clean code synthesis / mechanical typing AND verified runs; escalate to `worker-ds-high` (`thinking: high`, `max_tokens >= 12288` / `16384`) **only** when deterministic verification or `worker-ds-judge` fails twice, or on genuinely ambiguous root-cause debugging.
   - For multi-item episodes that genuinely require per-item LLM work, group **`3–5` homogeneous items (`< 28K–32K` ctx)** and never let `worker-ds-exec` silently patch a shared helper script on an unseen format without running `worker-ds-judge`.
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
