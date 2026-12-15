---
name: local-qwen-long-jobs
description: Orchestrate multi-hour dirty work, batch extraction, file refactoring, and audit jobs on local Qwen4-35B-A3B with 100% completion reliability using episodic fresh-context subagents, hybrid thinking split (worker-q4-high vs worker-q4-exec), and stateless spec-first blind diff verification. Use whenever delegating long, multi-item, or autonomous batch jobs to local Qwen4.
---

# Local Qwen4 Long-Horizon Job Harness (v0.5.1)

Use this workflow whenever running long, multi-file, or multi-hour jobs on local `Qwen4-35B-A3B` (DGX Spark) while keeping the main Pi session clean.

## Why This Pattern Works on `Qwen4-35B-A3B` (3B Active MoE)

Empirical soak & beyond-limit stress benchmarks (`1,460+` tasks, `504K`-context overload probe, and `c=16` multi-client storm) on DGX Spark established three physical rules:
1. **Fresh `< 15K` episodes beat long sessions**: Even though V2.31 handles `504K` context tokens with zero engine errors, mental arithmetic across huge contexts drifts on `3B` active parameters. Keep the master checklist on disk and spawn **fresh subagents per item or small batch**.
2. **Hybrid thinking split (`high` -> `off`)**:
   - `worker-q4-high` (`thinking: high`) is needed only for **initial script authoring, investigation, and debugging** (`~12%` of turns).
   - `worker-q4-exec` (`thinking: off`) must run **routine batch episodes** (`~88%` of turns). Keeping thinking ON during repetitive execution causes "overthinking code churn" and wastes `43%–90%` output tokens.
3. **Spec-First Stateless Blind Judge (`worker-q4-judge`)**: When a job lacks a pre-existing test suite, audit the initial helper script + first sample output once with `worker-q4-judge` — reading the spec and writing independent invariants **before** reading worker code comments (prevents Code-Comment Anchoring).

## Subagent Roster

| Subagent | Thinking | Role |
|---|---|---|
| `worker-q4-high` | `high` | Phase 1: Inspect 1 representative input, write modular `< 90`-line helper + verifier script (`<= 12` turns, zero invented filters), or debug a failed batch. |
| `worker-q4-judge` | `high` (read-only) | Phase 2: One-shot spec-first stateless audit of helper script / `git diff` + Unit 1 output against raw input sample. |
| `worker-q4-exec` | `off` | Phase 3: High-throughput episodic grind (`1` item or small batch per fresh subagent; safe parallel fan-out `c <= 8` on disjoint output paths). |

## Standard 4-Step Execution Loop

1. **Create on-disk manifest & acceptance check**
   - Enumerate all work units into a manifest/ledger file on disk (e.g. `work/manifest.json` or `work/ledger.jsonl`).
   - Define a deterministic shell/Python verification gate (row count, schema check, `unittest`/`pytest`, hash/diff check).

2. **Bootstrap & verify on Unit 1 ONLY (`worker-q4-high` -> `worker-q4-judge`)**
   - Dispatch `worker-q4-high` on **1 representative unit** (not 4+ shards at once — keep bootstrap `< 25K` context and `<= 12` turns) to author a clean `< 90`-line stdlib helper script + deterministic verifier script and produce Unit 1's output. Forbid invented filters not written in the spec.
   - If no pre-existing unit test covers the task, dispatch `worker-q4-judge` once with only: *(a)* task spec, *(b)* Unit 1 raw input + output path, and *(c)* helper script / diff. Instruct the judge to derive its check from the spec **before** reading worker code comments. Fix any `FAIL` defect via `worker-q4-high` before scaling out.

3. **Grind remaining units episodically (`worker-q4-exec`, `c <= 4..8`)**
   - Dispatch fresh `worker-q4-exec` calls (`thinking: off`), `1` unit or small batch (`< 15K` context) per subagent.
   - Enforce **strictly disjoint output files** per parallel worker (merge into a single summary/SQLite table in a separate step after parallel batches return).
   - If a single episode fails with an unexpected schema/edge case, escalate **only that unit** to `worker-q4-high`, patch the helper if needed, re-check, and resume `worker-q4-exec`.

4. **Final deterministic gate (Orchestrator)**
   - Never trust subagent `STATUS: done` self-reports alone. Run the deterministic verification script across all outputs (completeness count, zero duplicates, zero `<redacted>` leaks or parse errors) before reporting completion.
