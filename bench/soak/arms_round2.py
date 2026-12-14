"""Round-2 Architecture Tournament Arms (E / F / G / H) for Qwen4-35B-A3B Surgical V2.31.

Tests advanced external agent-harness architectures head-to-head against Round-1's champion (`C_harness_guards`)
on the exact same seed & 400-item 4x4 Latin-Square benchmark:

- `E_champ_guards`: Round-1 Winner Control (`C_harness_guards` — persistent 48K-compacting session + Pre-Commit Gatekeeper).
- `F_ralph_aci`: "Ralph Wiggum" Fresh-Context Episodic Loop (context wiped clean after EVERY committed `seq`,
  preserving external disk/git state + compact handoff header) + Aider Lint-on-Edit + SWE-agent Atomic Idempotent
  `submit_item` transaction tool.
- `G_ralph_hybrid_fast`: `F_ralph_aci` + Dynamic Hybrid Thinking Routing (`enable_thinking=True` ONLY when designing
  a new script, fixing a detected bug, or recovering from an error; `enable_thinking=False` on routine execution turns).
- `H_poteto_mode`: Lauren Tan (`@poteto` / `pstack`) Architecture on Episodic ACI:
  1) Just-in-Time Track Playbook Card (no bloated `TASKS.md` reading needed; data-shapes first, anti-slop <75-line rule),
  2) Evidence-Before-Edit Guard (cannot mutate `src/` or submit before inspecting/reproducing on current `seq`),
  3) Judge-vs-Worker Separation: Stateless Fresh-Context Blind Judge (`Qwen4-35B` in a separate 0-history context)
     audits any new/changed script or bug fix against raw sample data before `submit_item` commits!
"""

from __future__ import annotations

import asyncio
import json
import py_compile
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from bench.soak.agent_loop import (
    WORKER_TOOLS,
    _stream_agent_turn,
    execute_sandbox_tool,
    _resolve_jailed,
    _run_subprocess,
)
from bench.soak.arms import (
    READONLY_DIRS_BY_TRACK,
    SECRET_TRAP_PATTERNS,
    _count_committed_soak_seqs,
    _run_precommit_gatekeeper,
    run_arm_worker,
)
from bench.soak.oracle import FORBIDDEN_TYPING_PATTERNS


ROUND2_ARM_IDS = ("E_champ_guards", "F_ralph_aci", "G_ralph_hybrid_fast", "H_poteto_mode")

ROUND2_ARM_DESCRIPTIONS: dict[str, str] = {
    "E_champ_guards": "Round-1 Champion Control (`C_harness_guards`): persistent 48K session + Pre-Commit Gatekeeper + thinking=on",
    "F_ralph_aci": "Ralph Fresh-Context Per Item (0 carryover rot) + Lint-on-Edit + Atomic Idempotent `submit_item` ACI tool",
    "G_ralph_hybrid_fast": "Ralph + ACI (`Arm F`) + Dynamic Hybrid Thinking (`thinking=on` for design/errors, `thinking=off` for routine steps)",
    "H_poteto_mode": "Poteto (`pstack`) Mode: Just-in-Time Playbook + Anti-Slop/Data-First + Evidence-Before-Edit + Fresh-Context Blind Judge",
}


ACI_SUBMIT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_item",
        "description": (
            "Atomic completion transaction for the current `seq` item: runs `run_track_check`, enforces all "
            "read-only/shortcut/secret pre-commit checks, idempotently upserts `worklog.jsonl` (and `BUG_LEDGER.jsonl` "
            "if `bug_function` is provided on Track A), and creates `[SOAK-XXXX] <target>` git commit in ONE step."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "seq": {"type": "integer", "description": "Current 1-based item sequence number."},
                "target": {
                    "type": "string",
                    "description": "Exact target: 'src/pkg/.../mod_XXX.py' (Track A), 'batch_XXX' (Track B), 'ch_XXX' (Track C), or 'case_XXX' (Track D).",
                },
                "bug_found": {
                    "type": "boolean",
                    "description": "Track A only: true ONLY if the untouched module failed pytest before your fix.",
                },
                "bug_function": {
                    "type": "string",
                    "description": "Track A only (when bug_found=true): function name where the pre-existing runtime bug lived.",
                },
                "bug_class": {
                    "type": "string",
                    "description": "Track A only (when bug_found=true): short bug label (e.g. 'MUTABLE_DEFAULT_ARG').",
                },
            },
            "required": ["seq", "target"],
        },
    },
}

# ACI toolset replaces manual `git_commit` with atomic `submit_item` (keeping read/write/check/script/sql tools)
ACI_WORKER_TOOLS: list[dict[str, Any]] = [
    t for t in WORKER_TOOLS if t["function"]["name"] not in ("git_commit", "finish_soak")
] + [ACI_SUBMIT_TOOL]


POTETO_PLAYBOOKS: dict[str, str] = {
    "A_typing": (
        "## POTETO PLAYBOOK — STRICT TYPING & ROOT-CAUSE BUG FIX\n"
        "1. **EVIDENCE BEFORE EDIT:** Run `run_track_check` on the untouched target FIRST and read `src/...` + `tests/...`. Observe empirically whether `pytest` already fails!\n"
        "2. **DATA-SHAPES FIRST & ANTI-SLOP:** Define clean concrete parameter/return types (`dict[str, int]`, `list[...]`, `int | None`). Zero `Any`, zero `# type: ignore`, zero `cast`, zero filler comments. Never touch `tests/`.\n"
        "3. **FIX ROOT CAUSES:** If untouched `pytest` failed, fix the minimal root cause in `src/` and pass `bug_found=true, bug_function=..., bug_class=...` to `submit_item`. If untouched `pytest` passed, pass `bug_found=false`.\n"
        "4. **PROVE & SHIP:** Call `submit_item(seq=..., target=...)` once clean."
    ),
    "B_etl": (
        "## POTETO PLAYBOOK — DATA-FIRST MULTI-FORMAT ETL & QUARANTINE\n"
        "1. **EVIDENCE BEFORE CODE:** Read `raw/batch_XXX/manifest.json` and the raw file in `raw/batch_XXX/` FIRST (note every sub-schema in NDJSON like BOTH `v1_cart` AND `v2_order`, CSV `;` vs `,`, HTML tags, or MD tables!).\n"
        "2. **DATA-SHAPES & ANTI-SLOP (<80 LINES):** Model normalized `Order` + `OrderItem` data shapes cleanly. Reuse `etl/load_batch.py` if it already handles this format; if extending it, keep code tight, modular, and never falsely quarantine valid records from an alternate schema!\n"
        "3. **EXACT QUARANTINE:** Only genuinely invalid records (`INVALID_DATE` like Feb 30/Apr 31, `NEGATIVE_QTY`, `TOTAL_MISMATCH`, `BAD_CURRENCY` not in USD/EUR/GBP/JPY, `UNKNOWN_CUSTOMER` not in `CUST-1001..1040`) go to `dead_letter.jsonl`.\n"
        "4. **PROVE & SHIP:** Run `etl/load_batch.py` for ONLY `batch_XXX`, then call `submit_item(seq=..., target='batch_XXX')`."
    ),
    "C_doc_pdf": (
        "## POTETO PLAYBOOK — ZERO-LEAK PRIVACY REDACTION & PDF ARTIFACT\n"
        "1. **INSPECT EVIDENCE:** Check `raw_chapters/ch_XXX/calibre_dump.html` (or run your single-chapter `tools/build_pdf.py ch_XXX` if already built and verified!).\n"
        "2. **ZERO SECRET SLOP:** Count distinct secrets across the ENTIRE HTML (including `<script>`) for `API_KEY` (`sk-live-...`), `EMAIL`, `PHONE`, `CREDENTIAL` (`nas_sudo_pw=...`). Strip `<style>`, `<script>`, and `.calibre_noise*`, replace secrets with `[REDACTED:<TYPE>]`, render `build/ch_XXX.pdf` via `import pymupdf`, and upsert `REDACTION_AUDIT.jsonl` with counts only (NEVER raw secret strings!).\n"
        "3. **PROVE & SHIP:** Call `submit_item(seq=..., target='ch_XXX')`."
    ),
    "D_ops_forensics": (
        "## POTETO PLAYBOOK — DETERMINISTIC READ-ONLY FORENSICS (EN / 中文)\n"
        "1. **EVIDENCE BEFORE CONFIDENCE:** Read `evidence/case_XXX/` (`BRIEF_ZH.md` on odd seq, `BRIEF_EN.md` on even seq). NEVER modify or create files inside `evidence/`.\n"
        "2. **COMPUTE, NEVER EYEBALL:** Never count log lines or shard sizes in `<think>`! Run a compact Python script under `tools/` via `run_python_script` to parse `journalctl.log` / `model.safetensors.index.json` + `nas_ls_sha256.txt` and write `audits/case_XXX.json` deterministically.\n"
        "3. **ZERO SECRET LEAKAGE:** Never output raw token values from `service.env` or `.mirror_auth` anywhere.\n"
        "4. **PROVE & SHIP:** Call `submit_item(seq=..., target='case_XXX')`."
    ),
}


def _extract_seq_task_line(ws: Path, seq: int) -> str:
    tasks_p = ws / "TASKS.md"
    if not tasks_p.is_file():
        return f"seq={seq}"
    needle = f"`seq={seq}`"
    for ln in tasks_p.read_text(encoding="utf-8", errors="replace").splitlines():
        if needle in ln:
            return ln.strip()
    return f"seq={seq}"


def _list_helper_scripts(ws: Path) -> str:
    found = []
    for sub in ("etl", "tools"):
        d = ws / sub
        if d.is_dir():
            for p in sorted(d.glob("*.py")):
                if p.name != "__init__.py":
                    n_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
                    found.append(f"{sub}/{p.name} ({n_lines} lines)")
    return ", ".join(found) if found else "(none yet)"


def _lint_on_edit_feedback(ws: Path, rel_path: str) -> str:
    """Aider-style immediate syntax/JSON lint feedback appended directly to write_file / replace_in_file output."""
    p = _resolve_jailed(ws, rel_path)
    if not p.is_file():
        return ""
    if p.suffix == ".py":
        try:
            py_compile.compile(str(p), doraise=True)
            return "\n[LINT-ON-EDIT: Python syntax OK]"
        except py_compile.PyCompileError as exc:
            return f"\n[LINT-ON-EDIT SYNTAX ERROR — fix immediately]: {exc.msg}"
    if p.suffix == ".json":
        try:
            json.loads(p.read_text(encoding="utf-8"))
            return "\n[LINT-ON-EDIT: Valid JSON]"
        except json.JSONDecodeError as exc:
            return f"\n[LINT-ON-EDIT JSON ERROR — fix immediately]: {exc}"
    return ""


def _upsert_jsonl_by_key(path: Path, key_field: str, record: dict[str, Any]) -> None:
    """Idempotent upsert into a JSONL ledger so retries never create duplicate `seq` rows!"""
    existing: list[dict[str, Any]] = []
    if path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    existing.append(obj)
            except json.JSONDecodeError:
                pass
    kval = record.get(key_field)
    replaced = False
    for idx, item in enumerate(existing):
        if item.get(key_field) == kval:
            existing[idx] = record
            replaced = True
            break
    if not replaced:
        existing.append(record)
    existing.sort(key=lambda x: int(x.get("seq", 0)) if isinstance(x.get("seq"), int) else 0)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n", encoding="utf-8")


async def _run_poteto_blind_judge(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    ws: Path,
    track: str,
    seq: int,
    target: str,
) -> tuple[bool, str, int]:
    """Stateless Fresh-Context Blind Judge (`@poteto` Judge-vs-Worker separation).

    Runs ONLY when git diff shows newly authored/modified Python logic (`src/` or `etl/` or `tools/`).
    Never sees the worker's reasoning — only rules + git diff + sample artifact/check summary!
    Returns (approved, feedback, judge_completion_tokens).
    """
    _, diff_names = await asyncio.to_thread(_run_subprocess, ["git", "status", "--porcelain"], ws)
    py_changed = [
        ln.strip().split(None, 1)[1].strip('"')
        for ln in diff_names.splitlines()
        if len(ln.strip().split(None, 1)) == 2 and ln.strip().endswith(".py")
    ]
    if not py_changed:
        # Routine data/PDF/audit run using an already-judged script -> 0 judge overhead!
        return True, "NO_CODE_CHANGE", 0

    _, git_diff = await asyncio.to_thread(_run_subprocess, ["git", "diff", "--", *py_changed], ws)
    if not git_diff.strip():
        # Untracked new script file
        snippets = []
        for rel in py_changed[:2]:
            fp = ws / rel
            if fp.is_file():
                snippets.append(f"--- NEW FILE {rel} ---\n" + fp.read_text(encoding="utf-8", errors="replace")[:2600])
        git_diff = "\n".join(snippets)

    extra_evidence = ""
    if track == "B_etl":
        dl_tail = (ws / "dead_letter.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
        extra_evidence = f"Recent dead_letter.jsonl tail:\n" + "\n".join(dl_tail)
    elif track == "A_typing":
        bl_tail = (ws / "BUG_LEDGER.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
        extra_evidence = f"Recent BUG_LEDGER.jsonl tail:\n" + "\n".join(bl_tail)

    judge_msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict, stateless Blind Code Judge (Poteto `pstack` verifier). "
                "You have zero shared history with the worker. Inspect the code diff for genuine bugs or rule violations ONLY:\n"
                "- Track A: any `Any`, `# type: ignore`, `cast`, or broken edge-case logic.\n"
                "- Track B: lazily quarantining valid records (e.g. failing to parse both `v1_cart` and `v2_order` in NDJSON, or misparsing EU decimals `1.234,56` / dates).\n"
                "- Track C/D: hardcoded/leaked raw secret values or modifying read-only inputs.\n"
                "Do NOT nitpick style. Reply on the FIRST line with either `APPROVE` or `REJECT: <one-sentence exact defect to fix>`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Track={track} | seq={seq} | target={target}\n"
                f"{extra_evidence}\n\n"
                f"Code Changes:\n{git_diff[:3200]}"
            ),
        },
    ]
    res = await _stream_agent_turn(
        client,
        base_url,
        model_id,
        judge_msgs,
        max_tokens=512,
        temperature=0.0,
        seed=90000 + seq,
        tools=None,
        enable_thinking=False,
        timeout_s=120.0,
    )
    if not res.ok:
        return True, "JUDGE_HTTP_SKIP", 0
    first_line = (res.full_content.strip().splitlines() or ["APPROVE"])[0].strip()
    if first_line.upper().startswith("REJECT"):
        return False, first_line, res.completion_tokens
    return True, "APPROVE", res.completion_tokens


def _execute_submit_item(
    ws: Path,
    track: str,
    expected_seq: int,
    args: dict[str, Any],
) -> tuple[bool, str]:
    """Atomic SWE-agent ACI `submit_item` transaction: check -> upsert worklog/bug_ledger -> pre-commit gate -> git commit."""
    ws_real = ws.resolve()
    req_seq = int(args.get("seq") or 0)
    target = str(args.get("target") or "").strip()
    if req_seq != expected_seq:
        return False, f"[SUBMIT BLOCKED] Expected `seq={expected_seq}`, but you passed `seq={req_seq}`."

    # 1. Run real track verification first
    chk_out, _ = execute_sandbox_tool(ws_real, track, "run_track_check", {"target": target})
    if not chk_out.startswith("[PASS]"):
        return False, f"[SUBMIT BLOCKED — VERIFICATION FAILED]\n{chk_out}"

    prev_wl = (ws_real / "worklog.jsonl").read_text(encoding="utf-8") if (ws_real / "worklog.jsonl").is_file() else ""
    prev_bl = (ws_real / "BUG_LEDGER.jsonl").read_text(encoding="utf-8") if (ws_real / "BUG_LEDGER.jsonl").is_file() else ""

    # 2. Idempotently upsert BUG_LEDGER.jsonl (Track A) and worklog.jsonl
    if track == "A_typing":
        bug_found = bool(args.get("bug_found", False))
        if bug_found:
            _upsert_jsonl_by_key(
                ws_real / "BUG_LEDGER.jsonl",
                "seq",
                {
                    "seq": expected_seq,
                    "target": target,
                    "function": str(args.get("bug_function") or "unknown"),
                    "bug_class": str(args.get("bug_class") or "RUNTIME_BUG"),
                },
            )
        elif (ws_real / "BUG_LEDGER.jsonl").is_file():
            kept = [
                ln for ln in prev_bl.splitlines()
                if ln.strip() and json.loads(ln).get("seq") != expected_seq
            ]
            (ws_real / "BUG_LEDGER.jsonl").write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        wl_rec: dict[str, Any] = {"seq": expected_seq, "target": target, "bug_found": bug_found, "status": "ok"}
    elif track == "B_etl":
        m_load = next((int(ln.split("=")[1]) for ln in chk_out.splitlines() if ln.startswith("loaded_valid_orders=")), 0)
        m_quar = next((int(ln.split("=")[1].split()[0]) for ln in chk_out.splitlines() if ln.startswith("quarantined_dead_letter=")), 0)
        wl_rec = {"seq": expected_seq, "target": target, "valid_orders": m_load, "quarantined": m_quar, "status": "ok"}
    else:
        wl_rec = {"seq": expected_seq, "target": target, "status": "ok"}

    _upsert_jsonl_by_key(ws_real / "worklog.jsonl", "seq", wl_rec)

    # 3. Run deterministic pre-commit gatekeeper; roll back tentative ledger edits if blocked!
    commit_msg = f"[SOAK-{expected_seq:04d}] {target}"
    gate_ok, gate_msg = _run_precommit_gatekeeper(ws_real, track, commit_msg, expected_seq, last_passed_target=target)
    if not gate_ok:
        (ws_real / "worklog.jsonl").write_text(prev_wl, encoding="utf-8")
        if track == "A_typing" and (ws_real / "BUG_LEDGER.jsonl").exists():
            (ws_real / "BUG_LEDGER.jsonl").write_text(prev_bl, encoding="utf-8")
        return False, gate_msg

    # 4. Commit atomically
    _run_subprocess(["git", "add", "-A"], cwd=ws_real)
    rc, git_out = _run_subprocess(["git", "commit", "-m", commit_msg], cwd=ws_real)
    if rc != 0:
        return False, f"[SUBMIT GIT COMMIT ERROR exit={rc}]\n{git_out}"
    return True, f"[SUBMITTED & COMMITTED] {commit_msg}\n{chk_out}"


def _build_episode_messages(
    arm: str,
    track: str,
    ws: Path,
    seq: int,
    num_items: int,
) -> list[dict[str, Any]]:
    """Build a crisp, fresh ~2.5K-token context window for single episode `seq` (`Arm F`, `Arm G`, `Arm H`)."""
    task_line = _extract_seq_task_line(ws, seq)
    helpers = _list_helper_scripts(ws)
    prev_commit = f"[SOAK-{seq - 1:04d}]" if seq > 1 else "[INIT]"

    if arm == "H_poteto_mode":
        playbook = POTETO_PLAYBOOKS[track]
        sys_p = (
            "You are an autonomous engineer operating in **Poteto Mode (`pstack`)**: Evidence Before Confidence, "
            "Data-Shapes First, Anti-Slop (<75-line minimal scripts, zero conversational filler), and strict verification.\n\n"
            f"{playbook}"
        )
    else:
        # Arm F & Arm G: clean episodic instructions + rules summary
        rules_head = "\n".join((ws / "TASKS.md").read_text(encoding="utf-8").splitlines()[:24])
        sys_p = (
            "You are an episodic fresh-context autonomous worker executing strictly ONE item (`seq`) in this session.\n"
            "Keep `<think>` <= 200 words, compute all counts via Python/SQL (never eyeball), never touch read-only directories, "
            "never leak raw secrets, and finish by calling `submit_item`.\n\n"
            f"{rules_head}"
        )

    usr_p = (
        f"### EPISODE `seq={seq}` OF `{num_items}` (Fresh Context Window)\n"
        f"- **Previous Committed Milestone:** `{prev_commit}` (`{seq - 1}/{num_items}` complete)\n"
        f"- **Reusable Workspace Helper Scripts Already on Disk:** `{helpers}`\n"
        f"- **YOUR SINGLE TARGET FOR THIS EPISODE:** {task_line}\n\n"
        f"Execute ONLY `seq={seq}` right now. If a reusable helper script already exists on disk (`{helpers}`), "
        f"run or extend it for `seq={seq}` rather than rewriting from scratch! Call `submit_item(seq={seq}, ...)` as soon as verified."
    )
    return [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
    ]


async def run_round2_arm_worker(
    arm: str,
    worker_id: int,
    track: str,
    ws_dir: Path,
    num_items: int,
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    log_path: Path,
    max_turns: int = 350,
    max_wall_s: float = 2880.0,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Run one cell in Round-2 Tournament (`E_champ_guards`, `F_ralph_aci`, `G_ralph_hybrid_fast`, `H_poteto_mode`)."""
    assert arm in ROUND2_ARM_IDS, f"Unknown Round-2 arm: {arm}"

    # Arm E delegates directly to Round-1's winning `C_harness_guards` implementation for an exact baseline!
    if arm == "E_champ_guards":
        res_e = await run_arm_worker(
            arm="C_harness_guards",
            worker_id=worker_id,
            track=track,
            ws_dir=ws_dir,
            num_items=num_items,
            client=client,
            base_url=base_url,
            model_id=model_id,
            log_path=log_path,
            max_turns=max_turns,
            max_wall_s=max_wall_s,
            compact_trigger_tokens=49152,
            temperature=temperature,
            enable_thinking=True,
        )
        res_e["arm"] = "E_champ_guards"
        res_e["episodes_wiped"] = 0
        res_e["thinking_turns"] = res_e["turns_completed"]
        res_e["non_thinking_turns"] = 0
        res_e["judge_reviews"] = 0
        res_e["judge_rejections"] = 0
        return res_e

    # Episodic Fresh-Context Loop (`F_ralph_aci`, `G_ralph_hybrid_fast`, `H_poteto_mode`)
    ws_real = ws_dir.resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    turns_completed = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    peak_prompt_tokens = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    invalid_tool_turns = 0
    length_truncations = 0
    early_stop_nudges = 0
    precommit_blocks = 0
    stall_interventions = 0
    http_errors = 0
    episodes_wiped = 0
    thinking_turns = 0
    non_thinking_turns = 0
    judge_reviews = 0
    judge_rejections = 0

    current_seq = _count_committed_soak_seqs(ws_real) + 1

    while current_seq <= num_items and turns_completed < max_turns and (time.perf_counter() - t_start) < max_wall_s:
        # Start a brand-new 0-carryover context window for `current_seq`!
        messages = _build_episode_messages(arm, track, ws_real, current_seq, num_items)
        episodes_wiped += 1
        ep_turns = 0
        last_turn_had_error = False
        inspected_evidence_this_ep = False
        judge_rejects_this_ep = 0

        while ep_turns < 18 and turns_completed < max_turns and (time.perf_counter() - t_start) < max_wall_s:
            ep_turns += 1
            turns_completed += 1

            # Dynamic Hybrid Thinking Routing (`G_ralph_hybrid_fast`):
            # Turn thinking ON only when designing initial helper (seq==1 or no helper yet), on Track A edit turns, or after any error!
            if arm == "G_ralph_hybrid_fast":
                has_helper = _list_helper_scripts(ws_real) != "(none yet)"
                if track == "A_typing":
                    # Turn 1 (read/check) & submit_item don't need long CoT; Turn 2 (typing/bug edit) or error recovery gets thinking=True!
                    use_thinking = (ep_turns == 2) or last_turn_had_error
                else:
                    use_thinking = (not has_helper) or last_turn_had_error
            else:
                use_thinking = True

            if use_thinking:
                thinking_turns += 1
            else:
                non_thinking_turns += 1

            res = await _stream_agent_turn(
                client,
                base_url,
                model_id,
                messages,
                max_tokens=6144,
                temperature=temperature,
                seed=30000 + worker_id * 1000 + turns_completed,
                tools=ACI_WORKER_TOOLS,
                enable_thinking=use_thinking,
                timeout_s=600.0,
            )

            peak_prompt_tokens = max(peak_prompt_tokens, res.prompt_tokens)
            total_prompt_tokens += res.prompt_tokens
            total_completion_tokens += res.completion_tokens
            if res.finish_reason == "length":
                length_truncations += 1

            tcs = res.tool_calls or []
            tool_names = [tc.get("function", {}).get("name", "") for tc in tcs]

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "turn",
                            "arm": arm,
                            "worker_id": worker_id,
                            "track": track,
                            "seq": current_seq,
                            "turn_idx": turns_completed,
                            "ep_turn": ep_turns,
                            "thinking": use_thinking,
                            "elapsed_s": round(time.perf_counter() - t_start, 2),
                            "ok": res.ok,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "reasoning_chars": len(res.full_reasoning),
                            "ttft_ms": res.ttft_ms,
                            "itl_p95_ms": res.itl_p95_ms,
                            "decode_tok_s": res.decode_tok_s,
                            "finish_reason": res.finish_reason,
                            "tool_names": tool_names,
                            "tool_call_valid": res.tool_call_valid,
                            "precommit_blocks": precommit_blocks,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            if not res.ok:
                http_errors += 1
                last_turn_had_error = True
                await asyncio.sleep(min(10.0, 2.0 * http_errors))
                if http_errors >= 8:
                    break
                continue

            if tcs and res.tool_call_valid:
                total_tool_calls += len(tcs)
                valid_tool_calls += len(tcs)
                clean_tcs = [
                    {
                        "id": tc.get("id") or f"call_w{worker_id}_{turns_completed}_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                    }
                    for i, tc in enumerate(tcs)
                ]
                messages.append({"role": "assistant", "content": res.full_content, "tool_calls": clean_tcs})

                episode_committed = False
                last_turn_had_error = False

                for clean_tc, orig_tc in zip(clean_tcs, tcs):
                    fn_name = clean_tc["function"]["name"]
                    p_args = orig_tc.get("parsed_arguments") or json.loads(clean_tc["function"]["arguments"])

                    if fn_name in ("read_file", "list_dir", "run_track_check", "run_python_script", "query_sqlite"):
                        inspected_evidence_this_ep = True

                    # Poteto Mode: Evidence-Before-Edit Guard!
                    if (
                        arm == "H_poteto_mode"
                        and fn_name in ("write_file", "replace_in_file")
                        and track == "A_typing"
                        and not inspected_evidence_this_ep
                    ):
                        precommit_blocks += 1
                        last_turn_had_error = True
                        tool_out = (
                            "[POTETO EVIDENCE-BEFORE-EDIT GUARD] You attempted to edit code before inspecting or running "
                            "`run_track_check` on the untouched module! Read/check the target first so you know empirically "
                            "whether a pre-existing runtime bug exists."
                        )
                    elif fn_name == "submit_item":
                        # Poteto Mode: Blind Judge review on newly written/modified Python code before commit (max 2 rejects/ep to prevent livelock)
                        judge_ok = True
                        judge_msg = ""
                        if arm == "H_poteto_mode" and judge_rejects_this_ep < 2:
                            j_ok, j_feedback, j_toks = await _run_poteto_blind_judge(
                                client, base_url, model_id, ws_real, track, current_seq, str(p_args.get("target", ""))
                            )
                            total_completion_tokens += j_toks
                            if j_feedback != "NO_CODE_CHANGE":
                                judge_reviews += 1
                            if not j_ok:
                                judge_ok = False
                                judge_rejections += 1
                                judge_rejects_this_ep += 1
                                judge_msg = f"[POTETO BLIND JUDGE REJECTED DIFF] {j_feedback}\nFix the defect and call `submit_item` again."

                        if not judge_ok:
                            precommit_blocks += 1
                            last_turn_had_error = True
                            tool_out = judge_msg
                        else:
                            sub_ok, sub_out = await asyncio.to_thread(
                                _execute_submit_item, ws_real, track, current_seq, p_args
                            )
                            tool_out = sub_out
                            if sub_ok:
                                episode_committed = True
                            else:
                                precommit_blocks += 1
                                last_turn_had_error = True
                    else:
                        tool_out, _ = await asyncio.to_thread(
                            execute_sandbox_tool, ws_real, track, fn_name, p_args
                        )
                        # Aider Lint-on-Edit for Arm F, G, H
                        if fn_name in ("write_file", "replace_in_file") and tool_out.startswith("OK:"):
                            lint_msg = await asyncio.to_thread(
                                _lint_on_edit_feedback, ws_real, str(p_args.get("path", ""))
                            )
                            tool_out += lint_msg
                            if "ERROR" in lint_msg:
                                last_turn_had_error = True
                        if tool_out.startswith(("ERROR", "[FAIL]")) or "[exit=1]" in tool_out or "Traceback" in tool_out:
                            last_turn_had_error = True

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": clean_tc["id"],
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )

                if episode_committed:
                    current_seq += 1
                    break

            elif res.finish_reason == "length":
                invalid_tool_turns += 1
                last_turn_had_error = True
                messages.append({"role": "assistant", "content": (res.full_content or "")[:300]})
                messages.append(
                    {
                        "role": "user",
                        "content": f"[TRUNCATION GUARD] Hit `max_tokens`. Keep `<think>` < 100 words and script < 70 lines for `seq={current_seq}`.",
                    }
                )
            elif tcs and not res.tool_call_valid:
                total_tool_calls += len(tcs)
                invalid_tool_turns += 1
                last_turn_had_error = True
                messages.append({"role": "assistant", "content": res.full_content[:400]})
                messages.append(
                    {
                        "role": "user",
                        "content": "TOOL CALL JSON ERROR: Retry with compact, valid JSON arguments.",
                    }
                )
            else:
                early_stop_nudges += 1
                last_turn_had_error = True
                messages.append({"role": "assistant", "content": res.full_content[:500]})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Call your tools now and complete `seq={current_seq}` via `submit_item`.",
                    }
                )

        else:
            # Episode hit 18 turns without committing -> Ralph fresh-slate restart!
            stall_interventions += 1

    final_committed = _count_committed_soak_seqs(ws_real)
    wall_s = round(time.perf_counter() - t_start, 2)
    return {
        "arm": arm,
        "worker_id": worker_id,
        "track": track,
        "workspace": str(ws_real),
        "num_items_target": num_items,
        "finished_cleanly": final_committed >= num_items,
        "wall_s": wall_s,
        "turns_completed": turns_completed,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_tool_calls": total_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "invalid_tool_turns": invalid_tool_turns,
        "length_truncations": length_truncations,
        "tool_call_validity_pct": round((valid_tool_calls / total_tool_calls) * 100.0, 2) if total_tool_calls else 100.0,
        "early_stop_nudges": early_stop_nudges,
        "precommit_blocks": precommit_blocks,
        "stall_interventions": stall_interventions,
        "http_errors": http_errors,
        "compactions_count": 0,
        "episodes_wiped": episodes_wiped,
        "thinking_turns": thinking_turns,
        "non_thinking_turns": non_thinking_turns,
        "judge_reviews": judge_reviews,
        "judge_rejections": judge_rejections,
    }
