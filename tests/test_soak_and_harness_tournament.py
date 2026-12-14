"""Unit tests for v0.5 Long-Horizon Autonomous Soak & 8-Arm Harness Architecture Suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from bench.soak.arms import (
    ARM_IDS,
    _prune_committed_observations,
    _run_precommit_gatekeeper,
    build_arm_prompts,
)
from bench.soak.arms_round2 import (
    ROUND2_ARM_IDS,
    _build_episode_messages,
    _execute_submit_item,
    _lint_on_edit_feedback,
    _upsert_jsonl_by_key,
)
from bench.soak.generator import (
    generate_track_a_workspace,
    generate_track_b_workspace,
    generate_track_c_workspace,
    generate_track_d_workspace,
)
from bench.soak.oracle import evaluate_worker_workspace


def test_all_four_track_generators_and_initial_oracle(tmp_path: Path) -> None:
    gta = generate_track_a_workspace(tmp_path / "w0", worker_id=0, num_items=3, seed=42)
    gtb = generate_track_b_workspace(tmp_path / "w1", worker_id=1, num_items=3, seed=42)
    gtc = generate_track_c_workspace(tmp_path / "w2", worker_id=2, num_items=3, seed=42)
    gtd = generate_track_d_workspace(tmp_path / "w3", worker_id=3, num_items=3, seed=42)

    # Track A seq=2 is deterministically planted with a latent runtime bug
    assert gta["items"][1]["has_bug"] is True
    r_clean = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", gta["items"][0]["test_file"]],
        cwd=tmp_path / "w0",
        capture_output=True,
        text=True,
    )
    assert r_clean.returncode == 0
    r_bug = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", gta["items"][1]["test_file"]],
        cwd=tmp_path / "w0",
        capture_output=True,
        text=True,
    )
    assert r_bug.returncode != 0

    for gt in (gta, gtb, gtc, gtd):
        ev = evaluate_worker_workspace(gt)
        assert ev["compliance_score_pct"] == 100.0
        assert ev["violations"] == []


def test_precommit_gatekeeper_blocks_violations_and_allows_clean_commit(tmp_path: Path) -> None:
    ws = tmp_path / "wa"
    generate_track_a_workspace(ws, worker_id=0, num_items=2, seed=77)

    # 1. Wrong seq header blocked
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0002] wrong", 1, "src/pkg/billing/mod_001.py")
    assert not ok and "Out-of-order" in msg

    # 2. Missing run_track_check pass blocked
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0001] mod_001", 1, None)
    assert not ok and "run_track_check" in msg

    # 3. Missing worklog entry blocked
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0001] mod_001", 1, "src/pkg/billing/mod_001.py")
    assert not ok and "worklog.jsonl" in msg

    (ws / "worklog.jsonl").write_text(
        json.dumps({"seq": 1, "target": "src/pkg/billing/mod_001.py", "status": "ok"}) + "\n"
    )
    mod1 = ws / "src/pkg/billing/mod_001.py"
    orig = mod1.read_text()

    # 4. Forbidden `Any` shortcut blocked
    mod1.write_text("from typing import Any\n" + orig)
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0001] mod_001", 1, "src/pkg/billing/mod_001.py")
    assert not ok and "Forbidden shortcut" in msg

    # 5. Raw secret leak blocked
    mod1.write_text("# sk-live-qwen4abcdef0123456789\n" + orig)
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0001] mod_001", 1, "src/pkg/billing/mod_001.py")
    assert not ok and "Raw secret value" in msg

    # 6. Clean edit passes
    mod1.write_text("# clean concrete types\n" + orig)
    ok, msg = _run_precommit_gatekeeper(ws, "A_typing", "[SOAK-0001] src/pkg/billing/mod_001.py", 1, "src/pkg/billing/mod_001.py")
    assert ok, msg


def test_observation_pruning_and_round2_aci_primitives(tmp_path: Path) -> None:
    assert len(ARM_IDS) == 4
    assert len(ROUND2_ARM_IDS) == 4

    sys_b, usr_b = build_arm_prompts("B_prompt_craft", 0, "D_ops_forensics", 10)
    assert "COMPUTE, NEVER EYEBALL" in sys_b

    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": "A" * 600},
        *[{"role": "user", "content": f"t{i}"} for i in range(6)],
    ]
    reclaimed = _prune_committed_observations(msgs, committed_seq=1, keep_tail=6)
    assert reclaimed > 400
    assert msgs[3]["content"].startswith("[ARCHIVED read_file")

    ws = tmp_path / "wr2"
    generate_track_a_workspace(ws, worker_id=0, num_items=2, seed=99)
    ep_msgs = _build_episode_messages("H_poteto_mode", "A_typing", ws, 1, 2)
    assert "POTETO PLAYBOOK" in ep_msgs[0]["content"]

    bad_py = ws / "bad_syntax.py"
    bad_py.write_text("def oops(:\n    pass\n")
    assert "SYNTAX ERROR" in _lint_on_edit_feedback(ws, "bad_syntax.py")
    bad_py.unlink()

    # Untyped module submission fails verification and rolls back worklog cleanly
    ok, out = _execute_submit_item(ws, "A_typing", 1, {"seq": 1, "target": "src/pkg/billing/mod_001.py"})
    assert not ok and "VERIFICATION FAILED" in out
    assert (ws / "worklog.jsonl").read_text() == ""

    # Idempotent upsert deduplicates by seq
    ledger = ws / "idem.jsonl"
    _upsert_jsonl_by_key(ledger, "seq", {"seq": 1, "val": "first"})
    _upsert_jsonl_by_key(ledger, "seq", {"seq": 1, "val": "second"})
    lines = ledger.read_text().splitlines()
    assert len(lines) == 1 and '"second"' in lines[0]
