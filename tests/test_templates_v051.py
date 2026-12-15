from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PRIVACY_PATTERNS = [
    re.compile(r"\b192\.168\.\d+\.\d+\b"),
    re.compile(r"\b10\.\d+\.\d+\.\d+\b"),
    re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    re.compile(r"\.ts\.net\b", re.IGNORECASE),
    re.compile(r"/home/jeff\b"),
    re.compile(r"/volume1/agents\b"),
    re.compile(r"\bair2jeff\b", re.IGNORECASE),
    re.compile(r"\baj-local\b", re.IGNORECASE),
    re.compile(r"\bpj11ad\b", re.IGNORECASE),
]


def test_pi_and_hermes_v051_templates_valid() -> None:
    pi_dir = REPO_ROOT / "templates" / "pi"
    hermes_dir = REPO_ROOT / "templates" / "hermes"

    snippet = json.loads((pi_dir / "models.qwen4.snippet.json").read_text(encoding="utf-8"))
    model_entry = snippet["providers"]["local-spark"]["models"][0]
    assert model_entry["id"] == "Qwen4-35B-A3B"
    assert model_entry["maxTokens"] >= 8192
    assert model_entry["thinkingLevelMap"]["off"] == "none"
    assert model_entry["thinkingLevelMap"]["high"] == "high"
    assert model_entry["thinkingLevelMap"]["medium"] is None

    expected_thinking = {
        "worker-q4-high.md": "high",
        "worker-q4-exec.md": "off",
        "worker-q4-judge.md": "high",
    }
    for fname, think in expected_thinking.items():
        text = (pi_dir / "agents" / fname).read_text(encoding="utf-8")
        assert text.startswith("---\n"), fname
        assert f"thinking: {think}" in text, fname
        assert "v0.5.1" in text, fname
        assert "<< 'PY'" in text, fname

    judge_text = (pi_dir / "agents" / "worker-q4-judge.md").read_text(encoding="utf-8")
    assert "Spec-first anti-anchoring" in judge_text
    assert "BEFORE" in judge_text

    high_text = (pi_dir / "agents" / "worker-q4-high.md").read_text(encoding="utf-8")
    assert "zero invented filters" in high_text.lower()

    pi_skill = (pi_dir / "skills" / "local-qwen-long-jobs" / "SKILL.md").read_text(encoding="utf-8")
    assert "v0.5.1" in pi_skill

    hermes_cfg = (hermes_dir / "config.model_map.snippet.yaml").read_text(encoding="utf-8")
    assert "oneshot_max_children: 64" in hermes_cfg
    assert "name: local-exec" in hermes_cfg
    assert "reasoning_effort: none" in hermes_cfg
    assert "name: local" in hermes_cfg
    assert "reasoning_effort: high" in hermes_cfg

    hermes_skill = (hermes_dir / "skills" / "local-qwen-long-jobs" / "SKILL.md").read_text(encoding="utf-8")
    assert "version: 0.5.1" in hermes_skill
    assert "HARD RULES (DGX Spark Harness v0.5.1):" in hermes_skill


def test_repository_privacy_scrubbed() -> None:
    skip_dirs = {".git", ".venv", ".pytest_cache", "__pycache__"}
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if path.name == "test_templates_v051.py" or path.suffix in {".pyc", ".lock"}:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for pat in PRIVACY_PATTERNS:
            match = pat.search(content)
            assert match is None, f"Privacy leak {match.group(0)!r} in {path.relative_to(REPO_ROOT)}"
