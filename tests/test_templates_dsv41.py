"""Unit tests for DeepSeek-V4.1-Flash-1214 (TensorFold-Surgical TP=2) harness templates."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = REPO_ROOT / "templates"


def test_pi_dsv41_models_snippet() -> None:
    path = TEMPLATES / "pi/models.dsv41.snippet.json"
    raw = path.read_text(encoding="utf-8")
    assert not re.search(r"100\.\d+\.\d+\.\d+", raw), "No private Tailscale IPs in public templates"
    data = json.loads(raw)
    prov = data["providers"]["local-spark-dsv41"]
    assert prov["api"] == "openai-responses"
    assert prov["baseUrl"] == "http://127.0.0.1:18402/v1"
    model = prov["models"][0]
    assert model["id"] == "DeepSeek-V4.1-Flash-1214"
    assert model["contextWindow"] == 524288
    assert model["maxTokens"] >= 16384
    assert model["thinkingLevelMap"]["off"] == "none"
    assert model["thinkingLevelMap"]["high"] == "high"


def test_hermes_dsv41_model_map_snippet() -> None:
    path = TEMPLATES / "hermes/config.model_map.dsv41.snippet.yaml"
    raw = path.read_text(encoding="utf-8")
    assert not re.search(r"100\.\d+\.\d+\.\d+", raw), "No private Tailscale IPs in public templates"
    data = yaml.safe_load(raw)
    prov = data["providers"]["local-spark-dsv41"]
    assert prov["base_url"] == "http://127.0.0.1:18402/v1"
    assert "DeepSeek-V4.1-Flash-1214" in prov["models"]
    assert data["delegation"]["oneshot_max_children"] == 64
    opts = {o["name"]: o for o in data["delegation"]["backends"]["model_map"]["options"]}
    assert opts["local-ds-exec"]["reasoning_effort"] == "none"
    assert opts["local-ds"]["reasoning_effort"] == "high"


def test_dsv41_agent_and_skill_templates_calibrated() -> None:
    expected = [
        "pi/agents/worker-ds-high.md",
        "pi/agents/worker-ds-exec.md",
        "pi/agents/worker-ds-judge.md",
        "pi/skills/local-dsv41-long-jobs/SKILL.md",
        "hermes/skills/local-dsv41-long-jobs/SKILL.md",
    ]
    for rel in expected:
        txt = (TEMPLATES / rel).read_text(encoding="utf-8")
        assert txt.startswith("---\n"), f"{rel} must start with YAML frontmatter"
        assert not re.search(r"100\.\d+\.\d+\.\d+", txt), f"No private Tailscale IPs in {rel}"

    pi_skill = (TEMPLATES / "pi/skills/local-dsv41-long-jobs/SKILL.md").read_text(encoding="utf-8")
    hermes_skill = (TEMPLATES / "hermes/skills/local-dsv41-long-jobs/SKILL.md").read_text(encoding="utf-8")
    for skill_txt in (pi_skill, hermes_skill):
        assert "c <= 4" in skill_txt or "<= 4" in skill_txt
        assert "12288" in skill_txt
        assert "3–5" in skill_txt or "3-5" in skill_txt

    exec_agent = (TEMPLATES / "pi/agents/worker-ds-exec.md").read_text(encoding="utf-8")
    assert "c <= 4" in exec_agent
    assert "STATUS: blocked" in exec_agent
