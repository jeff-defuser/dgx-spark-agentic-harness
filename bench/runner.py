"""Lightweight OpenAI-compatible model discovery, percentile math, and tool-call schema validator."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


async def detect_model_info(
    client: httpx.AsyncClient,
    base_url: str,
    requested: str | None,
) -> tuple[str, dict[str, Any]]:
    r = await client.get(f"{base_url.rstrip('/')}/models", timeout=15.0)
    r.raise_for_status()
    data = r.json().get("data", [])
    if not data:
        if requested:
            return requested, {}
        raise RuntimeError(f"No models returned from {base_url}/models")
    if requested:
        matched = next((m for m in data if m.get("id") == requested), data[0])
        return requested, matched
    return data[0]["id"], data[0]


def _validate_tool_calls(
    tool_calls: list[dict[str, Any]],
    defined_tools: list[dict[str, Any]] | None,
) -> bool:
    if not tool_calls:
        return False
    allowed_names: set[str] | None = None
    if defined_tools:
        allowed_names = {
            t["function"]["name"]
            for t in defined_tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
        }
    for tc in tool_calls:
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False
        name = (fn.get("name") or "").strip()
        if not name:
            return False
        if allowed_names is not None and name not in allowed_names:
            return False
        raw_args = fn.get("arguments") or ""
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict):
            return False
        tc["parsed_arguments"] = parsed
    return True
