"""Strict schema validation for untrusted LLM tool-call proposals."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ToolRequest(BaseModel):
    """Strict schema for a proposed tool call; rejects extra fields."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    args: dict[str, Any] = Field(default_factory=dict)


def extract_tool_request(raw_text: str) -> ToolRequest | None:
    """Parse a raw model response into a ToolRequest if it is a JSON tool call.

    Returns None for normal conversational text, and raises ValueError if the
    output looks like a malformed or invalid tool JSON payload.
    """
    stripped = raw_text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed tool JSON: {exc}") from exc

    try:
        return ToolRequest.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid tool request schema: {exc}") from exc
