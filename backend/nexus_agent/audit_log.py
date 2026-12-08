"""Append-only local JSONL audit log for tool requests and policy decisions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLog:
    """Writes structured tool-execution audit events to logs/audit.jsonl."""

    def __init__(self, log_path: str | Path = "logs/audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        allowed: bool,
        tier: int,
        reason: str,
        outcome: str,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool,
            "args": args,
            "allowed": allowed,
            "tier": tier,
            "reason": reason,
            "outcome": outcome,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
