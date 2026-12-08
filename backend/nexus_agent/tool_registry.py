"""Allowlisted tool registry connecting validated ToolRequests to Python functions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from nexus_agent.audit_log import AuditLog
from nexus_agent.policy_engine import ALLOWLISTED_APPS, PolicyEngine
from nexus_agent.tool_schema import ToolRequest
from nexus_desktop.app_launcher import open_app, open_website
from nexus_desktop.system_info import get_system_status


class ToolRegistry:
    """Executes only policy-approved allowlisted tools and logs every attempt."""

    def __init__(self, audit_log: AuditLog | None = None) -> None:
        self.policy = PolicyEngine()
        self.audit = audit_log or AuditLog()

    def execute(self, req: ToolRequest) -> str:
        decision = self.policy.evaluate(req)
        if not decision.allowed:
            self.audit.record(
                tool=req.tool,
                args=req.args,
                allowed=False,
                tier=int(decision.tier),
                reason=decision.reason,
                outcome="blocked",
            )
            return f"Blocked by policy: {decision.reason}"

        try:
            result = self._dispatch(req)
            self.audit.record(
                tool=req.tool,
                args=req.args,
                allowed=True,
                tier=int(decision.tier),
                reason=decision.reason,
                outcome="success",
            )
            return result
        except Exception as exc:
            self.audit.record(
                tool=req.tool,
                args=req.args,
                allowed=True,
                tier=int(decision.tier),
                reason=decision.reason,
                outcome=f"error: {exc}",
            )
            return f"Tool '{req.tool}' failed: {exc}"

    @staticmethod
    def _dispatch(req: ToolRequest) -> str:
        if req.tool == "get_system_status":
            s: dict[str, Any] = get_system_status()
            parts = [
                f"CPU {s['cpu_percent']}%",
                f"RAM {s['ram_used_gib']}/{s['ram_total_gib']} GiB ({s['ram_percent']}%)",
            ]
            if s.get("battery_percent") is not None:
                parts.append(f"Battery {s['battery_percent']}%")
            if s.get("gpu_name"):
                parts.append(
                    f"GPU {s['gpu_name']} ({s['vram_free_gib']}/{s['vram_total_gib']} GiB VRAM free)"
                )
            return ", ".join(parts) + "."

        if req.tool == "get_current_time":
            now = datetime.now()
            return now.strftime("The current time is %I:%M %p on %A, %B %d, %Y.")

        if req.tool == "list_allowlisted_apps":
            return "Allowlisted apps: " + ", ".join(sorted(ALLOWLISTED_APPS)) + "."

        if req.tool == "open_app":
            return open_app(str(req.args["app_name"]))

        if req.tool == "open_website":
            browser = req.args.get("browser")
            query = req.args.get("query")
            return open_website(
                str(req.args["site_name"]),
                browser=str(browser) if browser else None,
                query=str(query) if query else None,
            )

        raise ValueError(f"Unhandled tool: {req.tool}")
