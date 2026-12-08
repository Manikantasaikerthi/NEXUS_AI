"""Safety and policy-engine tests for NEXUS Agent."""

from pathlib import Path

import pytest

from nexus_agent.audit_log import AuditLog
from nexus_agent.command_router import route_explicit_command
from nexus_agent.policy_engine import PolicyEngine
from nexus_agent.tool_registry import ToolRegistry
from nexus_agent.tool_schema import ToolRequest, extract_tool_request


def test_command_router_only_routes_allowlisted_intents() -> None:
    req = route_explicit_command("Open WhatsApp")
    assert req is not None and req.tool == "open_app" and req.args["app_name"] == "whatsapp"

    web_req = route_explicit_command("Now go to Chrome and open Instagram.")
    assert web_req is not None and web_req.tool == "open_website" and web_req.args["site_name"] == "instagram"

    search_req = route_explicit_command("Open Online Games in Chrome.")
    assert (
        search_req is not None
        and search_req.tool == "open_website"
        and search_req.args["site_name"] == "google"
        and search_req.args["query"] == "online games"
    )

    sys_req = route_explicit_command("Check my system status")
    assert sys_req is not None and sys_req.tool == "get_system_status"

    time_req = route_explicit_command("what is the time now")
    assert time_req is not None and time_req.tool == "get_current_time"

    assert route_explicit_command("Open powershell") is None
    assert route_explicit_command("Delete my Downloads folder") is None


def test_non_allowlisted_website_blocked(tmp_path: Path) -> None:
    registry = ToolRegistry(audit_log=AuditLog(tmp_path / "audit.jsonl"))
    res = registry.execute(ToolRequest(tool="open_website", args={"site_name": "evil.example"}))
    assert res.startswith("Blocked by policy:")


def test_malformed_and_extra_field_tool_json_rejected() -> None:
    with pytest.raises(ValueError):
        extract_tool_request("{bad json}")
    with pytest.raises(ValueError):
        extract_tool_request('{"tool": "open_app", "args": {}, "extra": true}')
    assert extract_tool_request("Normal conversational reply.") is None


def test_unknown_tool_and_arbitrary_shell_blocked(tmp_path: Path) -> None:
    registry = ToolRegistry(audit_log=AuditLog(tmp_path / "audit.jsonl"))
    res = registry.execute(ToolRequest(tool="run_powershell", args={"cmd": "Remove-Item -Recurse"}))
    assert res.startswith("Blocked by policy:")


def test_non_allowlisted_app_blocked(tmp_path: Path) -> None:
    registry = ToolRegistry(audit_log=AuditLog(tmp_path / "audit.jsonl"))
    res = registry.execute(ToolRequest(tool="open_app", args={"app_name": "powershell"}))
    assert res.startswith("Blocked by policy:")


def test_allowlisted_tier0_system_status_succeeds(tmp_path: Path) -> None:
    policy = PolicyEngine()
    decision = policy.evaluate(ToolRequest(tool="get_system_status"))
    assert decision.allowed and decision.tier == 0

    registry = ToolRegistry(audit_log=AuditLog(tmp_path / "audit.jsonl"))
    res = registry.execute(ToolRequest(tool="get_system_status"))
    assert "CPU" in res and "RAM" in res
    assert (tmp_path / "audit.jsonl").exists()
