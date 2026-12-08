"""Deterministic command router for explicit allowlisted desktop commands.

Small 0.5B local models can hallucinate conversational text instead of
emitting strict tool JSON. This router maps explicit user intents to
ToolRequest objects and still enforces PolicyEngine + ToolRegistry.
"""

from __future__ import annotations

import re

from nexus_agent.policy_engine import ALLOWLISTED_APPS, ALLOWLISTED_WEBSITES
from nexus_agent.tool_schema import ToolRequest

_ACTION_VERB_RE = re.compile(r"\b(?:open|launch|start|go to)\b", re.IGNORECASE)

_APP_ALIASES: dict[str, str] = {
    "vs code": "vscode",
    "visual studio code": "vscode",
    "calc": "calculator",
    "file explorer": "explorer",
    "files": "explorer",
    "microsoft edge": "edge",
    "google chrome": "chrome",
    "whats app": "whatsapp",
}


_SITE_ALIASES: dict[str, str] = {
    "instagream": "instagram",
    "insta": "instagram",
    "you tube": "youtube",
}


def route_explicit_command(user_text: str) -> ToolRequest | None:
    """Return a ToolRequest for explicit desktop commands, or None for normal chat."""
    clean = re.sub(r"[.!?,]+", " ", user_text.strip().lower())
    clean = re.sub(r"\s+", " ", clean).strip()

    if any(
        phrase in clean
        for phrase in (
            "what is the time",
            "whats the time",
            "what time is it",
            "current time",
            "time now",
            "tell me the time",
            "todays date",
            "today's date",
            "what is the date",
            "what day is it",
        )
    ):
        return ToolRequest(tool="get_current_time", args={})

    if any(
        phrase in clean
        for phrase in (
            "system status",
            "cpu usage",
            "ram usage",
            "memory usage",
            "battery status",
            "gpu status",
            "vram",
        )
    ):
        return ToolRequest(tool="get_system_status", args={})

    if "allowlisted app" in clean or "which apps can you open" in clean:
        return ToolRequest(tool="list_allowlisted_apps", args={})

    if not _ACTION_VERB_RE.search(clean):
        return None

    browser = "chrome" if "chrome" in clean else ("edge" if "edge" in clean else None)

    for alias, site in _SITE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", clean):
            args = {"site_name": site}
            if browser:
                args["browser"] = browser
            return ToolRequest(tool="open_website", args=args)

    # Prefer allowlisted website if mentioned (e.g. "Now go to Chrome and open Instagram").
    for site in sorted(ALLOWLISTED_WEBSITES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(site)}\b", clean):
            args = {"site_name": site}
            if browser:
                args["browser"] = browser
            return ToolRequest(tool="open_website", args=args)

    # If user says "open <something> in chrome/edge", search safely on Google instead of blank browser.
    if browser:
        site_match = re.search(
            r"\b(?:open|launch|start|go to)\s+(.+?)\s+(?:in|on|and)\s+(?:chrome|edge)\b",
            clean,
        )
        if site_match:
            target = site_match.group(1).strip()
            if target and target not in ("chrome", "edge") and target not in ALLOWLISTED_APPS:
                return ToolRequest(
                    tool="open_website",
                    args={"site_name": "google", "query": target, "browser": browser},
                )

    # Otherwise check allowlisted apps and aliases.
    for alias, canonical in _APP_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", clean):
            return ToolRequest(tool="open_app", args={"app_name": canonical})

    for app in sorted(ALLOWLISTED_APPS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(app)}\b", clean):
            return ToolRequest(tool="open_app", args={"app_name": app})

    return None
