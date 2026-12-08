"""Deterministic policy engine independent of the LLM.

All tool execution decisions are enforced here by ordinary Python logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from nexus_agent.tool_schema import ToolRequest


class PermissionTier(IntEnum):
    TIER_0_READ_ONLY = 0
    TIER_1_REVERSIBLE = 1
    TIER_2_MODIFYING = 2
    TIER_3_DESTRUCTIVE = 3


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    tier: PermissionTier
    requires_confirmation: bool
    reason: str


# Allowlisted tools and their fixed permission tiers.
TOOL_TIERS: dict[str, PermissionTier] = {
    "get_system_status": PermissionTier.TIER_0_READ_ONLY,
    "get_current_time": PermissionTier.TIER_0_READ_ONLY,
    "list_allowlisted_apps": PermissionTier.TIER_0_READ_ONLY,
    "open_app": PermissionTier.TIER_1_REVERSIBLE,
    "open_website": PermissionTier.TIER_1_REVERSIBLE,
}

# Strict allowlist of approved desktop applications (lowercase canonical names).
ALLOWLISTED_APPS: frozenset[str] = frozenset(
    {
        "notepad",
        "calculator",
        "vscode",
        "explorer",
        "whatsapp",
        "edge",
        "chrome",
    }
)

# Strict allowlist of approved websites (lowercase canonical names).
ALLOWLISTED_WEBSITES: frozenset[str] = frozenset(
    {
        "instagram",
        "youtube",
        "github",
        "google",
        "linkedin",
        "gmail",
        "wikipedia",
    }
)


class PolicyEngine:
    """Validates ToolRequest objects against fixed security rules."""

    def evaluate(self, req: ToolRequest) -> PolicyDecision:
        if req.tool not in TOOL_TIERS:
            return PolicyDecision(
                allowed=False,
                tier=PermissionTier.TIER_3_DESTRUCTIVE,
                requires_confirmation=False,
                reason=f"Tool '{req.tool}' is not in the allowlisted tool registry.",
            )

        tier = TOOL_TIERS[req.tool]

        if req.tool == "open_app":
            app_name = str(req.args.get("app_name", "")).strip().lower()
            if not app_name or app_name not in ALLOWLISTED_APPS:
                return PolicyDecision(
                    allowed=False,
                    tier=PermissionTier.TIER_3_DESTRUCTIVE,
                    requires_confirmation=False,
                    reason=(
                        f"Application '{app_name or '(empty)'}' is not allowlisted. "
                        f"Allowed: {sorted(ALLOWLISTED_APPS)}"
                    ),
                )

        if req.tool == "open_website":
            site_name = str(req.args.get("site_name", "")).strip().lower()
            if not site_name or site_name not in ALLOWLISTED_WEBSITES:
                return PolicyDecision(
                    allowed=False,
                    tier=PermissionTier.TIER_3_DESTRUCTIVE,
                    requires_confirmation=False,
                    reason=(
                        f"Website '{site_name or '(empty)'}' is not allowlisted. "
                        f"Allowed: {sorted(ALLOWLISTED_WEBSITES)}"
                    ),
                )

        if tier >= PermissionTier.TIER_3_DESTRUCTIVE:
            return PolicyDecision(
                allowed=False,
                tier=tier,
                requires_confirmation=False,
                reason="Tier 3 destructive/high-impact actions are denied by default.",
            )

        return PolicyDecision(
            allowed=True,
            tier=tier,
            requires_confirmation=(tier >= PermissionTier.TIER_2_MODIFYING),
            reason="Allowed by deterministic policy.",
        )
