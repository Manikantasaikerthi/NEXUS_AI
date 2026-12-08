"""Local Account Settings persistence for NEXUS Voice & Studio."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AccountSettings:
    wake_keywords: list[str] = field(default_factory=lambda: ["hey nexus", "open nexus"])
    require_owner_voice: bool = False
    clap_trigger_enabled: bool = True
    speaker_threshold: float = 0.88
    muted: bool = False


class AccountSettingsStore:
    """Reads and writes local account settings under voice_profiles/ (gitignored)."""

    def __init__(self, path: str | Path = "voice_profiles/account_settings.json") -> None:
        self.path = Path(path)

    def load(self) -> AccountSettings:
        if not self.path.exists():
            return AccountSettings()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return AccountSettings(
            wake_keywords=[str(k).strip().lower() for k in raw.get("wake_keywords", ["hey nexus"]) if str(k).strip()],
            require_owner_voice=bool(raw.get("require_owner_voice", False)),
            clap_trigger_enabled=bool(raw.get("clap_trigger_enabled", True)),
            speaker_threshold=float(raw.get("speaker_threshold", 0.88)),
            muted=bool(raw.get("muted", False)),
        )

    def save(self, settings: AccountSettings) -> AccountSettings:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
        return settings
