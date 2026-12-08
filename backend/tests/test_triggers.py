"""Tests for 2-clap acoustic detector, account settings, and API endpoints."""

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from nexus_voice.account_settings import AccountSettings, AccountSettingsStore
from nexus_voice.clap_detector import detect_double_clap
from nexus_voice.trigger_service import has_nexus_address, strip_nexus_prefix


def test_strip_nexus_prefix_and_address_check() -> None:
    assert has_nexus_address("Nexus, open WhatsApp")
    assert has_nexus_address("xs, open WhatsApp")
    assert not has_nexus_address("Please open WhatsApp")
    assert strip_nexus_prefix("Nexus, open WhatsApp") == "open WhatsApp"
    assert strip_nexus_prefix("xs, open WhatsApp") == "open WhatsApp"
    assert strip_nexus_prefix("Hey Nexus: check my system status") == "check my system status"
    assert strip_nexus_prefix("open notepad") == "open notepad"


def test_double_clap_detection() -> None:
    sr = 16000
    silence = np.zeros(sr * 2, dtype=np.float32)
    assert not detect_double_clap(silence, sample_rate=sr)

    # Steady continuous sine wave should NOT trigger double clap.
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    steady = 0.5 * np.sin(2.0 * np.pi * 250.0 * t).astype(np.float32)
    assert not detect_double_clap(steady, sample_rate=sr)

    # Single sharp clap should NOT trigger double clap.
    single = np.zeros(sr, dtype=np.float32)
    single[2000:2040] = 0.85
    assert not detect_double_clap(single, sample_rate=sr)

    # Two sharp claps 0.35s apart MUST trigger double clap.
    double_clap = np.zeros(sr, dtype=np.float32)
    double_clap[2000:2040] = 0.85
    double_clap[7600:7640] = 0.85
    assert detect_double_clap(double_clap, sample_rate=sr)

    # Four claps must NOT trigger 2-clap detection.
    four_claps = double_clap.copy()
    four_claps[11000:11040] = 0.85
    four_claps[14000:14040] = 0.85
    assert not detect_double_clap(four_claps, sample_rate=sr)


def test_account_settings_store_roundtrip(tmp_path: Path) -> None:
    store = AccountSettingsStore(tmp_path / "settings.json")
    saved = store.save(
        AccountSettings(
            wake_keywords=["hey jarvis", "open nexus"],
            require_owner_voice=True,
            clap_trigger_enabled=True,
            speaker_threshold=0.9,
            muted=False,
        )
    )
    loaded = store.load()
    assert loaded == saved


def test_account_settings_api_endpoints() -> None:
    client = TestClient(app)
    res = client.get("/api/account/settings")
    assert res.status_code == 200
    assert "wake_keywords" in res.json()
    assert "voice_enrolled" in res.json()
