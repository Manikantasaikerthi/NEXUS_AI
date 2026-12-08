"""Tier 1 allowlisted Windows application launcher (no shell=True)."""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from pathlib import Path

# Fixed, non-shell launch targets for approved Windows applications.
_EXE_CANDIDATES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "vscode": [
        str(Path.home() / "AppData/Local/Programs/Microsoft VS Code/Code.exe"),
        "code.cmd",
    ],
    "edge": [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
}

# Fixed Microsoft Store AppIDs launched via explorer.exe shell:AppsFolder\<AppID> (shell=False).
_STORE_APP_IDS: dict[str, str] = {
    "whatsapp": r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
}


def open_app(app_name: str) -> str:
    """Launch an allowlisted Windows application without shell=True."""
    canonical = app_name.strip().lower()

    if canonical in _STORE_APP_IDS:
        subprocess.Popen(["explorer.exe", _STORE_APP_IDS[canonical]], shell=False)
        return f"Opened {canonical}."

    candidates = _EXE_CANDIDATES.get(canonical)
    if not candidates:
        raise ValueError(f"Unsupported app '{app_name}'")

    for candidate in candidates:
        resolved = candidate if Path(candidate).exists() else shutil.which(candidate)
        if resolved:
            subprocess.Popen([resolved], shell=False)
            return f"Opened {canonical}."

    raise FileNotFoundError(f"Could not locate executable for '{canonical}' on this system.")


_WEBSITE_URLS: dict[str, str] = {
    "instagram": "https://www.instagram.com",
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "google": "https://www.google.com",
    "linkedin": "https://www.linkedin.com",
    "gmail": "https://mail.google.com",
    "wikipedia": "https://www.wikipedia.org",
}


def open_website(site_name: str, browser: str | None = None, query: str | None = None) -> str:
    """Open an allowlisted website URL visibly via Windows ShellExecute."""
    from urllib.parse import quote_plus

    canonical = site_name.strip().lower()
    url = _WEBSITE_URLS.get(canonical)
    if not url:
        raise ValueError(f"Unsupported website '{site_name}'")

    if canonical == "google" and query:
        url = f"https://www.google.com/search?q={quote_plus(query.strip()[:120])}"

    try:
        os.startfile(url)  # noqa: S606
    except Exception:
        webbrowser.open(url)
    return f"Opened {query or canonical} in your browser."
