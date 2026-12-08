# NEXUS-LLM & NEXUS Voice Threat Model & Privacy Policy

## 1. Security Boundaries
1. **The LLM is never the security boundary.** All model outputs are treated as untrusted text.
2. **Three distinct systems:**
   - **Wake-word detection** (`nexus_voice/wake_word.py`): triggers listening only; never authorizes actions.
   - **Speaker verification** (`nexus_voice/speaker_verification.py`): probabilistic acoustic match; cannot guarantee identity or defeat all replay/synthetic audio.
   - **Deterministic Policy Engine** (`nexus_agent/policy_engine.py`): enforces fixed permission tiers and allowlists independently of the LLM.

## 2. Permission Tiers
- **Tier 0 (Read-only):** `get_system_status`, `list_allowlisted_apps`.
- **Tier 1 (Reversible / Low-impact):** `open_app` (fixed allowlist, `shell=False`), `open_website` (fixed HTTPS URL map).
- **Tier 2 (Modifying):** Requires explicit confirmation (future phases).
- **Tier 3 (Destructive / High-impact):** Arbitrary PowerShell/CMD, bulk deletion, security/registry edits, financial/account actions — **denied by default**.

## 3. Privacy & Local-First Guarantees
- Audio capture, Whisper STT, LLM inference, and `pyttsx3` TTS run locally with zero paid cloud APIs.
- Hard mute (`set_muted(True)`) stops microphone capture.
- Owner voice enrolment discards raw audio and stores only an averaged L2-normalized embedding under `voice_profiles/owner_profile.npz` (gitignored), with a `--delete-profile` command.
- Local FastAPI server binds to `127.0.0.1:8000` by default.
