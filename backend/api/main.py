"""NEXUS Studio FastAPI backend (bound to 127.0.0.1 by default)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
os.chdir(_BACKEND_ROOT)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from nexus_desktop.system_info import get_system_status
from nexus_tools.doc_store import DocumentStore
from nexus_tools.image_gen import LocalImageGenerator
from nexus_tools.web_search import format_search_context, needs_web_search, search_web_snippets
from nexus_voice.account_settings import AccountSettings, AccountSettingsStore
from nexus_voice.speaker_verification import SpeakerVerifier
from nexus_voice.trigger_service import LaptopTriggerService

app = FastAPI(title="NEXUS Studio API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

_RESPONDERS: dict[str, Any] = {}
_RESPONDER_LOCK = threading.Lock()
_DOC_STORE = DocumentStore()
_IMAGE_GEN = LocalImageGenerator()
_STT_MODEL: Any = None
_SETTINGS_STORE = AccountSettingsStore()
_VERIFIER = SpeakerVerifier()
_WAKE_STT_MODEL: Any = None


def _get_stt_model() -> Any:
    global _STT_MODEL
    if _STT_MODEL is None:
        from faster_whisper import WhisperModel

        _STT_MODEL = WhisperModel("small.en", device="cpu", compute_type="int8")
    return _STT_MODEL


def _get_wake_stt_model() -> Any:
    global _WAKE_STT_MODEL
    if _WAKE_STT_MODEL is None:
        from faster_whisper import WhisperModel

        _WAKE_STT_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    return _WAKE_STT_MODEL


_TRIGGER_SERVICE = LaptopTriggerService(
    stt_loader=_get_stt_model,
    wake_stt_loader=_get_wake_stt_model,
    responder_loader=lambda: _get_responder("instruct"),
    settings_store=_SETTINGS_STORE,
    verifier=_VERIFIER,
)

_IMAGE_CMD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:generate|create|draw|make)\s+(?:an?\s+)?(?:image|picture|photo|art)\s+(?:of\s+)?(.+)$",
    re.IGNORECASE,
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    model: Literal["instruct", "nexus-gpt"] = "instruct"
    max_new_tokens: int = Field(default=160, ge=8, le=512)
    use_web_search: bool = True


class ChatResponse(BaseModel):
    model_label: str
    reply: str
    sources: list[str] = Field(default_factory=list)
    image_url: str | None = None


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=500)
    steps: int = Field(default=2, ge=1, le=8)


class AccountSettingsPayload(BaseModel):
    wake_keywords: list[str] = Field(default_factory=lambda: ["hey nexus", "open nexus"])
    require_owner_voice: bool = False
    clap_trigger_enabled: bool = True
    speaker_threshold: float = Field(default=0.88, ge=0.5, le=0.99)
    muted: bool = False


def _load_json(path: str | Path, default: Any) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _get_responder(model_key: str) -> Any:
    with _RESPONDER_LOCK:
        if model_key not in _RESPONDERS:
            from nexus_voice.conversation import InstructResponder, NexusGPTResponder

            if model_key == "nexus-gpt":
                _RESPONDERS[model_key] = NexusGPTResponder()
            else:
                _RESPONDERS[model_key] = InstructResponder()
        return _RESPONDERS[model_key]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "NEXUS Studio"}


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    gpt_eval = _load_json("experiments/nexus_10m_eval.json", {})
    adapt_eval = _load_json("experiments/nexus_adapt_eval.json", {})
    return {
        "models": [
            {
                "id": "instruct",
                "name": "NEXUS-Adapt (Qwen2.5-0.5B + LoRA)",
                "track": "Track B — Pretrained + LoRA fine-tuned",
                "parameters": adapt_eval.get("total_params", 494573440),
                "trainable_params": adapt_eval.get("trainable_params", 540672),
            },
            {
                "id": "nexus-gpt",
                "name": "NEXUS-GPT-10M (From Scratch)",
                "track": "Track A — Random initialization",
                "parameters": gpt_eval.get("parameters", 6838784),
                "test_ppl": gpt_eval.get("test_ppl"),
            },
        ]
    }


@app.get("/api/docs")
def list_docs() -> dict[str, Any]:
    return {"docs": _DOC_STORE.doc_names, "chunks": len(_DOC_STORE.chunks)}


@app.delete("/api/docs")
def clear_docs() -> dict[str, str]:
    _DOC_STORE.clear()
    return {"status": "cleared"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit.")
    try:
        info = _DOC_STORE.add_file(file.filename or "document.txt", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**info, "docs": _DOC_STORE.doc_names}


@app.post("/api/voice")
async def transcribe_voice(audio: UploadFile = File(...)) -> dict[str, Any]:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        from faster_whisper.audio import decode_audio

        cfg = _SETTINGS_STORE.load()
        decoded = decode_audio(str(tmp_path), sampling_rate=16000)

        if cfg.require_owner_voice:
            if not _VERIFIER.is_enrolled():
                raise HTTPException(
                    status_code=403,
                    detail="Owner voice match is enabled, but no voice profile is enrolled.",
                )
            _VERIFIER.threshold = cfg.speaker_threshold
            ver = _VERIFIER.verify(decoded, sample_rate=16000)
            if not ver.verified:
                raise HTTPException(
                    status_code=403,
                    detail=f"Voice rejected (score={ver.score}, threshold={ver.threshold}).",
                )

        stt = _get_stt_model()
        segments, _ = stt.transcribe(decoded, language="en", beam_size=3, vad_filter=True)
        seg_list = list(segments)
        text = " ".join(s.text.strip() for s in seg_list).strip()
        avg_logprob = (
            sum(s.avg_logprob for s in seg_list) / len(seg_list) if seg_list else -10.0
        )
        return {"transcript": text, "avg_logprob": round(avg_logprob, 3)}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/voice/mic")
def transcribe_pc_mic() -> dict[str, Any]:
    """Record one utterance from the PC microphone with VAD, verify owner, and transcribe."""
    from nexus_voice.vad import record_utterance_vad

    cfg = _SETTINGS_STORE.load()
    if cfg.muted:
        raise HTTPException(status_code=403, detail="Microphone is hard-muted in Account Settings.")

    audio = record_utterance_vad()
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="No speech detected. Please speak clearly.")

    if cfg.require_owner_voice:
        if not _VERIFIER.is_enrolled():
            raise HTTPException(
                status_code=403,
                detail="Owner voice match is enabled, but no voice profile is enrolled.",
            )
        _VERIFIER.threshold = cfg.speaker_threshold
        ver = _VERIFIER.verify(audio, sample_rate=16000)
        if not ver.verified:
            raise HTTPException(
                status_code=403,
                detail=f"Voice rejected (score={ver.score}, threshold={ver.threshold}).",
            )

    stt = _get_stt_model()
    segments, _ = stt.transcribe(audio, language="en", beam_size=3, vad_filter=True)
    seg_list = list(segments)
    text = " ".join(s.text.strip() for s in seg_list).strip()
    avg_logprob = sum(s.avg_logprob for s in seg_list) / len(seg_list) if seg_list else -10.0
    return {"transcript": text, "avg_logprob": round(avg_logprob, 3)}


@app.get("/api/account/settings")
def get_account_settings() -> dict[str, Any]:
    cfg = _SETTINGS_STORE.load()
    return {
        "wake_keywords": cfg.wake_keywords,
        "require_owner_voice": cfg.require_owner_voice,
        "clap_trigger_enabled": cfg.clap_trigger_enabled,
        "speaker_threshold": cfg.speaker_threshold,
        "muted": cfg.muted,
        "voice_enrolled": _VERIFIER.is_enrolled(),
        "trigger_running": _TRIGGER_SERVICE.running,
        "last_trigger": _TRIGGER_SERVICE.last_trigger,
        "last_interaction": _TRIGGER_SERVICE.last_interaction,
    }


@app.post("/api/account/settings")
def save_account_settings(payload: AccountSettingsPayload) -> dict[str, Any]:
    cleaned_kw = [k.strip().lower() for k in payload.wake_keywords if k.strip()]
    cfg = AccountSettings(
        wake_keywords=cleaned_kw or ["hey nexus"],
        require_owner_voice=payload.require_owner_voice,
        clap_trigger_enabled=payload.clap_trigger_enabled,
        speaker_threshold=payload.speaker_threshold,
        muted=payload.muted,
    )
    _SETTINGS_STORE.save(cfg)
    _VERIFIER.threshold = cfg.speaker_threshold
    return get_account_settings()


@app.post("/api/account/voice")
async def upload_owner_voice(audio: UploadFile = File(...)) -> dict[str, Any]:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    suffix = Path(audio.filename or "voice.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        from faster_whisper.audio import decode_audio

        decoded = decode_audio(str(tmp_path), sampling_rate=16000)
        if len(decoded) < 16000:
            raise HTTPException(
                status_code=400,
                detail="Please provide at least 1.5 seconds of clear speech.",
            )
        mid = len(decoded) // 2
        _VERIFIER.enrol([decoded[:mid], decoded[mid:]], sample_rate=16000)
        return {"status": "enrolled", "voice_enrolled": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Voice enrolment failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/account/voice/mic")
def enrol_owner_voice_via_pc_mic() -> dict[str, Any]:
    """Record 3.5 seconds directly from the PC microphone via sounddevice and enrol."""
    import sounddevice as sd

    sr = 16000
    duration = 3.5
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    mono = audio.squeeze(-1)
    mid = len(mono) // 2
    try:
        _VERIFIER.enrol([mono[:mid], mono[mid:]], sample_rate=sr)
        return {"status": "enrolled", "voice_enrolled": True}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/account/voice")
def delete_owner_voice() -> dict[str, Any]:
    deleted = _VERIFIER.delete_profile()
    return {"deleted": deleted, "voice_enrolled": _VERIFIER.is_enrolled()}


@app.post("/api/trigger/start")
def start_trigger_listener() -> dict[str, Any]:
    _TRIGGER_SERVICE.start()
    return {"trigger_running": _TRIGGER_SERVICE.running}


@app.post("/api/trigger/stop")
def stop_trigger_listener() -> dict[str, Any]:
    _TRIGGER_SERVICE.stop()
    return {"trigger_running": _TRIGGER_SERVICE.running}


@app.post("/api/image")
def generate_image(req: ImageRequest) -> dict[str, str]:
    out_path = _IMAGE_GEN.generate(req.prompt, steps=req.steps)
    return {"image_url": f"/api/images/{out_path.name}", "prompt": req.prompt}


@app.get("/api/images/{filename}")
def get_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = (_IMAGE_GEN.output_dir / safe_name).resolve()
    if target.parent != _IMAGE_GEN.output_dir.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(target, media_type="image/png")


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # Handle explicit image-generation requests directly.
    img_match = _IMAGE_CMD_RE.match(req.message)
    if img_match and req.model == "instruct":
        prompt = img_match.group(1).strip()
        out_path = _IMAGE_GEN.generate(prompt)
        return ChatResponse(
            model_label="stabilityai/sd-turbo (local)",
            reply=f"Generated image for: {prompt}",
            image_url=f"/api/images/{out_path.name}",
        )

    responder = _get_responder(req.model)
    if req.model == "nexus-gpt":
        reply = responder.reply(req.message, max_new_tokens=req.max_new_tokens)
        return ChatResponse(model_label=responder.label, reply=reply)

    context_parts: list[str] = []
    sources: list[str] = []
    fallback_lines: list[str] = []

    if _DOC_STORE.chunks:
        doc_hits = _DOC_STORE.search(req.message, top_k=3)
        if doc_hits:
            doc_lines = ["Document excerpts:"]
            for hit in doc_hits:
                doc_lines.append(f"- [{hit.doc_name}] {hit.text}")
                fallback_lines.append(f"[{hit.doc_name}] {hit.text}")
                if f"doc:{hit.doc_name}" not in sources:
                    sources.append(f"doc:{hit.doc_name}")
            context_parts.append("\n".join(doc_lines))

    if req.use_web_search and needs_web_search(req.message):
        try:
            snippets = search_web_snippets(req.message, max_results=4)
            if snippets:
                context_parts.append(format_search_context(snippets))
                for s in snippets:
                    fallback_lines.append(f"• {s['title']}: {s['body']}")
                    if str(s.get("url", "")).startswith("http"):
                        sources.append(s["url"])
        except Exception:
            pass

    extra_context = "\n\n".join(context_parts)
    reply = responder.reply(
        req.message, max_new_tokens=req.max_new_tokens, extra_context=extra_context
    )

    # Guard against 0.5B model false refusals when grounded context was already retrieved.
    lower_reply = reply.lower()
    if fallback_lines and any(
        phrase in lower_reply
        for phrase in ("i can't", "cannot provide", "sorry,", "without access", "don't have access")
    ):
        reply = "\n".join(fallback_lines[:4])

    return ChatResponse(model_label=responder.label, reply=reply, sources=sources)


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    audit_path = Path("logs/audit.jsonl")
    audit_entries: list[dict[str, Any]] = []
    if audit_path.exists():
        lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        audit_entries = [json.loads(ln) for ln in lines[-20:]]

    return {
        "system": get_system_status(),
        "nexus_10m_history": _load_json("experiments/nexus_10m_history.json", []),
        "nexus_10m_eval": _load_json("experiments/nexus_10m_eval.json", {}),
        "nexus_adapt_eval": _load_json("experiments/nexus_adapt_eval.json", {}),
        "audit_log": list(reversed(audit_entries)),
    }


def _warmup_models() -> None:
    """Preload wake STT, command STT, and instruction responder in background."""
    try:
        _get_wake_stt_model()
        _get_stt_model()
        _get_responder("instruct")
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="NEXUS Studio FastAPI server.")
    parser.add_argument(
        "--autostart-listener",
        action="store_true",
        help="Start 2-clap and wake-keyword listener automatically on launch.",
    )
    args = parser.parse_args()

    threading.Thread(target=_warmup_models, daemon=True).start()
    if args.autostart_listener:
        _TRIGGER_SERVICE.start()

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
