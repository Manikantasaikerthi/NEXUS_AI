# NEXUS-LLM

**Build. Train. Fine-tune. Evaluate. Deploy. Assist.**

An end-to-end, local-first Small Language Model (SLM) engineering platform and permission-controlled desktop voice assistant built on Windows 11 (NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM).

## Project Architecture

```text
NEXUS_AI/
├── backend/                  # Python ML, Voice, Agent & FastAPI Server
│   ├── api/                  # FastAPI endpoints (127.0.0.1:8000)
│   ├── configs/              # Training & model YAML configs
│   ├── data/                 # FineWeb-Edu streaming & NEXUS SFT dataset
│   ├── evaluation/           # Held-out test perplexity & latency evaluator
│   ├── experiments/          # Saved training histories & eval reports
│   ├── model/                # NEXUS-GPT PyTorch Transformer from scratch
│   ├── nexus_agent/          # Command router, schema validator, PolicyEngine, AuditLog
│   ├── nexus_desktop/        # Read-only system metrics & allowlisted app/web launcher
│   ├── nexus_tools/          # DuckDuckGo web search, PDF/TXT RAG, sd-turbo image gen
│   ├── nexus_voice/          # VAD, 2-clap detector, wake word, speaker check, trigger service
│   ├── tokenizer/            # Custom 8K ByteLevel BPE tokenizer trainer
│   ├── training/             # Pretraining (Track A) & LoRA SFT (Track B)
│   ├── tests/                # 20 unit, safety, API, tool & voice tests
│   ├── requirements.txt
│   ├── Dockerfile
│   └── docker-compose.yml
├── frontend/                 # React + Vite AI Studio UI (Vercel-ready)
├── docs/                     # Threat model & privacy policy
├── scripts/                  # Env check, background launcher & Windows Startup installer
├── Start_NEXUS.bat           # 1-Click local launcher (backend listener + UI)
└── vercel.json               # Vercel static frontend deployment config
```

## One-Click Local Start (Windows)

Double-click **`Start_NEXUS.bat`** in the project root — it starts the backend (`--autostart-listener`), launches the Vite UI, and opens `http://127.0.0.1:5173/`.

To auto-listen every time you boot Windows (no admin required):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_startup.ps1
```

## Measured Benchmarks (RTX 4060 Laptop GPU, 8 GB VRAM)

- **Track A — NEXUS-GPT-10M (From Scratch):** `6,838,784` params, `8K` custom BPE tokenizer, `1,200` steps on `8.47M` `FineWeb-Edu` tokens (`~59,051 tok/s`, `460.4 MiB` peak VRAM). Held-out test perplexity dropped from `8,280.02` (step 0) to **`368.98`** (`test_loss=5.9107` on `460,980` test tokens).
- **Track B — NEXUS-Adapt (LoRA Fine-Tuning):** `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (`r=8`, `alpha=16`, `540,672` trainable / `494.57M` total = **`0.109%`**) trained in `13.02s` (`1,247.4 MiB` peak VRAM).

## Deploying Frontend to Vercel

`vercel.json` is configured to build `frontend/` (`frontend/dist`).
> **Note:** Vercel hosts the static React frontend only; local PyTorch inference, microphone capture, and desktop tools run on your local PC backend (`127.0.0.1:8000`).
