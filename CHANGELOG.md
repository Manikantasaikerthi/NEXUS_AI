# NEXUS-LLM Changelog & Milestone Tracker

All milestones require actual command/test evidence before being marked complete.

## [Unreleased] — Phase 0 & Phase 1 Milestones (2026-12-08)

### Phase 0 — Environment & Hardware Verification (PASSED)
- Created `.venv` (`Python 3.13.5`) and installed `torch 2.11.0+cu128`.
- Verified `scripts/verify_env.py`:
  - `CUDA available: True` on **NVIDIA GeForce RTX 4060 Laptop GPU** (`PyTorch CUDA: 12.8`)
  - `GPU tensor OK`: 512x512 matmul, `peak_allocated=11.12 MiB`
  - `Audio (sd)`: `8 input(s), 8 output(s)` (`Default I/O: input index=1, output index=4`)
  - Disk: `229.82 GB` free; RAM: `8.40 GiB` free / `23.71 GiB` total

### Phase 1A — Data Pipeline, Custom BPE Tokenizer & NEXUS-10M Smoke Training (PASSED)
- `data/prepare_dataset.py` (`HuggingFaceFW/fineweb-edu`, `sample-10BT`):
  - Scanned `2,583` rows, kept `2,500` deduplicated documents, split by document: `train=2,250` (`8,443,535` chars), `val=125` (`500,280` chars), `test=125` (`410,682` chars).
- `tokenizer/train_tokenizer.py`:
  - Trained custom 8,000-token ByteLevel BPE tokenizer strictly on `train.jsonl`; round-trip match `True`.
- `model/gpt.py` & `tests/test_gpt.py`:
  - Implemented decoder-only GPT Transformer (`6,838,784` unique trainable parameters with tied embeddings).
  - Unit tests (`pytest tests/test_gpt.py -v`): `3 passed in 3.68s` (shapes, causal mask non-leakage, gradients & generation).
- `training/pretrain.py` (200-step GPU smoke run, `batch_size=4`, `grad_accum=4`, `context_length=256`):
  - `Train tokens: 2,167,672` (`8,467` chunks); `Val tokens: 131,305` (`512` chunks)
  - Validation loss improved from `9.0195` (`val_ppl=8262.24` at step 0) to `6.9450` (`val_ppl=1037.98` at step 200)
  - Throughput: `~58,776 tok/s`, Peak VRAM: `460.4 MiB`
  - Saved checkpoint: `checkpoints/nexus_10m_smoke.pt` (`26.11 MiB`)

### Phase 1B — Push-to-Talk Local Voice Prototype (Implemented)
- `nexus_voice/push_to_talk.py`: local `sounddevice` capture + `faster-whisper` (`tiny.en`) STT + `pyttsx3` offline Windows TTS.

### Next Steps
- Run a longer NEXUS-10M / NEXUS-25M pretraining experiment (e.g., 1,000–2,000 steps) and evaluate on `test.jsonl`.
- Begin Track B (NEXUS-Adapt LoRA fine-tuning) and/or Phase 2 (wake-word detection) after testing live push-to-talk round-trip.
