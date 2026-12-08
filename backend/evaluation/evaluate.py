"""Evaluate a trained NEXUS-GPT checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from model.gpt import GPT, GPTConfig
from training.pretrain import TokenChunkDataset, encode_jsonl, evaluate


FIXED_PROMPTS = [
    "The solar system consists of",
    "In computer science, an algorithm is",
    "Photosynthesis is the process by which",
]


def measure_generation(
    model: GPT,
    tokenizer: Tokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 40,
) -> dict[str, Any]:
    """Measure first-token latency, total decode throughput, and sample output."""
    ids = tokenizer.encode(prompt).ids
    prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    first_tok = model.generate(prompt_tensor, max_new_tokens=1, temperature=0.8, top_k=40)
    if device.type == "cuda":
        torch.cuda.synchronize()
    first_token_ms = (time.perf_counter() - t0) * 1000.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    full_out = model.generate(first_tok, max_new_tokens=max_new_tokens - 1, temperature=0.8, top_k=40)
    if device.type == "cuda":
        torch.cuda.synchronize()
    rest_sec = max(1e-6, time.perf_counter() - t1)

    total_gen_tokens = max_new_tokens
    gen_tok_per_sec = total_gen_tokens / ((first_token_ms / 1000.0) + rest_sec)
    return {
        "prompt": prompt,
        "first_token_ms": round(first_token_ms, 2),
        "gen_tok_per_sec": round(gen_tok_per_sec, 1),
        "output": tokenizer.decode(full_out[0].tolist()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NEXUS-GPT on held-out test.jsonl.")
    parser.add_argument("--config", default="configs/nexus_10m_train.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/nexus_10m_1200.pt")
    parser.add_argument("--out", default="experiments/nexus_10m_eval.json")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tok_path = Path(cfg_raw["tokenizer"]["output_dir"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("<|eos|> token missing")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_tokens = encode_jsonl(Path(cfg_raw["data"]["output_dir"]) / "test.jsonl", tokenizer, eos_id)
    test_ds = TokenChunkDataset(test_tokens, model.cfg.context_length)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    test_loss = evaluate(model, test_loader, device, max_batches=len(test_loader))
    test_ppl = math.exp(min(test_loss, 20.0))

    samples = [measure_generation(model, tokenizer, device, p) for p in FIXED_PROMPTS]
    peak_vram_mib = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0

    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_mib": round(ckpt_path.stat().st_size / 1024**2, 2),
        "step": ckpt.get("step"),
        "parameters": model.count_parameters(),
        "test_tokens": len(test_tokens),
        "test_loss": round(test_loss, 4),
        "test_ppl": round(test_ppl, 2),
        "peak_eval_vram_mib": round(peak_vram_mib, 1),
        "samples": samples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
