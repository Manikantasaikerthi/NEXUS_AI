"""Minimal reproducible pretraining script for NEXUS-GPT (Track A).

Trains from random initialization on tokenized FineWeb-Edu splits, logs
training/validation loss, perplexity, throughput (tok/s), and peak VRAM,
and saves a resumable checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from model.gpt import GPT, GPTConfig


class TokenChunkDataset(Dataset):
    """Fixed-length next-token prediction chunks from a 1D token tensor."""

    def __init__(self, tokens: torch.Tensor, context_length: int) -> None:
        self.tokens = tokens
        self.context_length = context_length
        self.num_chunks = max(0, (len(tokens) - 1) // context_length)

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.context_length
        chunk = self.tokens[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]


def encode_jsonl(jsonl_path: Path, tokenizer: Tokenizer, eos_id: int) -> torch.Tensor:
    """Encode a JSONL document split into a flat 1D int64 token tensor."""
    ids: list[int] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            ids.extend(tokenizer.encode(text).ids)
            ids.append(eos_id)
    return torch.tensor(ids, dtype=torch.long)


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: torch.device, max_batches: int = 25) -> float:
    """Compute average cross-entropy loss on a validation/test loader."""
    model.eval()
    total_loss = 0.0
    count = 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        assert loss is not None
        total_loss += float(loss.item())
        count += 1
    model.train()
    return total_loss / max(1, count)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretrain NEXUS-GPT from scratch.")
    parser.add_argument("--config", default="configs/nexus_10m.yaml")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-path", default="checkpoints/nexus_10m_smoke.pt")
    parser.add_argument("--history-path", default="experiments/nexus_10m_history.json")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    m_cfg = cfg_raw["model"]
    gpt_cfg = GPTConfig(
        vocab_size=int(m_cfg["vocab_size"]),
        context_length=int(m_cfg["context_length"]),
        embed_dim=int(m_cfg["embed_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        num_heads=int(m_cfg["num_heads"]),
        ffn_dim=int(m_cfg["ffn_dim"]),
        dropout=float(m_cfg["dropout"]),
        tie_weights=bool(m_cfg.get("tie_weights", True)),
    )

    tok_path = Path(cfg_raw["tokenizer"]["output_dir"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("<|eos|> token missing from tokenizer")

    data_dir = Path(cfg_raw["data"]["output_dir"])
    train_tokens = encode_jsonl(data_dir / "train.jsonl", tokenizer, eos_id)
    val_tokens = encode_jsonl(data_dir / "val.jsonl", tokenizer, eos_id)

    train_ds = TokenChunkDataset(train_tokens, gpt_cfg.context_length)
    val_ds = TokenChunkDataset(val_tokens, gpt_cfg.context_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT(gpt_cfg).to(device)
    param_count = model.count_parameters()

    print(f"Device          : {device}")
    print(f"Parameters      : {param_count:,}")
    print(f"Train tokens    : {len(train_tokens):,} ({len(train_ds)} chunks)")
    print(f"Val tokens      : {len(val_tokens):,} ({len(val_ds)} chunks)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    warmup_steps = min(100, max(1, args.max_steps // 10))
    train_iter = iter(train_loader)
    start_time = time.perf_counter()
    tokens_processed = 0
    val_loss = evaluate(model, val_loader, device)
    print(f"step=0 | val_loss={val_loss:.4f} | val_ppl={math.exp(val_loss):.2f}")
    history: list[dict[str, float | int]] = [
        {"step": 0, "val_loss": round(val_loss, 4), "val_ppl": round(math.exp(val_loss), 2)}
    ]

    model.train()
    for step in range(1, args.max_steps + 1):
        lr = get_lr(step - 1, warmup_steps, args.max_steps, args.lr, args.lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            assert loss is not None
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item()) / args.grad_accum
            tokens_processed += x.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            elapsed = time.perf_counter() - start_time
            tok_per_sec = tokens_processed / max(1e-6, elapsed)
            val_loss = evaluate(model, val_loader, device)
            val_ppl = math.exp(min(val_loss, 20.0))
            peak_mb = (
                torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
            )
            print(
                f"step={step} | train_loss={accum_loss:.4f} | val_loss={val_loss:.4f} "
                f"| val_ppl={val_ppl:.2f} | tok/s={tok_per_sec:.0f} | peak_vram={peak_mb:.1f} MiB"
            )
            history.append(
                {
                    "step": step,
                    "train_loss": round(accum_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 2),
                    "tok_per_sec": round(tok_per_sec, 1),
                    "peak_vram_mib": round(peak_mb, 1),
                }
            )

    history_path = Path(args.history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": vars(gpt_cfg),
            "step": args.max_steps,
            "val_loss": val_loss,
        },
        save_path,
    )
    ckpt_mb = save_path.stat().st_size / 1024**2
    print(f"Saved checkpoint: {save_path} ({ckpt_mb:.2f} MiB)")

    prompt_text = "The solar system"
    prompt_ids = torch.tensor([tokenizer.encode(prompt_text).ids], dtype=torch.long, device=device)
    gen_ids = model.generate(prompt_ids, max_new_tokens=40, temperature=0.8, top_k=40)
    print(f"Sample output   : {tokenizer.decode(gen_ids[0].tolist())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
