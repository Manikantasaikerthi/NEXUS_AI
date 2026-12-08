"""Train a custom ByteLevel BPE tokenizer strictly on the training split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_train_texts(train_jsonl: Path) -> Iterator[str]:
    """Yield document texts from the training JSONL split."""
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def train_bpe_tokenizer(config: dict) -> Path:
    """Train and save a ByteLevel BPE tokenizer on train.jsonl only."""
    tok_cfg = config["tokenizer"]
    data_dir = Path(config["data"]["output_dir"])
    train_path = data_dir / "train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training split not found at {train_path}. Run data/prepare_dataset.py first."
        )

    out_dir = Path(tok_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=int(tok_cfg["vocab_size"]),
        min_frequency=int(tok_cfg.get("min_frequency", 2)),
        special_tokens=list(tok_cfg["special_tokens"]),
    )

    tokenizer.train_from_iterator(iter_train_texts(train_path), trainer=trainer)
    save_path = out_dir / "tokenizer.json"
    tokenizer.save(str(save_path))

    # Verify round-trip encode/decode on a sample string.
    sample = "NEXUS-LLM builds small language models locally on Windows 11."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)
    print(f"Saved tokenizer  : {save_path}")
    print(f"Vocab size       : {tokenizer.get_vocab_size()}")
    print(f"Sample tokens ({len(encoded.ids)}): {encoded.tokens[:12]}")
    print(f"Round-trip match : {decoded == sample}")
    return save_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train custom BPE tokenizer.")
    parser.add_argument("--config", default="configs/nexus_10m.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_bpe_tokenizer(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
