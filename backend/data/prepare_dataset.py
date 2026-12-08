"""Stream, clean, deduplicate, and split a small FineWeb-Edu sample by document.

Splits happen at the document level BEFORE any sequence chunking so that
overlapping chunks from the same source document never leak across splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from tqdm import tqdm


_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive whitespace while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines).strip()
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned)


def is_valid_document(text: str, min_chars: int, max_chars: int) -> bool:
    """Filter out empty, too-short, too-long, or mostly non-printable documents."""
    if not text or len(text) < min_chars or len(text) > max_chars:
        return False
    printable = sum(ch.isprintable() or ch == "\n" for ch in text)
    return (printable / len(text)) >= 0.98


def prepare_splits(config: dict[str, Any]) -> dict[str, Any]:
    """Stream documents, deduplicate, split by document, and write JSONL files."""
    data_cfg = config["data"]
    out_dir = Path(data_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stream = load_dataset(
        data_cfg["dataset_name"],
        name=data_cfg.get("dataset_config"),
        split=data_cfg.get("split", "train"),
        streaming=True,
    )

    target_docs = int(data_cfg["target_docs"])
    min_chars = int(data_cfg["min_doc_chars"])
    max_chars = int(data_cfg["max_doc_chars"])

    seen_hashes: set[str] = set()
    docs: list[dict[str, str]] = []
    scanned = 0

    for row in tqdm(stream, desc="Streaming FineWeb-Edu", total=target_docs * 2):
        scanned += 1
        raw_text = row.get("text", "")
        cleaned = normalize_text(raw_text)
        if not is_valid_document(cleaned, min_chars, max_chars):
            continue

        doc_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
        if doc_hash in seen_hashes:
            continue
        seen_hashes.add(doc_hash)

        docs.append({"id": doc_hash, "text": cleaned})
        if len(docs) >= target_docs:
            break

    # Deterministic shuffle by seed before splitting by document.
    import random

    rng = random.Random(int(data_cfg.get("seed", 42)))
    rng.shuffle(docs)

    n_total = len(docs)
    n_train = int(n_total * float(data_cfg["train_ratio"]))
    n_val = int(n_total * float(data_cfg["val_ratio"]))

    splits = {
        "train": docs[:n_train],
        "val": docs[n_train : n_train + n_val],
        "test": docs[n_train + n_val :],
    }

    stats: dict[str, Any] = {
        "dataset_name": data_cfg["dataset_name"],
        "dataset_config": data_cfg.get("dataset_config"),
        "scanned_rows": scanned,
        "kept_docs": n_total,
        "splits": {},
    }

    for split_name, split_docs in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        chars = 0
        with path.open("w", encoding="utf-8") as f:
            for item in split_docs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                chars += len(item["text"])
        stats["splits"][split_name] = {"docs": len(split_docs), "chars": chars}

    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare NEXUS-LLM text splits.")
    parser.add_argument("--config", default="configs/nexus_10m.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    stats = prepare_splits(config)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
