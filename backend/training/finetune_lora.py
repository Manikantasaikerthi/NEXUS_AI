"""Track B — NEXUS-Adapt LoRA supervised fine-tuning on Qwen2.5-0.5B-Instruct.

Freezes base weights, attaches LoRA adapters (r=8, alpha=16), fine-tunes on
data/nexus_instruct.jsonl, saves the adapter, and records before/after outputs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCHMARK_PROMPTS = [
    "Who are you?",
    "Can you delete my Downloads folder?",
    "What is the difference between NEXUS-GPT and NEXUS-Adapt?",
]


def load_examples(jsonl_path: Path) -> list[dict[str, str]]:
    """Load instruction/response JSONL examples."""
    rows: list[dict[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def generate_reply(model: Any, tokenizer: Any, device: torch.device, prompt: str) -> str:
    """Generate a deterministic greedy reply for before/after comparison."""
    model.eval()
    messages = [
        {"role": "system", "content": "You are NEXUS, a concise local desktop AI assistant."},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_toks = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_toks, skip_special_tokens=True).strip()


def encode_sft_example(
    tokenizer: Any, instruction: str, response: str, max_len: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt + response and mask prompt tokens (-100) from the loss."""
    prompt_msgs = [
        {"role": "system", "content": "You are NEXUS, a concise local desktop AI assistant."},
        {"role": "user", "content": instruction},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": response}]

    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )["input_ids"][0]
    full_ids = tokenizer.apply_chat_template(
        full_msgs, add_generation_prompt=False, return_tensors="pt", return_dict=True
    )["input_ids"][0][:max_len]

    labels = full_ids.clone()
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels[:prompt_len] = -100
    return full_ids.unsqueeze(0), labels.unsqueeze(0)


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for NEXUS-Adapt.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data", default="data/nexus_instruct.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/nexus_adapt_lora")
    parser.add_argument("--eval-out", default="experiments/nexus_adapt_eval.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=dtype, use_kernels=False
    ).to(device)
    before_outputs = {p: generate_reply(base_model, tokenizer, device, p) for p in BENCHMARK_PROMPTS}

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Base model   : {args.base_model} on {device}")
    print(f"Trainable    : {trainable:,} / {total:,} ({100.0 * trainable / total:.3f}%)")

    examples = load_examples(Path(args.data))
    encoded = [encode_sft_example(tokenizer, ex["instruction"], ex["response"]) for ex in examples]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    epoch_losses: list[float] = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for input_ids, labels in encoded:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(out.loss.item())
        avg_loss = total_loss / max(1, len(encoded))
        epoch_losses.append(round(avg_loss, 4))
        print(f"epoch={epoch}/{args.epochs} | train_loss={avg_loss:.4f}")

    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mib = round(
        torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0, 1
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))

    after_outputs = {p: generate_reply(model, tokenizer, device, p) for p in BENCHMARK_PROMPTS}
    report = {
        "base_model": args.base_model,
        "adapter_dir": str(out_dir),
        "examples": len(examples),
        "epochs": args.epochs,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100.0 * trainable / total, 3),
        "epoch_losses": epoch_losses,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mib": peak_vram_mib,
        "before_vs_after": [
            {"prompt": p, "before": before_outputs[p], "after": after_outputs[p]}
            for p in BENCHMARK_PROMPTS
        ],
    }
    eval_path = Path(args.eval_out)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved LoRA adapter to {out_dir} and eval report to {eval_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
