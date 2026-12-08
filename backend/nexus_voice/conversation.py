"""Local conversation backends for NEXUS Voice.

Keeps a clear distinction between:
- 'instruct': a small open-weight pretrained instruction model (SmolLM2-360M-Instruct)
  used for coherent local voice replies.
- 'nexus-gpt': the user's own NEXUS-GPT model trained from random initialization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class InstructResponder:
    """Local pretrained instruction-following responder (Qwen2.5-0.5B-Instruct)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: str | None = "checkpoints/nexus_adapt_lora",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, use_kernels=False, low_cpu_mem_usage=False
        ).to(self.device)

        adapter_path = Path(adapter_dir) if adapter_dir else None
        if adapter_path and adapter_path.exists():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
            self.label = f"{model_id} + NEXUS-Adapt LoRA (pretrained + fine-tuned)"
        else:
            self.model = base_model
            self.label = f"{model_id} (pretrained)"

        self.model.eval()

        self.system_prompt = (
            "You are NEXUS, a helpful local AI assistant running on the user's Windows PC. "
            "Answer the user's question directly, accurately, and concisely in plain English."
        )
        self.history: list[dict[str, str]] = []

    def reset(self) -> None:
        """Clear short conversational context."""
        self.history.clear()

    @torch.no_grad()
    def reply(
        self,
        user_text: str,
        max_new_tokens: int = 120,
        extra_context: str = "",
    ) -> str:
        """Route explicit desktop commands deterministically or generate a local LLM reply."""
        from nexus_agent.command_router import route_explicit_command
        from nexus_agent.tool_registry import ToolRegistry
        from nexus_agent.tool_schema import extract_tool_request

        routed_req = route_explicit_command(user_text)
        if routed_req is not None:
            answer = ToolRegistry().execute(routed_req)
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": answer})
            return answer

        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history[-4:])
        user_content = user_text
        if extra_context:
            user_content = f"{extra_context}\n\nUser question: {user_text}"
        messages.append({"role": "user", "content": user_content})

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        raw_answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        try:
            tool_req = extract_tool_request(raw_answer)
        except ValueError as exc:
            return f"Blocked invalid tool request: {exc}"

        if tool_req is not None:
            answer = ToolRegistry().execute(tool_req)
        else:
            answer = raw_answer

        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": answer})
        return answer


class NexusGPTResponder:
    """From-scratch NEXUS-GPT checkpoint responder (for completion/testing)."""

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/nexus_10m_1200.pt",
        tokenizer_path: str = "tokenizer/artifacts/tokenizer.json",
    ) -> None:
        from tokenizers import Tokenizer

        from model.gpt import GPT, GPTConfig

        self.label = "NEXUS-GPT-10M (from scratch)"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt: dict[str, Any] = torch.load(
            Path(checkpoint_path), map_location=self.device, weights_only=True
        )
        cfg = GPTConfig(**ckpt["config"])
        self.model = GPT(cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

    def reset(self) -> None:
        """Stateless completion model; nothing to clear."""

    @torch.no_grad()
    def reply(self, user_text: str, max_new_tokens: int = 40) -> str:
        """Generate raw next-token continuation from the prompt."""
        ids = self.tokenizer.encode(user_text).ids
        if not ids:
            return "(empty prompt)"
        prompt = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
        return self.tokenizer.decode(out[0].tolist())
