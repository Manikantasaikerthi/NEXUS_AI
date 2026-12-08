"""Local image generation using Hugging Face diffusers (stabilityai/sd-turbo)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import torch


class LocalImageGenerator:
    """Lazy-loaded local text-to-image generator sized for 8 GB VRAM."""

    def __init__(
        self,
        model_id: str = "stabilityai/sd-turbo",
        output_dir: str | Path = "outputs/images",
    ) -> None:
        self.model_id = model_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pipe: Any = None

    def _load(self) -> Any:
        if self._pipe is None:
            from diffusers import AutoPipelineForText2Image

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            variant = "fp16" if device == "cuda" else None
            self._pipe = AutoPipelineForText2Image.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                variant=variant,
            ).to(device)
        return self._pipe

    def generate(self, prompt: str, steps: int = 2) -> Path:
        """Generate a 512x512 PNG locally and return its saved file path."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pipe = self._load()
        image = pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            width=512,
            height=512,
        ).images[0]

        out_path = self.output_dir / f"nexus_{uuid.uuid4().hex[:10]}.png"
        image.save(out_path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_path
