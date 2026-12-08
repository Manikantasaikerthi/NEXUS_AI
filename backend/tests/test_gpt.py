"""Unit tests for NEXUS-GPT architecture, causal masking, and gradients."""

import torch

from model.gpt import GPT, GPTConfig


def test_forward_shapes_and_parameter_count() -> None:
    cfg = GPTConfig(
        vocab_size=8000,
        context_length=256,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        ffn_dim=1024,
        dropout=0.0,
        tie_weights=True,
    )
    model = GPT(cfg)
    params = model.count_parameters()
    # Expected ~6.8M-10M range for 256-dim, 6-layer, 8K-vocab tied model.
    assert 5_000_000 < params < 12_000_000

    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0


def test_causal_mask_prevents_future_leakage() -> None:
    cfg = GPTConfig(
        vocab_size=128,
        context_length=32,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=256,
        dropout=0.0,
    )
    model = GPT(cfg)
    model.eval()

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
    x2 = torch.tensor([[1, 2, 3, 99, 88, 77]])

    logits1, _ = model(x1)
    logits2, _ = model(x2)

    # First 3 positions must be identical since tokens 0..2 are identical.
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5)
    # Position 3 onward must differ.
    assert not torch.allclose(logits1[:, 3:, :], logits2[:, 3:, :], atol=1e-5)


def test_backward_gradients_and_generation() -> None:
    cfg = GPTConfig(
        vocab_size=128,
        context_length=16,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=256,
        dropout=0.0,
    )
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))

    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)

    prompt = torch.tensor([[1, 2, 3]])
    out = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
    assert out.shape == (1, 8)
