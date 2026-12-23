"""Unit tests for Task 6 single-variable architecture ablation modes."""

from __future__ import annotations

import torch

from ion.model import IONConfig, IONModel


def test_ablation_configurations_forward_and_cache() -> None:
    base_kwargs = dict(
        vocab_size=256,
        context_length=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_ff=192,
    )
    variants = [
        {"pos_encoding": "learned"},
        {"pos_encoding": "none"},
        {"norm_type": "layernorm"},
        {"ffn_type": "gelu", "d_ff": 288},
        {"tie_word_embeddings": False},
        {"n_kv_heads": 2},
    ]

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    for ov in variants:
        cfg = IONConfig(**{**base_kwargs, **ov})
        model = IONModel(cfg).eval()
        logits, loss = model(x, targets=y)
        assert logits.shape == (2, 16, 256)
        assert loss is not None and torch.isfinite(loss)

        # Verify KV-cached incremental decoding matches full forward for every ablation
        p = x[:, :8]
        nxt = x[:, 8:9]
        with torch.no_grad():
            full_l, _ = model(x[:, :9])
            _, kv = model.forward_with_cache(p)
            step_l, _ = model.forward_with_cache(nxt, past_key_values=kv)
        assert torch.allclose(full_l[:, -1:, :], step_l, atol=1e-5), f"Cache mismatch on {ov}"
