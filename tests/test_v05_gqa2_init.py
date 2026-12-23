"""Phase 13 tests: verify shared-tensor initialization parity between MHA-8 and GQA-2."""

from __future__ import annotations

from pathlib import Path

import torch

from ion.model import IONConfig, IONModel
from ion.training import set_seed
from scripts.train_ion_v05_gqa2 import compute_flops_per_token, initialize_gqa_with_shared_parity


def test_gqa2_shared_tensor_initialization_parity() -> None:
    root = Path(__file__).resolve().parents[1]
    ref_cfg = IONConfig.from_yaml(root / "configs" / "ion_v04_250m.yaml")
    gqa_cfg = IONConfig.from_yaml(root / "configs" / "ion_v05_gqa2_250m.yaml")

    set_seed(42)
    ref_model = IONModel(ref_cfg)
    ref_sd = ref_model.state_dict()

    gqa_model, audit = initialize_gqa_with_shared_parity(ref_cfg, gqa_cfg, seed=42)
    gqa_sd = gqa_model.state_dict()

    # Naive same-seed diverges after layer 0 k_proj
    assert audit["naive_same_seed_identical_tensors_count"] < audit["aligned_shared_tensors_count"]
    assert audit["aligned_shared_parameters"] == 26_679_808
    assert audit["mismatched_shape_parameters"] == 786_432
    assert gqa_model.count_parameters()["total_parameters"] == 27_466_240

    for name, t in gqa_sd.items():
        if ref_sd[name].shape == t.shape:
            assert torch.equal(ref_sd[name], t), f"Mismatch on shared tensor {name}"
        else:
            assert ".k_proj." in name or ".v_proj." in name

    flops_mha = compute_flops_per_token(ref_cfg)
    flops_gqa = compute_flops_per_token(gqa_cfg)
    assert flops_gqa["train_flops_per_tok_full_attn"] < flops_mha["train_flops_per_tok_full_attn"]
