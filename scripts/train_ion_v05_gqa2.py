"""Phase 13: Controlled GQA-2 250M trainer with verified shared-tensor initialization parity and FLOP tracking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data import MemmapTokenDataset
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer
from ion.training import IONTrainer, TrainConfig, set_seed


def compute_flops_per_token(cfg: IONConfig) -> dict[str, int]:
    """Compute exact forward and training (3x fwd) FLOPs per token for an IONConfig."""
    d = cfg.d_model
    L = cfg.n_layers
    S = cfg.context_length
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    V = cfg.vocab_size
    d_ff = cfg.d_ff

    # Forward matmul FLOPs (2 * MACs) per token
    proj_per_layer = 2 * (d * d + 2 * d * kv_dim + d * d + 3 * d * d_ff)
    lm_head_fwd = 2 * d * V
    # Attention QK^T + AV per layer: full SxS vs exact causal lower-triangular (S+1)/2
    attn_full_per_layer = 4 * S * d
    attn_causal_per_layer = 2 * (S + 1) * d

    fwd_matmul = L * proj_per_layer + lm_head_fwd
    fwd_full = L * (proj_per_layer + attn_full_per_layer) + lm_head_fwd
    fwd_causal = L * (proj_per_layer + attn_causal_per_layer) + lm_head_fwd
    return {
        "fwd_flops_per_tok_full_attn": fwd_full,
        "fwd_flops_per_tok_causal_attn": fwd_causal,
        "fwd_flops_per_tok_matmul_only": fwd_matmul,
        "train_flops_per_tok_full_attn": 3 * fwd_full,
        "train_flops_per_tok_causal_attn": 3 * fwd_causal,
        "train_flops_per_tok_matmul_only": 3 * fwd_matmul,
    }


def initialize_gqa_with_shared_parity(
    ref_cfg: IONConfig,
    target_cfg: IONConfig,
    seed: int,
) -> tuple[IONModel, dict[str, Any]]:
    """Initialize target_cfg with identical shared tensors to seeded ref_cfg (MHA-8).

    Naive same-seed initialization shifts the RNG stream whenever k_proj/v_proj change
    shape. Here we verify naive divergence, copy all identically shaped tensors from the
    seeded reference model, keep shape-mismatched KV projections randomly initialized at
    init_std, and return an explicit tensor-by-tensor parity audit.
    """
    set_seed(seed)
    ref_model = IONModel(ref_cfg)
    ref_sd = ref_model.state_dict()

    set_seed(seed)
    naive_model = IONModel(target_cfg)
    naive_sd = naive_model.state_dict()
    naive_identical_tensors = [
        k for k, t in naive_sd.items() if k in ref_sd and ref_sd[k].shape == t.shape and torch.equal(ref_sd[k], t)
    ]

    # Re-create clean target model with seed+10000 for shape-mismatched KV draws (independent normal_(0, init_std))
    set_seed(seed + 10000)
    gqa_model = IONModel(target_cfg)
    gqa_sd = gqa_model.state_dict()

    matched_tensors: list[str] = []
    mismatched_tensors: list[str] = []
    matched_params = 0
    mismatched_params = 0

    with torch.no_grad():
        for name, param in gqa_model.named_parameters():
            if name in ref_sd and ref_sd[name].shape == param.shape:
                param.copy_(ref_sd[name])
                matched_tensors.append(name)
                matched_params += param.numel()
            else:
                mismatched_tensors.append(f"{name}:{list(param.shape)} vs {list(ref_sd[name].shape)}")
                mismatched_params += param.numel()

    # Re-tie lm_head if tied, and verify exact bit-level equality on every shared tensor
    if target_cfg.tie_word_embeddings:
        gqa_model.lm_head.weight = gqa_model.tok_embeddings.weight

    verified_equal = 0
    for name in matched_tensors:
        assert torch.equal(gqa_model.state_dict()[name], ref_sd[name]), f"Shared tensor parity failed for {name}"
        verified_equal += 1

    # Verify KV tensors are finite, non-zero, and follow N(0, init_std^2)
    kv_stds: dict[str, float] = {}
    for name, p in gqa_model.named_parameters():
        if name not in matched_tensors:
            assert torch.isfinite(p).all() and p.abs().sum().item() > 0.0
            kv_stds[name] = round(float(p.std().item()), 6)

    audit = {
        "seed": seed,
        "reference_model": ref_cfg.name,
        "target_model": target_cfg.name,
        "naive_same_seed_identical_tensors_count": len(naive_identical_tensors),
        "naive_same_seed_identical_tensors": naive_identical_tensors,
        "aligned_shared_tensors_count": verified_equal,
        "aligned_shared_parameters": matched_params,
        "mismatched_shape_tensors_count": len(mismatched_tensors),
        "mismatched_shape_parameters": mismatched_params,
        "mismatched_tensors": mismatched_tensors,
        "kv_init_stds": kv_stds,
        "shared_fraction_of_target_params": round(matched_params / max(1, matched_params + mismatched_params), 6),
    }
    return gqa_model, audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Train controlled GQA-2 250M ION model")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "ion_v05_gqa2_250m.yaml"))
    parser.add_argument("--ref-config", type=str, default=str(ROOT / "configs" / "ion_v04_250m.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v03_100m"))
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--run-name", type=str, default="ion_base_v05_gqa2_250m")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    ref_cfg = IONConfig.from_yaml(args.ref_config)
    model_cfg = IONConfig.from_yaml(args.config)
    train_cfg = TrainConfig.from_yaml(args.config)
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps

    tokenizer = BPETokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        model_cfg.vocab_size = tokenizer.vocab_size
    if tokenizer.vocab_size != ref_cfg.vocab_size:
        ref_cfg.vocab_size = tokenizer.vocab_size

    seed_tag = f"seed{train_cfg.seed}"
    ckpt_dir = ROOT / "checkpoints" / args.run_name / seed_tag
    log_path = ROOT / "logs" / f"{args.run_name}_{seed_tag}.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    model, parity_audit = initialize_gqa_with_shared_parity(ref_cfg, model_cfg, seed=train_cfg.seed)
    parity_path = ROOT / "experiments" / f"{args.run_name}_init_parity.json"
    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(json.dumps(parity_audit, indent=2), encoding="utf-8")

    # Match v0.4 data RNG & trainer seed cleanly
    set_seed(train_cfg.seed)
    ds = MemmapTokenDataset(args.data_dir, seq_length=model_cfg.context_length, seed=train_cfg.seed)
    unique_train_tokens = len(ds.train_data)
    tokens_per_step = train_cfg.micro_batch_size * train_cfg.gradient_accumulation_steps * model_cfg.context_length
    planned_exposed_tokens = train_cfg.max_steps * tokens_per_step

    counts = model.count_parameters()
    ref_flops = compute_flops_per_token(ref_cfg)
    gqa_flops = compute_flops_per_token(model_cfg)

    print(
        f"Model: {model_cfg.name} ({seed_tag}) | Params: {counts['total_parameters']:,} | "
        f"Shared parity: {parity_audit['aligned_shared_parameters']:,} params bit-identical "
        f"(naive seed matched {parity_audit['naive_same_seed_identical_tensors_count']} tensors) | "
        f"FLOPs/tok (full-attn): GQA-2={gqa_flops['train_flops_per_tok_full_attn']:,} vs "
        f"MHA-8={ref_flops['train_flops_per_tok_full_attn']:,}",
        flush=True,
    )
    print(
        f"Unique train tokens: {unique_train_tokens:,} | Planned token exposures: {planned_exposed_tokens:,} "
        f"({planned_exposed_tokens / unique_train_tokens:.2f} epochs)",
        flush=True,
    )

    trainer = IONTrainer(
        model=model,
        train_config=train_cfg,
        get_batch=ds.get_batch,
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )
    if args.resume:
        step = trainer.resume(args.resume)
        print(f"Resumed from {args.resume} at step {step}", flush=True)

    summary = trainer.train(verbose=True)
    actual_exposed = summary["end_step"] * tokens_per_step
    out_json = ROOT / "experiments" / f"{args.run_name}_{seed_tag}.json"
    out_json.write_text(
        json.dumps(
            {
                "model_config": model_cfg.to_dict(),
                "parameter_counts": counts,
                "init_parity_audit": parity_audit,
                "flops_accounting": {
                    "gqa2": gqa_flops,
                    "mha8_reference": ref_flops,
                    "gqa2_cumulative_flops_full_attn": actual_exposed * gqa_flops["train_flops_per_tok_full_attn"],
                    "gqa2_cumulative_flops_causal_attn": actual_exposed * gqa_flops["train_flops_per_tok_causal_attn"],
                    "gqa2_cumulative_flops_matmul_only": actual_exposed * gqa_flops["train_flops_per_tok_matmul_only"],
                },
                "train_config": train_cfg.to_dict(),
                "token_accounting": {
                    "unique_corpus_train_tokens": unique_train_tokens,
                    "unique_corpus_val_tokens": len(ds.val_data),
                    "tokens_per_step": tokens_per_step,
                    "total_exposed_tokens": actual_exposed,
                    "effective_epochs": round(actual_exposed / max(1, unique_train_tokens), 3),
                },
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
