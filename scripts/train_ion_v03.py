"""Phase 11 Task 4: Train ION Base v0.3 control budgets (100M / 250M / 500M) with unique vs exposed token tracking."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data import MemmapTokenDataset
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer
from ion.training import IONTrainer, TrainConfig, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ION Base v0.3")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "ion_v03_100m.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v03_100m"))
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--run-name", type=str, default="ion_base_v03_100m")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    model_cfg = IONConfig.from_yaml(args.config)
    train_cfg = TrainConfig.from_yaml(args.config)
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps

    tokenizer = BPETokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        model_cfg.vocab_size = tokenizer.vocab_size

    seed_tag = f"seed{train_cfg.seed}"
    ckpt_dir = ROOT / "checkpoints" / args.run_name / seed_tag
    log_path = ROOT / "logs" / f"{args.run_name}_{seed_tag}.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    set_seed(train_cfg.seed)
    ds = MemmapTokenDataset(args.data_dir, seq_length=model_cfg.context_length, seed=train_cfg.seed)
    unique_train_tokens = len(ds.train_data)
    tokens_per_step = train_cfg.micro_batch_size * train_cfg.gradient_accumulation_steps * model_cfg.context_length
    planned_exposed_tokens = train_cfg.max_steps * tokens_per_step

    model = IONModel(model_cfg)
    counts = model.count_parameters()
    print(
        f"Model: {model_cfg.name} ({seed_tag}) | Params: {counts['total_parameters']:,} | "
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
