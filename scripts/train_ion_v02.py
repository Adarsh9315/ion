"""Phase 10 Task 4: Train ION Base v0.2 (29.83M) on the source-isolated 50M+ token corpus."""

from __future__ import annotations

import argparse
import json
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
    parser = argparse.ArgumentParser(description="Train ION Base v0.2")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "ion_v02_30m.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v02_50m"))
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "checkpoints" / "ion_base_v02" / "tokenizer.json"))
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
    assert tokenizer.vocab_size == model_cfg.vocab_size

    seed_tag = f"seed{train_cfg.seed}"
    ckpt_dir = ROOT / "checkpoints" / "ion_base_v02" / seed_tag
    log_path = ROOT / "logs" / f"ion_base_v02_{seed_tag}.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    set_seed(train_cfg.seed)
    ds = MemmapTokenDataset(args.data_dir, seq_length=model_cfg.context_length, seed=train_cfg.seed)
    model = IONModel(model_cfg)
    counts = model.count_parameters()
    print(f"Model: {model_cfg.name} ({seed_tag}) | Params: {counts['total_parameters']:,}", flush=True)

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
    out_json = ROOT / "experiments" / f"ion_base_v02_{seed_tag}.json"
    out_json.write_text(
        json.dumps(
            {
                "model_config": model_cfg.to_dict(),
                "parameter_counts": counts,
                "train_config": train_cfg.to_dict(),
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved training summary to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
