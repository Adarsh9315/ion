"""Phase 8: Run ION pretraining on a prepared memmap dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data import MemmapTokenDataset
from ion.inference import GenerationConfig, IONGenerator
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer
from ion.training import IONTrainer, TrainConfig, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretrain ION decoder-only Transformer")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "ion_30m.yaml"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_base_v01"))
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json"))
    parser.add_argument("--checkpoint-dir", type=str, default=str(ROOT / "checkpoints" / "ion_base_v01"))
    parser.add_argument("--log-path", type=str, default=str(ROOT / "logs" / "ion_base_v01_train.jsonl"))
    parser.add_argument(
        "--experiment-out",
        type=str,
        default=str(ROOT / "experiments" / "ion_base_v01_exp01.json"),
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    model_cfg = IONConfig.from_yaml(args.config)
    train_cfg = TrainConfig.from_yaml(args.config)
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps

    tokenizer = BPETokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        print(
            f"[INFO] Adjusting model vocab_size from {model_cfg.vocab_size} to trained tokenizer vocab_size {tokenizer.vocab_size}"
        )
        model_cfg.vocab_size = tokenizer.vocab_size

    set_seed(train_cfg.seed)
    ds = MemmapTokenDataset(args.data_dir, seq_length=model_cfg.context_length, seed=train_cfg.seed)
    model = IONModel(model_cfg)
    counts = model.count_parameters()
    print(f"Model: {model_cfg.name} | Params: {counts['total_parameters']:,}")

    trainer = IONTrainer(
        model=model,
        train_config=train_cfg,
        get_batch=ds.get_batch,
        checkpoint_dir=args.checkpoint_dir,
        log_path=args.log_path,
    )
    if args.resume:
        step = trainer.resume(args.resume)
        print(f"Resumed from {args.resume} at step {step}")

    summary = trainer.train(verbose=True)
    print("Training summary:", json.dumps(summary, indent=2))

    # Sample local inference from best checkpoint
    ckpt_dir = Path(args.checkpoint_dir)
    eval_ckpt = ckpt_dir / "best.pt" if (ckpt_dir / "best.pt").exists() else ckpt_dir / "latest.pt"
    gen = IONGenerator.from_checkpoint(eval_ckpt, args.tokenizer)
    gen_cfg = GenerationConfig(max_new_tokens=64, temperature=0.8, top_k=40, top_p=0.9, do_sample=True)
    prompts = [
        "Thermodynamics is the branch of physics",
        "def parse_config(",
        "In mathematics, a linear",
        "La physique est",
    ]
    samples = []
    print("\n=== Pretrained ION Sample Generations ===")
    for p in prompts:
        out = gen.generate(p, config=gen_cfg)
        samples.append({"prompt": p, "output": out})
        print(f"PROMPT: {p!r}\nOUTPUT: {out!r}\n")

    exp_path = Path(args.experiment_out)
    exp_path.parent.mkdir(parents=True, exist_ok=True)
    exp_path.write_text(
        json.dumps(
            {
                "model_config": model_cfg.to_dict(),
                "parameter_counts": counts,
                "train_config": train_cfg.to_dict(),
                "summary": summary,
                "samples": samples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
