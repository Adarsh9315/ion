"""Phase 5 & 6: Train ION on a controlled synthetic dataset, test checkpoint resume & generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data import MemmapTokenDataset, build_synthetic_records, prepare_memmap_dataset
from ion.inference import GenerationConfig, IONGenerator
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer, SpecialTokens
from ion.training import IONTrainer, TrainConfig, set_seed


def main() -> int:
    set_seed(42)
    cfg_path = ROOT / "configs" / "ion_synthetic.yaml"
    model_cfg = IONConfig.from_yaml(cfg_path)
    train_cfg = TrainConfig.from_yaml(cfg_path)

    print("=== Phase 5: Synthetic Dataset & Tokenizer ===")
    records = build_synthetic_records(num_repeats=240)
    tok_path = ROOT / "checkpoints" / "synthetic" / "tokenizer.json"
    tokenizer = BPETokenizer(vocab_size=model_cfg.vocab_size, special_tokens=SpecialTokens())
    tok_stats = tokenizer.train([r.text for r in records], min_frequency=2, verbose=False)
    tokenizer.save(tok_path)
    print(f"Tokenizer trained: {tok_stats}")

    data_dir = ROOT / "datasets" / "processed" / "synthetic"
    data_meta = prepare_memmap_dataset(records, tokenizer, data_dir, val_ratio=0.1, seed=42)
    print(f"Dataset prepared: train_tokens={data_meta['train_tokens']:,}, val_tokens={data_meta['val_tokens']:,}")

    ds = MemmapTokenDataset(data_dir, seq_length=model_cfg.context_length, seed=42)

    model = IONModel(model_cfg)
    counts = model.count_parameters()
    print(f"Model: {model_cfg.name} | Total params: {counts['total_parameters']:,}")

    ckpt_dir = ROOT / "checkpoints" / "synthetic"
    log_path = ROOT / "logs" / "synthetic_train.jsonl"
    if log_path.exists():
        log_path.unlink()

    # Train first half (steps 0..75), then test resumption for steps 75..150
    half_cfg = TrainConfig.from_dict({**train_cfg.to_dict(), "max_steps": 75})
    trainer = IONTrainer(
        model=model,
        train_config=half_cfg,
        get_batch=ds.get_batch,
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )
    print(f"Training on device={trainer.device}, amp_dtype={trainer.amp_dtype}")
    s1 = trainer.train(verbose=True)
    print(f"Phase 5a complete (steps 0..75): {json.dumps(s1)}")

    print("=== Phase 6: Checkpoint Resumption & Local Inference ===")
    resumed_trainer = IONTrainer(
        model=IONModel(model_cfg),
        train_config=train_cfg,
        get_batch=ds.get_batch,
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )
    resumed_from = resumed_trainer.resume(ckpt_dir / "latest.pt")
    print(f"Resumed from step={resumed_from}, best_val_loss={resumed_trainer.best_val_loss:.4f}")
    s2 = resumed_trainer.train(verbose=True)
    print(f"Phase 5b/6 complete (steps 75..150): {json.dumps(s2)}")

    # Generate samples from best checkpoint
    best_or_latest = ckpt_dir / "best.pt" if (ckpt_dir / "best.pt").exists() else ckpt_dir / "latest.pt"
    gen = IONGenerator.from_checkpoint(best_or_latest, tok_path)
    prompts = [
        "Physics note 10:",
        "Arithmetic trace 5:",
        "def compute_square_3(",
        "Multilingual sample 1:",
    ]
    gen_cfg = GenerationConfig(max_new_tokens=48, temperature=0.7, top_k=20, top_p=0.9, do_sample=True)
    print("\n=== Synthetic Generation Samples ===")
    for p in prompts:
        out = gen.generate(p, config=gen_cfg)
        print(f"PROMPT: {p!r}\nOUTPUT: {out!r}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
