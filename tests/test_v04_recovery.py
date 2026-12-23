"""Phase 12 tests: exact checkpoint recovery and seeded training reproducibility."""

from __future__ import annotations

from pathlib import Path

import torch

from ion.data import MemmapTokenDataset, build_synthetic_records, prepare_memmap_dataset
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer
from ion.training import IONTrainer, TrainConfig, set_seed


def test_checkpoint_recovery_exact_reproducibility(tmp_path: Path) -> None:
    """Verify uninterrupted run vs save-and-resume produces identical weights and losses."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer(vocab_size=350)
    records = build_synthetic_records(num_repeats=8)
    tok.train([r.text for r in records], min_frequency=2)
    data_dir = tmp_path / "data"
    prepare_memmap_dataset(records, tok, data_dir, val_ratio=0.2, seed=42)

    mcfg = IONConfig(
        name="ion-recovery-test",
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_ff=192,
        dropout=0.0,
        tie_word_embeddings=True,
    )

    def make_tcfg(max_steps: int) -> TrainConfig:
        return TrainConfig(
            seed=42,
            micro_batch_size=2,
            gradient_accumulation_steps=2,
            max_steps=max_steps,
            learning_rate=5e-4,
            min_learning_rate=5e-5,
            warmup_steps=2,
            eval_interval=3,
            eval_steps=2,
            log_interval=3,
            save_interval=3,
            milestone_steps=[3, 6],
            mixed_precision="fp32",
        )

    # Uninterrupted 0 -> 6
    set_seed(42)
    ds_full = MemmapTokenDataset(data_dir, seq_length=32, seed=42)
    t_full = IONTrainer(IONModel(mcfg), make_tcfg(6), ds_full.get_batch, checkpoint_dir=tmp_path / "full", device=device)
    sum_full = t_full.train(verbose=False)

    # Split 0 -> 3, then resume 3 -> 6
    set_seed(42)
    ds_part = MemmapTokenDataset(data_dir, seq_length=32, seed=42)
    t_part = IONTrainer(IONModel(mcfg), make_tcfg(3), ds_part.get_batch, checkpoint_dir=tmp_path / "split", device=device)
    t_part.train(verbose=False)
    assert (tmp_path / "split" / "milestones" / "step_00003.pt").exists()

    ds_res = MemmapTokenDataset(data_dir, seq_length=32, seed=999)  # intentionally wrong seed; resume must restore it
    t_res = IONTrainer(IONModel(mcfg), make_tcfg(6), ds_res.get_batch, checkpoint_dir=tmp_path / "split", device=device)
    resumed_step = t_res.resume(tmp_path / "split" / "latest.pt")
    assert resumed_step == 3
    sum_res = t_res.train(verbose=False)
    assert (tmp_path / "split" / "milestones" / "step_00006.pt").exists()

    assert abs(sum_full["final_train_loss"] - sum_res["final_train_loss"]) < 1e-6
    assert abs(sum_full["best_val_loss"] - sum_res["best_val_loss"]) < 1e-6
    for p1, p2 in zip(t_full.model.parameters(), t_res.model.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)
