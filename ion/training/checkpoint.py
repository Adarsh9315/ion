"""Checkpoint saving and restoration for ION."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ion.model.config import IONConfig
from ion.model.transformer import IONModel
from ion.training.utils import get_rng_state, set_rng_state


def save_checkpoint(
    path: str | Path,
    model: IONModel,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    step: int = 0,
    best_val_loss: float | None = None,
    train_config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, optimizer/scaler state, config, step, and RNG states."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": int(step),
        "best_val_loss": best_val_loss,
        "train_config": train_config or {},
        "rng_state": get_rng_state(),
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> tuple[IONModel, dict[str, Any]]:
    """Load an IONModel and metadata dictionary from a checkpoint file."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    config = IONConfig.from_dict(ckpt["model_config"])
    model = IONModel(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    if restore_rng and "rng_state" in ckpt:
        set_rng_state(ckpt["rng_state"])

    return model, ckpt
