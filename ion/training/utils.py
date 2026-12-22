"""ION training utilities: seeding, LR scheduling, and GPU/VRAM/thermal monitoring."""

from __future__ import annotations

import math
import random
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_lr(
    step: int,
    max_steps: int,
    learning_rate: float,
    min_learning_rate: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay schedule."""
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_learning_rate
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)


def get_amp_dtype(preference: str = "auto") -> tuple[torch.dtype | None, bool]:
    """Resolve mixed-precision dtype and whether GradScaler is required.

    Returns:
        (autocast_dtype, use_grad_scaler)
    """
    if not torch.cuda.is_available():
        return None, False

    pref = preference.lower()
    if pref in ("fp32", "none", "off"):
        return None, False
    if pref == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    if pref == "fp16":
        return torch.float16, True
    # "auto"
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


@dataclass
class GPUStats:
    """Snapshot of GPU memory and thermal telemetry."""

    available: bool
    device_name: str = ""
    allocated_mb: float = 0.0
    reserved_mb: float = 0.0
    max_allocated_mb: float = 0.0
    total_vram_mb: float = 0.0
    temperature_c: int | None = None
    utilization_pct: int | None = None


def query_gpu_stats(device: torch.device | None = None) -> GPUStats:
    """Collect PyTorch CUDA memory stats and nvidia-smi temperature/utilization."""
    if not torch.cuda.is_available():
        return GPUStats(available=False)

    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    stats = GPUStats(
        available=True,
        device_name=props.name,
        allocated_mb=torch.cuda.memory_allocated(idx) / (1024**2),
        reserved_mb=torch.cuda.memory_reserved(idx) / (1024**2),
        max_allocated_mb=torch.cuda.max_memory_allocated(idx) / (1024**2),
        total_vram_mb=props.total_memory / (1024**2),
    )

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={idx}",
                "--query-gpu=temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 2:
                stats.temperature_c = int(round(float(parts[0])))
                stats.utilization_pct = int(round(float(parts[1])))
    except Exception:
        pass

    return stats


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
