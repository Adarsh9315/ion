"""Training loop and optimizer builder for ION."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import yaml

from ion.model.transformer import IONModel
from ion.training.checkpoint import load_checkpoint, save_checkpoint
from ion.training.utils import (
    get_amp_dtype,
    get_lr,
    query_gpu_stats,
    set_seed,
)


@dataclass
class TrainConfig:
    """Hyperparameters for pretraining ION."""

    seed: int = 42
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_steps: int = 1000
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    mixed_precision: str = "auto"
    eval_interval: int = 100
    eval_steps: int = 20
    log_interval: int = 10
    save_interval: int = 250
    early_stopping_patience: int | None = None
    max_vram_gb: float = 7.5
    max_temp_c: int = 88
    milestone_steps: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw.get("training", raw))


def build_optimizer(model: IONModel, config: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay on 2D+ parameters only."""
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for p in model.parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    try:
        return torch.optim.AdamW(
            groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            fused=use_fused,
        )
    except Exception:
        return torch.optim.AdamW(
            groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
        )


BatchFn = Callable[[str, int], tuple[torch.Tensor, torch.Tensor]]


class IONTrainer:
    """Resumable mixed-precision trainer with gradient accumulation and GPU monitoring."""

    def __init__(
        self,
        model: IONModel,
        train_config: TrainConfig,
        get_batch: BatchFn,
        checkpoint_dir: str | Path = "checkpoints",
        log_path: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.config = train_config
        set_seed(train_config.seed)

        self.model = model.to(self.device)
        self.get_batch = get_batch
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.amp_dtype, use_scaler = get_amp_dtype(train_config.mixed_precision)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if self.device.type == "cuda" else None
        self.optimizer = build_optimizer(self.model, train_config, self.device)

        self.step = 0
        self.best_val_loss: float = float("inf")
        self.history: list[dict[str, Any]] = []

    def _data_rng_extra(self) -> dict[str, Any]:
        owner = getattr(self.get_batch, "__self__", None)
        rng = getattr(owner, "rng", None)
        if rng is not None and hasattr(rng, "bit_generator"):
            return {"data_rng_state": rng.bit_generator.state}
        return {}

    def resume(self, checkpoint_path: str | Path) -> int:
        """Restore model, optimizer, scaler, step, and RNG state from checkpoint."""
        loaded_model, ckpt = load_checkpoint(checkpoint_path, device=self.device, restore_rng=True)
        self.model.load_state_dict(loaded_model.state_dict())
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scaler is not None and "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.step = int(ckpt.get("step", 0))
        if ckpt.get("best_val_loss") is not None:
            self.best_val_loss = float(ckpt["best_val_loss"])
        extra = ckpt.get("extra") or {}
        if "data_rng_state" in extra:
            owner = getattr(self.get_batch, "__self__", None)
            rng = getattr(owner, "rng", None)
            if rng is not None and hasattr(rng, "bit_generator"):
                rng.bit_generator.state = extra["data_rng_state"]
        return self.step

    @torch.no_grad()
    def evaluate(self) -> float:
        """Estimate validation cross-entropy loss over `eval_steps` micro-batches."""
        self.model.eval()
        losses: list[float] = []
        for _ in range(self.config.eval_steps):
            x, y = self.get_batch("val", self.config.micro_batch_size)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if self.amp_dtype is not None and self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    _, loss = self.model(x, targets=y)
            else:
                _, loss = self.model(x, targets=y)
            assert loss is not None
            losses.append(float(loss.item()))
        self.model.train()
        return sum(losses) / max(1, len(losses))

    def _log_event(self, event: dict[str, Any]) -> None:
        self.history.append(event)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    def train(self, verbose: bool = True) -> dict[str, Any]:
        """Run training from `self.step` up to `self.config.max_steps`."""
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        start_step = self.step
        milestone_set = set(self.config.milestone_steps or [])
        t0 = time.perf_counter()
        last_train_loss = float("nan")
        last_val_loss: float | None = None
        no_improve_evals = 0
        stopped_early = False

        while self.step < self.config.max_steps:
            lr = get_lr(
                step=self.step,
                max_steps=self.config.max_steps,
                learning_rate=self.config.learning_rate,
                min_learning_rate=self.config.min_learning_rate,
                warmup_steps=self.config.warmup_steps,
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            tokens_this_step = 0

            for _ in range(self.config.gradient_accumulation_steps):
                x, y = self.get_batch("train", self.config.micro_batch_size)
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                tokens_this_step += x.numel()

                if self.amp_dtype is not None and self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        _, loss = self.model(x, targets=y)
                else:
                    _, loss = self.model(x, targets=y)

                assert loss is not None
                scaled_loss = loss / self.config.gradient_accumulation_steps
                accum_loss += float(loss.item()) / self.config.gradient_accumulation_steps

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if self.scaler is not None and self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip))
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip))
                self.optimizer.step()

            self.step += 1
            last_train_loss = accum_loss

            should_log = (
                self.step == 1
                or self.step % self.config.log_interval == 0
                or self.step == self.config.max_steps
            )
            should_eval = (
                self.config.eval_interval > 0
                and (self.step % self.config.eval_interval == 0 or self.step == self.config.max_steps)
            )
            should_save = (
                self.config.save_interval > 0
                and (self.step % self.config.save_interval == 0 or self.step == self.config.max_steps)
            )

            gpu_stats = query_gpu_stats(self.device) if (should_log or should_eval) else None
            if gpu_stats and gpu_stats.available:
                if gpu_stats.allocated_mb / 1024.0 > self.config.max_vram_gb:
                    raise RuntimeError(
                        f"VRAM allocation {gpu_stats.allocated_mb / 1024.0:.2f}GB exceeded guard {self.config.max_vram_gb:.2f}GB"
                    )
                if gpu_stats.temperature_c is not None and gpu_stats.temperature_c >= self.config.max_temp_c:
                    time.sleep(2.0)

            step_val_loss: float | None = None
            if should_eval:
                step_val_loss = self.evaluate()
                last_val_loss = step_val_loss
                if step_val_loss < self.best_val_loss:
                    self.best_val_loss = step_val_loss
                    no_improve_evals = 0
                    save_checkpoint(
                        self.checkpoint_dir / "best.pt",
                        self.model,
                        optimizer=self.optimizer,
                        scaler=self.scaler,
                        step=self.step,
                        best_val_loss=self.best_val_loss,
                        train_config=self.config.to_dict(),
                        extra=self._data_rng_extra(),
                    )
                else:
                    no_improve_evals += 1

            if should_log or should_eval:
                dt = time.perf_counter() - t0
                event: dict[str, Any] = {
                    "step": self.step,
                    "train_loss": round(last_train_loss, 5),
                    "val_loss": round(step_val_loss, 5) if step_val_loss is not None else None,
                    "lr": lr,
                    "grad_norm": round(grad_norm, 4),
                    "tokens_per_step": tokens_this_step,
                    "elapsed_sec": round(dt, 2),
                }
                if gpu_stats and gpu_stats.available:
                    event["vram_alloc_mb"] = round(gpu_stats.allocated_mb, 1)
                    event["vram_peak_mb"] = round(gpu_stats.max_allocated_mb, 1)
                    event["gpu_temp_c"] = gpu_stats.temperature_c
                    event["gpu_util_pct"] = gpu_stats.utilization_pct
                self._log_event(event)
                if verbose:
                    val_str = f" val_loss={step_val_loss:.4f}" if step_val_loss is not None else ""
                    vram_str = (
                        f" vram={gpu_stats.allocated_mb:.0f}/{gpu_stats.max_allocated_mb:.0f}MB temp={gpu_stats.temperature_c}C"
                        if gpu_stats and gpu_stats.available
                        else ""
                    )
                    print(
                        f"[step {self.step:4d}/{self.config.max_steps}] "
                        f"loss={last_train_loss:.4f}{val_str} lr={lr:.2e} gnorm={grad_norm:.3f}{vram_str}"
                    )

            if should_save:
                save_checkpoint(
                    self.checkpoint_dir / "latest.pt",
                    self.model,
                    optimizer=self.optimizer,
                    scaler=self.scaler,
                    step=self.step,
                    best_val_loss=self.best_val_loss,
                    train_config=self.config.to_dict(),
                    extra=self._data_rng_extra(),
                )

            if self.step in milestone_set:
                save_checkpoint(
                    self.checkpoint_dir / "milestones" / f"step_{self.step:05d}.pt",
                    self.model,
                    optimizer=None,
                    scaler=None,
                    step=self.step,
                    best_val_loss=self.best_val_loss,
                    train_config=self.config.to_dict(),
                    extra={"exposed_tokens": self.step * tokens_this_step, "last_train_loss": last_train_loss},
                )

            if (
                should_eval
                and self.config.early_stopping_patience is not None
                and no_improve_evals >= self.config.early_stopping_patience
            ):
                stopped_early = True
                save_checkpoint(
                    self.checkpoint_dir / "latest.pt",
                    self.model,
                    optimizer=self.optimizer,
                    scaler=self.scaler,
                    step=self.step,
                    best_val_loss=self.best_val_loss,
                    train_config=self.config.to_dict(),
                    extra=self._data_rng_extra(),
                )
                if verbose:
                    print(
                        f"[early_stop] No val_loss improvement for {no_improve_evals} evaluations; stopping at step {self.step}"
                    )
                break

        final_gpu = query_gpu_stats(self.device)
        return {
            "start_step": start_step,
            "end_step": self.step,
            "stopped_early": stopped_early,
            "final_train_loss": last_train_loss,
            "final_val_loss": last_val_loss,
            "best_val_loss": self.best_val_loss,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mb": round(final_gpu.max_allocated_mb, 1) if final_gpu.available else 0.0,
            "gpu_temp_c": final_gpu.temperature_c if final_gpu.available else None,
        }
