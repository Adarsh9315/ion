"""Sequence-level padded trainer with completion loss masking and curriculum support."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ion.model import IONModel
from ion.tokenizer import BPETokenizer
from ion.training import (
    TrainConfig,
    build_optimizer,
    get_amp_dtype,
    get_lr,
    query_gpu_stats,
    save_checkpoint,
    set_seed,
)


@dataclass
class EncodedExample:
    """Single tokenized training example with completion-only loss masking."""

    input_ids: list[int]
    labels: list[int]
    difficulty: int = 1
    meta: dict[str, Any] | None = None


def encode_prompt_completion(
    tokenizer: BPETokenizer,
    prompt_text: str,
    completion_text: str,
    max_seq_len: int,
    difficulty: int = 1,
    meta: dict[str, Any] | None = None,
) -> EncodedExample:
    """Tokenize prompt + completion and mask prompt tokens (-100) for next-token loss."""
    prompt_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
    comp_ids = tokenizer.encode(completion_text, add_bos=False, add_eos=True)

    full = (prompt_ids + comp_ids)[:max_seq_len]
    # Shift for next-token prediction: inputs = full[:-1], targets = full[1:]
    # Wait: IONModel expects input_ids [B, T] and targets [B, T] already shifted by caller
    # Mask all positions predicting prompt tokens; supervise from the first completion token onward.
    n_prompt = min(len(prompt_ids), len(full))
    if len(full) < 2:
        raise ValueError("Encoded example too short (< 2 tokens)")

    inp = full[:-1]
    tgt = full[1:]
    # Target index j corresponds to token full[j + 1]; mask j if (j + 1) < n_prompt
    masked_tgt = [
        -100 if (j + 1) < n_prompt else tok
        for j, tok in enumerate(tgt)
    ]
    return EncodedExample(input_ids=inp, labels=masked_tgt, difficulty=difficulty, meta=meta)


def collate_examples(
    examples: list[EncodedExample],
    pad_id: int,
    max_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch of EncodedExamples into (input_ids, targets, attention_mask)."""
    target_len = max(len(ex.input_ids) for ex in examples)
    if max_len is not None:
        target_len = min(target_len, max_len)

    b_in: list[list[int]] = []
    b_tgt: list[list[int]] = []
    b_mask: list[list[int]] = []

    for ex in examples:
        seq_in = ex.input_ids[:target_len]
        seq_tgt = ex.labels[:target_len]
        pad_n = target_len - len(seq_in)
        b_in.append(seq_in + [pad_id] * pad_n)
        b_tgt.append(seq_tgt + [-100] * pad_n)
        b_mask.append([1] * len(seq_in) + [0] * pad_n)

    return (
        torch.tensor(b_in, dtype=torch.long),
        torch.tensor(b_tgt, dtype=torch.long),
        torch.tensor(b_mask, dtype=torch.long),
    )


def train_sequence_experiment(
    model: IONModel,
    tokenizer: BPETokenizer,
    examples: list[EncodedExample],
    train_config: TrainConfig,
    checkpoint_dir: str | Path,
    log_path: str | Path | None = None,
    curriculum: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train IONModel on EncodedExamples with fixed compute budget and optional curriculum."""
    if not examples:
        raise ValueError("Cannot train on empty examples list")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(train_config.seed)
    rng = random.Random(train_config.seed)

    model = model.to(device)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    amp_dtype, use_scaler = get_amp_dtype(train_config.mixed_precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    optimizer = build_optimizer(model, train_config, device)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(log_path) if log_path else None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if log_file.exists():
            log_file.unlink()

    # Pre-group by difficulty for curriculum mode
    d1 = [e for e in examples if e.difficulty <= 1] or examples
    d12 = [e for e in examples if e.difficulty <= 2] or examples
    all_ex = examples

    total_tokens = 0
    total_supervised_tokens = 0
    t0 = time.perf_counter()
    last_loss = float("nan")

    for step in range(train_config.max_steps):
        lr = get_lr(
            step=step,
            max_steps=train_config.max_steps,
            learning_rate=train_config.learning_rate,
            min_learning_rate=train_config.min_learning_rate,
            warmup_steps=train_config.warmup_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if curriculum:
            frac = step / max(1, train_config.max_steps)
            if frac < 0.34:
                pool = d1
            elif frac < 0.67:
                pool = d12
            else:
                pool = all_ex
        else:
            pool = all_ex

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(train_config.gradient_accumulation_steps):
            batch_ex = [rng.choice(pool) for _ in range(train_config.micro_batch_size)]
            x, y, mask = collate_examples(batch_ex, pad_id=tokenizer.pad_id, max_len=model.config.context_length)
            total_tokens += int(mask.sum().item())
            total_supervised_tokens += int((y != -100).sum().item())

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, targets=y, attention_mask=mask, ignore_index=-100)
            else:
                _, loss = model(x, targets=y, attention_mask=mask, ignore_index=-100)

            assert loss is not None
            scaled = loss / train_config.gradient_accumulation_steps
            accum_loss += float(loss.item()) / train_config.gradient_accumulation_steps

            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip))
            optimizer.step()

        last_loss = accum_loss
        cur_step = step + 1
        should_log = cur_step == 1 or cur_step % train_config.log_interval == 0 or cur_step == train_config.max_steps
        gpu = query_gpu_stats(device) if should_log else None
        if gpu and gpu.available:
            if gpu.allocated_mb / 1024.0 > train_config.max_vram_gb:
                raise RuntimeError(f"VRAM guard exceeded: {gpu.allocated_mb / 1024.0:.2f}GB")
            if gpu.temperature_c is not None and gpu.temperature_c >= train_config.max_temp_c:
                time.sleep(2.0)

        if should_log:
            event = {
                "step": cur_step,
                "train_loss": round(last_loss, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_so_far": total_tokens,
                "supervised_tokens_so_far": total_supervised_tokens,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "vram_peak_mb": round(gpu.max_allocated_mb, 1) if gpu and gpu.available else 0.0,
                "gpu_temp_c": gpu.temperature_c if gpu and gpu.available else None,
            }
            if log_file:
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
            if verbose:
                t_str = f" temp={gpu.temperature_c}C" if gpu and gpu.temperature_c is not None else ""
                print(f"  [step {cur_step:3d}/{train_config.max_steps}] loss={last_loss:.4f} lr={lr:.2e}{t_str}")

    save_checkpoint(
        ckpt_dir / "final.pt",
        model,
        optimizer=optimizer,
        scaler=scaler,
        step=train_config.max_steps,
        train_config=train_config.to_dict(),
    )
    final_gpu = query_gpu_stats(device)
    return {
        "steps": train_config.max_steps,
        "num_examples": len(examples),
        "final_train_loss": round(last_loss, 5),
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(final_gpu.max_allocated_mb, 1) if final_gpu.available else 0.0,
        "gpu_temp_c": final_gpu.temperature_c if final_gpu.available else None,
    }
