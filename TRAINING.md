# ION Training Guide

## Hardware & Memory Management (8GB VRAM Target)
ION is tuned for an NVIDIA RTX 3070 Laptop GPU (8GB VRAM):
- **Mixed precision**: Automatic `bfloat16` on Ampere+ GPUs (or `float16` + `GradScaler`).
- **Micro-batching + Gradient Accumulation**: Default `micro_batch_size=8`, `gradient_accumulation_steps=4` (16,384 tokens/optimizer step) keeps peak VRAM well under 2 GB.
- **Memory-mapped datasets**: `train.bin` and `val.bin` are streamed via `numpy.memmap`, avoiding full-corpus RAM allocation.
- **Thermal & VRAM guards**: Trainer monitors `torch.cuda.memory_allocated` and `nvidia-smi` GPU temperature/utilization, pausing briefly if temperature >= 88°C and aborting safely before OOM if VRAM exceeds `max_vram_gb`.

## Resumability
Every `save_interval` steps (and on best validation loss), atomic `.pt` checkpoints store:
- `model_config` and `model_state_dict`
- `optimizer_state_dict` and `scaler_state_dict`
- `step`, `best_val_loss`, and RNG states (`python`, `numpy`, `torch`, `cuda`)

Use `--resume checkpoints/.../latest.pt` in training scripts to continue interrupted runs cleanly.
