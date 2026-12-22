"""Phase 0/1 environment, CUDA, PyTorch, and GPU memory diagnostic script."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.model import IONConfig, IONModel
from ion.training import query_gpu_stats


def main() -> int:
    print("=== ION Environment & Hardware Validation ===")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"CPU cores: {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical")
    ram_gb = psutil.virtual_memory().total / (1024**3)
    print(f"System RAM: {ram_gb:.2f} GB")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available in PyTorch.")
        return 1

    print(f"CUDA runtime version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

    gpu = query_gpu_stats()
    print(f"GPU: {gpu.device_name}")
    print(f"Total VRAM: {gpu.total_vram_mb:.1f} MB")
    print(f"Idle Temperature: {gpu.temperature_c} C")

    # Quick GPU tensor allocation & model memory check
    cfg = IONConfig.from_yaml(ROOT / "configs" / "ion_30m.yaml")
    torch.cuda.reset_peak_memory_stats()
    model = IONModel(cfg).to("cuda")
    counts = model.count_parameters()
    print(f"ION-30M total parameters: {counts['total_parameters']:,}")

    x = torch.randint(0, cfg.vocab_size, (4, cfg.context_length), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (4, cfg.context_length), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
        logits, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()
    torch.cuda.synchronize()

    post_gpu = query_gpu_stats()
    print(f"Probe micro-batch (4x512) loss: {loss.item():.4f}, logits shape: {tuple(logits.shape)}")
    print(f"VRAM allocated: {post_gpu.allocated_mb:.1f} MB | Peak VRAM: {post_gpu.max_allocated_mb:.1f} MB")
    print(f"GPU Temp: {post_gpu.temperature_c} C | Utilization: {post_gpu.utilization_pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
