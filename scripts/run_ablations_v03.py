"""Phase 11 Task 6: Single-variable architecture ablation suite on ion_v03_100m (1,000 steps each)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.training import load_checkpoint
from scripts.eval_ion_v02 import eval_domain_test_loss
from ion.tokenizer import BPETokenizer
import math
import numpy as np


@torch.inference_mode()
def eval_strided_memmap_loss(bin_path: Path, model: Any, seq_len: int = 512, num_batches: int = 80, batch_size: int = 8) -> tuple[float, float]:
    """Evaluate evenly spaced windows across the entire .bin split (avoiding domain-order prefix bias)."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    max_start = len(arr) - seq_len - 1
    step = max(1, max_start // (num_batches * batch_size))
    positions = [i * step for i in range(num_batches * batch_size) if i * step < max_start]
    total_loss = 0.0
    n_b = 0
    for off in range(0, len(positions), batch_size):
        chunk = positions[off : off + batch_size]
        if not chunk:
            break
        xs = np.stack([arr[p : p + seq_len].astype(np.int64) for p in chunk])
        ys = np.stack([arr[p + 1 : p + 1 + seq_len].astype(np.int64) for p in chunk])
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x_t, targets=y_t)
        else:
            _, loss = model(x_t, targets=y_t)
        assert loss is not None
        total_loss += float(loss.item())
        n_b += 1
    mean_loss = total_loss / max(1, n_b)
    return round(mean_loss, 4), round(math.exp(min(20.0, mean_loss)), 2)


ABLATIONS: list[tuple[str, Path, str]] = [
    ("control_1k", ROOT / "configs" / "ablations" / "ablation_control_1k.yaml", "Baseline control (RoPE, RMSNorm, SwiGLU, tied, MHA-8, ctx=512)"),
    ("learned_pos", ROOT / "configs" / "ablations" / "ablation_learned_pos.yaml", "pos_encoding=learned (vs rope)"),
    ("layernorm", ROOT / "configs" / "ablations" / "ablation_layernorm.yaml", "norm_type=layernorm (vs rmsnorm)"),
    ("gelu", ROOT / "configs" / "ablations" / "ablation_gelu.yaml", "ffn_type=gelu, d_ff=2496 (vs swiglu, d_ff=1664)"),
    ("untied", ROOT / "configs" / "ablations" / "ablation_untied.yaml", "tie_word_embeddings=false (vs true)"),
    ("gqa2", ROOT / "configs" / "ablations" / "ablation_gqa2.yaml", "n_kv_heads=2 (vs 8)"),
    ("ctx1024", ROOT / "configs" / "ablations" / "ablation_ctx1024.yaml", "context_length=1024 (vs 512)"),
]


def evaluate_ablation(run_name: str, seed: int, data_dir: Path, tok: BPETokenizer) -> dict[str, Any]:
    exp_json = ROOT / "experiments" / f"{run_name}_seed{seed}.json"
    exp = json.loads(exp_json.read_text(encoding="utf-8"))
    best_pt = ROOT / "checkpoints" / run_name / f"seed{seed}" / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_meta = load_checkpoint(best_pt, device=device)
    model.eval()
    seq_len = model.config.context_length
    val_loss, val_ppl = eval_strided_memmap_loss(data_dir / "val.bin", model, seq_len=512, num_batches=80)
    test_loss, test_ppl = eval_strided_memmap_loss(data_dir / "test.bin", model, seq_len=512, num_batches=80)
    test_native_loss, test_native_ppl = (
        eval_strided_memmap_loss(data_dir / "test.bin", model, seq_len=seq_len, num_batches=80, batch_size=4)
        if seq_len != 512
        else (test_loss, test_ppl)
    )
    domain_test = eval_domain_test_loss(model, tok, data_dir / "test.jsonl", max_per_bucket=40)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summ = exp["summary"]
    elapsed_s = summ.get("elapsed_sec")
    exposed = exp["token_accounting"]["total_exposed_tokens"]
    tok_per_s = round(exposed / elapsed_s, 1) if elapsed_s else None
    return {
        "run_name": run_name,
        "params": exp["parameter_counts"]["total_parameters"],
        "best_step": ckpt_meta["step"],
        "best_trainer_val_loss": round(summ["best_val_loss"], 4),
        "eval_val_loss": val_loss,
        "eval_val_ppl": val_ppl,
        "eval_test_loss": test_loss,
        "eval_test_ppl": test_ppl,
        "eval_test_native_ctx_loss": test_native_loss,
        "eval_test_native_ctx_ppl": test_native_ppl,
        "test_programming_loss": domain_test["by_domain"].get("programming", {}).get("loss"),
        "test_code_repair_loss": domain_test["by_domain"].get("code_repair", {}).get("loss"),
        "test_general_loss": domain_test["by_domain"].get("general", {}).get("loss"),
        "tokens_per_sec": tok_per_s,
        "elapsed_s": elapsed_s,
        "peak_vram_mb": summ.get("peak_vram_mb"),
        "gpu_temp_c": summ.get("gpu_temp_c"),
        "exposed_tokens": exposed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 6 single-variable architecture ablations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v03_100m"))
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    tok = BPETokenizer.load(args.tokenizer)
    py = sys.executable

    rows: list[dict[str, Any]] = []
    for key, cfg_path, desc in ABLATIONS:
        run_name = f"ablation_{key}"
        exp_json = ROOT / "experiments" / f"{run_name}_seed{args.seed}.json"
        if not (args.skip_existing and exp_json.exists()):
            print(f"\n=== Running ablation: {run_name} ({desc}) ===", flush=True)
            cmd = [
                py,
                "-u",
                str(ROOT / "scripts" / "train_ion_v03.py"),
                "--config",
                str(cfg_path),
                "--data-dir",
                str(data_dir),
                "--tokenizer",
                args.tokenizer,
                "--run-name",
                run_name,
                "--seed",
                str(args.seed),
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Ablation {run_name} failed with exit code {res.returncode}")
        else:
            print(f"\n=== Reusing completed ablation: {run_name} ===", flush=True)

        metrics = evaluate_ablation(run_name, args.seed, data_dir, tok)
        metrics["description"] = desc
        rows.append(metrics)
        print(
            f"  -> {run_name}: params={metrics['params']:,}, val={metrics['eval_val_loss']} "
            f"(ppl={metrics['eval_val_ppl']}), test={metrics['eval_test_loss']} (ppl={metrics['eval_test_ppl']}), "
            f"vram={metrics['peak_vram_mb']}MB, tok/s={metrics['tokens_per_sec']}",
            flush=True,
        )

    ctrl = rows[0]
    for r in rows:
        r["delta_test_loss_vs_control"] = round(r["eval_test_loss"] - ctrl["eval_test_loss"], 4)
        r["delta_val_loss_vs_control"] = round(r["eval_val_loss"] - ctrl["eval_val_loss"], 4)

    out_path = ROOT / "experiments" / "ablations_v03_results.json"
    out_path.write_text(json.dumps({"seed": args.seed, "runs": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
