"""Phase 10 Tasks 5 & 6: Comprehensive evaluation of ION Base v0.2 + ION Evolve readiness gate."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.evolve import build_task_suite
from ion.evolve.eval import evaluate_model_on_tasks
from ion.evolve.feedback import format_task_prompt
from ion.evolve.trainer_seq import encode_prompt_completion, train_sequence_experiment
from ion.inference import GenerationConfig, IONGenerator
from ion.model import IONModel
from ion.tokenizer import BPETokenizer
from ion.training import TrainConfig, load_checkpoint


@torch.inference_mode()
def eval_memmap_loss(model: IONModel, bin_path: Path, seq_len: int = 512, max_batches: int = 200, batch_size: int = 8) -> tuple[float, float]:
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    device = next(model.parameters()).device
    total_loss = 0.0
    n_batches = 0
    stride = batch_size * seq_len
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, min(len(arr) - seq_len - 1, max_batches * stride), stride):
        xs = []
        ys = []
        for b in range(batch_size):
            pos = start + b * seq_len
            if pos + seq_len + 1 >= len(arr):
                break
            xs.append(arr[pos : pos + seq_len].astype(np.int64))
            ys.append(arr[pos + 1 : pos + 1 + seq_len].astype(np.int64))
        if not xs:
            break
        x_t = torch.from_numpy(np.stack(xs)).to(device)
        y_t = torch.from_numpy(np.stack(ys)).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x_t, targets=y_t)
        else:
            _, loss = model(x_t, targets=y_t)
        assert loss is not None
        total_loss += float(loss.item())
        n_batches += 1

    mean_loss = total_loss / max(1, n_batches)
    return round(mean_loss, 4), round(math.exp(min(20.0, mean_loss)), 2)


@torch.inference_mode()
def eval_domain_test_loss(model: IONModel, tok: BPETokenizer, test_jsonl: Path, max_per_bucket: int = 80) -> dict[str, Any]:
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    ctx = model.config.context_length

    by_domain: dict[str, list[list[int]]] = defaultdict(list)
    by_lang: dict[str, list[list[int]]] = defaultdict(list)
    for line in test_jsonl.open("r", encoding="utf-8"):
        row = json.loads(line)
        dom = row["domain"]
        lang = row["language"]
        if len(by_domain[dom]) < max_per_bucket or len(by_lang[lang]) < max_per_bucket:
            ids = tok.encode(row["text"], add_bos=True, add_eos=True)[:ctx]
            if len(ids) >= 16:
                if len(by_domain[dom]) < max_per_bucket:
                    by_domain[dom].append(ids)
                if len(by_lang[lang]) < max_per_bucket:
                    by_lang[lang].append(ids)

    def score_group(seqs: list[list[int]]) -> dict[str, float]:
        tot_nll = 0.0
        tot_tok = 0
        for ids in seqs:
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, _ = model(x)
            else:
                logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += len(ids) - 1
        avg = tot_nll / max(1, tot_tok)
        return {"chunks": len(seqs), "tokens": tot_tok, "loss": round(avg, 4), "ppl": round(math.exp(min(20.0, avg)), 2)}

    return {
        "by_domain": {k: score_group(v) for k, v in sorted(by_domain.items())},
        "by_language": {k: score_group(v) for k, v in sorted(by_lang.items())},
    }


def measure_repetition_and_samples(ckpt_path: Path, tok_path: Path) -> dict[str, Any]:
    gen = IONGenerator.from_checkpoint(ckpt_path, tok_path)
    prompts = [
        ("text_science", "Thermodynamics is the branch of physics that studies"),
        ("text_math", "In linear algebra, the eigenvalues of a matrix satisfy"),
        ("text_general", "During the Industrial Revolution, technological advances"),
        ("text_french", "La physique moderne repose sur"),
        ("code_python", "def binary_search(items: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted items, or -1.\"\"\"\n"),
        ("code_dict", "def count_frequencies(words: list[str]) -> dict[str, int]:\n    \"\"\"Count occurrences of each word.\"\"\"\n"),
    ]
    greedy_cfg = GenerationConfig(max_new_tokens=64, do_sample=False)
    sample_cfg = GenerationConfig(max_new_tokens=64, temperature=0.7, top_k=40, top_p=0.9, do_sample=True)

    outputs: list[dict[str, Any]] = []
    rep_4gram_rates: list[float] = []
    distinct2_rates: list[float] = []

    for label, p in prompts:
        p_ids = gen.tokenizer.encode(p, add_bos=True, add_eos=False)
        g_ids = gen.generate_ids(p_ids, greedy_cfg)[len(p_ids) :]
        s_ids = gen.generate_ids(p_ids, sample_cfg)[len(p_ids) :]

        # Repetition metrics on greedy continuation
        if len(g_ids) >= 4:
            grams4 = [tuple(g_ids[i : i + 4]) for i in range(len(g_ids) - 3)]
            rep_4 = 1.0 - (len(set(grams4)) / len(grams4))
        else:
            rep_4 = 0.0
        if len(g_ids) >= 2:
            grams2 = [tuple(g_ids[i : i + 2]) for i in range(len(g_ids) - 1)]
            d2 = len(set(grams2)) / len(grams2)
        else:
            d2 = 1.0

        rep_4gram_rates.append(rep_4)
        distinct2_rates.append(d2)
        outputs.append(
            {
                "label": label,
                "prompt": p,
                "greedy": gen.tokenizer.decode(g_ids, skip_special_tokens=True),
                "sampled": gen.tokenizer.decode(s_ids, skip_special_tokens=True),
                "greedy_rep_4gram": round(rep_4, 4),
                "greedy_distinct_2": round(d2, 4),
            }
        )

    return {
        "mean_greedy_rep_4gram": round(sum(rep_4gram_rates) / len(rep_4gram_rates), 4),
        "mean_greedy_distinct_2": round(sum(distinct2_rates) / len(distinct2_rates), 4),
        "samples": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ION Base v0.2 and ION Evolve readiness gate")
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints" / "ion_base_v02" / "seed42" / "best.pt"))
    parser.add_argument("--tok", type=str, default=str(ROOT / "checkpoints" / "ion_base_v02" / "tokenizer.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v02_50m"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    tok_path = Path(args.tok)
    data_dir = Path(args.data_dir)

    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    model.eval()
    tok = BPETokenizer.load(tok_path)

    print(f"=== Task 5: Evaluating ION Base v0.2 ({ckpt_path.name}, step={ckpt_meta['step']}) ===", flush=True)
    train_loss, train_ppl = eval_memmap_loss(model, data_dir / "train.bin", seq_len=model.config.context_length, max_batches=120)
    val_loss, val_ppl = eval_memmap_loss(model, data_dir / "val.bin", seq_len=model.config.context_length, max_batches=120)
    test_loss, test_ppl = eval_memmap_loss(model, data_dir / "test.bin", seq_len=model.config.context_length, max_batches=120)
    print(f"  Train loss={train_loss} (PPL={train_ppl}) | Val loss={val_loss} (PPL={val_ppl}) | Test loss={test_loss} (PPL={test_ppl})", flush=True)

    domain_eval = eval_domain_test_loss(model, tok, data_dir / "test.jsonl")
    print("  Domain breakdown:", json.dumps(domain_eval["by_domain"]), flush=True)
    print("  Language breakdown:", json.dumps(domain_eval["by_language"]), flush=True)

    # Repetition & generation comparison: v0.2 vs untouched v0.1
    v02_gen = measure_repetition_and_samples(ckpt_path, tok_path)
    v01_gen = measure_repetition_and_samples(
        ROOT / "checkpoints" / "ion_base_v01" / "best.pt",
        ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json",
    )
    print(
        f"  Repetition (greedy 4-gram): v0.1={v01_gen['mean_greedy_rep_4gram']} -> v0.2={v02_gen['mean_greedy_rep_4gram']} | "
        f"Distinct-2: v0.1={v01_gen['mean_greedy_distinct_2']} -> v0.2={v02_gen['mean_greedy_distinct_2']}",
        flush=True,
    )

    # Task 6: ION Evolve v2 Readiness Gate on train_evolve (144 tasks)
    print("\n=== Task 6: ION Evolve v2 Readiness Gate (train_evolve 144 tasks) ===", flush=True)
    splits = build_task_suite(verify_references=False)
    evolve_tasks = splits["train_evolve"]
    warmup_tasks = splits["train_warmup"]

    # 6a. Zero-shot on train_evolve
    gate_zeroshot = evaluate_model_on_tasks(
        ckpt_path, tok_path, evolve_tasks, num_samples=3, max_new_tokens=72, eval_failure_recovery=False, seed=42
    )
    print(
        f"  v0.2 Zero-shot on train_evolve: greedy_pass@1={gate_zeroshot['greedy_pass_at_1']} "
        f"({gate_zeroshot['greedy_passed_count']}/144), pass@3={gate_zeroshot['pass_at_3']}",
        flush=True,
    )

    # 6b. After Stage-0 format warmup (75 steps on 60 train_warmup tasks)
    warmup_model, _ = load_checkpoint(ckpt_path, device="cpu")
    warmup_examples = []
    from ion.evolve.feedback import split_signature_and_body
    for t in warmup_tasks:
        _, body = split_signature_and_body(t.reference_solution)
        warmup_examples.append(
            encode_prompt_completion(tok, format_task_prompt(t), f"{body}\n<|end|>", max_seq_len=512, difficulty=t.difficulty)
        )
    warmup_dir = ROOT / "checkpoints" / "ion_base_v02" / "readiness_warmup"
    warmup_train = train_sequence_experiment(
        warmup_model,
        tok,
        warmup_examples,
        TrainConfig(seed=42, micro_batch_size=8, gradient_accumulation_steps=2, max_steps=75, learning_rate=4e-4, min_learning_rate=1e-4, warmup_steps=7, weight_decay=0.05, log_interval=25),
        checkpoint_dir=warmup_dir,
        log_path=ROOT / "logs" / "ion_v02_readiness_warmup.jsonl",
        verbose=True,
    )
    gate_warmup = evaluate_model_on_tasks(
        warmup_dir / "final.pt", tok_path, evolve_tasks, num_samples=3, max_new_tokens=72, eval_failure_recovery=False, seed=42
    )
    print(
        f"  v0.2 + Warmup on train_evolve: greedy_pass@1={gate_warmup['greedy_pass_at_1']} "
        f"({gate_warmup['greedy_passed_count']}/144), pass@3={gate_warmup['pass_at_3']} | "
        f"cats={gate_warmup['by_category_greedy']} | fails={gate_warmup['failure_category_counts']}",
        flush=True,
    )

    report = {
        "checkpoint": str(ckpt_path),
        "ckpt_step": ckpt_meta["step"],
        "split_losses": {
            "train": {"loss": train_loss, "ppl": train_ppl},
            "val": {"loss": val_loss, "ppl": val_ppl},
            "test": {"loss": test_loss, "ppl": test_ppl},
            "generalization_gap_test_minus_train": round(test_loss - train_loss, 4),
        },
        "domain_and_language_test": domain_eval,
        "generation_and_repetition": {
            "v01_baseline": v01_gen,
            "v02": v02_gen,
        },
        "evolve_readiness_gate": {
            "target_greedy_pass_at_1": "0.15 - 0.25",
            "zeroshot": {k: v for k, v in gate_zeroshot.items() if k != "task_results"},
            "after_stage0_warmup": {
                "warmup_train": warmup_train,
                **{k: v for k, v in gate_warmup.items() if k != "task_results"},
            },
        },
    }
    out_path = ROOT / "experiments" / "ion_base_v02_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
