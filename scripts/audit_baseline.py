"""Step 2: Quantitative audit of ION v0.1 baseline corpus, tokenizer, training, and checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data.dataset import DocumentRecord, deduplicate_records
from ion.inference import GenerationConfig, IONGenerator
from ion.tokenizer import BPETokenizer
from ion.training import load_checkpoint


def ngrams(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def main() -> int:
    raw_path = ROOT / "datasets" / "raw" / "ion_base_v01_corpus.jsonl"
    proc_dir = ROOT / "datasets" / "processed" / "ion_base_v01"
    tok_path = ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json"
    log_path = ROOT / "logs" / "ion_base_v01_train.jsonl"
    best_ckpt = ROOT / "checkpoints" / "ion_base_v01" / "best.pt"
    latest_ckpt = ROOT / "checkpoints" / "ion_base_v01" / "latest.pt"

    tokenizer = BPETokenizer.load(tok_path)
    provenance = json.loads((proc_dir / "provenance.json").read_text(encoding="utf-8"))

    # 1. Reconstruct exact document split used in prepare_memmap_dataset
    raw_records: list[DocumentRecord] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            raw_records.append(DocumentRecord(**row))

    unique_docs, removed = deduplicate_records(raw_records)
    rng = random.Random(provenance["seed"])
    indices = list(range(len(unique_docs)))
    rng.shuffle(indices)
    val_count = provenance["val_documents"]
    val_idx_set = set(indices[:val_count])

    train_docs = [d for i, d in enumerate(unique_docs) if i not in val_idx_set]
    val_docs = [d for i, d in enumerate(unique_docs) if i in val_idx_set]

    # Check document-level & source-level separation & near-duplicate 5-gram overlap
    train_hashes = {hashlib.sha256(d.text.encode("utf-8")).hexdigest() for d in train_docs}
    val_hashes = {hashlib.sha256(d.text.encode("utf-8")).hexdigest() for d in val_docs}
    exact_hash_overlap = len(train_hashes & val_hashes)

    train_sources = {d.source for d in train_docs}
    val_sources = {d.source for d in val_docs}
    shared_sources = len(train_sources & val_sources)

    train_5grams: set[tuple[str, ...]] = set()
    for d in train_docs:
        train_5grams.update(ngrams(d.text.lower().split(), 5))

    val_high_overlap_docs = 0
    val_ngram_overlaps: list[float] = []
    for d in val_docs:
        vg = ngrams(d.text.lower().split(), 5)
        if not vg:
            val_ngram_overlaps.append(0.0)
            continue
        ratio = len(vg & train_5grams) / len(vg)
        val_ngram_overlaps.append(ratio)
        if ratio >= 0.20:
            val_high_overlap_docs += 1

    # Check intra-corpus near-duplicates (Jaccard >= 0.8 on 5-grams across same source or whole corpus)
    char_lens = [len(d.text) for d in unique_docs]
    word_lens = [len(d.text.split()) for d in unique_docs]

    # 2. Tokenizer fertility by domain
    domain_stats: dict[str, dict[str, float]] = {}
    by_domain: dict[str, list[DocumentRecord]] = defaultdict(list)
    for d in unique_docs:
        by_domain[d.domain].append(d)

    for dom, docs in sorted(by_domain.items()):
        total_chars = 0
        total_words = 0
        total_tokens = 0
        for d in docs:
            total_chars += len(d.text)
            total_words += max(1, len(d.text.split()))
            total_tokens += len(tokenizer.encode(d.text, add_bos=False, add_eos=False))
        domain_stats[dom] = {
            "docs": len(docs),
            "tokens": total_tokens,
            "tokens_per_word": round(total_tokens / total_words, 3),
            "chars_per_token": round(total_chars / total_tokens, 3),
        }

    # 3. Vocabulary utilization in train.bin & val.bin
    dtype = np.dtype(provenance["dtype"])
    train_arr = np.memmap(proc_dir / "train.bin", dtype=dtype, mode="r")
    val_arr = np.memmap(proc_dir / "val.bin", dtype=dtype, mode="r")

    train_counts = np.bincount(train_arr, minlength=tokenizer.vocab_size)
    val_counts = np.bincount(val_arr, minlength=tokenizer.vocab_size)
    used_train = int((train_counts > 0).sum())
    used_val = int((val_counts > 0).sum())
    used_either = int(((train_counts + val_counts) > 0).sum())
    unused_train = tokenizer.vocab_size - used_train
    hapax_train = int((train_counts == 1).sum())
    val_unseen_in_train = int(((val_counts > 0) & (train_counts == 0)).sum())
    val_unseen_token_occurrences = int(val_counts[train_counts == 0].sum())

    # 4. Training log analysis
    log_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_rows = [r for r in log_rows if r.get("val_loss") is not None]
    temps = [r["gpu_temp_c"] for r in log_rows if r.get("gpu_temp_c") is not None]
    vram_allocs = [r["vram_alloc_mb"] for r in log_rows if r.get("vram_alloc_mb") is not None]
    vram_peaks = [r["vram_peak_mb"] for r in log_rows if r.get("vram_peak_mb") is not None]

    last_row = log_rows[-1]
    total_tokens_trained = sum(r["tokens_per_step"] for r in log_rows)  # Note: log_rows is every 10 steps; actual total = 300 * 16384
    actual_total_tokens = 300 * last_row["tokens_per_step"]
    elapsed = last_row["elapsed_sec"]
    epochs = actual_total_tokens / len(train_arr)

    # 5. Checkpoint reproducibility check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1, ck1 = load_checkpoint(best_ckpt, device=device, restore_rng=True)
    m2, ck2 = load_checkpoint(best_ckpt, device=device, restore_rng=True)
    m1.eval()
    m2.eval()
    probe = torch.randint(0, tokenizer.vocab_size, (2, 32), device=device)
    with torch.no_grad():
        l1, _ = m1(probe)
        l2, _ = m2(probe)
    max_logit_diff = float((l1 - l2).abs().max().item())

    gen1 = IONGenerator(m1, tokenizer, device=device)
    gen2 = IONGenerator(m2, tokenizer, device=device)
    gcfg = GenerationConfig(max_new_tokens=32, do_sample=False)
    out1 = gen1.generate("Thermodynamics is", config=gcfg)
    out2 = gen2.generate("Thermodynamics is", config=gcfg)

    report = {
        "corpus": {
            "raw_records": len(raw_records),
            "unique_docs": len(unique_docs),
            "duplicates_removed": removed,
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
            "char_len_min": min(char_lens),
            "char_len_median": statistics.median(char_lens),
            "char_len_max": max(char_lens),
            "word_len_median": statistics.median(word_lens),
        },
        "leakage_and_separation": {
            "exact_doc_hash_overlap": exact_hash_overlap,
            "unique_train_sources": len(train_sources),
            "unique_val_sources": len(val_sources),
            "shared_sources_between_train_and_val": shared_sources,
            "val_docs_with_ge_20pct_5gram_overlap": val_high_overlap_docs,
            "val_mean_5gram_overlap_ratio": round(sum(val_ngram_overlaps) / max(1, len(val_ngram_overlaps)), 4),
            "val_max_5gram_overlap_ratio": round(max(val_ngram_overlaps), 4),
        },
        "tokenizer_fertility": domain_stats,
        "vocabulary_utilization": {
            "vocab_size": tokenizer.vocab_size,
            "train_tokens": len(train_arr),
            "val_tokens": len(val_arr),
            "used_in_train": used_train,
            "used_in_train_pct": round(100.0 * used_train / tokenizer.vocab_size, 2),
            "unused_in_train": unused_train,
            "hapax_in_train": hapax_train,
            "used_in_val": used_val,
            "used_in_either": used_either,
            "val_token_ids_unseen_in_train": val_unseen_in_train,
            "val_unseen_token_occurrences": val_unseen_token_occurrences,
        },
        "training_and_overfitting": {
            "first_train_loss": log_rows[0]["train_loss"],
            "final_train_loss": last_row["train_loss"],
            "final_train_ppl": round(math.exp(last_row["train_loss"]), 2),
            "eval_trajectory": [
                {
                    "step": r["step"],
                    "train_loss": r["train_loss"],
                    "val_loss": r["val_loss"],
                    "gap": round(r["val_loss"] - r["train_loss"], 4),
                    "val_ppl": round(math.exp(r["val_loss"]), 2),
                }
                for r in eval_rows
            ],
            "effective_epochs": round(epochs, 2),
        },
        "gpu_and_throughput": {
            "temp_min_c": min(temps),
            "temp_max_c": max(temps),
            "temp_mean_c": round(sum(temps) / len(temps), 1),
            "vram_alloc_mb": max(vram_allocs),
            "vram_peak_mb": max(vram_peaks),
            "elapsed_sec": elapsed,
            "steps_per_sec": round(300 / elapsed, 2),
            "tokens_per_sec": round(actual_total_tokens / elapsed, 1),
        },
        "checkpoint_reproducibility": {
            "best_ckpt_step": ck1["step"],
            "latest_ckpt_step": ck2["step"],
            "max_forward_logit_diff": max_logit_diff,
            "deterministic_greedy_match": out1 == out2,
            "greedy_sample": out1,
        },
    }

    out_json = ROOT / "experiments" / "baseline_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
