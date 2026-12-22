"""Task 2 & 3: Validate v0.2 source-isolated pipeline on local/cached permissive corpus
and benchmark the existing 16K tokenizer vs alternative vocabulary sizes (8K, 16K-v02, 24K).
Does NOT download any new datasets.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data.pipeline_v02 import RawSourceDocument, run_v02_pipeline
from ion.tokenizer import BPETokenizer, SpecialTokens


def load_local_permissive_sources() -> list[RawSourceDocument]:
    """Assemble unchunked source documents from existing v0.1 raw cache & Python stdlib (no downloads)."""
    docs: list[RawSourceDocument] = []

    # 1. Reconstruct full unchunked Wikipedia articles from cached v0.1 raw corpus by source
    raw_v01 = ROOT / "datasets" / "raw" / "ion_base_v01_corpus.jsonl"
    wiki_grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with raw_v01.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["source"].startswith("wikipedia:"):
                wiki_grouped[row["source"]].append(row)

    for src, rows in sorted(wiki_grouped.items()):
        full_text = "\n\n".join(r["text"] for r in rows)
        docs.append(
            RawSourceDocument(
                doc_id=src,
                source_group=src,
                text=full_text,
                source=src,
                license=rows[0]["license"],
                domain=rows[0]["domain"],
            )
        )

    # 2. Collect full unchunked Python stdlib modules (PSF-2.0) — broader set up to 60 modules
    stdlib_dir = Path(sys.base_prefix) / "Lib"
    py_files = sorted(stdlib_dir.glob("*.py"))[:50]
    for fp in py_files:
        if fp.name.startswith("_") and fp.name not in ("__future__.py",):
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")[:30000]
            if len(text) >= 400:
                src = f"python-stdlib:{fp.name}"
                docs.append(
                    RawSourceDocument(
                        doc_id=src,
                        source_group=src,
                        text=text,
                        source=src,
                        license="PSF-2.0",
                        domain="programming",
                    )
                )
        except Exception:
            continue

    return docs


def evaluate_tokenizer(
    name: str,
    tok: BPETokenizer,
    train_texts: list[str],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark tokenizer fertility, code/multilingual efficiency, and vocab utilization."""
    t0 = time.perf_counter()
    train_used: Counter[int] = Counter()
    for txt in train_texts:
        train_used.update(tok.encode(txt, add_bos=False, add_eos=False))

    total_chars = 0
    total_words = 0
    total_tokens = 0
    total_utf8_bytes = 0
    by_domain: dict[str, dict[str, float]] = defaultdict(lambda: {"chars": 0, "words": 0, "tokens": 0, "bytes": 0, "docs": 0})
    by_lang: dict[str, dict[str, float]] = defaultdict(lambda: {"chars": 0, "words": 0, "tokens": 0, "bytes": 0, "docs": 0})
    eval_used: set[int] = set()

    for row in eval_rows:
        txt = row["text"]
        dom = row["domain"]
        lang = row["language"]
        ids = tok.encode(txt, add_bos=False, add_eos=False)
        eval_used.update(ids)

        c = len(txt)
        w = max(1, len(txt.split()))
        b = len(txt.encode("utf-8"))
        n = len(ids)

        total_chars += c
        total_words += w
        total_tokens += n
        total_utf8_bytes += b

        for bucket in (by_domain[dom], by_lang[lang]):
            bucket["chars"] += c
            bucket["words"] += w
            bucket["tokens"] += n
            bucket["bytes"] += b
            bucket["docs"] += 1

    elapsed = time.perf_counter() - t0
    used_train_n = len(train_used)
    domain_metrics = {
        k: {
            "docs": int(v["docs"]),
            "tokens_per_word": round(v["tokens"] / v["words"], 3),
            "chars_per_token": round(v["chars"] / v["tokens"], 3),
            "bytes_per_token": round(v["bytes"] / v["tokens"], 3),
        }
        for k, v in sorted(by_domain.items())
    }
    lang_metrics = {
        k: {
            "docs": int(v["docs"]),
            "tokens_per_word": round(v["tokens"] / v["words"], 3),
            "chars_per_token": round(v["chars"] / v["tokens"], 3),
            "bytes_per_token": round(v["bytes"] / v["tokens"], 3),
        }
        for k, v in sorted(by_lang.items())
    }

    return {
        "name": name,
        "vocab_size": tok.vocab_size,
        "eval_tokens": total_tokens,
        "eval_tokens_per_word": round(total_tokens / max(1, total_words), 3),
        "eval_chars_per_token": round(total_chars / max(1, total_tokens), 3),
        "eval_bytes_per_token": round(total_utf8_bytes / max(1, total_tokens), 3),
        "docs_per_512_ctx_est": round(512.0 / (total_tokens / max(1, len(eval_rows))), 3),
        "train_vocab_utilized": used_train_n,
        "train_vocab_utilized_pct": round(100.0 * used_train_n / tok.vocab_size, 2),
        "eval_vocab_utilized": len(eval_used),
        "encode_sec": round(elapsed, 2),
        "by_domain": domain_metrics,
        "by_language": lang_metrics,
    }


def main() -> int:
    docs = load_local_permissive_sources()
    print(f"Loaded {len(docs)} unchunked source documents (zero downloads)")

    v01_tok = BPETokenizer.load(ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json")
    out_dir = ROOT / "datasets" / "processed" / "ion_v02_pilot"

    domain_weights = {
        "general": 0.25,
        "science": 0.20,
        "math": 0.15,
        "reasoning": 0.10,
        "programming": 0.20,
        "multilingual": 0.10,
    }

    prov = run_v02_pipeline(
        docs,
        tokenizer=v01_tok,
        output_dir=out_dir,
        val_ratio=0.12,
        test_ratio=0.12,
        domain_weights=domain_weights,
        max_chars_per_chunk=2000,
        seed=42,
    )
    print("v0.2 Pipeline Provenance Summary:")
    print(json.dumps(prov, indent=2, ensure_ascii=False))

    train_rows = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(l) for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    test_rows = [json.loads(l) for l in (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    train_texts = [r["text"] for r in train_rows]
    eval_rows = val_rows + test_rows

    # Benchmark existing 16K v0.1 tokenizer vs 8K, 16K-v02, and 24K trained on v0.2 train split
    comparisons: list[dict[str, Any]] = []
    comparisons.append(evaluate_tokenizer("v01_16k_existing", v01_tok, train_texts, eval_rows))

    for target_v in (8000, 16000, 24000):
        t0 = time.perf_counter()
        tok = BPETokenizer(vocab_size=target_v, special_tokens=SpecialTokens())
        train_stats = tok.train(train_texts, min_frequency=2, verbose=False)
        train_s = round(time.perf_counter() - t0, 2)
        res = evaluate_tokenizer(f"v02_{target_v // 1000}k", tok, train_texts, eval_rows)
        res["train_time_sec"] = train_s
        res["train_stats"] = train_stats
        comparisons.append(res)

    # Resource projection for 50M-token target
    bytes_per_tok_v01 = comparisons[0]["eval_bytes_per_token"]
    est_raw_text_mb = (50_000_000 * bytes_per_tok_v01) / (1024**2)
    est_bin_mb = (50_000_000 * 2) / (1024**2)  # uint16 = 2 bytes/token
    est_train_sec_1ep = 50_000_000 / 62336.1  # measured v0.1 throughput

    report = {
        "v02_pilot_provenance": prov,
        "tokenizer_comparisons": comparisons,
        "resource_projection_50m": {
            "target_tokens": 50_000_000,
            "est_raw_utf8_text_mb": round(est_raw_text_mb, 1),
            "est_memmap_uint16_mb": round(est_bin_mb, 1),
            "est_train_time_1epoch_min": round(est_train_sec_1ep / 60.0, 1),
            "est_peak_vram_gb": 2.0,
            "target_optimizer_steps_16k_tok_per_step": 50_000_000 // 16384,
        },
    }

    out_json = ROOT / "experiments" / "v02_pipeline_and_tokenizer_eval.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Tokenizer Comparison & 50M Resource Projection ===")
    print(json.dumps(report["tokenizer_comparisons"], indent=2))
    print(json.dumps(report["resource_projection_50m"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
