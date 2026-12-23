"""Phase 11 Task 3: Prepare v0.3 programming-enhanced multi-domain corpus.

Supports --target-tokens (default 100M) and --dry-run (local validation without HF downloads).
Strict source-level splitting BEFORE chunking + license check + hidden_eval sanitization.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from datasets import load_dataset

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data.corpus_v03 import (
    build_stateful_and_reasoning_programming_docs,
    generate_corpus_quality_report,
    sanitize_against_eval_tasks,
)
from ion.data.pipeline_v02 import RawSourceDocument, run_v02_pipeline
from ion.evolve import build_task_suite
from ion.tokenizer import BPETokenizer, SpecialTokens

_WORKER_TOK: BPETokenizer | None = None


def _init_worker(tok_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = BPETokenizer.load(tok_path)


def _encode_batch_worker(texts: list[str]) -> list[list[int]]:
    assert _WORKER_TOK is not None
    return [_WORKER_TOK.encode(t, add_bos=True, add_eos=True) for t in texts]


def _stream_target_bytes(
    repo: str,
    config: str | None,
    split: str,
    target_mb: float,
    domain: str,
    license_name: str,
    extractor: Any,
    prefix: str,
    max_docs: int = 120000,
) -> list[RawSourceDocument]:
    target_bytes = int(target_mb * 1024 * 1024)
    collected_bytes = 0
    docs: list[RawSourceDocument] = []

    ds = load_dataset(repo, config, split=split, streaming=True) if config else load_dataset(repo, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if idx >= max_docs or collected_bytes >= target_bytes:
            break
        res = extractor(row, idx)
        if res is None:
            continue
        source_group, text = res
        if len(text) < 100:
            continue
        text = text[:40000]
        docs.append(
            RawSourceDocument(
                doc_id=f"{prefix}_{idx}",
                source_group=f"{prefix}:{source_group}",
                text=text,
                source=f"{repo}:{config or 'default'}",
                license=license_name,
                domain=domain,
            )
        )
        collected_bytes += len(text.encode("utf-8", errors="ignore"))

    print(
        f"[STREAM] {prefix}: {len(docs)} docs, {collected_bytes / (1024**2):.2f} MB (target {target_mb:.1f} MB)",
        flush=True,
    )
    return docs


def _encode_jsonl_to_bin(jsonl_path: Path, bin_path: Path, tok_path: Path, workers: int = 6) -> int:
    texts = [json.loads(line)["text"] for line in jsonl_path.open("r", encoding="utf-8")]
    if not texts:
        bin_path.write_bytes(b"")
        return 0
    chunk_size = 512
    batches = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    total_tokens = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        with bin_path.open("wb") as fb:
            for enc in pool.map(_encode_batch_worker, batches):
                for ids in enc:
                    fb.write(np.asarray(ids, dtype=np.uint16).tobytes())
                    total_tokens += len(ids)
    return total_tokens


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare ION v0.3 programming-focused corpus")
    parser.add_argument("--target-millions", type=int, default=100, choices=[100, 250, 500])
    parser.add_argument("--dry-run", action="store_true", help="Validate locally with curated stateful docs + cached v0.1 only")
    args = parser.parse_args()

    scale = args.target_millions / 100.0
    t_start = time.perf_counter()

    # Always include curated stateful & multi-language programming docs
    docs: list[RawSourceDocument] = build_stateful_and_reasoning_programming_docs()

    if args.dry_run:
        # Local dry-run validation (zero network downloads)
        raw_v01 = ROOT / "datasets" / "raw" / "ion_base_v01_corpus.jsonl"
        if raw_v01.exists():
            for i, line in enumerate(raw_v01.open("r", encoding="utf-8")):
                row = json.loads(line)
                docs.append(
                    RawSourceDocument(
                        doc_id=f"v01_{i}",
                        source_group=row["source"],
                        text=row["text"],
                        source=row["source"],
                        license=row["license"],
                        domain=row["domain"],
                    )
                )
        out_dir = ROOT / "datasets" / "processed" / "ion_v03_dryrun"
    else:
        # 100M base scale (~410 MB UTF-8 across balanced programming + general/STEM/multilingual)
        # 45% programming & algorithmic/debugging/repair + 55% general/science/math/reasoning/multilingual
        def ext_fineweb(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            return (urlparse(row.get("url", "")).netloc or f"fw_{idx}"), row.get("text", "")

        def ext_owm(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            return (urlparse(row.get("url", "")).netloc or f"owm_{idx}"), row.get("text", "")

        def ext_wiki(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            return str(row.get("title") or row.get("id") or f"w_{idx}"), row.get("text", "")

        def ext_csn(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            code = row.get("code", "")
            docstr = row.get("docstring", "")
            if not code:
                return None
            txt = f"# {docstr.strip()}\n{code}" if docstr and docstr.strip() else code
            return str(row.get("repo") or f"csn_{idx}"), txt

        def ext_codefb(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            q = (row.get("query") or "").strip()
            a = (row.get("answer") or "").strip()
            lang = (row.get("lang") or "code").lower()
            if not q or not a:
                return None
            return f"{lang}_{idx // 4}", f"# Language: {lang}\nProblem:\n{q}\n\nSolution:\n{a}"

        def ext_stack_xs(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            lang = row.get("lang", "")
            if lang not in ("C", "C++", "Rust", "Python"):
                return None
            return f"{lang}_{row.get('ext', 'src')}_{idx // 4}", row.get("content", "")

        def ext_cosmo(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
            return f"{row.get('seed_data', 'cosmo')}_{idx // 5}", row.get("text", "")

        # Programming & Algorithmic & Multi-language Code (~185 MB at 100M)
        docs.extend(_stream_target_bytes("Nan-Do/code-search-net-python", None, "train", 75.0 * scale, "programming", "Apache-2.0", ext_csn, "csn_py", max_docs=140000))
        docs.extend(_stream_target_bytes("m-a-p/CodeFeedback-Filtered-Instruction", None, "train", 70.0 * scale, "code_repair", "Apache-2.0", ext_codefb, "codefb", max_docs=140000))
        docs.extend(_stream_target_bytes("BEE-spoke-data/the-stack-smol-xs-all", None, "train", 40.0 * scale, "programming", "ODC-BY", ext_stack_xs, "stack_c_cpp_rust", max_docs=300000))

        # Preserved General, Science, Math, Reasoning & Multilingual (~225 MB at 100M)
        docs.extend(_stream_target_bytes("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 80.0 * scale, "general", "ODC-BY", ext_fineweb, "fw_edu", max_docs=120000))
        docs.extend(_stream_target_bytes("open-web-math/open-web-math", None, "train", 45.0 * scale, "math", "ODC-BY", ext_owm, "owm", max_docs=60000))
        docs.extend(_stream_target_bytes("wikimedia/wikipedia", "20231101.en", "train", 40.0 * scale, "science", "CC-BY-SA-4.0", ext_wiki, "wiki_en", max_docs=60000))
        docs.extend(_stream_target_bytes("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 35.0 * scale, "reasoning", "ODC-BY", ext_cosmo, "cosmo", max_docs=60000))
        for lang, mb in [("fr", 7.0), ("de", 7.0), ("es", 7.0), ("ja", 6.0)]:
            docs.extend(_stream_target_bytes("wikimedia/wikipedia", f"20231101.{lang}", "train", mb * scale, "multilingual", "CC-BY-SA-4.0", ext_wiki, f"wiki_{lang}", max_docs=30000))

        out_dir = ROOT / "datasets" / "processed" / f"ion_v03_{args.target_millions}m"

    # Strict hidden_eval sanitization BEFORE splitting
    eval_tasks = build_task_suite(verify_references=False)["hidden_eval"]
    docs, san_stats = sanitize_against_eval_tasks(docs, eval_tasks)
    print(f"Sanitized against hidden_eval: kept={len(docs)}, dropped={san_stats}", flush=True)

    prov = run_v02_pipeline(
        docs,
        tokenizer=None,
        output_dir=out_dir,
        val_ratio=0.03,
        test_ratio=0.03,
        domain_weights=None,
        max_chars_per_chunk=2000,
        seed=42,
    )
    prov["sanitized_hidden_eval"] = san_stats
    (out_dir / "provenance_v02.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")

    q_report = generate_corpus_quality_report(out_dir)
    print("Quality Report Summary:", json.dumps(q_report["split_quality_details"], indent=2), flush=True)

    if not args.dry_run:
        # Train clean 16K BPE tokenizer on stratified ~35 MB train sample
        train_texts = [json.loads(line)["text"] for line in (out_dir / "train.jsonl").open("r", encoding="utf-8")]
        rng = random.Random(42)
        rng.shuffle(train_texts)
        tok_sample: list[str] = []
        sbytes = 0
        for t in train_texts:
            tok_sample.append(t)
            sbytes += len(t.encode("utf-8"))
            if sbytes >= 35 * 1024 * 1024:
                break
        tok_v03 = BPETokenizer(vocab_size=16000, special_tokens=SpecialTokens())
        tok_stats = tok_v03.train(tok_sample, min_frequency=3, verbose=True)
        tok_path = ROOT / "checkpoints" / f"ion_base_v03_{args.target_millions}m" / "tokenizer.json"
        tok_v03.save(tok_path)

        token_counts: dict[str, int] = {}
        for sname in ("train", "val", "test"):
            token_counts[sname] = _encode_jsonl_to_bin(out_dir / f"{sname}.jsonl", out_dir / f"{sname}.bin", tok_path, workers=6)
        prov["token_counts"] = token_counts
        prov["dtype"] = "uint16"
        prov["vocab_size"] = tok_v03.vocab_size
        prov["tokenizer_train_stats"] = tok_stats
        prov["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
        (out_dir / "provenance_v02.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Completed v0.3 {args.target_millions}M corpus: {token_counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
