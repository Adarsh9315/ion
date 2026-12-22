"""Phase 10 Tasks 2-3: Stream ~50M-token permissive multi-domain corpus, run source-isolated
v0.2 pipeline, train leak-free 16K BPE tokenizer strictly on train, benchmark against v0.1,
and encode train/val/test .bin memmap splits.
"""

from __future__ import annotations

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

from ion.data.pipeline_v02 import RawSourceDocument, run_v02_pipeline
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
    max_docs: int = 40000,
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
        if len(text) < 120:
            continue
        # Cap individual raw doc size so one huge doc doesn't dominate a split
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
        f"[STREAM] {prefix}: {len(docs)} docs, {collected_bytes / (1024**2):.2f} MB "
        f"(target {target_mb:.1f} MB)",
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
    dtype = np.uint16

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        with bin_path.open("wb") as fb:
            for encoded_batch in pool.map(_encode_batch_worker, batches):
                for ids in encoded_batch:
                    fb.write(np.asarray(ids, dtype=dtype).tobytes())
                    total_tokens += len(ids)
    return total_tokens


def main() -> int:
    t_start = time.perf_counter()
    docs: list[RawSourceDocument] = []

    print("=== Phase 10 Task 2: Streaming ~50M-Token Permissive Multi-Domain Corpus ===", flush=True)

    # 1. General Educational (~56 MB -> ~13M tokens)
    def ext_fineweb(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
        txt = row.get("text", "")
        host = urlparse(row.get("url", "")).netloc or f"doc_{idx}"
        return host, txt

    docs.extend(
        _stream_target_bytes(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "train",
            target_mb=56.0, domain="general", license_name="ODC-BY",
            extractor=ext_fineweb, prefix="fineweb_edu",
        )
    )

    # 2. Science & Math (~54 MB -> ~12.5M tokens)
    def ext_owm(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
        txt = row.get("text", "")
        host = urlparse(row.get("url", "")).netloc or f"math_{idx}"
        return host, txt

    docs.extend(
        _stream_target_bytes(
            "open-web-math/open-web-math", None, "train",
            target_mb=28.0, domain="math", license_name="ODC-BY",
            extractor=ext_owm, prefix="open_web_math",
        )
    )

    def ext_wiki(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
        txt = row.get("text", "")
        title = row.get("title") or row.get("id") or f"art_{idx}"
        return str(title), txt

    docs.extend(
        _stream_target_bytes(
            "wikimedia/wikipedia", "20231101.en", "train",
            target_mb=26.0, domain="science", license_name="CC-BY-SA-4.0",
            extractor=ext_wiki, prefix="wiki_en",
        )
    )

    # 3. Programming & Technical Docs (~46 MB -> ~12.5M tokens)
    def ext_csn(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
        code = row.get("code", "")
        docstr = row.get("docstring", "")
        repo = row.get("repo") or f"repo_{idx}"
        if not code:
            return None
        combined = f"# {docstr.strip()}\n{code}" if docstr and docstr.strip() else code
        return str(repo), combined

    docs.extend(
        _stream_target_bytes(
            "Nan-Do/code-search-net-python", None, "train",
            target_mb=46.0, domain="programming", license_name="MIT",
            extractor=ext_csn, prefix="csn_python", max_docs=80000,
        )
    )

    # 4. Reasoning & Textbooks (~34 MB -> ~7.5M tokens)
    def ext_cosmo(row: dict[str, Any], idx: int) -> tuple[str, str] | None:
        txt = row.get("text", "")
        seed_d = f"{row.get('seed_data', 'cosmo')}_{idx // 5}"
        return seed_d, txt

    docs.extend(
        _stream_target_bytes(
            "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train",
            target_mb=34.0, domain="reasoning", license_name="Apache-2.0",
            extractor=ext_cosmo, prefix="cosmopedia_v2",
        )
    )

    # 5. Multilingual (~22 MB across FR, DE, ES, JA -> ~5M tokens, >= hundreds of sources each)
    for lang, mb in [("fr", 6.0), ("de", 6.0), ("es", 6.0), ("ja", 5.0)]:
        docs.extend(
            _stream_target_bytes(
                "wikimedia/wikipedia", f"20231101.{lang}", "train",
                target_mb=mb, domain="multilingual", license_name="CC-BY-SA-4.0",
                extractor=ext_wiki, prefix=f"wiki_{lang}",
            )
        )

    print(f"\nTotal unchunked source documents collected: {len(docs)}", flush=True)

    out_dir = ROOT / "datasets" / "processed" / "ion_v02_50m"
    print("=== Running v0.2 Source-Isolated Cleaning, Dedup & 3-Way Split ===", flush=True)
    prov = run_v02_pipeline(
        docs,
        tokenizer=None,
        output_dir=out_dir,
        val_ratio=0.04,
        test_ratio=0.04,
        domain_weights=None,  # Keep natural balanced stream shares without synthetic oversampling
        max_chars_per_chunk=2000,
        seed=42,
    )
    print("Split & Dedup Summary:", json.dumps(prov, indent=2), flush=True)

    # Train clean 16K BPE tokenizer strictly on stratified ~28 MB sample of train.jsonl
    print("\n=== Training Leak-Free 16K BPE Tokenizer Strictly on v0.2 Train Split ===", flush=True)
    train_texts = [json.loads(line)["text"] for line in (out_dir / "train.jsonl").open("r", encoding="utf-8")]
    rng = random.Random(42)
    rng.shuffle(train_texts)
    tok_sample: list[str] = []
    sample_bytes = 0
    for txt in train_texts:
        tok_sample.append(txt)
        sample_bytes += len(txt.encode("utf-8"))
        if sample_bytes >= 28 * 1024 * 1024:
            break

    tok_v02 = BPETokenizer(vocab_size=16000, special_tokens=SpecialTokens())
    tok_stats = tok_v02.train(tok_sample, min_frequency=3, verbose=True)
    tok_v02_path = ROOT / "checkpoints" / "ion_base_v02" / "tokenizer.json"
    tok_v02.save(tok_v02_path)
    print(f"Saved v0.2 tokenizer to {tok_v02_path}: {tok_stats}", flush=True)

    # Multiprocessed tokenization of train / val / test into uint16 .bin
    print("\n=== Tokenizing Splits into uint16 Memory-Mapped .bin Files ===", flush=True)
    token_counts: dict[str, int] = {}
    for sname in ("train", "val", "test"):
        t0 = time.perf_counter()
        n_tok = _encode_jsonl_to_bin(out_dir / f"{sname}.jsonl", out_dir / f"{sname}.bin", tok_v02_path, workers=6)
        token_counts[sname] = n_tok
        print(f"  {sname}.bin: {n_tok:,} tokens ({time.perf_counter() - t0:.1f}s)", flush=True)

    prov["token_counts"] = token_counts
    prov["dtype"] = "uint16"
    prov["vocab_size"] = tok_v02.vocab_size
    prov["tokenizer_train_stats"] = tok_stats
    prov["total_prep_sec"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "provenance_v02.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")

    # Quick fertility comparison on held-out test.jsonl vs v01_16k
    v01_tok = BPETokenizer.load(ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json")
    test_rows = [json.loads(line) for line in (out_dir / "test.jsonl").open("r", encoding="utf-8")]
    sample_eval = test_rows[:2000]
    for label, tk in [("v01_16k_existing", v01_tok), ("v02_16k_clean", tok_v02)]:
        tot_tok = sum(len(tk.encode(r["text"], add_bos=False, add_eos=False)) for r in sample_eval)
        tot_w = sum(max(1, len(r["text"].split())) for r in sample_eval)
        tot_b = sum(len(r["text"].encode("utf-8")) for r in sample_eval)
        print(
            f"[Tokenizer Eval on v0.2 test ({len(sample_eval)} chunks)] {label}: "
            f"{tot_tok / tot_w:.3f} tok/word, {tot_b / tot_tok:.3f} B/tok",
            flush=True,
        )

    print(f"\nCompleted v0.2 corpus preparation in {prov['total_prep_sec']}s | total tokens={sum(token_counts.values()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
