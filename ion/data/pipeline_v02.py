"""ION Base v0.2 Data Pipeline: source-isolated splitting, license enforcement,
quality filtering, exact & MinHash near-duplicate removal, language ID,
domain-balanced sampling, and 3-way train/val/test memmap export.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ion.data.dataset import clean_text
from ion.tokenizer.bpe import BPETokenizer


ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC0-1.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Apache-2.0",
        "PSF-2.0",
        "ODC-BY",
        "Public Domain",
    }
)


@dataclass
class RawSourceDocument:
    """An unchunked source-level document with explicit provenance and license."""

    doc_id: str
    source_group: str
    text: str
    source: str
    license: str
    domain: str = "general"


@dataclass
class CleanChunk:
    """A cleaned, language-tagged chunk belonging to a single source_group."""

    doc_id: str
    source_group: str
    text: str
    source: str
    license: str
    domain: str
    language: str
    sha256: str


def verify_license(license_str: str) -> bool:
    """Return True iff the license matches our permissive allowlist."""
    return license_str.strip() in ALLOWED_LICENSES


def identify_language(text: str, domain: str = "general") -> str:
    """Deterministic script + stopword language/modality classifier."""
    if not text:
        return "unknown"

    if domain == "programming" or (
        re.search(r"^\s*(def |class |import |from .+ import )", text, flags=re.MULTILINE)
        and text.count("\n") >= 2
    ):
        return "code"

    sample = text[:2000]
    counts = Counter()
    for ch in sample:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF or 0x4E00 <= cp <= 0x9FFF:
            counts["ja_cjk"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["hi"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["ar"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["ru"] += 1
        elif ch.isalpha():
            counts["latin"] += 1

    total_alpha = sum(counts.values())
    if total_alpha == 0:
        return "unknown"
    if counts["ja_cjk"] / total_alpha > 0.15:
        return "ja"
    if counts["hi"] / total_alpha > 0.25:
        return "hi"
    if counts["ar"] / total_alpha > 0.25:
        return "ar"
    if counts["ru"] / total_alpha > 0.25:
        return "ru"

    words = set(re.findall(r"[a-zA-ZÀ-ÿ']+", sample.lower()))
    fr_hits = len(words & {"le", "la", "les", "des", "est", "une", "dans", "pour", "avec", "sur"})
    de_hits = len(words & {"der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "nicht"})
    es_hits = len(words & {"el", "la", "los", "las", "de", "que", "es", "una", "para", "con"})
    en_hits = len(words & {"the", "and", "is", "of", "to", "in", "that", "for", "with", "as"})

    scores = {"en": en_hits, "fr": fr_hits, "de": de_hits, "es": es_hits}
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score == 0:
        return "en" if counts["latin"] > 0 else "unknown"
    return best_lang


def passes_quality_filter(text: str, domain: str = "general") -> tuple[bool, str]:
    """Check length, character quality, and line-level repetition spam."""
    min_len = 80 if domain == "programming" else 120
    if len(text) < min_len:
        return False, "too_short"

    # Check alphanumeric + whitespace ratio
    good_chars = sum(1 for ch in text if ch.isalnum() or ch.isspace() or ch in ".,;:!?()-_'\"[]{}+=*/<>")
    if good_chars / len(text) < 0.70:
        return False, "low_text_ratio"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.55:
            return False, "repetitive_lines"

    words = text.split()
    if domain != "programming" and len(words) < 18:
        return False, "too_few_words"

    return True, "ok"


def _word_5grams(text: str) -> set[bytes]:
    words = text.lower().split()
    if len(words) < 5:
        return {text.lower().encode("utf-8")}
    return {" ".join(words[i : i + 5]).encode("utf-8") for i in range(len(words) - 4)}


_MINHASH_A = np.array(
    [6364136223846793005 + 2 * i for i in range(32)], dtype=np.uint64
)[:, None]
_MINHASH_B = np.array(
    [1442695040888963407 + 4 * i for i in range(32)], dtype=np.uint64
)[:, None]


def _minhash_signature(shingles: set[bytes], num_hashes: int = 32) -> tuple[int, ...]:
    """Compute a fast vectorized 32-hash MinHash signature via universal hashing."""
    if not shingles:
        return (0,) * num_hashes
    base_hashes = np.fromiter(
        (int.from_bytes(hashlib.blake2b(sh, digest_size=8).digest(), "little") for sh in shingles),
        dtype=np.uint64,
        count=len(shingles),
    )[None, :]
    # uint64 arithmetic wraps modulo 2^64 naturally in NumPy
    sigs = (_MINHASH_A[:num_hashes] * base_hashes + _MINHASH_B[:num_hashes]).min(axis=1)
    return tuple(int(x) for x in sigs.tolist())


def deduplicate_near_duplicates(
    chunks: list[CleanChunk],
    jaccard_threshold: float = 0.70,
) -> tuple[list[CleanChunk], dict[str, int]]:
    """Remove exact SHA-256 duplicates and banded MinHash near-duplicates."""
    seen_sha: set[str] = set()
    bands: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    kept: list[CleanChunk] = []
    kept_shingles: list[set[bytes]] = []

    exact_removed = 0
    near_removed = 0
    band_size = 2  # 32 / 2 = 16 bands

    for ch in chunks:
        if ch.sha256 in seen_sha:
            exact_removed += 1
            continue

        shingles = _word_5grams(ch.text)
        sig = _minhash_signature(shingles, num_hashes=32)

        candidate_idxs: set[int] = set()
        chunk_bands = [(b, sig[b * band_size : (b + 1) * band_size]) for b in range(16)]
        for band_key in chunk_bands:
            for existing_idx in bands.get(band_key, ()):
                candidate_idxs.add(existing_idx)

        is_near_dup = False
        for idx in candidate_idxs:
            other = kept_shingles[idx]
            union_len = len(shingles | other)
            if union_len > 0 and (len(shingles & other) / union_len) >= jaccard_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            near_removed += 1
            continue

        new_idx = len(kept)
        seen_sha.add(ch.sha256)
        kept.append(ch)
        kept_shingles.append(shingles)
        for band_key in chunk_bands:
            bands[band_key].append(new_idx)

    return kept, {"exact_duplicates_removed": exact_removed, "near_duplicates_removed": near_removed}


def chunk_document(text: str, max_chars: int = 2000, min_chars: int = 120) -> list[str]:
    """Chunk an already-split document along paragraph/blank-line boundaries."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for p in paras:
        if cur_len > 0 and cur_len + len(p) + 2 > max_chars:
            joined = "\n\n".join(buf)
            if len(joined) >= min_chars:
                chunks.append(joined)
            buf = []
            cur_len = 0
        buf.append(p)
        cur_len += len(p) + 2

    if buf:
        joined = "\n\n".join(buf)
        if len(joined) >= min_chars:
            chunks.append(joined)
    return chunks


def split_sources_three_way(
    docs: list[RawSourceDocument],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[RawSourceDocument]]:
    """Split RawSourceDocuments at the source_group level BEFORE chunking.

    Stratifies across domains so every split receives balanced coverage while
    guaranteeing zero shared `source_group`s between train, val, and test.
    """
    by_group: dict[str, list[RawSourceDocument]] = defaultdict(list)
    for d in docs:
        if not verify_license(d.license):
            raise ValueError(f"Disallowed license {d.license!r} on source {d.source}")
        by_group[d.source_group].append(d)

    # Group source_groups by primary domain for stratified assignment
    domain_groups: dict[str, list[str]] = defaultdict(list)
    for sg, sdocs in sorted(by_group.items()):
        dom = Counter(d.domain for d in sdocs).most_common(1)[0][0]
        domain_groups[dom].append(sg)

    rng = random.Random(seed)
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for dom, sgs in sorted(domain_groups.items()):
        shuffled = list(sgs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n >= 3:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            while n_val + n_test >= n:
                if n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    n_test = 0
                    break
        elif n == 2:
            n_val, n_test = 1, 0
        else:
            n_val, n_test = 0, 0

        split_groups["val"].update(shuffled[:n_val])
        split_groups["test"].update(shuffled[n_val : n_val + n_test])
        split_groups["train"].update(shuffled[n_val + n_test :])

    assert not (split_groups["train"] & split_groups["val"])
    assert not (split_groups["train"] & split_groups["test"])
    assert not (split_groups["val"] & split_groups["test"])

    return {
        split_name: [d for d in docs if d.source_group in sg_set]
        for split_name, sg_set in split_groups.items()
    }


def domain_balance_chunks(
    chunks: list[CleanChunk],
    target_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> list[CleanChunk]:
    """Rebalance training chunks across domains (never applied to val/test)."""
    if not chunks or not target_weights:
        return chunks

    by_dom: dict[str, list[CleanChunk]] = defaultdict(list)
    for c in chunks:
        by_dom[c.domain].append(c)

    rng = random.Random(seed)
    total = len(chunks)
    weight_sum = sum(target_weights.get(d, 0.0) for d in by_dom)
    if weight_sum <= 0:
        return chunks

    balanced: list[CleanChunk] = []
    for dom, items in sorted(by_dom.items()):
        w = target_weights.get(dom, 0.0)
        if w <= 0:
            continue
        target_n = max(1, int(round(total * (w / weight_sum))))
        if target_n <= len(items):
            sampled = rng.sample(items, target_n)
        else:
            q, r = divmod(target_n, len(items))
            sampled = items * q + rng.sample(items, r)
        balanced.extend(sampled)

    rng.shuffle(balanced)
    return balanced


def run_v02_pipeline(
    raw_docs: list[RawSourceDocument],
    tokenizer: BPETokenizer | None,
    output_dir: str | Path,
    val_ratio: float = 0.08,
    test_ratio: float = 0.08,
    domain_weights: dict[str, float] | None = None,
    max_chars_per_chunk: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the complete v0.2 source-isolated data pipeline and write artifacts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. License verification & source-level 3-way split BEFORE chunking
    valid_license_docs: list[RawSourceDocument] = []
    rejected_license = 0
    for d in raw_docs:
        if verify_license(d.license):
            valid_license_docs.append(d)
        else:
            rejected_license += 1

    split_raw = split_sources_three_way(
        valid_license_docs,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    # 2. Clean, chunk, quality-filter, and language-ID per split
    split_chunks_raw: dict[str, list[CleanChunk]] = {"train": [], "val": [], "test": []}
    filter_rejections: Counter[str] = Counter()

    for split_name, docs in split_raw.items():
        for doc in docs:
            cleaned = clean_text(doc.text)
            if not cleaned:
                filter_rejections["empty_doc"] += 1
                continue
            min_ch = 80 if doc.domain == "programming" else 120
            for idx, piece in enumerate(chunk_document(cleaned, max_chars=max_chars_per_chunk, min_chars=min_ch)):
                ok, reason = passes_quality_filter(piece, domain=doc.domain)
                if not ok:
                    filter_rejections[reason] += 1
                    continue
                lang = identify_language(piece, domain=doc.domain)
                sha = hashlib.sha256(piece.encode("utf-8")).hexdigest()
                split_chunks_raw[split_name].append(
                    CleanChunk(
                        doc_id=f"{doc.doc_id}#c{idx}",
                        source_group=doc.source_group,
                        text=piece,
                        source=doc.source,
                        license=doc.license,
                        domain=doc.domain,
                        language=lang,
                        sha256=sha,
                    )
                )

    # 3. Exact + near-duplicate removal globally (first train, then val, then test so zero cross-split dupes survive)
    all_ordered = split_chunks_raw["train"] + split_chunks_raw["val"] + split_chunks_raw["test"]
    split_tags = (
        ["train"] * len(split_chunks_raw["train"])
        + ["val"] * len(split_chunks_raw["val"])
        + ["test"] * len(split_chunks_raw["test"])
    )
    # Tag source_group boundaries by attaching index and filtering globally
    seen_sha: set[str] = set()
    bands: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    kept_shingles: list[set[bytes]] = []
    dedup_counts = {"exact_duplicates_removed": 0, "near_duplicates_removed": 0}
    split_chunks: dict[str, list[CleanChunk]] = {"train": [], "val": [], "test": []}

    for ch, sname in zip(all_ordered, split_tags):
        if ch.sha256 in seen_sha:
            dedup_counts["exact_duplicates_removed"] += 1
            continue
        shingles = _word_5grams(ch.text)
        sig = _minhash_signature(shingles, num_hashes=32)
        chunk_bands = [(b, sig[b * 2 : (b + 1) * 2]) for b in range(16)]
        cands = {idx for bk in chunk_bands for idx in bands.get(bk, ())}
        if any(
            len(shingles | kept_shingles[idx]) > 0
            and len(shingles & kept_shingles[idx]) / len(shingles | kept_shingles[idx]) >= 0.70
            for idx in cands
        ):
            dedup_counts["near_duplicates_removed"] += 1
            continue

        new_idx = len(kept_shingles)
        seen_sha.add(ch.sha256)
        kept_shingles.append(shingles)
        for bk in chunk_bands:
            bands[bk].append(new_idx)
        split_chunks[sname].append(ch)

    # 4. Domain-balanced sampling on train ONLY
    train_before_balance = len(split_chunks["train"])
    split_chunks["train"] = domain_balance_chunks(split_chunks["train"], target_weights=domain_weights, seed=seed)

    # Verify zero source_group overlap across splits
    sg_train = {c.source_group for c in split_chunks["train"]}
    sg_val = {c.source_group for c in split_chunks["val"]}
    sg_test = {c.source_group for c in split_chunks["test"]}
    assert not (sg_train & sg_val)
    assert not (sg_train & sg_test)
    assert not (sg_val & sg_test)

    # Save cleaned JSONL splits for inspection / tokenizer evaluation
    for sname, items in split_chunks.items():
        with (out_path / f"{sname}.jsonl").open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    # 5. Optional tokenization to memmap .bin files
    token_counts: dict[str, int] = {}
    dtype_name = None
    if tokenizer is not None:
        dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
        dtype_name = "uint16" if dtype == np.uint16 else "uint32"
        for sname, items in split_chunks.items():
            toks = 0
            with (out_path / f"{sname}.bin").open("wb") as fb:
                for item in items:
                    ids = tokenizer.encode(item.text, add_bos=True, add_eos=True)
                    fb.write(np.asarray(ids, dtype=dtype).tobytes())
                    toks += len(ids)
            token_counts[sname] = toks

    # Build provenance report
    domain_dist = {s: dict(Counter(c.domain for c in items)) for s, items in split_chunks.items()}
    lang_dist = {s: dict(Counter(c.language for c in items)) for s, items in split_chunks.items()}
    license_dist = dict(Counter(c.license for items in split_chunks.values() for c in items))

    provenance = {
        "pipeline_version": "v0.2",
        "seed": seed,
        "raw_documents_input": len(raw_docs),
        "rejected_disallowed_license": rejected_license,
        "quality_filter_rejections": dict(filter_rejections),
        "deduplication": dedup_counts,
        "train_chunks_before_balance": train_before_balance,
        "split_chunk_counts": {s: len(items) for s, items in split_chunks.items()},
        "split_source_group_counts": {"train": len(sg_train), "val": len(sg_val), "test": len(sg_test)},
        "source_group_overlap_train_val": len(sg_train & sg_val),
        "source_group_overlap_train_test": len(sg_train & sg_test),
        "source_group_overlap_val_test": len(sg_val & sg_test),
        "token_counts": token_counts,
        "dtype": dtype_name,
        "vocab_size": tokenizer.vocab_size if tokenizer else None,
        "domains_by_split": domain_dist,
        "languages_by_split": lang_dist,
        "licenses": license_dist,
    }
    (out_path / "provenance_v02.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return provenance
