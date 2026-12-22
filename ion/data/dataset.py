"""Dataset loading, cleaning, deduplication, provenance tracking, and memmap streaming."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

from ion.tokenizer.bpe import BPETokenizer


@dataclass
class DocumentRecord:
    """A single document with provenance and licensing metadata."""

    text: str
    source: str
    license: str
    domain: str = "general"


def clean_text(text: str) -> str:
    """Normalize line endings and strip non-printable control characters while preserving code formatting."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove control characters except newline and tab
    cleaned_chars = [
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    ]
    cleaned = "".join(cleaned_chars)
    # Collapse 4+ consecutive newlines to 2 newlines
    cleaned = re.sub(r"\n{4,}", "\n\n", cleaned)
    return cleaned.strip()


def deduplicate_records(records: Iterable[DocumentRecord]) -> tuple[list[DocumentRecord], int]:
    """Exact-hash deduplication over cleaned document text."""
    seen_hashes: set[str] = set()
    unique: list[DocumentRecord] = []
    removed = 0

    for rec in records:
        cleaned = clean_text(rec.text)
        if not cleaned:
            removed += 1
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            removed += 1
            continue
        seen_hashes.add(digest)
        unique.append(
            DocumentRecord(
                text=cleaned,
                source=rec.source,
                license=rec.license,
                domain=rec.domain,
            )
        )
    return unique, removed


def prepare_memmap_dataset(
    records: Iterable[DocumentRecord],
    tokenizer: BPETokenizer,
    output_dir: str | Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    min_val_docs: int = 1,
) -> dict[str, Any]:
    """Clean, deduplicate, split, tokenize, and write train.bin / val.bin memmap files + provenance.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    unique_docs, removed_count = deduplicate_records(records)
    if len(unique_docs) < 2:
        raise ValueError(f"Need at least 2 unique non-empty documents to split train/val, got {len(unique_docs)}")

    rng = random.Random(seed)
    indices = list(range(len(unique_docs)))
    rng.shuffle(indices)

    val_count = max(min_val_docs, int(round(len(unique_docs) * val_ratio)))
    val_count = min(val_count, len(unique_docs) - 1)
    val_idx_set = set(indices[:val_count])

    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    dtype_name = "uint16" if dtype == np.uint16 else "uint32"

    train_bin = out_path / "train.bin"
    val_bin = out_path / "val.bin"

    train_tokens = 0
    val_tokens = 0
    domain_counts: dict[str, int] = {}
    sources: dict[str, dict[str, Any]] = {}

    with train_bin.open("wb") as f_train, val_bin.open("wb") as f_val:
        for i, doc in enumerate(unique_docs):
            domain_counts[doc.domain] = domain_counts.get(doc.domain, 0) + 1
            if doc.source not in sources:
                sources[doc.source] = {"license": doc.license, "documents": 0}
            sources[doc.source]["documents"] += 1

            ids = tokenizer.encode(doc.text, add_bos=True, add_eos=True)
            arr = np.asarray(ids, dtype=dtype)
            if i in val_idx_set:
                f_val.write(arr.tobytes())
                val_tokens += len(ids)
            else:
                f_train.write(arr.tobytes())
                train_tokens += len(ids)

    metadata = {
        "total_unique_documents": len(unique_docs),
        "duplicates_or_empty_removed": removed_count,
        "train_documents": len(unique_docs) - val_count,
        "val_documents": val_count,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "dtype": dtype_name,
        "vocab_size": tokenizer.vocab_size,
        "seed": seed,
        "domains": domain_counts,
        "sources": sources,
    }
    (out_path / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class MemmapTokenDataset:
    """Memory-mapped token stream supporting low-RAM random sequence batch sampling."""

    def __init__(self, data_dir: str | Path, seq_length: int, seed: int = 42) -> None:
        self.data_dir = Path(data_dir)
        self.seq_length = int(seq_length)
        prov_path = self.data_dir / "provenance.json"
        if not prov_path.exists():
            prov_path = self.data_dir / "provenance_v02.json"
        self.meta = json.loads(prov_path.read_text(encoding="utf-8"))
        self.dtype = np.dtype(self.meta["dtype"])

        self.train_data = np.memmap(self.data_dir / "train.bin", dtype=self.dtype, mode="r")
        self.val_data = np.memmap(self.data_dir / "val.bin", dtype=self.dtype, mode="r")

        if len(self.train_data) <= self.seq_length + 1:
            raise ValueError(
                f"train.bin has {len(self.train_data)} tokens, need > seq_length+1 ({self.seq_length + 1})"
            )
        if len(self.val_data) <= self.seq_length + 1:
            raise ValueError(
                f"val.bin has {len(self.val_data)} tokens, need > seq_length+1 ({self.seq_length + 1})"
            )
        self.rng = np.random.default_rng(seed)

    def get_batch(self, split: str, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        max_start = len(data) - self.seq_length - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([data[s : s + self.seq_length] for s in starts]).astype(np.int64)
        y_np = np.stack([data[s + 1 : s + 1 + self.seq_length] for s in starts]).astype(np.int64)
        return torch.from_numpy(x_np), torch.from_numpy(y_np)


def build_synthetic_records(num_repeats: int = 80) -> list[DocumentRecord]:
    """Generate structured synthetic multi-domain documents for Phase 5 pipeline validation."""
    templates = [
        (
            "science",
            "Physics note {k}: Kinetic energy equals 0.5 * m * v^2. "
            "When mass is {m} kg and velocity is {v} m/s, energy is {ke} joules.\n"
            "Summary: conservation of energy applies in isolated systems.",
        ),
        (
            "math",
            "Arithmetic trace {k}: Let a = {a}, b = {b}. "
            "Step 1: a + b = {s}. Step 2: a * b = {p}. Therefore sum={s} and product={p}.",
        ),
        (
            "code",
            "def compute_square_{k}(n: int) -> int:\n"
            "    \"\"\"Return n squared plus {a}.\"\"\"\n"
            "    result = n * n + {a}\n"
            "    return result\n",
        ),
        (
            "general",
            "Encyclopedia entry {k}: Water boils at 100 degrees Celsius at standard atmospheric pressure. "
            "In mountain regions with lower pressure, the boiling point decreases.",
        ),
        (
            "multilingual",
            "Multilingual sample {k}: English hello world. Español: hola mundo. "
            "Français: bonjour le monde. 日本語: こんにちは世界. Math symbol: ∀x ∈ ℝ, x² ≥ 0.",
        ),
    ]

    records: list[DocumentRecord] = []
    for i in range(num_repeats):
        a = (i % 17) + 2
        b = (i % 13) + 3
        m = (i % 9) + 1
        v = (i % 7) + 2
        for domain, tmpl in templates:
            text = tmpl.format(k=i, a=a, b=b, s=a + b, p=a * b, m=m, v=v, ke=0.5 * m * v * v)
            records.append(
                DocumentRecord(
                    text=text,
                    source="ion-synthetic-generator",
                    license="CC0-1.0 (synthetic)",
                    domain=domain,
                )
            )
    return records
