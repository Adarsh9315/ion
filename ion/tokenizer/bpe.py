"""Independently implemented Byte-Level BPE tokenizer for ION.

Supports general-purpose natural language, multilingual Unicode text,
mathematics, and programming languages with configurable special tokens
(<|pad|>, <|unk|>, <|bos|>, <|eos|>), encoding/decoding, and JSON persistence.
"""

from __future__ import annotations

import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SpecialTokens:
    """Reserved special token strings."""

    pad: str = "<|pad|>"
    unk: str = "<|unk|>"
    bos: str = "<|bos|>"
    eos: str = "<|eos|>"

    def as_list(self) -> list[str]:
        return [self.pad, self.unk, self.bos, self.eos]


def _pretokenize_text(text: str) -> list[str]:
    """Split text into Unicode-aware chunks suitable for general & code BPE.

    Rules:
    - Preserves newlines as standalone or grouped chunks (`\\r\\n`, `\\n`).
    - Keeps runs of spaces/tabs together so code indentation merges cleanly.
    - Attaches at most one leading space to a following letter word (GPT-style).
    - Splits numbers into groups of up to 3 digits to avoid huge digit tokens.
    - Keeps punctuation/symbol characters separate unless repeated identically.
    """
    if not text:
        return []

    chunks: list[str] = []
    n = len(text)
    i = 0

    def is_letter(ch: str) -> bool:
        return unicodedata.category(ch).startswith("L")

    def is_number(ch: str) -> bool:
        return unicodedata.category(ch).startswith("N")

    while i < n:
        ch = text[i]

        # Newlines
        if ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                chunks.append("\r\n")
                i += 2
            else:
                chunks.append("\r")
                i += 1
            continue
        if ch == "\n":
            j = i + 1
            while j < n and text[j] == "\n":
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Single space followed by letters (standard BPE word prefix)
        if ch == " " and i + 1 < n and is_letter(text[i + 1]):
            j = i + 2
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Other horizontal whitespace runs (preserve code indentation)
        if ch in (" ", "\t") or unicodedata.category(ch).startswith("Z"):
            j = i + 1
            while j < n and (text[j] in (" ", "\t") or unicodedata.category(text[j]).startswith("Z")):
                # If a single space precedes a letter at the end of a multi-space run,
                # leave the last space for the letter word if desired? Better keep indentation intact.
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Letter words
        if is_letter(ch):
            j = i + 1
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Numbers (grouped up to 3 digits)
        if is_number(ch):
            j = i + 1
            while j < n and is_number(text[j]) and (j - i) < 3:
                j += 1
            chunks.append(text[i:j])
            i = j
            continue

        # Punctuation / Symbols: keep single space prefix if followed by non-space? Keep standalone or short run of same char
        j = i + 1
        while j < n and text[j] == ch and (j - i) < 4:
            j += 1
        chunks.append(text[i:j])
        i = j

    return chunks


class BPETokenizer:
    """Byte-Level BPE tokenizer with special tokens and JSON serialization."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        vocab_size: int = 16000,
        special_tokens: SpecialTokens | None = None,
        merges: list[tuple[int, int, int]] | None = None,
    ) -> None:
        if vocab_size < 260:
            raise ValueError(f"vocab_size must be at least 260 (4 special + 256 bytes), got {vocab_size}")
        self.target_vocab_size = int(vocab_size)
        self.special_tokens = special_tokens or SpecialTokens()

        special_list = self.special_tokens.as_list()
        if len(set(special_list)) != len(special_list):
            raise ValueError("Special tokens must be distinct.")

        self.num_special = len(special_list)
        self.byte_offset = self.num_special

        # Map special tokens: IDs 0..3
        self.special_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(special_list)}
        self.id_to_special: dict[int, str] = {idx: tok for idx, tok in enumerate(special_list)}

        # Base byte vocabulary: IDs 4..259
        self.vocab: dict[int, bytes] = {self.byte_offset + b: bytes([b]) for b in range(256)}

        # Merges: list of (left_id, right_id, new_id) in merge priority order
        self.merges: list[tuple[int, int, int]] = []
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        if merges:
            for rank, (left, right, new_id) in enumerate(merges):
                self.merges.append((left, right, new_id))
                self.merge_ranks[(left, right)] = (rank, new_id)
                self.vocab[new_id] = self.vocab[left] + self.vocab[right]

        # Regex matching any special token literally during encoding
        escaped = [re.escape(tok) for tok in special_list]
        self._special_pattern = re.compile("(" + "|".join(escaped) + ")")

        # Cache per pre-token bytes chunk
        self._encode_chunk_cached = lru_cache(maxsize=262144)(self._encode_chunk_uncached)

    @property
    def pad_id(self) -> int:
        return self.special_to_id[self.special_tokens.pad]

    @property
    def unk_id(self) -> int:
        return self.special_to_id[self.special_tokens.unk]

    @property
    def bos_id(self) -> int:
        return self.special_to_id[self.special_tokens.bos]

    @property
    def eos_id(self) -> int:
        return self.special_to_id[self.special_tokens.eos]

    @property
    def vocab_size(self) -> int:
        return self.num_special + len(self.vocab)

    def _clear_cache(self) -> None:
        self._encode_chunk_cached.cache_clear()

    def train(self, texts: Iterable[str], min_frequency: int = 2, verbose: bool = False) -> dict[str, int]:
        """Train BPE merges on an iterable of texts up to `target_vocab_size`."""
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        total_chars = 0

        for text in texts:
            if not text:
                continue
            total_chars += len(text)
            # Strip special token literals if present in raw text before pretokenization
            parts = self._special_pattern.split(text)
            for part in parts:
                if not part or part in self.special_to_id:
                    continue
                for chunk in _pretokenize_text(part):
                    raw = chunk.encode("utf-8")
                    ids = tuple(b + self.byte_offset for b in raw)
                    if len(ids) >= 2:
                        chunk_counts[ids] += 1

        # Reset merges to base byte vocabulary
        self.vocab = {self.byte_offset + b: bytes([b]) for b in range(256)}
        self.merges = []
        self.merge_ranks = {}
        self._clear_cache()

        num_merges_needed = self.target_vocab_size - (self.num_special + 256)
        if num_merges_needed <= 0 or not chunk_counts:
            return {"num_merges": 0, "vocab_size": self.vocab_size, "unique_chunks": len(chunk_counts), "total_chars": total_chars}

        # Indexed data structures for fast incremental BPE merging
        seqs: list[list[int]] = []
        freqs: list[int] = []
        for seq_tuple, freq in chunk_counts.items():
            seqs.append(list(seq_tuple))
            freqs.append(freq)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

        for cid, seq in enumerate(seqs):
            f = freqs[cid]
            for j in range(len(seq) - 1):
                pair = (seq[j], seq[j + 1])
                pair_counts[pair] += f
                pair_to_chunks[pair].add(cid)

        heap: list[tuple[int, tuple[int, int]]] = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency]
        heapq.heapify(heap)

        next_id = self.num_special + 256
        merges_done = 0

        while merges_done < num_merges_needed and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(best_pair, 0)
            if cur_cnt < min_frequency or -neg_cnt != cur_cnt:
                continue

            new_id = next_id
            next_id += 1
            left, right = best_pair

            self.merges.append((left, right, new_id))
            self.merge_ranks[best_pair] = (merges_done, new_id)
            self.vocab[new_id] = self.vocab[left] + self.vocab[right]
            merges_done += 1

            affected = list(pair_to_chunks.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            dirty_pairs: set[tuple[int, int]] = set()

            for cid in affected:
                seq = seqs[cid]
                if len(seq) < 2:
                    continue
                f = freqs[cid]

                # Subtract old pairs from this chunk
                for j in range(len(seq) - 1):
                    p = (seq[j], seq[j + 1])
                    if p != best_pair:
                        pair_counts[p] -= f
                        pair_to_chunks[p].discard(cid)
                        dirty_pairs.add(p)

                # Merge occurrences of best_pair left-to-right
                new_seq: list[int] = []
                j = 0
                L = len(seq)
                while j < L:
                    if j + 1 < L and seq[j] == left and seq[j + 1] == right:
                        new_seq.append(new_id)
                        j += 2
                    else:
                        new_seq.append(seq[j])
                        j += 1
                seqs[cid] = new_seq

                # Add new pairs from updated chunk
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    pair_counts[p] += f
                    pair_to_chunks[p].add(cid)
                    dirty_pairs.add(p)

            for p in dirty_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, p))
                elif cnt <= 0:
                    pair_counts.pop(p, None)
                    pair_to_chunks.pop(p, None)

            if verbose and merges_done % 1000 == 0:
                print(f"[BPE] merges={merges_done}/{num_merges_needed} vocab_size={self.vocab_size}")

        return {
            "num_merges": merges_done,
            "vocab_size": self.vocab_size,
            "unique_chunks": len(chunk_counts),
            "total_chars": total_chars,
        }

    def _encode_chunk_uncached(self, raw_bytes: bytes) -> tuple[int, ...]:
        ids = [b + self.byte_offset for b in raw_bytes]
        if len(ids) < 2 or not self.merge_ranks:
            return tuple(ids)

        while len(ids) >= 2:
            best_rank: int | None = None
            best_new_id = -1
            best_pair: tuple[int, int] | None = None
            for j in range(len(ids) - 1):
                pair = (ids[j], ids[j + 1])
                entry = self.merge_ranks.get(pair)
                if entry is not None:
                    rank, new_id = entry
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_new_id = new_id
                        best_pair = pair
            if best_pair is None:
                break

            left, right = best_pair
            new_ids: list[int] = []
            j = 0
            L = len(ids)
            while j < L:
                if j + 1 < L and ids[j] == left and ids[j + 1] == right:
                    new_ids.append(best_new_id)
                    j += 2
                else:
                    new_ids.append(ids[j])
                    j += 1
            ids = new_ids

        return tuple(ids)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[int]:
        """Encode a string into token IDs."""
        out: list[int] = []
        if add_bos:
            out.append(self.bos_id)

        if not text:
            if add_eos:
                out.append(self.eos_id)
            return out

        parts = self._special_pattern.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_to_id:
                out.append(self.special_to_id[part])
                continue
            for chunk in _pretokenize_text(part):
                out.extend(self._encode_chunk_cached(chunk.encode("utf-8")))

        if add_eos:
            out.append(self.eos_id)
        return out

    def encode_batch(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        padding: bool = False,
        max_length: int | None = None,
    ) -> list[list[int]]:
        """Encode a batch of strings with optional truncation and right-padding."""
        encoded = [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]
        if max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]
        if padding and encoded:
            target_len = max_length if max_length is not None else max(len(s) for s in encoded)
            encoded = [s + [self.pad_id] * max(0, target_len - len(s)) for s in encoded]
        return encoded

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a UTF-8 string."""
        byte_buf = bytearray()
        pieces: list[str] = []

        def flush_bytes() -> None:
            if byte_buf:
                pieces.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special_tokens:
                    flush_bytes()
                    pieces.append(self.id_to_special[tid])
            elif tid in self.vocab:
                byte_buf.extend(self.vocab[tid])
            else:
                # Unknown token ID fallback
                if not skip_special_tokens:
                    flush_bytes()
                    pieces.append(self.special_tokens.unk)

        flush_bytes()
        return "".join(pieces)

    def save(self, path: str | Path) -> Path:
        """Save tokenizer configuration and merges to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "target_vocab_size": self.target_vocab_size,
            "actual_vocab_size": self.vocab_size,
            "special_tokens": asdict(self.special_tokens),
            "merges": self.merges,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load tokenizer configuration and merges from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        st = SpecialTokens(**data["special_tokens"])
        merges = [tuple(m) for m in data["merges"]]
        return cls(
            vocab_size=data["target_vocab_size"],
            special_tokens=st,
            merges=merges,  # type: ignore[arg-type]
        )
