"""Phase 7: Prepare a small, properly licensed real-world general-purpose corpus.

Collects real public texts with explicit provenance & licensing across:
- General educational text & general knowledge (Wikipedia CC-BY-SA-4.0 & Gutenberg Public Domain)
- Science & mathematics (Wikipedia STEM articles CC-BY-SA-4.0)
- Programming & technical documentation (Python stdlib modules & docstrings PSF-2.0)
- Reasoning examples (structured math/logic educational texts)
- Multilingual text (Wikipedia articles in ES, FR, DE, JA CC-BY-SA-4.0)

Cleans, deduplicates, trains the 16k BPE tokenizer, and writes train.bin / val.bin + provenance.json.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data import DocumentRecord, prepare_memmap_dataset
from ion.model import IONConfig
from ion.tokenizer import BPETokenizer, SpecialTokens


WIKI_TOPICS: list[tuple[str, str, str]] = [
    # (lang, domain, title)
    ("en", "science", "Physics"),
    ("en", "science", "Thermodynamics"),
    ("en", "science", "Quantum mechanics"),
    ("en", "science", "Chemistry"),
    ("en", "science", "Molecular biology"),
    ("en", "math", "Mathematics"),
    ("en", "math", "Calculus"),
    ("en", "math", "Linear algebra"),
    ("en", "math", "Probability theory"),
    ("en", "reasoning", "Logic"),
    ("en", "reasoning", "Deductive reasoning"),
    ("en", "reasoning", "Scientific method"),
    ("en", "reasoning", "Algorithm"),
    ("en", "general", "History of science"),
    ("en", "general", "Earth"),
    ("en", "general", "Human brain"),
    ("en", "general", "Economics"),
    ("en", "general", "Philosophy"),
    ("en", "programming", "Computer science"),
    ("en", "programming", "Compiler"),
    ("en", "programming", "Operating system"),
    ("en", "programming", "Transformer (deep learning architecture)"),
    ("es", "multilingual", "Ciencia"),
    ("es", "multilingual", "Matemáticas"),
    ("fr", "multilingual", "Physique"),
    ("fr", "multilingual", "Informatique"),
    ("de", "multilingual", "Mathematik"),
    ("ja", "multilingual", "人工知能"),
]


def fetch_wikipedia_extract(lang: str, title: str, cache_dir: Path) -> str | None:
    """Fetch plain-text extract of a Wikipedia article via MediaWiki API (CC-BY-SA-4.0) with local cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = urllib.parse.quote(f"{lang}__{title}", safe="") + ".txt"
    cache_file = cache_dir / safe_name
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "titles": title,
            "format": "json",
            "redirects": "1",
        }
    )
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ION-Research-Bot/0.1 (Forion AI; educational-pretraining)"},
    )
    for attempt in range(3):
        try:
            time.sleep(0.8)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                extract = page.get("extract", "")
                if extract and len(extract) > 200:
                    cache_file.write_text(extract, encoding="utf-8")
                    return extract
            return None
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait_s = 3.0 * (attempt + 1)
                print(f"[RATE_LIMIT] {lang}:{title} (429), backing off {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            print(f"[WARN] Failed fetching {lang}:{title}: {exc}")
            return None
        except Exception as exc:
            print(f"[WARN] Failed fetching {lang}:{title}: {exc}")
            return None
    print(f"[WARN] Exhausted retries for {lang}:{title}")
    return None


def collect_python_stdlib_docs(max_files: int = 35, max_chars_per_file: int = 25000) -> list[DocumentRecord]:
    """Collect real programming & technical documentation from local Python stdlib (PSF-2.0)."""
    stdlib_dir = Path(sys.base_prefix) / "Lib"
    records: list[DocumentRecord] = []
    if not stdlib_dir.exists():
        return records

    candidate_names = [
        "json/__init__.py",
        "pathlib/__init__.py",
        "collections/__init__.py",
        "itertools.py",
        "functools.py",
        "dataclasses.py",
        "argparse.py",
        "csv.py",
        "hashlib.py",
        "heapq.py",
        "bisect.py",
        "math.py",
        "statistics.py",
        "random.py",
        "re/__init__.py",
        "typing.py",
        "unittest/case.py",
        "asyncio/tasks.py",
        "concurrent/futures/thread.py",
        "urllib/parse.py",
        "http/client.py",
        "logging/__init__.py",
        "subprocess.py",
        "tempfile.py",
        "shutil.py",
        "datetime.py",
        "decimal.py",
        "fractions.py",
        "difflib.py",
        "textwrap.py",
        "contextlib.py",
        "enum.py",
        "inspect.py",
        "ast.py",
        "tokenize.py",
    ]
    for rel in candidate_names[:max_files]:
        fp = stdlib_dir / rel
        if fp.exists() and fp.is_file():
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
                if len(text) > 300:
                    records.append(
                        DocumentRecord(
                            text=text,
                            source=f"python-stdlib:{rel}",
                            license="PSF-2.0",
                            domain="programming",
                        )
                    )
            except Exception:
                continue
    return records


def main() -> int:
    model_cfg = IONConfig.from_yaml(ROOT / "configs" / "ion_30m.yaml")
    records: list[DocumentRecord] = []

    cache_dir = ROOT / "datasets" / "raw" / "wiki_cache"
    print("=== Collecting Real Permissively Licensed Corpus ===")
    for lang, domain, title in WIKI_TOPICS:
        text = fetch_wikipedia_extract(lang, title, cache_dir=cache_dir)
        if text:
            # Split long articles into ~2000-char paragraphs so train/val split mixes topics cleanly
            chunks = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 120]
            for chunk in chunks:
                records.append(
                    DocumentRecord(
                        text=chunk,
                        source=f"wikipedia:{lang}:{title}",
                        license="CC-BY-SA-4.0",
                        domain=domain,
                    )
                )
            print(f"Fetched {lang}:{title} -> {len(chunks)} passages")

    stdlib_records = collect_python_stdlib_docs()
    print(f"Collected {len(stdlib_records)} Python stdlib modules (PSF-2.0)")
    for rec in stdlib_records:
        # Split code files into ~2500 char blocks on blank lines to fit context nicely
        lines = rec.text.splitlines()
        buf: list[str] = []
        cur_len = 0
        for line in lines:
            buf.append(line)
            cur_len += len(line) + 1
            if cur_len >= 2200 and line.strip() == "":
                records.append(
                    DocumentRecord(
                        text="\n".join(buf),
                        source=rec.source,
                        license=rec.license,
                        domain="programming",
                    )
                )
                buf = []
                cur_len = 0
        if buf and cur_len >= 200:
            records.append(
                DocumentRecord(
                    text="\n".join(buf),
                    source=rec.source,
                    license=rec.license,
                    domain="programming",
                )
            )

    print(f"Total collected raw records: {len(records)}")
    if len(records) < 20:
        print("ERROR: Insufficient real corpus records collected.")
        return 1

    # Save raw corpus snapshot with provenance
    raw_path = ROOT / "datasets" / "raw" / "ion_base_v01_corpus.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(
                json.dumps(
                    {"text": r.text, "source": r.source, "license": r.license, "domain": r.domain},
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Train 16,000-vocab BPE tokenizer on the real corpus
    tok_path = ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json"
    tokenizer = BPETokenizer(vocab_size=model_cfg.vocab_size, special_tokens=SpecialTokens())
    print(f"Training BPE tokenizer (target vocab={model_cfg.vocab_size})...")
    tok_stats = tokenizer.train([r.text for r in records], min_frequency=2, verbose=True)
    tokenizer.save(tok_path)
    print(f"Tokenizer saved to {tok_path}: {tok_stats}")

    out_dir = ROOT / "datasets" / "processed" / "ion_base_v01"
    meta = prepare_memmap_dataset(records, tokenizer, out_dir, val_ratio=0.1, seed=42)
    print(f"Processed corpus saved to {out_dir}")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
