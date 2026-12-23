# Dataset Card — ION v0.3 Programming-Focused Corpus (`DATASET_V03_CARD.md`)

Pipeline implementation: [corpus_v03.py](file:///D:/code/llms/ion/ion/data/corpus_v03.py), [prepare_v03_corpus.py](file:///D:/code/llms/ion/scripts/prepare_v03_corpus.py)  
Unit tests: [test_corpus_v03.py](file:///D:/code/llms/ion/tests/test_corpus_v03.py)

---

## 1. Design Goals & License Audit (Rule 5)
All candidate sources were audited via Hugging Face Hub API ([check_v03_sources.py](file:///D:/code/llms/ion/scripts/check_v03_sources.py)) prior to pipeline inclusion:
- **Rejected**: `nickrosh/Evol-Instruct-Code-80k-v1` (`cc-by-nc-sa-4.0` non-commercial restriction) and gated repositories (`bigcode/the-stack-smol`, `bigcode/the-stack-dedup`).
- **Approved Permissive Sources (`~45%` Programming / Algorithmic / Repair + `55%` General / STEM / Multilingual at `100M` scale)**:

| Source | License | Domain / Coverage | 100M Budget (Raw MB) |
|---|---|---|---:|
| `Nan-Do/code-search-net-python` | `Apache-2.0` | Python functions + docstrings (`repo`-isolated) | `75 MB` |
| `m-a-p/CodeFeedback-Filtered-Instruction` | `Apache-2.0` | Multi-step debugging, code repair, Python/C/C++ Q&A | `70 MB` |
| `BEE-spoke-data/the-stack-smol-xs-all` | `ODC-BY` | Permissive C, C++, Rust, Python source files | `40 MB` |
| Curated stateful & transformation suite (`corpus_v03.py`) | `MIT` | Stacks, ring queues, linked lists, BSTs, Dijkstra, hash maps, repair (Py/C/C++/Rust) | Built-in |
| `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `ODC-BY` | General educational text | `80 MB` |
| `open-web-math/open-web-math` | `ODC-BY` | Mathematics & formal derivations | `45 MB` |
| `wikimedia/wikipedia` (`20231101.en`) | `CC-BY-SA-4.0` | Science & technical knowledge | `40 MB` |
| `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `ODC-BY` | Textbooks & step-by-step reasoning | `35 MB` |
| `wikimedia/wikipedia` (`fr, de, es, ja`) | `CC-BY-SA-4.0` | Multilingual text (`6–7 MB`/language) | `27 MB` |
| **Total (`100M` target)** | **Permissive** | **`~412 MB` raw → `~100M` `uint16` tokens (`~191 MB` `.bin`)** | **`~412 MB`** |

---

## 2. Isolation, Deduplication & Quality Controls
1. **Hidden Eval Sanitization (`sanitize_against_eval_tasks`)**: Strips any document containing a `hidden_eval` prompt, reference solution, or even homonym `def <entry_point>(` before splitting.
2. **Source-Level 3-Way Split Before Chunking**: Separates `source_group`s across `train` (`94%`), `val` (`3%`), and `test` (`3%`) prior to paragraph/block chunking.
3. **Deduplication & Filtering**: SHA-256 exact + 32-hash banded MinHash near-duplicate removal, license allowlist verification, quality filtering, language ID (`python`, `c`, `cpp`, `rust`, `en`, `fr`, `de`, `es`, `ja`), and automated `quality_report_v03.json`.

---

## 3. Executed `100M` Corpus (`ion_v03_100m`, `109.00M` Total Tokens)
Prepared via [prepare_v03_corpus.py](file:///D:/code/llms/ion/scripts/prepare_v03_corpus.py) (`--target-millions 100`) and logged in [provenance_v02.json](file:///D:/code/llms/ion/datasets/processed/ion_v03_100m/provenance_v02.json) and [quality_report_v03.json](file:///D:/code/llms/ion/datasets/processed/ion_v03_100m/quality_report_v03.json):

| Metric | Train | Val | Test |
|---|---:|---:|---:|
| Unique `source_group`s | 43,583 | 1,390 | 1,393 |
| Cross-split `source_group` overlap | `0` (`train∩val`) | `0` (`train∩test`) | `0` (`val∩test`) |
| Clean chunks | 213,839 | 7,346 | 6,620 |
| `uint16` tokens | **`102,454,605`** | **`3,540,713`** | **`3,005,970`** |
| Char length (min / median / max) | `80 / 1,558 / 40,000` | `88 / 1,633 / 40,000` | `112 / 1,523 / 40,000` |

- **Sanitization & Filtering**: `123,638` raw docs → `30` homonym `def <entry_point>(` snippets stripped (`0` prompt/solution matches) → `123,608` kept; `0` disallowed licenses (`Apache-2.0`: `118,402`, `ODC-BY`: `69,861`, `CC-BY-SA-4.0`: `39,531`, `MIT`: `11`); `1,615` low-quality chunks rejected (`1,163` repetitive lines, `433` too few words, `19` low text ratio); `379` exact + `2,339` MinHash near-duplicates removed.
- **Languages across all 3 splits**: `python` (`65,823 / 1,624 / 2,058`), `code` (`17,421 / 435 / 188`), `cpp` (`1,337 / 35 / 38`), `c` (`553 / 14 / 25`), `rust` (`255 / 16 / 2`), `en` (`115,217 / 4,855 / 3,895`), plus `fr`, `de`, `es`, `ja`.
- **Total unique tokens**: **`109,001,288`** (`16,000`-vocab BPE trained strictly on `35 MB` of `train`).

## 4. Resource & Compute Estimates (RTX 3070 8GB, Ryzen 9 5900HX, 31.96 GB Free on `D:`)
| Budget | Est. `.bin` Disk | Optimizer Steps (`16,384` tok/step) | Est. Train Time (`~50K tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|
| **`100M` tokens (Active Control)** | `~208 MB` | `6,104` | `~33 min` | `~2.04 GB` |
| `250M` tokens (Gate 2) | `~477 MB` | `~15,259` | `~82 min` | `~2.04 GB` |
| `500M` tokens (Gate 3) | `~954 MB` | `~30,518` | `~165 min` | `~2.04 GB` |
