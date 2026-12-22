# Dataset Card — ION Base v0.2 Pipeline (`DATASET_V02_CARD.md`)

Pipeline implementation: [pipeline_v02.py](file:///D:/code/llms/ion/ion/data/pipeline_v02.py)  
Validation script & stats: [validate_v02_and_tokenizers.py](file:///D:/code/llms/ion/scripts/validate_v02_and_tokenizers.py), [v02_pipeline_and_tokenizer_eval.json](file:///D:/code/llms/ion/experiments/v02_pipeline_and_tokenizer_eval.json)

---

## 1. Pipeline Upgrades Over v0.1
1. **Source-Level Splitting Before Chunking**: Groups raw documents by `source_group` and stratifies across domains into `train` / `val` / `test` prior to paragraph chunking, eliminating the `47/47` source leakage identified in [BASELINE_AUDIT.md](file:///D:/code/llms/ion/BASELINE_AUDIT.md).
2. **License Allowlist Enforcement**: Accepts only permissive licenses (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `PSF-2.0`, `ODC-BY`, `Public Domain`).
3. **Quality Filtering**: Enforces minimum length (`120` chars prose / `80` chars code), alphanumeric+punctuation ratio (`>= 0.70`), minimum word count (`>= 18` words prose), and line-level uniqueness (`>= 0.55`).
4. **Exact + Near-Duplicate Removal**: Exact SHA-256 deduplication plus 32-hash banded MinHash (`16` bands × `2` hashes, word 5-gram Jaccard `>= 0.70`) applied globally across `train -> val -> test`.
5. **Deterministic Language ID**: Classifies chunks into `en`, `fr`, `de`, `es`, `ja`, `hi`, `ar`, `ru`, `code`, or `unknown`.
6. **Domain-Balanced Sampling**: Applied strictly to `train` only; `val` and `test` retain natural un-resampled distributions.

---

## 2. Local Validation Run (`ion_v02_pilot`, Zero External Downloads)
Validated on `50` unchunked local source documents (cached Wikipedia articles + 26 Python stdlib modules):

| Metric | Train | Val | Test |
|---|---:|---:|---:|
| Unique `source_group`s | 31 | 9 | 8 |
| Chunks (post-filter & dedup) | 544 | 193 | 127 |
| Cross-split `source_group` overlap | `0` (`train∩val`) | `0` (`train∩test`) | `0` (`val∩test`) |
| Tokens (`uint16`, 16K vocab) | 230,787 | 80,299 | 59,522 |
| Quality rejections | `14` (`13` too few words, `1` repetitive lines) | — | — |
| Near-duplicates removed | `1` (globally across splits) | — | — |
| Disallowed license rejections | `0` | — | — |
| Licenses | `CC-BY-SA-4.0` (716 chunks), `PSF-2.0` (148 chunks) | — | — |

### Language & Domain Coverage Finding
- In the small `50`-source validation corpus, single-source languages (`de`: 1 source, `ja`: 1 source) landed entirely in one split (`de` in `train`, `ja` in `test`), confirming why the full **50M-token v0.2 corpus** must include **at least 3–5 independent `source_group`s per non-English language**.

---

## 3. Executed 60.38M-Token v0.2 Corpus (`ion_v02_50m`, Approved & Processed)
Prepared by [prepare_v02_corpus.py](file:///D:/code/llms/ion/scripts/prepare_v02_corpus.py) in `321.6s` (provenance logged in [provenance_v02.json](file:///D:/code/llms/ion/datasets/processed/ion_v02_50m/provenance_v02.json)):

| Source / Domain | License | Raw Docs | Split Chunks (`train / val / test`) |
|---|---|---:|---|
| `HuggingFaceFW/fineweb-edu` (`general`) | `ODC-BY` | 13,109 (`56.0 MB`) | `11,984 / 631 / 493` |
| `open-web-math/open-web-math` (`math`) | `ODC-BY` | 4,526 (`28.0 MB`) | `14,254 / 821 / 471` |
| `wikimedia/wikipedia` `en` (`science`) | `CC-BY-SA-4.0` | 1,506 (`26.0 MB`) | `14,825 / 778 / 725` |
| `Nan-Do/code-search-net-python` (`programming`) | `MIT` | 29,240 (`46.0 MB`) | `38,303 / 314 / 365` |
| `HuggingFaceTB/smollm-corpus` (`reasoning`) | `Apache-2.0` | 9,509 (`34.0 MB`) | `22,059 / 852 / 918` |
| `wikimedia/wikipedia` `fr/de/es/ja` (`multilingual`) | `CC-BY-SA-4.0` | 1,382 (`23.0 MB`) | `11,167 / 465 / 498` |
| **Total** | **Permissive** | **59,272** | **`112,592 / 3,861 / 3,470` chunks** |

- **Source-group isolation**: `17,037` train / `740` val / `740` test `source_group`s (**`0` overlaps** across all pairs).
- **Deduplication & quality**: `215` exact duplicates + `1,417` MinHash near-duplicates + `769` low-quality chunks removed.
- **Final `uint16` tokens**: `train.bin = 55,602,954`, `val.bin = 2,722,796`, `test.bin = 2,051,440` (**`60,377,190` total tokens**).
