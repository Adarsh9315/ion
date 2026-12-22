# Tokenizer Baseline Comparison (`TOKENIZER_COMPARISON.md`)

Evaluation script: [validate_v02_and_tokenizers.py](file:///D:/code/llms/ion/scripts/validate_v02_and_tokenizers.py)  
Raw benchmark output: [v02_pipeline_and_tokenizer_eval.json](file:///D:/code/llms/ion/experiments/v02_pipeline_and_tokenizer_eval.json)

---

## 1. Benchmark Setup
Compared the existing v0.1 `16K` tokenizer ([tokenizer.json](file:///D:/code/llms/ion/checkpoints/ion_base_v01/tokenizer.json)) against three alternative BPE configurations (`8K`, `16K-v02`, `24K` target) trained **strictly on the v0.2 `train` split** (`544` chunks, `944,161` chars) and evaluated on the held-out `val + test` splits (`320` chunks, `139,181`–`192,322` tokens depending on tokenizer).

*Note: Because `v01_16k_existing` was originally trained on the v0.1 corpus before source-level splitting, its metrics reflect prior exposure to the Japanese and Wikipedia sources in `val+test`; `v02_*` tokenizers had zero exposure to `val+test` sources (including `ja`, which had only 1 source in the local pilot).*

---

## 2. Overall Comparison (`val + test` Held-Out Splits)
| Tokenizer | Actual Vocab | Eval Tokens | Tokens / Word | Chars / Token | Bytes / Token | Docs / 512 Ctx | Train Vocab Used |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v01_16k_existing` | 16,000 | 139,181 | 1.756 | 4.076 | 4.282 | 1.177 | 66.44% (`10,630`) |
| `v02_8k` | 8,000 | 192,322 | 2.427 | 2.949 | 3.099 | 0.852 | 93.21% (`7,457`) |
| `v02_16k` | 16,000 | 181,389 | 2.289 | 3.127 | 3.286 | 0.903 | 85.34% (`13,655`) |
| `v02_24k` | 18,449* | 179,872 | 2.270 | 3.154 | 3.314 | 0.911 | 77.60% (`14,316`) |

*\*On the 944K-char local pilot `train` split with `min_frequency=2`, BPE exhausted eligible pairs at `18,449` tokens.*

---

## 3. Code & Multilingual Breakdown (Tokens / Word ↓ and Bytes / Token ↑)
| Tokenizer | Code (`programming`) | English (`en`) | French (`fr`) | Japanese (`ja`) |
|---|---|---|---|---|
| `v01_16k_existing` | `2.451` tok/w (`3.48` B/tok) | `1.375` tok/w (`4.78` B/tok) | `1.708` tok/w (`4.15` B/tok) | `23.17` tok/w (`4.04` B/tok) |
| `v02_8k` | `2.732` tok/w (`3.12` B/tok) | `1.737` tok/w (`3.79` B/tok) | `2.226` tok/w (`3.18` B/tok) | `89.59` tok/w (`1.05` B/tok) |
| `v02_16k` | `2.594` tok/w (`3.29` B/tok) | `1.501` tok/w (`4.37` B/tok) | `2.018` tok/w (`3.51` B/tok) | `88.84` tok/w (`1.05` B/tok) |
| `v02_24k` | `2.581` tok/w (`3.30` B/tok) | `1.483` tok/w (`4.43` B/tok) | `1.987` tok/w (`3.56` B/tok) | `88.80` tok/w (`1.05` B/tok) |

---

## 4. Key Findings & Decision
1. **`8K` degrades sequence efficiency significantly**: Requires `+13.7%` more tokens on English (`1.737` vs `1.501`) and `+6.0%` more tokens overall than `v02_16k`, shrinking effective context capacity (`0.852` vs `0.903` docs per 512-token window).
2. **`24K` yields negligible compression gains on `~1M` chars while inflating embedding parameters**: Only `-0.8%` fewer tokens than `v02_16k` (`179,872` vs `181,389`), whereas raising `vocab_size` from `16K` to `24K` at `d_model=512` adds `4.10M` embedding parameters (`13.7%` of the entire 30M parameter budget).
3. **Multilingual training coverage is mandatory**: Without Japanese documents in `train`, `v02_*` tokenizers fall back to raw UTF-8 byte tokens (`1.05` bytes/token vs `4.04` bytes/token in `v01`).
4. **Recommendation**: **Retain the `16,000` vocabulary size** for ION Base v0.2, and retrain a clean leak-free `16K` BPE tokenizer strictly on the `50M`-token `train` split (with balanced multilingual sources included) once approved.
