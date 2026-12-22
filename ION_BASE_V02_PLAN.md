# ION Base v0.2 Training & Validation Plan (`ION_BASE_V02_PLAN.md`)

## 1. Research Objective
Test whether a `29.83M`-parameter `ION-30M` model trained on a **clean, source-isolated `50M`-token corpus** achieves substantially better learning efficiency per token, lower held-out perplexity, reduced repetition, and `>= 15–25%` greedy `Pass@1` on `train_evolve` (enabling meaningful ION Evolve experiments without scaling parameter count).

## 2. Resource & Compute Budget (Validated on RTX 3070 Laptop GPU)
Measured from [validate_v02_and_tokenizers.py](file:///D:/code/llms/ion/scripts/validate_v02_and_tokenizers.py) and [baseline_audit.json](file:///D:/code/llms/ion/experiments/baseline_audit.json):

| Resource | Requirement / Estimate | Available on Target Machine |
|---|---|---|
| Target corpus tokens | `50,000,000` (`45M` train / `2.5M` val / `2.5M` test) | — |
| Raw UTF-8 text on SSD | `~204 MB` (at `4.28` bytes/token) | `44.3 GB` free on `D:` |
| Processed `uint16` `.bin` on SSD | `~95.4 MB` (`2` bytes/token) | `44.3 GB` free on `D:` |
| Model parameters | `29,825,536` (`6` layers, `d=512`, `h=8`, `d_ff=1664`, `ctx=512`, `vocab=16000`) | — |
| Peak GPU VRAM | `~2.04 GB` (`micro_batch=8`, `accum=4`, `BF16`) | `8,191.5 MB` (RTX 3070) |
| Training throughput | `~62,336 tokens/sec` (`3.80 steps/s` @ `16,384 tok/step`) | — |
| Wall-clock time (1 epoch = `2,750–3,051` steps) | **`~13.4 minutes`** (plus periodic eval + thermal pauses) | — |
| Thermal management | Brief `3s` pause if GPU temp `>= 84°C`, hard guard `88°C` | Laptop chassis cooling |

## 3. Execution Stages (Pending User Approval for 50M Download)
1. **Stage A — Streamed 50M-Token Ingestion (Requires Approval)**:
   - Stream bounded slices (~`50M` tokens total) from permissive sources (`fineweb-edu`, `cosmopedia`, `wikipedia` multi-language, permissive Python code) through [pipeline_v02.py](file:///D:/code/llms/ion/ion/data/pipeline_v02.py).
   - Verify `0` cross-split `source_group` overlap (`train / val / test`), license allowlist compliance, and MinHash deduplication stats.
2. **Stage B — Clean `16K` BPE Tokenizer Training**:
   - Train a leak-free `16K` BPE tokenizer strictly on `v02/train` (or compare directly against `v01_16k` on held-out `v02/val` & `v02/test` fertility before freezing).
3. **Stage C — ION Base v0.2 Training (`checkpoints/ion_base_v02/`, preserving `v01`)**:
   - Random initialization (`seed=42`, plus multi-seed validation if budget permits), AdamW (`lr=6e-4 -> 6e-5`), BF16, cosine schedule, gradient clipping `1.0`, early stopping on patience over `val_loss`, checkpoint recovery every `500` steps.
4. **Stage D — Comprehensive Evaluation (`ION_BASE_V02_RESULTS.md`)**:
   - Held-out `val` and `test` cross-entropy + perplexity, per-domain & per-language perplexity, n-gram repetition rate, text & code completion quality, throughput, VRAM, and GPU temperature.
5. **Stage E — ION Evolve Readiness Gate (Task 6)**:
   - Evaluate `ION Base v0.2` (and a Stage-0 format warmup) on `train_evolve` (`144` tasks).
   - Gate: Check whether greedy `Pass@1 >= 15–25%` before launching ION Evolve v2; if below threshold, diagnose failure categories before proceeding.
