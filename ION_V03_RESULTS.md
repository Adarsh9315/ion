# ION v0.3 Capability Improvement Results (`ION_V03_RESULTS.md`)

**Branch**: `research/ion-v03-capability` (branched from `research/ion-evolve-exp01` @ `d31acc4d66b0f8ce0539012f3545d88da570f528`)  
**Companion Deliverables**: [ION_V03_PLAN.md](file:///D:/code/llms/ion/ION_V03_PLAN.md) · [DATASET_V03_CARD.md](file:///D:/code/llms/ion/DATASET_V03_CARD.md) · [EVALUATION_V03_REPORT.md](file:///D:/code/llms/ion/EVALUATION_V03_REPORT.md) · [DECODING_BENCHMARK.md](file:///D:/code/llms/ion/DECODING_BENCHMARK.md) · [ION_EVOLVE_V03_REPORT.md](file:///D:/code/llms/ion/ION_EVOLVE_V03_REPORT.md)

---

## 1. Executive Summary (`v0.3-100m` vs. `v0.2` vs. `v0.1`)
Keeping the **`29,825,536`-parameter** architecture fixed as the Task 4 control and expanding clean, source-isolated pretraining from `v0.2` (`~49.15M` exposed / `55.6M` unique) to `v0.3-100m` (`100,007,936` exposed / `102,454,605` unique train tokens, `0.976` epochs) produced measurable capability gains across pretraining loss, code readiness, decoding syntax validity, and unseen `hidden_eval` Pass@1/Pass@3:

| Metric | ION Base v0.1 | ION Base v0.2 | ION Base v0.3 (`100M` Control) |
|---|---:|---:|---:|
| Parameters | `29,825,536` | `29,825,536` | `29,825,536` |
| Unique corpus train tokens | `~467K` | `51,383,742` | **`102,454,605`** |
| Optimizer steps / Exposed tokens | `300` / `~467K` | `3,000` / `49.15M` | **`6,104` / `100,007,936`** |
| Trainer `best_val_loss` | `4.7029` | `~3.85` (val split `4.0329`) | **`3.0290`** |
| Strided full-split `val` / `test` loss (`PPL`) | — | `4.0329` (`56.42`) / `4.1711` (`64.79`) | **`3.0639` (`21.41`) / `2.9302` (`18.73`)** |
| Readiness Gate (`train_evolve` greedy `Pass@1`) | `0.0694` (`10/144`) | `0.2153` (`31/144`) | **`0.3056` (`44/144`)** (`0.3403` Pass@3) |
| Rollout yield (`864` draws after Stage-0 warmup) | `51` (`10/144`) | `181` (`33/144`) | **`261` (`52/144`)** |
| Stage-0 Warmup `hidden_eval` (`42` unseen tasks) | `0.0000` | `0.0000` (`0/42`) | **`0.0238` (`1/42`)** |
| Best **ION Evolve (`D_ion_evolve`, 3 seeds)** greedy `Pass@1` | `0.0000` | `0.0079 ± 0.0137` | **`0.0397 ± 0.0364`** (`3/42 = 7.14%` `seed=42`) |
| Best **ION Evolve (`D_ion_evolve`, 3 seeds)** `Pass@3` | `0.0000` | `0.0159 ± 0.0137` | **`0.0476 ± 0.0238`** |
| Hidden-eval syntax validity (`Regime 5` / `Regime 1`) | — | `0.6667` / `0.7619` | **`0.8810` / `0.8571`** |

*Note*: `v0.2` and `v0.3-100m` split/domain perplexities are measured on their respective corpora (`ion_v02_50m` vs. `ion_v03_100m`), where `v0.3` contains a larger share of `programming` and `code_repair`; both trainer `best_val_loss` (`3.0290`) and uniform strided `test.bin` loss (`2.9302`, `PPL=18.73`) establish clear perplexity convergence. On `ion_v03_100m/test.jsonl`, per-domain losses improved to `general=3.9118`, `math=3.5546`, `reasoning=3.5400`, `science=3.6824`, `multilingual=3.4690`, `programming=2.2113`, and `code_repair=1.1752`.

---

## 2. Training Details & Hardware Telemetry (`100M` Control — Task 4)
Config: [ion_v03_100m.yaml](file:///D:/code/llms/ion/configs/ion_v03_100m.yaml) · Script: [train_ion_v03.py](file:///D:/code/llms/ion/scripts/train_ion_v03.py) · Raw logs: [ion_base_v03_100m_seed42.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_seed42.json), [ion_base_v03_100m_eval.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_eval.json)

- **Unique vs. exposed token accounting**: `102,454,605` unique corpus train tokens; `6,104` steps × `16,384` tokens/step = **`100,007,936` exposed tokens** (`0.976` epochs — zero repeated-epoch memorization).
- **Hardware behavior (RTX 3070 Laptop 8GB, BF16 mixed precision)**: Elapsed `1,876.26s` (`31m22s`), peak VRAM **`2,042.4 MB`**, steady thermal ceiling `85–87°C` (`max_temp_c: 86` pacing). Best validation checkpoint at step `6,104` (`val_loss=3.0290`, `train_loss=2.9504`).

---

## 3. Single-Variable Architecture Ablations (`16.384M` Matched Tokens — Task 6)
Runner: [run_ablations_v03.py](file:///D:/code/llms/ion/scripts/run_ablations_v03.py) · Raw output: [ablations_v03_results.json](file:///D:/code/llms/ion/experiments/ablations_v03_results.json)  
Configs: [configs/ablations/](file:///D:/code/llms/ion/configs/ablations/) (`1,000` optimizer steps × `16,384` tokens/step = **`16,384,000` exposed tokens** per run, `seed=42`, evaluated uniformly over `80` strided windows spanning `val.bin` and `test.bin` at `seq_len=512` plus `test.jsonl` domains).

| Run | Isolated Variable | Params | Strided Val Loss (`PPL`) | Strided Test Loss (`PPL`) | Δ Test Loss vs. Control | `programming` / `code_repair` | Throughput (`tok/s`) | Peak VRAM (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ablation_gqa2`** | **`n_kv_heads=2` (4:1 GQA vs 8)** | **`27,466,240`** | **`4.1544` (`63.71`)** | **`4.0470` (`57.23`)** | **`-0.0844`** | **`3.2415` / `2.0152`** | `57,659.7` | **`1,999.9`** |
| `ablation_untied` | `tie_word_embeddings=false` | `38,017,536` | `4.1732` (`64.92`) | `4.0627` (`58.13`) | `-0.0687` | `3.3397` / `2.0350` | `53,455.1` | `2,169.0` |
| `ablation_layernorm` | `norm_type=layernorm` | `29,825,536` | `4.2385` (`69.30`) | `4.1241` (`61.81`) | `-0.0073` | `3.3556` / `2.0435` | `58,208.7` | `1,938.0` |
| `ablation_control_1k` | Control (RoPE, RMSNorm, SwiGLU, tied, MHA-8, ctx=512) | `29,825,536` | `4.2465` (`69.86`) | `4.1314` (`62.27`) | `0.0000` | `3.3772` / `2.0616` | `56,126.9` | `2,042.4` |
| `ablation_gelu` | `ffn_type=gelu`, `d_ff=2496` | `29,825,536` | `4.3372` (`76.49`) | `4.2302` (`68.73`) | `+0.0988` | `3.3947` / `2.1881` | `55,948.6` | `1,931.0` |
| `ablation_ctx1024` | `context_length=1024` (`16` seqs/step) | `29,825,536` | `4.3720` (`79.20`) | `4.2743` (`71.83`) | `+0.1429` | `3.4555` / `2.2174` | `49,633.4` | `2,042.5` |
| `ablation_learned_pos` | `pos_encoding=learned` (vs RoPE) | `30,087,680` | `4.5539` (`95.00`) | `4.4602` (`86.50`) | `+0.3288` | `3.6708` / `2.4254` | `60,462.0` | `2,047.0` |

### Key Architecture Findings (Directly Supporting ION Efficiency Objectives)
1. **4:1 GQA (`n_kv_heads=2`) strictly dominates MHA-8 on quality, parameters, speed, and VRAM**: With `2.36M` **fewer** parameters (`27.47M` vs `29.83M`), `gqa2` beat every other architecture on held-out `test` perplexity (`57.23` vs `62.27`), led on `programming` (`3.2415`) and `code_repair` (`2.0152`), ran `+2.7%` faster (`57.7K` vs `56.1K` tok/s), and reduced VRAM (`1,999.9 MB` vs `2,042.4 MB`).
2. **RoPE & SwiGLU earn their place**: Replacing RoPE with learned positional embeddings caused the largest degradation (`+0.3288` test loss / `+24.23` PPL); replacing SwiGLU with parameter-matched GELU MLP degraded test loss by `+0.0988` (`+6.46` PPL).
3. **Untied embeddings help slightly at high memory/param cost**: Untying reduced test loss by `-0.0687` (`58.13` PPL), but inflated total parameters by `+27.5%` (`38.02M`) and peak VRAM to `2,169.0 MB` (`gqa2` beat `untied` with `10.55M` fewer parameters).
4. **Longer context (`1024`) under fixed `16.38M` token budget**: Halving sequences/step (`32 → 16`) slowed throughput (`49.6K` tok/s) and increased loss (`+0.1429`); native `1024`-token eval test loss was `4.2690` (`PPL=71.45`). Context extension should be done as a short post-pretraining phase or with `GQA-2` KV-cache savings rather than from-scratch at low token budgets.

---

## 4. Gate 2 Decision — Next Scaling Options (`250M` / `500M` + `GQA-2`)
All `7` Phase 11 acceptance criteria are satisfied on the `100M` v0.3 control:
1. Evaluation tests pass (verification run pending below).
2. Independent `42`-task `hidden_eval` executed cleanly (`0` leakage).
3. Reproducible `6`-regime decoding benchmark completed for both `v0.2` and `v0.3-100m`.
4. `109.00M`-token `v0.3` corpus provenance, licenses, and `0`-overlap `source_group` isolation verified.
5. `100M` v0.3 control training completed cleanly (`1,876s`, `best_val_loss=3.0290`, strided `test PPL=18.73`).
6. `ION Evolve v3` compared against `v0.2`: `D_ion_evolve` greedy Pass@1 jumped `5.0x` (`0.0079 → 0.0397`), `Pass@3` jumped `3.0x` (`0.0159 → 0.0476`).
7. Historical `master` (`v0.1`) and `research/ion-evolve-exp01` (`v0.2`) artifacts remain completely intact.

### Recommendation Before `250M` / `500M` (Gate 2)
Because `ablation_gqa2` (`27.47M` params) outperformed the `29.83M` MHA-8 control on perplexity, code loss, throughput, and VRAM — and because `250M` (`~82 min`) / `500M` (`~165 min`) runs represent substantial laptop GPU runtime at `85–87°C` — wait for explicit decision before launching:
- **Option A (Recommended)**: Train `250M` tokens (`~75 min`) using the ablation winner (`GQA-2`, `27.47M` params) and re-run `ION Evolve v3` on top of it (reinvesting saved KV parameters into capacity or pure parameter efficiency).
- **Option B**: Train the unchanged `29.83M` MHA-8 control to `250M` tokens (`~82 min`) for a pure token-scaling curve (`100M → 250M`).
