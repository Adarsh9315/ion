# ION v0.5 GQA-2 Controlled Comparison Report (`ION_V05_GQA2_REPORT.md`)

**Branch**: `research/ion-v05-gqa2` (branched cleanly from `research/ion-v04-scaling` @ `b0c5a8e0d699f89c351242bf47e1a703dd9c751d`)  
**Configuration**: [ion_v05_gqa2_250m.yaml](file:///D:/code/llms/ion/configs/ion_v05_gqa2_250m.yaml) · **Trainer**: [train_ion_v05_gqa2.py](file:///D:/code/llms/ion/scripts/train_ion_v05_gqa2.py) · **Evaluator**: [eval_ion_v05_gqa2.py](file:///D:/code/llms/ion/scripts/eval_ion_v05_gqa2.py)  
**Raw Results**: [ion_base_v05_gqa2_250m_seed42.json](file:///D:/code/llms/ion/experiments/ion_base_v05_gqa2_250m_seed42.json), [ion_base_v05_gqa2_250m_init_parity.json](file:///D:/code/llms/ion/experiments/ion_base_v05_gqa2_250m_init_parity.json), [ion_base_v05_gqa2_250m_eval.json](file:///D:/code/llms/ion/experiments/ion_base_v05_gqa2_250m_eval.json), [ion_base_v05_gqa2_250m_hidden_base.json](file:///D:/code/llms/ion/experiments/ion_base_v05_gqa2_250m_hidden_base.json), [ion_base_v05_gqa2_250m_hidden_warmup.json](file:///D:/code/llms/ion/experiments/ion_base_v05_gqa2_250m_hidden_warmup.json), [decoding_benchmark_ion_base_v05_gqa2_250m.json](file:///D:/code/llms/ion/experiments/decoding_benchmark_ion_base_v05_gqa2_250m.json)  
**MHA-8 Control Reference (Untouched)**: [ion_v04_250m.yaml](file:///D:/code/llms/ion/configs/ion_v04_250m.yaml), [ION_V04_SCALING_REPORT.md](file:///D:/code/llms/ion/ION_V04_SCALING_REPORT.md), [ion_base_v04_250m_eval.json](file:///D:/code/llms/ion/experiments/ion_base_v04_250m_eval.json)

---

## 1. Methodology, Controls & Initialization Parity

### Single-Variable Architecture Control
| Setting | `v0.4` MHA-8 Control | `v0.5` GQA-2 Experiment |
|---|---|---|
| Attention KV heads (`n_kv_heads`) | **`8`** (`1:1` MHA) | **`2`** (`4:1` GQA) |
| Query heads / Layers / Hidden / FFN / Ctx | `8` / `6` / `512` / `1664` (`SwiGLU`) / `512` | Identical (`RoPE`, `RMSNorm`, tied embeddings, `16K` BPE) |
| Total parameters (unique) | `29,825,536` (`21,633,536` non-emb) | **`27,466,240`** (`19,274,240` non-emb; **`-7.91%`**) |
| Corpus, split, & seed | `ion_v03_100m` (`102.45M` unique train tok), `seed=42` | Identical (`250,003,456` exposed tok, `2.440` epochs) |
| Schedule & precision | `15,259` steps, `16,384` tok/step, AdamW, cosine `6e-4 → 6e-5`, BF16 | Identical |

### Verified Shared-Tensor Initialization Parity ([test_v05_gqa2_init.py](file:///D:/code/llms/ion/tests/test_v05_gqa2_init.py))
- Naive `set_seed(42)` initialization of `GQA-2` shifted the PyTorch RNG stream at `layers.0.attn.k_proj` (`[128, 512]` vs `[512, 512]`), matching only **`13`** tensors (`norm` weights initialized to `1.0`) out of `56`.
- `initialize_gqa_with_shared_parity` aligned and bit-level verified (`torch.equal`) all **`44` shared tensors (`26,679,808` parameters = `97.14%` of GQA-2)** against `MHA-8 (seed=42)`, leaving only the `12` shape-mismatched KV projection tensors (`786,432` params) randomly initialized (`N(0, 0.02^2)`).
- Source isolation & anti-leakage audit: `0` `source_group` overlaps (`43,583 / 1,390 / 1,393`), `0` `hidden_eval` overlaps (`204` vs `42` tasks), `0` prompt/solution/signature/homonym hits in `train/val/test.jsonl` (`leak_free=true`).
- Checkpoint recovery verified (`23` total automated tests in `pytest`, including [test_v04_recovery.py](file:///D:/code/llms/ion/tests/test_v04_recovery.py)).

---

## 2. Analytical Training FLOPs Accounting & Hardware Telemetry

For sequence length `S = 512`, `d = 512`, `L = 6`, `d_ff = 1664`, `V = 16000`, `kv_dim = n_kv_heads * 64`, training compute (`3x` forward FLOPs for forward + activation/weight backward) is tracked under three exact formulas in [train_ion_v05_gqa2.py](file:///D:/code/llms/ion/scripts/train_ion_v05_gqa2.py):

| Metric | `MHA-8` (`v0.4`) | `GQA-2` (`v0.5`) | Delta (`GQA-2` vs `MHA-8`) |
|---|---:|---:|---|
| Total parameters | `29,825,536` | **`27,466,240`** | `-2,359,296` (`-7.91%`) |
| Train FLOPs/token (`3 × (L*(proj + 4Sd) + Vd)`, full attn) | `197,787,648` | **`183,631,872`** | **`-7.16%` FLOPs/tok** (`0.9284x`) |
| Train FLOPs/token (causal `2(S+1)d` attn) | `188,368,896` | **`174,213,120`** | **`-7.51%` FLOPs/tok** |
| Train FLOPs/token (matmul-only `6N_non_emb`) | `178,913,280` | **`164,757,504`** | **`-7.91%` FLOPs/tok** |
| Total training FLOPs at `250.00M` tokens (`full_attn`) | `4.945e16` | `4.591e16` | `-3.54e15` (`= 232.11M` MHA-8 tok) |
| Wall-clock time (`15,259` steps) | `4,718.56s` (`78m39s`) | **`4,413.82s` (`73m34s`)** | **`-304.74s` (`-6.46%` faster)** |
| Sustained throughput | `52,983.0 tok/s` | **`56,641.1 tok/s`** | **`+3,658.1 tok/s` (`+6.90%`)** |
| Peak CUDA VRAM | `2,042.4 MB` | **`1,999.9 MB`** | `-42.5 MB` (`-2.08%`) |
| Steady / Final GPU temp | `86–87°C` / `84°C` | `86–87°C` / `85°C` | Comparable |
| Theoretical KV cache per sequence (`S=512`, BF16) | `12.58 MB`/seq | **`3.15 MB`/seq** | **`4.0x` smaller KV cache** |

---

## 3. Comparison A — Token-Matched (`GQA-2` vs. `MHA-8` at Identical Exposed Tokens)

Evaluated uniformly across `80` deterministic strided windows on `val.bin` and `test.bin` (`seq_len=512`):

| Exposed Tokens | Step | `MHA-8` Val (`PPL`) | `GQA-2` Val (`PPL`) | `MHA-8` Test (`PPL`) | `GQA-2` Test (`PPL`) | Δ Test Loss (`GQA-2 - MHA-8`) |
|---:|---:|---:|---:|---:|---:|---:|
| `25.00M` | `1,526` | **`3.6430`** (`38.21`) | `3.6918` (`40.12`) | **`3.5107`** (`33.47`) | `3.5628` (`35.26`) | `+0.0521` (`+5.35%` PPL) |
| `50.00M` | `3,052` | **`3.3496`** (`28.49`) | `3.3799` (`29.37`) | **`3.2155`** (`24.92`) | `3.2480` (`25.74`) | `+0.0325` (`+3.29%` PPL) |
| `100.01M` | `6,104` | **`3.1329`** (`22.94`) | `3.1620` (`23.62`) | **`2.9965`** (`20.01`) | `3.0264` (`20.62`) | `+0.0299` (`+3.05%` PPL) |
| `150.00M` | `9,155` | **`3.0017`** (`20.12`) | `3.0351` (`20.80`) | **`2.8673`** (`17.59`) | `2.9011` (`18.19`) | `+0.0338` (`+3.41%` PPL) |
| `200.00M` | `12,207` | **`2.9150`** (`18.45`) | `2.9480` (`19.07`) | **`2.7808`** (`16.13`) | `2.8132` (`16.66`) | `+0.0324` (`+3.29%` PPL) |
| `221.18M` (`best.pt`) | `13,500` | **`2.8927`** (`18.04`) | `2.9232` (`18.60`) | **`2.7575`** (`15.76`) | `2.7891` (`16.27`) | `+0.0316` (`+3.24%` PPL) |
| `250.00M` (final) | `15,259` | **`2.8777`** (`17.77`) | `2.9094` (`18.35`) | **`2.7433`** (`15.54`) | `2.7742` (`16.03`) | `+0.0309` (`+3.15%` PPL) |

- **Token-matched finding**: Across every single token milestone (`25M` through `250M`), `MHA-8` (`29.83M`) maintained a consistent `~0.030–0.034` nat (`~3.1–3.4%` PPL) advantage over `GQA-2` (`27.47M`). The gap did not close with more tokens.
- **Per-domain & per-language held-out losses (`test.jsonl`, `best.pt`)**: `MHA-8` led across all `8` domains (`programming`: `2.0709` vs `2.1187`; `code_repair`: `1.0344` vs `1.0393`; `general`: `3.7159` vs `3.7555`; `math`: `3.4194` vs `3.4531`; `reasoning`: `3.2753` vs `3.3042`; `science`: `3.4659` vs `3.4823`; `multilingual`: `3.2469` vs `3.2788`) and all `6` language buckets (`en`: `1.2311` vs `1.2377`; `code`: `2.0692` vs `2.1149`).

---

## 4. Comparison B — Compute-Matched (`GQA-2` vs. `MHA-8` at Equivalent Cumulative FLOPs)

*(Distinct from Section 3: here `GQA-2` is evaluated at `~1.077x` more tokens/steps (`mha8_step / 0.928429`) so cumulative training FLOPs (`full_attn`) match `MHA-8`.)*

| Cumulative FLOPs (`full_attn`) | `MHA-8` Step (`Tok`) | `GQA-2` Step (`Tok`) | `MHA-8` Test Loss (`PPL`) | `GQA-2` Test Loss (`PPL`) | Δ Test Loss (`GQA-2 - MHA-8`) |
|---:|---:|---:|---:|---:|---:|
| `4.95e15` | `1,526` (`25.00M`) | `1,644` (`26.94M`) | **`3.5107`** (`33.47`) | `3.5140` (`33.58`) | `+0.0033` (`+0.33%` PPL) |
| `9.89e15` | `3,052` (`50.00M`) | `3,287` (`53.85M`) | **`3.2155`** (`24.92`) | `3.2198` (`25.02`) | `+0.0043` (`+0.40%` PPL) |
| `1.98e16` | `6,104` (`100.01M`) | `6,575` (`107.72M`) | **`2.9965`** (`20.01`) | `3.0030` (`20.14`) | `+0.0065` (`+0.65%` PPL) |
| `2.97e16` | `9,155` (`150.00M`) | `9,861` (`161.56M`) | **`2.8673`** (`17.59`) | `2.8721` (`17.67`) | `+0.0048` (`+0.45%` PPL) |
| `3.96e16` | `12,207` (`200.00M`) | `13,148` (`215.42M`) | **`2.7808`** (`16.13`) | `2.7952` (`16.37`) | `+0.0144` (`+1.49%` PPL) |
| `4.37e16` | `13,500` (`221.18M`, `best.pt`) | `14,541` (`238.24M`) | **`2.7575`** (`15.76`) | `2.7784` (`16.09`) | `+0.0209` (`+2.09%` PPL) |

- **Compute-matched finding**: From `4.95e15` to `2.97e16` FLOPs (`25M`–`150M` MHA-8 tokens), `GQA-2` virtually **matches** `MHA-8` (`+0.003` to `+0.006` nats, `< 0.7%` PPL difference), closing `~80–90%` of the token-matched gap via its `7.16%` lower FLOPs/token. Beyond `3.96e16` FLOPs (`200M+`), `MHA-8` retains a modest edge (`-0.014` to `-0.021` nats). Note that at step `14,541` vs `13,500`, `GQA-2` has decayed slightly further along the shared `15,259`-step cosine schedule yet `MHA-8` still holds `15.76` vs `16.09` test PPL.

---

## 5. Functional Capability & Decoding Comparison (Zero-Shot vs. Stage-0 Warmup Strictly Separated)

### 5A. Base Zero-Shot (No Task Fine-Tuning / No Warmup)
| Metric (`seed=42`) | `MHA-8` (`best.pt`) | `GQA-2` (`best.pt`) | `GQA-2` Compute-Matched (`step 14,541`) |
|---|---:|---:|---:|
| Zero-shot `train_evolve` (`144`) greedy / sampled / Pass@3 | `0.0208` (`3/144`) / `0.0139` / `0.0347` | `0.0208` (`3/144`) / **`0.0208`** / `0.0347` | — |
| Zero-shot `hidden_eval` (`42`) greedy / sampled / Pass@3 | **`0.0238` (`1/42`)** / `0.0000` / **`0.0238`** | `0.0000` (`0/42`) / `0.0000` / `0.0000` | `0.0000` (`0/42`) |
| Zero-shot `hidden_eval` failures (`syntax / runtime / logical / passed`) | `26 / 4 / 11 / 1` | `32 / 0 / 10 / 0` | — |

### 5B. After Identical Stage-0 Format Warmup (`60 train_warmup` Tasks, `75` Steps)
| Metric (`seed=42`) | `MHA-8` (`best.pt`) | `GQA-2` Token-Matched (`best.pt`) | `GQA-2` Compute-Matched (`step 14,541`) |
|---|---:|---:|---:|
| Stage-0 `train_evolve` (`144`) greedy / Pass@3 | **`0.3403` (`49/144`)** / **`0.3681`** | `0.2708` (`39/144`) / `0.3194` | `0.2708` (`39/144`) / `0.3194` |
| `train_evolve` by category (`data_structures` / `boundary` / `debug`) | `0.000` / `0.591` / `0.313` | **`0.133` (`2/15`)** / `0.409` / `0.125` | **`0.133`** / `0.591` / `0.125` |
| Stage-0 `hidden_eval` (`42`) greedy Pass@1 | `0.0238` (`1/42`) | `0.0238` (`1/42`) | `0.0238` (`1/42`) |
| Stage-0 `hidden_eval` sampled Pass@1 | `0.0238` (`1/42`) | `0.0238` (`1/42`) | `0.0238` (`1/42`) |
| Stage-0 `hidden_eval` **Pass@3** | **`0.0476`** | `0.0238` | **`0.0476`** |
| Stage-0 `hidden_eval` failures (`syntax / runtime / logical / passed`) | `5 / 14 / 22 / 1` | **`1`** / `19 / 21 / 1` | — |

### 5C. Six-Regime Decoding Benchmark (`12` Base Prompts × `3` + `42` Hidden Eval)
- **`1_greedy`**: Base code syntax validity `0.7500` (`GQA-2`) vs `1.0000` (`MHA-8`); base prose 4-gram rep `0.6021` (`GQA-2`) vs `0.6959` (`MHA-8`); Stage-0 hidden syntax validity reached **`0.9762` (`41/42`)** on `GQA-2` (`1` syntax error) vs `0.8810` (`37/42`, `5` syntax errors) on `MHA-8`, with identical `0.0238` (`1/42`) execution pass rate.
- **`2_temp_0.7` / `3_temp_0.8_top_p_0.9` / `4_temp_0.7_top_k_50`**: Hidden syntax validity `0.9048` / `0.8571` / `0.9048` (`GQA-2`) vs `0.8810` (`MHA-8`); hidden exec pass rate `0.0238` (`1/42`) for all three on both models.
- **`5_temp_0.7_top_p_0.9_rep_1.15`**: Base 4-gram rep `0.0513` (`GQA-2`) vs `0.0689` (`MHA-8`), hidden exec pass `0.0238` (`GQA-2`) vs `0.0000` (`MHA-8`).
- **`6_combined_sampling_rep_controls`**: Base 4-gram rep `0.0000` on both; hidden syntax dropped to `0.6667` on both (`0.0000` exec on `GQA-2`, `0.0238` on `MHA-8`).

---

## 6. Limitations & Reconciling the Earlier Short Ablation
1. **Why the Task 6 1k-step ablation differed from the 250M controlled comparison**: In Phase 11 Task 6 ([ablations_v03_results.json](file:///D:/code/llms/ion/experiments/ablations_v03_results.json)), `ablation_gqa2` used naive `set_seed(42)` (which shifted the RNG stream across layers `0..5` relative to `ablation_control_1k`) and ran only `1,000` steps (`16.38M` tokens). With proper shared-tensor initialization parity (`97.14%` bit-identical tensors) over `250M` tokens, `MHA-8` consistently outperformed `GQA-2` on perplexity and `train_evolve` readiness.
2. **Single-seed scope**: Both `v0.4` (`MHA-8`) and `v0.5` (`GQA-2`) are `seed=42` runs, and `ION Evolve` rollouts were not yet run on `v0.4` or `v0.5` (`hidden_eval` Pass@1 differences of `1/42` vs `0/42` are small-sample differences).
3. **Effective epochs (`2.44x`)**: Both models reused the `102.45M`-token `ion_v03_100m` corpus for `250M` exposures.

---

## 7. Honest Verdict on GQA-2 for ION
- **GQA-2 is a solid engineering efficiency win, NOT a capability win at ~27–30M scale**:
  - `+6.90%` faster training throughput (`56.6K` vs `53.0K tok/s`), `-42.5 MB` peak VRAM, `-7.91%` parameters (`27.47M` vs `29.83M`), `-7.16%` training FLOPs/token, `4x` smaller KV cache, and higher greedy hidden-eval syntax validity (`97.6%` vs `88.1%`).
  - However, `GQA-2` did **not** beat `MHA-8` on token-matched perplexity (`16.03` vs `15.54` test PPL), compute-matched late perplexity (`16.09` vs `15.76` test PPL), Stage-0 `train_evolve` readiness (`27.08%` vs `34.03%`), or zero-shot `hidden_eval` (`0/42` vs `1/42`).
- **Recommendation**: Do **not** adopt GQA-2 (`n_kv_heads=2`) blindly as a pure parameter-shrinking replacement for MHA-8 when maximizing capability per model; retain `MHA-8` as the capability baseline (or test **GQA-4** / reinvesting GQA-2's saved `2.36M` params and `7.2%` FLOPs into FFN/depth only if needed for longer-context `1024+` KV-cache budgets), and evaluate `ION Evolve` post-training on the stronger `250M` `MHA-8` checkpoint next if approved.
