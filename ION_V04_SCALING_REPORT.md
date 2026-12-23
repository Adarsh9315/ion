# ION v0.4 Scaling Report — `250M`-Token MHA-8 Control (`ION_V04_SCALING_REPORT.md`)

**Branch**: `research/ion-v04-scaling` (branched cleanly from `research/ion-v03-capability` @ `b4a7297eda9a0a89fb9a9d7318dff22b7feb22a5`)  
**Configuration**: [ion_v04_250m.yaml](file:///D:/code/llms/ion/configs/ion_v04_250m.yaml)  
**Raw Results**: [ion_base_v04_250m_seed42.json](file:///D:/code/llms/ion/experiments/ion_base_v04_250m_seed42.json), [ion_base_v04_250m_eval.json](file:///D:/code/llms/ion/experiments/ion_base_v04_250m_eval.json), [ion_base_v04_250m_hidden_base.json](file:///D:/code/llms/ion/experiments/ion_base_v04_250m_hidden_base.json), [ion_base_v04_250m_hidden_warmup.json](file:///D:/code/llms/ion/experiments/ion_base_v04_250m_hidden_warmup.json), [decoding_benchmark_ion_base_v04_250m.json](file:///D:/code/llms/ion/experiments/decoding_benchmark_ion_base_v04_250m.json)  
**Baseline Reference**: [ion_base_v03_100m_seed42.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_seed42.json), [ion_base_v03_100m_eval.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_eval.json), [ION_V03_RESULTS.md](file:///D:/code/llms/ion/ION_V03_RESULTS.md)

---

## 1. Controlled Experiment Invariants & Leakage Verification
All architecture, tokenizer, corpus, ordering, and optimizer settings were held identical to the `v0.3-100m` control ([ion_v03_100m.yaml](file:///D:/code/llms/ion/configs/ion_v03_100m.yaml)), changing **only** the cosine training horizon from `6,104` steps (`100.01M` tokens) to `15,259` steps (`250.00M` tokens):
- **Architecture**: Decoder-only Transformer (`29,825,536` parameters; `6` layers, `d_model=512`, `n_heads=8`, `n_kv_heads=8`, `d_ff=1664`, `context_length=512`, RoPE, RMSNorm, SwiGLU, tied `16,000`-vocab embeddings).
- **Initialization & Seed**: Random initialization, `seed=42`, identical step-1 loss (`9.7662`) and gradient norm (`4.927`) verified against `v0.3-100m`.
- **Corpus & Tokenizer**: `ion_v03_100m` (`102,454,605` unique train / `3,540,713` val / `3,005,970` test tokens) and `checkpoints/ion_base_v03_100m/tokenizer.json`. At `250,003,456` exposed tokens, training covers `2.440` effective epochs.
- **Leakage Verification**: `0` `source_group` overlaps across `train` (`43,583`), `val` (`1,390`), and `test` (`1,393`); `0` overlaps across `204` train tasks vs. `42` `hidden_eval` tasks; `0` prompt, solution, signature, or homonym hits in `train.jsonl`, `val.jsonl`, and `test.jsonl` (`leak_free=true`).
- **Checkpoint Recovery & Reproducibility**: Verified in [test_v04_recovery.py](file:///D:/code/llms/ion/tests/test_v04_recovery.py) (`IONTrainer.resume()` restores model, optimizer, scaler, RNG state, and `MemmapTokenDataset` generator state cleanly with exact weight and loss equivalence against uninterrupted training).

---

## 2. Scaling Curve Across Consistent Token Milestones (`25M → 250M`)
To ensure apples-to-apples comparisons across milestones (avoiding prefix-ordering bias in `val.bin`/`test.bin` and cosine-horizon effects), all checkpoints below were evaluated with the **identical deterministic strided evaluation** (`80` evenly spaced windows across the full split at `seq_len=512`):

| Checkpoint / Milestone | Step | Exposed Tokens (`M`) | Effective Epochs | Strided Train Loss (`PPL`) | Strided Val Loss (`PPL`) | Strided Test Loss (`PPL`) | Gen. Gap (`Test - Train`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0.4_step_01526` | `1,526` | `25.00M` | `0.244` | `3.3762` (`29.26`) | `3.6430` (`38.21`) | `3.5107` (`33.47`) | `+0.1345` |
| `v0.4_step_03052` | `3,052` | `50.00M` | `0.488` | `3.0480` (`21.07`) | `3.3496` (`28.49`) | `3.2155` (`24.92`) | `+0.1675` |
| `v0.4_step_06104` | `6,104` | `100.01M` | `0.976` | `2.7853` (`16.20`) | `3.1329` (`22.94`) | `2.9965` (`20.01`) | `+0.2112` |
| `v0.4_step_09155` | `9,155` | `150.00M` | `1.464` | `2.6280` (`13.85`) | `3.0017` (`20.12`) | `2.8673` (`17.59`) | `+0.2393` |
| `v0.4_step_12207` | `12,207` | `200.00M` | `1.952` | `2.5195` (`12.42`) | `2.9150` (`18.45`) | `2.7808` (`16.13`) | `+0.2613` |
| `v0.4_best` (min trainer val) | `13,500` | `221.18M` | `2.159` | — | `2.8927` (`18.04`) | `2.7575` (`15.76`) | — |
| `v0.4_step_15259` (final) | `15,259` | `250.00M` | `2.440` | **`2.4608` (`11.71`)** | **`2.8777` (`17.77`)** | **`2.7433` (`15.54`)** | `+0.2825` |
| *`v0.3_100m_control`* (`best.pt`) | *`6,104`* | *`100.01M`* | *`0.976`* | *`2.7183` (`15.15`)* | *`3.0639` (`21.41`)* | *`2.9302` (`18.73`)* | *`+0.2119`* |

### Methodological Notes on the Loss Curve
1. **Cosine horizon effect at `100M` (`step 6,104`)**: `v0.3_100m_control` (`test PPL=18.73`) slightly outperformed `v0.4_step_06104` (`test PPL=20.01`) at `100.01M` tokens because `v0.3` had already decayed LR to `6.0e-5` by step `6,104`, whereas `v0.4` (scheduled for `15,259` steps) was still at a higher learning rate (`~4.1e-4`) at step `6,104`. Once `v0.4` passed `~130M` tokens and decayed below `3e-4`, it cleanly surpassed `v0.3-100m` (`17.59` PPL at `150M`, `16.13` PPL at `200M`, **`15.54` PPL at `250M`**).
2. **`v0.4_best` (`step 13,500`) vs. `v0.4_step_15259` (`250M`)**: The trainer's `eval_steps=40` random validation estimate selected `step=13,500` (`2.7507` vs `2.7550` at step `15,259`), while deterministic full-split strided evaluation shows `step_15259` continued improving on both `val` (`2.8927 → 2.8777`) and `test` (`2.7575 → 2.7433`, **`-17.0%` PPL** vs `v0.3-100m`).
3. **Epoch repetition & generalization gap**: Crossing from `0.976` epochs (`v0.3-100m`, gap `+0.2119`) to `2.440` epochs (`v0.4_step_15259`, gap `+0.2825`) slightly widened the train-test gap (`+0.0706`), while held-out test perplexity still decreased monotonically across every milestone (`20.01 → 17.59 → 16.13 → 15.54`).

---

## 3. Direct Comparison: `v0.3-100m` vs. `v0.4-250m` (`best.pt` Protocol)
*(Both models evaluated under the identical protocol from [eval_ion_v03.py](file:///D:/code/llms/ion/scripts/eval_ion_v03.py) / [eval_ion_v04_scaling.py](file:///D:/code/llms/ion/scripts/eval_ion_v04_scaling.py). Prefix-eval and strided-eval metrics are kept strictly separated.)*

### 3A. Split, Domain, & Language Held-Out Losses (`test.jsonl`)
| Metric (Matched Protocol) | `v0.3-100m` (`best`, `100M`) | `v0.4-250m` (`best`, `221M`) | `v0.4` (`step 15,259`, `250M`) | Change (`v0.4 best` vs `v0.3`) |
|---|---:|---:|---:|---|
| Strided `val.bin` loss / PPL | `3.0639` / `21.41` | `2.8927` / `18.04` | **`2.8777` / `17.77`** | `-0.1712` (`-15.7%` PPL; `-17.0%` at final) |
| Strided `test.bin` loss / PPL | `2.9302` / `18.73` | `2.7575` / `15.76` | **`2.7433` / `15.54`** | `-0.1727` (`-15.9%` PPL; `-17.0%` at final) |
| Prefix `val.bin` / `test.bin` loss | `2.1011` / `1.9924` | **`1.9894` / `1.8699`** | — | `-0.1117` / `-0.1225` |
| `code_repair` (`test.jsonl`) | `1.1752` (`3.24`) | `1.0344` (`2.81`) | **`1.0223` (`2.78`)** | `-0.1408` (`-13.3%` PPL) |
| `programming` (`test.jsonl`) | `2.2113` (`9.13`) | **`2.0709` (`7.93`)** | `2.0790` (`8.00`) | `-0.1404` (`-13.1%` PPL) |
| `general` (`test.jsonl`) | `3.9118` (`49.99`) | `3.7159` (`41.10`) | **`3.6951` (`40.25`)** | `-0.1959` (`-17.8%` PPL) |
| `math` (`test.jsonl`) | `3.5546` (`34.97`) | `3.4194` (`30.55`) | **`3.4085` (`30.22`)** | `-0.1352` (`-12.6%` PPL) |
| `reasoning` (`test.jsonl`) | `3.5400` (`34.47`) | `3.2753` (`26.45`) | **`3.2477` (`25.73`)** | `-0.2647` (`-23.3%` PPL) |
| `science` (`test.jsonl`) | `3.6824` (`39.74`) | `3.4659` (`32.00`) | **`3.4436` (`31.30`)** | `-0.2165` (`-19.5%` PPL) |
| `multilingual` (`test.jsonl`) | `3.4690` (`32.10`) | `3.2469` (`25.71`) | **`3.2217` (`25.07`)** | `-0.2221` (`-19.9%` PPL) |
| Languages (`de` / `es` / `fr` / `ja`) | `3.69 / 3.43 / 3.47 / 3.42` | **`3.44 / 3.22 / 3.25 / 3.26`** | — | `-0.16` to `-0.25` nats across all 4 |

### 3B. Functional Code Capability (`train_evolve` 144 Tasks & Untouched `hidden_eval` 42 Tasks)
| Capability Benchmark (Identical Protocol) | `v0.3-100m` (`best`) | `v0.4` (`100M` `step_06104`) | `v0.4-250m` (`best`) | Absolute & Relative Delta (`v0.4` vs `v0.3`) |
|---|---:|---:|---:|---|
| Base **Zero-Shot** `train_evolve` greedy (`144`) | `0.0000` (`0/144`) | — | **`0.0208` (`3/144`)** | **`+2.08 pp`** (emerged from `0%`) |
| Base **Zero-Shot** `train_evolve` Pass@3 | `0.0000` | — | **`0.0347`** | **`+3.47 pp`** |
| Base **Zero-Shot** `hidden_eval` greedy (`42`) | `0.0000` (`0/42`) | — | **`0.0238` (`1/42`)** | **`+2.38 pp`** (first zero-shot solve) |
| Base **Zero-Shot** `hidden_eval` Pass@3 (`42`) | `0.0000` | — | **`0.0238`** | **`+2.38 pp`** |
| Stage-0 Warmup `train_evolve` greedy (`144`) | `0.3056` (`44/144`) | `0.3264` (`47/144`) | **`0.3403` (`49/144`)** | **`+3.47 pp` (`+11.4%` rel)** |
| Stage-0 Warmup `train_evolve` Pass@3 | `0.3403` | — | **`0.3681`** | **`+2.78 pp` (`+8.2%` rel)** |
| Stage-0 Warmup `hidden_eval` greedy (`42`) | `0.0238` (`1/42`) | `0.0000` (`0/42`) | `0.0238` (`1/42`) | `0.00 pp` (unchanged Pass@1) |
| Stage-0 Warmup `hidden_eval` sampled Pass@1 | `0.0238` (`1/42`) | `0.0000` (`0/42`) | `0.0238` (`1/42`) | `0.00 pp` (unchanged) |
| Stage-0 Warmup `hidden_eval` **Pass@3** (`42`) | `0.0238` | `0.0000` | **`0.0476`** | **`+2.38 pp` (`2.0x` rel)** |

- **Category shifts (`Stage-0 Warmup`, `v0.4` vs `v0.3`)**:
  - `train_evolve`: `boundary_conditions` jumped `0.3636 → 0.5909` (`+22.73 pp`), `debugging` `0.1875 → 0.3125` (`+12.50 pp`), `code_transformations` `0.2727 → 0.3636` (`+9.09 pp`), while `functions` dipped `0.4375 → 0.3750` and `error_handling` `0.4545 → 0.3636`; `data_structures` remained `0.0000` (`0/15`).
  - `hidden_eval`: `error_handling` Pass@3 doubled **`0.1667 → 0.3333`** (`2/6` tasks solved across 3 samples), while all 6 other hidden categories remained `0.0000` prior to Evolve training.
  - Greedy failure reduction on `hidden_eval` Base (`v0.4` vs `v0.3`): syntax failures dropped `30 → 26`, and runtime/logical solutions shifted `0 → 1` passed. On Stage-0 Warmup `hidden_eval`, greedy syntax errors dropped `6 → 5` (`88.1%` valid syntax).

### 3C. Decoding Stability (`12` Base Prompts × `3` + `42` Hidden Eval)
| Regime | `v0.3-100m` Base Code Syntax | `v0.4-250m` Base Code Syntax | `v0.3` Hidden Syntax / Exec | `v0.4` Hidden Syntax / Exec |
|---|---:|---:|---:|---:|
| `1_greedy` | `0.2500` | **`1.0000`** | `0.8571` / `0.0238` | **`0.8810`** / `0.0238` |
| `2_temp_0.7` | `0.3333` | `0.3333` | `0.8571` / `0.0238` | **`0.8810`** / `0.0238` |
| `3_temp_0.8_top_p_0.9` | `0.4167` | `0.4167` | `0.8333` / `0.0238` | **`0.8810`** / `0.0238` |
| `5_temp_0.7_top_p_0.9_rep_1.15` | `0.6667` | `0.5833` | `0.8810` / `0.0000` | `0.8810` / `0.0000` |
| `6_combined_sampling_rep_controls` | `0.5000` | `0.3333` | `0.7857` / `0.0000` | `0.6667` / **`0.0238`** |

Greedy base prose repetition remained nearly identical (`0.5356 → 0.5082` 4-gram rep on 6 fixed probes), while greedy base Python code syntax validity on the `4` benchmark functions jumped from **`0.2500` to `1.0000`**.

---

## 4. Hardware Telemetry & Efficiency Comparison
| Metric | `v0.3-100m` Control | `v0.4-250m` Control |
|---|---:|---:|
| Wall-clock training time | `1,876.26s` (`31m16s`) | `4,718.56s` (`1h18m39s`) |
| Sustained throughput | `53,301.7 tok/s` | `52,983.0 tok/s` (`-0.6%`) |
| Peak CUDA VRAM allocated | `2,042.4 MB` | `2,042.4 MB` |
| Steady GPU temperature | `85–87°C` (final `85°C`) | `86–87°C` (final `84°C`) |
| Validation checkpoint (`best_val_loss`) | `3.0290` (`step 6,104`) | `2.7507` (`step 13,500`) |

---

## 5. Honest Assessment & Next Controlled Architecture Comparison (`GQA-2`)
1. **Perplexity improved cleanly, functional capability improved modestly**: Scaling `100M → 250M` tokens (`2.5x` compute) reduced held-out test perplexity by **`-17.0%`** (`18.73 → 15.54`), lifted base zero-shot code solving from `0%` off the floor (`3/144` `train_evolve`, `1/42` `hidden_eval`), raised Stage-0 Warmup `train_evolve` readiness from `30.56% → 34.03%`, and doubled Stage-0 Warmup `hidden_eval` Pass@3 (`0.0238 → 0.0476`). However, Stage-0 Warmup `hidden_eval` greedy Pass@1 remained flat at **`0.0238` (`1/42`)**, and `data_structures` stayed `0/15` (`0%`) without task-level Evolve rollouts.
2. **Diminishing returns from pure token repetition at 29.83M MHA-8**: Between `150M` (`1.46` epochs, test PPL `17.59`), `200M` (`1.95` epochs, `16.13`), and `250M` (`2.44` epochs, `15.54`), each `50M`-token block yielded smaller PPL drops (`-2.42 → -1.46 → -0.59` PPL) while the train-test generalization gap rose (`+0.2393 → +0.2613 → +0.2825`).
3. **Controlled Next Step (Locked)**: With the **`250M` MHA-8 (`29.83M` params)** scaling baseline established (`25M`–`250M` milestones, `15.54` test PPL, `34.03%` `train_evolve`, `4.76%` `hidden_eval` Pass@3), the next controlled experiment is **`GQA-2` (`n_kv_heads=2`, `27.47M` params) at the exact `250M` token budget (`seed=42`, same corpus/tokenizer/schedule)** — followed by `ION Evolve` — to test whether GQA-2 achieves higher capability per parameter and per FLOP/VRAM byte at matched compute.
