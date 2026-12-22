# ION — Independent Decoder-Only Language Model

ION is an independently developed general-purpose autoregressive Transformer language model built from scratch by Forion AI.

## Features
- **Custom Architecture**: Decoder-only Transformer with Token Embeddings, Rotary Positional Embeddings (RoPE), Causal Multi-Head Self-Attention (SDPA), RMSNorm, SwiGLU feed-forward networks, pre-norm residuals, and tied/untied LM head (`~29.83M` parameters in `ion-30m-v0.1`).
- **Custom Byte-Level BPE Tokenizer**: Independently trainable Unicode-safe BPE tokenizer with `<|pad|>`, `<|unk|>`, `<|bos|>`, `<|eos|>`, general text, math, multilingual, and code support.
- **8GB VRAM-Safe Training Pipeline**: AdamW with decoupled weight decay, BF16/FP16 mixed precision, gradient accumulation, gradient clipping, linear warmup + cosine LR decay, memory-mapped `.bin` streaming, checkpoint saving/resumption, and live GPU VRAM/temperature telemetry.
- **Local PyTorch Inference Engine**: Greedy, temperature, top-k, and top-p decoding with EOS termination.

## Repository Layout
```
ion/
  configs/        # Model and training YAML configs
  ion/
    model/        # IONConfig, RMSNorm, RoPE, CausalSelfAttention, SwiGLU, IONModel
    tokenizer/    # Independently trained Byte-Level BPE tokenizer
    training/     # AdamW trainer, mixed precision, checkpoints, GPU monitor
    inference/    # Local PyTorch autoregressive text generator
    data/         # Cleaning, deduplication, provenance, memmap dataset streaming
  tests/          # Automated unit & integration tests
  scripts/        # Environment check, synthetic training, corpus prep, pretraining, inference
  datasets/       # Raw & processed datasets + provenance manifests
  checkpoints/    # Saved model/optimizer checkpoints
  logs/           # JSONL training metrics
  experiments/    # Experiment records
```

## Quickstart
```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\train_synthetic.py
```
