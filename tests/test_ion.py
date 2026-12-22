"""Automated test suite for ION covering all 10 required verification areas."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ion.data import DocumentRecord, MemmapTokenDataset, build_synthetic_records, prepare_memmap_dataset
from ion.inference import GenerationConfig, IONGenerator
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer, SpecialTokens
from ion.training import IONTrainer, TrainConfig, load_checkpoint, save_checkpoint, set_seed


def _small_config(vocab_size: int = 512) -> IONConfig:
    return IONConfig(
        name="ion-test-tiny",
        vocab_size=vocab_size,
        context_length=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_ff=192,
        dropout=0.0,
        tie_word_embeddings=True,
    )


# 1. Tokenizer encode/decode
def test_tokenizer_encode_decode_and_persistence(tmp_path: Path) -> None:
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)",
        "Multilingual: Bonjour, Español, 日本語テスト, Math: ∀x ∈ ℝ, ∑ x_i.",
        "Energy equation: E = mc^2 and kinetic energy 0.5 * m * v^2.",
    ] * 10

    tok = BPETokenizer(vocab_size=400, special_tokens=SpecialTokens())
    stats = tok.train(corpus, min_frequency=2)
    assert stats["vocab_size"] <= 400
    assert tok.vocab_size > 260

    samples = [
        "The quick brown fox!",
        "def fibonacci(n):\n    return n",
        "日本語テスト ∀x ∈ ℝ 🚀",
        "",
    ]
    for s in samples:
        ids = tok.encode(s, add_bos=True, add_eos=True)
        assert ids[0] == tok.bos_id
        assert ids[-1] == tok.eos_id
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert decoded == s

    # Unknown token ID fallback & padding batch
    assert tok.decode([999999], skip_special_tokens=False) == tok.special_tokens.unk
    batch = tok.encode_batch(["hello", "hello world"], padding=True, max_length=12)
    assert len(batch) == 2
    assert len(batch[0]) == 12 and len(batch[1]) == 12
    assert batch[0][-1] == tok.pad_id

    # Save & reload
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    reloaded = BPETokenizer.load(tok_path)
    for s in samples:
        assert reloaded.encode(s, add_bos=True, add_eos=True) == tok.encode(s, add_bos=True, add_eos=True)
        assert reloaded.decode(reloaded.encode(s)) == s


# 2. Model initialization
def test_model_initialization() -> None:
    set_seed(123)
    cfg = _small_config()
    m1 = IONModel(cfg)
    set_seed(123)
    m2 = IONModel(cfg)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    # Random weights should not be all zeros
    assert m1.tok_embeddings.weight.abs().sum().item() > 0.0
    assert m1.lm_head.weight.data_ptr() == m1.tok_embeddings.weight.data_ptr()


# 3. Parameter counting
def test_parameter_counting() -> None:
    cfg_30m = IONConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "ion_30m.yaml")
    model_30m = IONModel(cfg_30m)
    counts = model_30m.count_parameters()

    # Exact verification for 6 layers, d_model=512, n_heads=8, d_ff=1664, vocab=16000, tied=True
    expected_total = 29_825_536
    assert counts["total_parameters"] == expected_total
    assert counts["trainable_parameters"] == expected_total
    assert 29_000_000 <= counts["total_parameters"] <= 31_000_000


# 4. Causal attention masking
def test_causal_attention_masking() -> None:
    cfg = _small_config()
    model = IONModel(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    # Mutate future tokens at indices >= 8
    x2[:, 8:] = (x2[:, 8:] + 17) % cfg.vocab_size

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Logits at positions 0..7 must be strictly unaffected by tokens at 8..15
    assert torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-5, rtol=1e-5)
    # Logits at positions >= 8 should differ
    assert not torch.allclose(logits1[:, 8:, :], logits2[:, 8:, :], atol=1e-4)


# 5. Forward pass
def test_forward_pass() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_config()
    model = IONModel(cfg).to(device)

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    logits, loss = model(x, targets=y)

    assert logits.shape == (2, 32, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)


# 6. Backpropagation
def test_backpropagation() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_config()
    model = IONModel(cfg).to(device)

    x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
            grad_count += 1
    assert grad_count > 0


# 7. Optimizer updates
def test_optimizer_updates() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(7)
    cfg = _small_config()
    model = IONModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, cfg.vocab_size, (4, 16), device=device)
    y = torch.roll(x, shifts=-1, dims=1)

    initial_weight = model.layers[0].attn.q_proj.weight.detach().clone()
    _, loss0 = model(x, targets=y)
    assert loss0 is not None
    initial_loss = loss0.item()

    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        opt.step()

    assert not torch.equal(initial_weight, model.layers[0].attn.q_proj.weight)
    _, loss_after = model(x, targets=y)
    assert loss_after is not None and loss_after.item() < initial_loss


# 8. Checkpoint saving
def test_checkpoint_saving(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_config(vocab_size=400)
    model = IONModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_path = tmp_path / "ckpts" / "step_10.pt"
    saved = save_checkpoint(ckpt_path, model, optimizer=opt, step=10, best_val_loss=1.23)
    assert saved.exists()
    raw = torch.load(saved, map_location="cpu", weights_only=False)
    assert raw["step"] == 10
    assert raw["best_val_loss"] == 1.23
    assert "model_state_dict" in raw and "optimizer_state_dict" in raw and "rng_state" in raw


# 9. Checkpoint restoration and training resumption
def test_checkpoint_restoration(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_config(vocab_size=400)

    # Prepare tiny memmap dataset
    tok = BPETokenizer(vocab_size=400)
    records = build_synthetic_records(num_repeats=6)
    tok.train([r.text for r in records], min_frequency=2)
    data_dir = tmp_path / "data"
    prepare_memmap_dataset(records, tok, data_dir, val_ratio=0.2, seed=42)
    ds = MemmapTokenDataset(data_dir, seq_length=32, seed=42)

    model = IONModel(cfg)
    tcfg = TrainConfig(
        seed=42,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=4,
        learning_rate=1e-3,
        warmup_steps=2,
        eval_interval=2,
        eval_steps=2,
        log_interval=2,
        save_interval=2,
    )
    ckpt_dir = tmp_path / "ckpts"
    trainer = IONTrainer(model, tcfg, ds.get_batch, checkpoint_dir=ckpt_dir, device=device)
    summary = trainer.train(verbose=False)
    assert summary["end_step"] == 4

    latest_ckpt = ckpt_dir / "latest.pt"
    assert latest_ckpt.exists()

    # Load and compare logits
    restored_model, ckpt_meta = load_checkpoint(latest_ckpt, device=device)
    assert ckpt_meta["step"] == 4
    probe = torch.randint(0, cfg.vocab_size, (1, 16), device=device)
    trainer.model.eval()
    restored_model.eval()
    with torch.no_grad():
        l1, _ = trainer.model(probe)
        l2, _ = restored_model(probe)
    assert torch.allclose(l1, l2, atol=1e-6)

    # Resume training up to step 6
    tcfg_resume = TrainConfig(
        seed=42,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=6,
        learning_rate=1e-3,
        warmup_steps=2,
        eval_interval=2,
        eval_steps=2,
        log_interval=2,
        save_interval=2,
    )
    resumed_trainer = IONTrainer(IONModel(cfg), tcfg_resume, ds.get_batch, checkpoint_dir=ckpt_dir, device=device)
    resumed_step = resumed_trainer.resume(latest_ckpt)
    assert resumed_step == 4
    resumed_summary = resumed_trainer.train(verbose=False)
    assert resumed_summary["start_step"] == 4
    assert resumed_summary["end_step"] == 6


# 10. Text generation
def test_text_generation(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer(vocab_size=350)
    tok.train(["hello world from ion model test", "python code def foo(): return 42"] * 10, min_frequency=2)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    cfg = _small_config(vocab_size=tok.vocab_size)
    model = IONModel(cfg).to(device)
    ckpt_path = tmp_path / "gen.pt"
    save_checkpoint(ckpt_path, model, step=1)

    gen = IONGenerator.from_checkpoint(ckpt_path, tok_path, device=device)

    # Greedy deterministic check & KV-cache vs full forward equivalence
    greedy_cfg = GenerationConfig(max_new_tokens=10, do_sample=False, stop_on_eos=False)
    out1 = gen.generate_ids([tok.bos_id, 10, 11], greedy_cfg)
    out2 = gen.generate_ids([tok.bos_id, 10, 11], greedy_cfg)
    assert out1 == out2
    assert len(out1) == 13

    # Verify KV-cache logits match full-sequence forward logits on CPU float32
    cpu_model = IONModel(cfg).cpu().eval()
    prompt_t = torch.tensor([[tok.bos_id, 10, 11]], dtype=torch.long)
    next_t = torch.tensor([[12]], dtype=torch.long)
    with torch.no_grad():
        full_logits, _ = cpu_model(torch.cat([prompt_t, next_t], dim=1))
        _, kv = cpu_model.forward_with_cache(prompt_t, past_key_values=None)
        step_logits, _ = cpu_model.forward_with_cache(next_t, past_key_values=kv)
    assert torch.allclose(full_logits[:, -1:, :], step_logits, atol=1e-5)

    # Verify batched left-padded greedy decoding matches single-prompt greedy decoding
    p1 = [tok.bos_id, 10, 11]
    p2 = [tok.bos_id, 10, 11, 12, 13]
    batched_out = gen.generate_batch_ids([p1, p2], greedy_cfg)
    assert batched_out[0] == gen.generate_ids(p1, greedy_cfg)
    assert batched_out[1] == gen.generate_ids(p2, greedy_cfg)

    # Top-k / Top-p / Temperature sampling check
    sample_cfg = GenerationConfig(max_new_tokens=12, temperature=0.8, top_k=20, top_p=0.9, do_sample=True)
    text = gen.generate("hello", sample_cfg)
    assert isinstance(text, str)
    assert text.startswith("hello")
