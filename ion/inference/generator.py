"""Local PyTorch autoregressive inference engine for ION."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ion.model.transformer import IONModel
from ion.tokenizer.bpe import BPETokenizer
from ion.training.checkpoint import load_checkpoint


@dataclass
class GenerationConfig:
    """Decoding configuration for ION text generation."""

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    do_sample: bool = True
    stop_on_eos: bool = True


def _filter_top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Apply top-k and nucleus (top-p) filtering to 1D/2D logits [batch, vocab]."""
    if top_k > 0 and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)

        # Remove tokens with cumulative probability above threshold (keep first token above threshold)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        mask = sorted_mask.scatter(dim=-1, index=sorted_indices, src=sorted_mask)
        logits = logits.masked_fill(mask, float("-inf"))

    return logits


class IONGenerator:
    """Local PyTorch text generator using an IONModel and BPETokenizer."""

    def __init__(
        self,
        model: IONModel,
        tokenizer: BPETokenizer,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        device: str | torch.device | None = None,
    ) -> "IONGenerator":
        resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(checkpoint_path, device=resolved, restore_rng=False)
        tokenizer = BPETokenizer.load(tokenizer_path)
        return cls(model=model, tokenizer=tokenizer, device=resolved)

    @torch.no_grad()
    def generate_ids(
        self,
        prompt_ids: list[int],
        config: GenerationConfig | None = None,
    ) -> list[int]:
        """Autoregressively generate token IDs given prompt token IDs."""
        cfg = config or GenerationConfig()
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]

        ctx_limit = self.model.config.context_length
        idx = torch.tensor([prompt_ids[-ctx_limit:]], dtype=torch.long, device=self.device)
        generated: list[int] = list(prompt_ids)

        for _ in range(cfg.max_new_tokens):
            idx_cond = idx[:, -ctx_limit:]
            logits, _ = self.model(idx_cond)
            next_logits = logits[:, -1, :]  # [1, vocab_size]

            if not cfg.do_sample or cfg.temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / cfg.temperature
                filtered = _filter_top_k_top_p(scaled, top_k=cfg.top_k, top_p=cfg.top_p)
                probs = F.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = int(next_token.item())
            generated.append(token_id)
            idx = torch.cat([idx, next_token], dim=1)

            if cfg.stop_on_eos and token_id == self.tokenizer.eos_id:
                break

        return generated

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        add_bos: bool = True,
        skip_special_tokens: bool = True,
    ) -> str:
        """Encode prompt, generate continuation, and decode full text."""
        prompt_ids = self.tokenizer.encode(prompt, add_bos=add_bos, add_eos=False)
        out_ids = self.generate_ids(prompt_ids, config=config)
        return self.tokenizer.decode(out_ids, skip_special_tokens=skip_special_tokens)
