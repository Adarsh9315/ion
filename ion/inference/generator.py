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
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    do_sample: bool = True
    stop_on_eos: bool = True


def _apply_repetition_controls(
    logits: torch.Tensor,
    sequences: list[list[int]],
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> torch.Tensor:
    """Apply CTRL repetition penalty and n-gram repetition blocking to [batch, vocab] logits."""
    if repetition_penalty == 1.0 and no_repeat_ngram_size <= 0:
        return logits

    logits = logits.clone()
    for b, seq in enumerate(sequences):
        if not seq:
            continue
        if repetition_penalty != 1.0:
            seen = torch.tensor(sorted(set(seq)), dtype=torch.long, device=logits.device)
            vals = logits[b, seen]
            logits[b, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        if no_repeat_ngram_size >= 2 and len(seq) >= no_repeat_ngram_size - 1:
            prefix_len = no_repeat_ngram_size - 1
            tail = tuple(seq[-prefix_len:])
            banned: list[int] = []
            for idx in range(len(seq) - no_repeat_ngram_size + 1):
                if tuple(seq[idx : idx + prefix_len]) == tail:
                    banned.append(seq[idx + prefix_len])
            if banned:
                banned_t = torch.tensor(banned, dtype=torch.long, device=logits.device)
                logits[b, banned_t] = float("-inf")
    return logits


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

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: list[int],
        config: GenerationConfig | None = None,
    ) -> list[int]:
        """Autoregressively generate token IDs using KV-cached incremental decoding."""
        cfg = config or GenerationConfig()
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]

        ctx_limit = self.model.config.context_length
        idx_window = prompt_ids[-ctx_limit:]
        idx = torch.tensor([idx_window], dtype=torch.long, device=self.device)
        generated: list[int] = list(prompt_ids)
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        # Prefill KV cache on prompt
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, past_kv = self.model.forward_with_cache(idx, past_key_values=None)
        else:
            logits, past_kv = self.model.forward_with_cache(idx, past_key_values=None)

        for _ in range(cfg.max_new_tokens):
            next_logits = logits[:, -1, :].float()  # [1, vocab_size]
            next_logits = _apply_repetition_controls(
                next_logits, [generated], cfg.repetition_penalty, cfg.no_repeat_ngram_size
            )

            if not cfg.do_sample or cfg.temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / cfg.temperature
                filtered = _filter_top_k_top_p(scaled, top_k=cfg.top_k, top_p=cfg.top_p)
                probs = F.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = int(next_token.item())
            generated.append(token_id)

            if cfg.stop_on_eos and token_id == self.tokenizer.eos_id:
                break

            cached_len = past_kv[0][0].size(2)
            if cached_len >= ctx_limit:
                # Slide window and re-prefill if context limit is reached
                idx_slide = torch.tensor([generated[-ctx_limit:]], dtype=torch.long, device=self.device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, past_kv = self.model.forward_with_cache(idx_slide, past_key_values=None)
                else:
                    logits, past_kv = self.model.forward_with_cache(idx_slide, past_key_values=None)
            else:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, past_kv = self.model.forward_with_cache(next_token, past_key_values=past_kv)
                else:
                    logits, past_kv = self.model.forward_with_cache(next_token, past_key_values=past_kv)

        return generated

    @torch.inference_mode()
    def generate_batch_ids(
        self,
        prompt_ids_list: list[list[int]],
        config: GenerationConfig | None = None,
    ) -> list[list[int]]:
        """Batched KV-cached generation using left-padding and explicit RoPE positions."""
        if not prompt_ids_list:
            return []
        if len(prompt_ids_list) == 1:
            return [self.generate_ids(prompt_ids_list[0], config=config)]

        cfg = config or GenerationConfig()
        ctx_limit = self.model.config.context_length
        max_prompt_len = max(1, ctx_limit - cfg.max_new_tokens)

        prompts = [(p if p else [self.tokenizer.bos_id])[-max_prompt_len:] for p in prompt_ids_list]
        max_p = max(len(p) for p in prompts)
        pad_id = self.tokenizer.pad_id

        input_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        pos_rows: list[list[int]] = []
        next_pos: list[int] = []

        for p in prompts:
            pad_n = max_p - len(p)
            input_rows.append([pad_id] * pad_n + p)
            mask_rows.append([0] * pad_n + [1] * len(p))
            pos_rows.append([0] * pad_n + list(range(len(p))))
            next_pos.append(len(p))

        inp = torch.tensor(input_rows, dtype=torch.long, device=self.device)
        attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=self.device)
        pos_ids = torch.tensor(pos_rows, dtype=torch.long, device=self.device)
        cur_pos = torch.tensor(next_pos, dtype=torch.long, device=self.device).unsqueeze(1)  # [B, 1]

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, past_kv = self.model.forward_with_cache(
                    inp, past_key_values=None, attention_mask=attn_mask, position_ids=pos_ids
                )
        else:
            logits, past_kv = self.model.forward_with_cache(
                inp, past_key_values=None, attention_mask=attn_mask, position_ids=pos_ids
            )

        batch_size = len(prompts)
        finished = [False] * batch_size
        gen_tokens: list[list[int]] = [[] for _ in range(batch_size)]

        for _ in range(cfg.max_new_tokens):
            next_logits = logits[:, -1, :].float()
            full_seqs = [list(orig) + gen for orig, gen in zip(prompts, gen_tokens)]
            next_logits = _apply_repetition_controls(
                next_logits, full_seqs, cfg.repetition_penalty, cfg.no_repeat_ngram_size
            )
            if not cfg.do_sample or cfg.temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / cfg.temperature
                filtered = _filter_top_k_top_p(scaled, top_k=cfg.top_k, top_p=cfg.top_p)
                probs = F.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            tok_list = next_token.squeeze(1).tolist()
            for i, tid in enumerate(tok_list):
                if not finished[i]:
                    gen_tokens[i].append(int(tid))
                    if cfg.stop_on_eos and tid == self.tokenizer.eos_id:
                        finished[i] = True

            if all(finished):
                break
            if past_kv[0][0].size(2) >= ctx_limit:
                break

            ones = torch.ones((batch_size, 1), dtype=torch.long, device=self.device)
            attn_mask = torch.cat([attn_mask, ones], dim=1)
            step_pos = cur_pos.clamp(max=ctx_limit - 1)
            cur_pos = cur_pos + 1

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, past_kv = self.model.forward_with_cache(
                        next_token, past_key_values=past_kv, attention_mask=attn_mask, position_ids=step_pos
                    )
            else:
                logits, past_kv = self.model.forward_with_cache(
                    next_token, past_key_values=past_kv, attention_mask=attn_mask, position_ids=step_pos
                )

        return [list(orig) + gen for orig, gen in zip(prompt_ids_list, gen_tokens)]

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
