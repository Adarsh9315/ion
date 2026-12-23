"""Decoder-only autoregressive Transformer implementation for ION.

Architecture components:
- Token embeddings
- Rotary Positional Embeddings (RoPE)
- Causal multi-head self-attention (with optional GQA)
- RMSNorm (pre-norm & final norm)
- SwiGLU feed-forward network
- Residual connections
- Language modelling output head (optionally tied to token embeddings)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ion.model.config import IONConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tensors for Rotary Positional Embeddings."""
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half_dim, dtype=torch.float32, device=device) / half_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, half_dim]
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply rotary positional embeddings to query or key tensor.

    Args:
        x: Tensor of shape [batch, n_heads, seq_len, head_dim]
        cos: Tensor of shape [max_seq_len, head_dim // 2]
        sin: Tensor of shape [max_seq_len, head_dim // 2]
        pos_offset: Starting sequence position for KV-cached decoding
        position_ids: Optional LongTensor [batch, seq_len] for batched padded decoding
    """
    if position_ids is not None:
        cos_t = cos[position_ids].unsqueeze(1)  # [batch, 1, seq_len, half_dim]
        sin_t = sin[position_ids].unsqueeze(1)
    else:
        seq_len = x.size(2)
        cos_t = cos[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0)
        sin_t = sin[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0)

    x_fp32 = x.float()
    half = x_fp32.size(-1) // 2
    x1 = x_fp32[..., :half]
    x2 = x_fp32[..., half:]
    rotated = torch.cat([x1 * cos_t - x2 * sin_t, x2 * cos_t + x1 * sin_t], dim=-1)
    return rotated.to(x.dtype)


def make_norm(config: IONConfig) -> nn.Module:
    if config.norm_type == "layernorm":
        return nn.LayerNorm(config.d_model, eps=config.rms_norm_eps, bias=config.bias)
    return RMSNorm(config.d_model, eps=config.rms_norm_eps)


class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with RoPE, optional GQA, and optional KV cache."""

    def __init__(self, config: IONConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout
        self.use_rope = config.pos_encoding == "rope"

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=config.bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x.shape
        pos_offset = past_kv[0].size(2) if past_kv is not None else 0

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, cos, sin, pos_offset=pos_offset, position_ids=position_ids)
            k = apply_rope(k, cos, sin, pos_offset=pos_offset, position_ids=position_ids)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        drop_p = self.dropout if self.training else 0.0

        if attention_mask is None:
            if past_kv is None:
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=True)
            elif seq_len == 1:
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=False)
            else:
                total_len = k_attn.size(2)
                q_pos = torch.arange(pos_offset, pos_offset + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=causal, dropout_p=drop_p, is_causal=False)
        else:
            pad_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, total_len]
            if past_kv is not None and seq_len == 1:
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=pad_mask, dropout_p=drop_p, is_causal=False)
            else:
                causal = torch.tril(torch.ones(seq_len, k_attn.size(2), dtype=torch.bool, device=x.device))
                combined = causal.unsqueeze(0).unsqueeze(0) & pad_mask
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=combined, dropout_p=drop_p, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.head_dim)
        proj = self.o_proj(out)
        if use_cache:
            assert present_kv is not None
            return proj, present_kv
        return proj


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: IONConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class GELUFFN(nn.Module):
    """Standard 2-projection GELU feed-forward network for SwiGLU ablations."""

    def __init__(self, config: IONConfig) -> None:
        super().__init__()
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.gelu(self.w_up(x))))


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block with causal attention and SwiGLU/GELU FFN."""

    def __init__(self, config: IONConfig) -> None:
        super().__init__()
        self.attn_norm = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = make_norm(config)
        self.ffn = SwiGLU(config) if config.ffn_type == "swiglu" else GELUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, present_kv = self.attn(
                self.attn_norm(x),
                cos,
                sin,
                attention_mask=attention_mask,
                past_kv=past_kv,
                use_cache=True,
                position_ids=position_ids,
            )
            x = x + attn_out
            x = x + self.ffn(self.ffn_norm(x))
            return x, present_kv
        x = x + self.attn(self.attn_norm(x), cos, sin, attention_mask=attention_mask, position_ids=position_ids)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class IONModel(nn.Module):
    """ION decoder-only autoregressive Transformer language model."""

    def __init__(self, config: IONConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embeddings = (
            nn.Embedding(config.context_length, config.d_model)
            if config.pos_encoding == "learned"
            else None
        )
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = make_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.context_length,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections per GPT/Llama convention
        resid_std = config.init_std / math.sqrt(2 * config.n_layers)
        for block in self.layers:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass for next-token language modeling.

        Args:
            input_ids: LongTensor of shape [batch, seq_len]
            targets: Optional LongTensor of shape [batch, seq_len]
            attention_mask: Optional mask [batch, seq_len] (1=keep, 0=pad)
            ignore_index: Label index ignored in cross-entropy loss

        Returns:
            logits: Tensor of shape [batch, seq_len, vocab_size]
            loss: Scalar cross-entropy loss if targets provided, else None
        """
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model context_length {self.config.context_length}"
            )

        x = self.tok_embeddings(input_ids)
        if self.pos_embeddings is not None:
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = x + self.pos_embeddings(pos)
        x = self.drop(x)
        cos = self.rope_cos
        sin = self.rope_sin

        for layer in self.layers:
            x = layer(x, cos, sin, attention_mask=attention_mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
            )

        return logits, loss

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental decoding forward pass returning logits and updated per-layer KV caches."""
        _, seq_len = input_ids.shape
        pos_offset = past_key_values[0][0].size(2) if past_key_values is not None else 0
        if pos_offset + seq_len > self.config.context_length:
            raise ValueError(
                f"Total cached sequence length {pos_offset + seq_len} exceeds context_length {self.config.context_length}"
            )

        x = self.tok_embeddings(input_ids)
        if self.pos_embeddings is not None:
            if position_ids is not None:
                x = x + self.pos_embeddings(position_ids)
            else:
                pos = torch.arange(pos_offset, pos_offset + seq_len, device=input_ids.device).unsqueeze(0)
                x = x + self.pos_embeddings(pos)
        x = self.drop(x)
        cos = self.rope_cos
        sin = self.rope_sin
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(
                x,
                cos,
                sin,
                attention_mask=attention_mask,
                past_kv=layer_past,
                use_cache=True,
                position_ids=position_ids,
            )
            new_caches.append(present_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits, new_caches

    def count_parameters(self) -> dict[str, Any]:
        """Return unique and detailed parameter counts for the model."""
        # Deduplicate shared/tied parameters by data_ptr
        seen: set[int] = set()
        total = 0
        trainable = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n

        emb_params = self.tok_embeddings.weight.numel()
        lm_head_params = 0 if self.config.tie_word_embeddings else self.lm_head.weight.numel()
        blocks_params = sum(p.numel() for p in self.layers.parameters())
        final_norm_params = sum(p.numel() for p in self.final_norm.parameters())

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_embedding_parameters": total - emb_params,
            "embedding_parameters": emb_params,
            "lm_head_parameters": lm_head_params,
            "transformer_blocks_parameters": blocks_params,
            "final_norm_parameters": final_norm_params,
            "tied_embeddings": self.config.tie_word_embeddings,
        }
