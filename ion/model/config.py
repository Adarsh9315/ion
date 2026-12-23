"""Configuration dataclass for ION decoder-only Transformer models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass
class IONConfig:
    """Architecture hyperparameters for ION."""

    name: str = "ion-30m-v0.1"
    vocab_size: int = 16000
    context_length: int = 512
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 8
    d_ff: int = 1664
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    bias: bool = False
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    pos_encoding: str = "rope"   # "rope" | "learned" | "none"
    norm_type: str = "rmsnorm"   # "rmsnorm" | "layernorm"
    ffn_type: str = "swiglu"     # "swiglu" | "gelu"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.vocab_size <= 0 or self.context_length <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size, context_length, and n_layers must be positive")
        if self.pos_encoding not in ("rope", "learned", "none"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding}")
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")
        if self.ffn_type not in ("swiglu", "gelu"):
            raise ValueError(f"Unsupported ffn_type: {self.ffn_type}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IONConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "IONConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        model_section = raw.get("model", raw)
        return cls.from_dict(model_section)
