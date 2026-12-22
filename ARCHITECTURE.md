# ION Architecture Specification (`ion-30m-v0.1`)

## Model Summary
| Component | Setting |
|---|---|
| Model family | Decoder-only autoregressive Transformer |
| Layers (`n_layers`) | 6 |
| Hidden size (`d_model`) | 512 |
| Attention heads (`n_heads`) | 8 (`head_dim = 64`) |
| KV heads (`n_kv_heads`) | 8 (MHA; GQA configurable) |
| SwiGLU FFN dim (`d_ff`) | 1664 |
| Context length | 512 tokens |
| Vocabulary size | 16,000 tokens |
| Positional encoding | Rotary Positional Embeddings (RoPE, `theta = 10000.0`) |
| Normalization | Pre-norm `RMSNorm` (`eps = 1e-6`, computed in FP32) |
| Activation | SwiGLU (`w_down(silu(w_gate(x)) * w_up(x))`) |
| Bias | Disabled (`bias = false`) |
| Weight tying | `lm_head.weight` tied to `tok_embeddings.weight` |
| Total parameters | **29,825,536** (~29.83M) |

## Exact Parameter Breakdown
- Token Embeddings (`16,000 x 512`): `8,192,000`
- Per Transformer Layer (`x 6`):
  - `q_proj, k_proj, v_proj, o_proj` (`4 x 512 x 512`): `1,048,576`
  - `w_gate, w_up, w_down` (`3 x 512 x 1664`): `2,555,904`
  - `attn_norm, ffn_norm` (`2 x 512`): `1,024`
  - Layer total: `3,605,504` (`21,633,024` across 6 layers)
- Final `RMSNorm`: `512`
- LM Head: `0` unique parameters (tied to `tok_embeddings`)
- **Total Unique Parameters**: `29,825,536`

## Weight Initialization
- Linear & Embedding layers: `N(0, 0.02)`
- Residual output projections (`attn.o_proj`, `ffn.w_down`): `N(0, 0.02 / sqrt(2 * n_layers))`
- All weights are initialized randomly from scratch; zero pretrained weights are used.
