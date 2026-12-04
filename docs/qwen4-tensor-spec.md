# Qwen4-35B-A3B-oQ4e-mtp Authoritative Checkpoint & Tensor Spec

Ground-truth specification verified directly from binary safetensors headers (CPU-only `struct` inspection across all 7 shards, 0 missing/extra keys, 0 quantization shape mismatches) and `config.json` of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp`), cross-checked against HuggingFace `transformers` (`qwen4_moe`) and `mlx-vlm` (`qwen4_exp` / `qwen4_exp_mtp`).

---

## 1. Checkpoint Overview, Shards & Quantization Policy (`oQ4e`)

- **Model type**: `qwen4_moe` (`Qwen4MoeForConditionalGeneration`)
  - Text backbone: `qwen4_moe_text` — 40 layers (`30 linear_attention` + `10 full_attention`/QSA), `hidden_size=2048`, `hc_count=4` (4 residual streams, `hc_hidden_size=8192`), `hc_lowrank=256`, `vocab_size=248320`, `tie_word_embeddings=false`, `max_position_embeddings=1048576`, `rms_norm_eps=1e-6`.
  - Vision tower: `qwen4_moe_vision` — 27-layer ViT, `hidden_size=1152`, `intermediate_size=4304`, `num_heads=16` (`head_dim=72`), `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`, `out_hidden_size=2048`, `num_position_embeddings=2304` (48×48), `deepstack_visual_indexes=[]`.
  - MTP head: 1 layer (`mtp.layers.0`), QSA full attention + MoE + hyper-connections, shares `embed_tokens` and `lm_head`.
- **Total checkpoint**: **3,260 tensors**, **35,215,020,666 B** payload (**32.797 GiB**), **56.823B** logical weights, **7 safetensors shards** (`__metadata__ = {"format": "mlx"}`).
- **Special tokens** (`tokenizer_config.json` / `config.json` / `generation_config.json`):
  - Tokenizer: **Tiktoken BPE** (`tiktoken.model`, 248,044 base tokens + 276 reserved/special slots = `248320`; **no `tokenizer.json` shipped**).
  - `pad_token_id` / `bos_token_id` (`<|endoftext|>`): `248044`
  - `<|im_start|>`: `248045`, `<|im_end|>`: `248046` (`eos_token_id = [248046, 248044]`)
  - `<|vision_start|>`: `248053`, `<|vision_end|>`: `248054`, `<|vision_pad|>`: `248055`, `<|image_pad|>`: `248056`, `<|video_pad|>`: `248057`
  - `<tool_call>`: `248058`, `</tool_call>`: `248059`, `<think>`: `248068`, `</think>`: `248069`

### Shard Layout (Important for Partial / Offloaded Loading)

| Shard | Size (bytes) | Tensors | Contents |
|---|---:|---:|---|
| `model-00001-of-00007.safetensors` | 5,000,135,784 | 150 | PLE n-gram shards only (`50 × {weight,scales,biases}`) |
| `model-00002-of-00007.safetensors` | 5,000,135,846 | 150 | PLE n-gram shards only (`50 × {weight,scales,biases}`) |
| `model-00003-of-00007.safetensors` | 5,014,005,763 | 1,120 | Remaining 28 PLE shards (84), 7 PLE non-shard, 950 LM dense/norms, 16 MTP, **63 `vision_tower`** |
| `model-00004-of-00007.safetensors` | 5,101,663,561 | 1,540 | 1,143 LM dense/norms, 69 `switch_mlp`, 51 MTP, 7 PLE non-shard, **270 `vision_tower`** |
| `model-00005-of-00007.safetensors` | 5,133,842,457 | 102 | `switch_mlp` routed experts only |
| `model-00006-of-00007.safetensors` | 5,133,842,480 | 102 | `switch_mlp` routed experts only |
| `model-00007-of-00007.safetensors` | 4,831,851,600 | 96 | 87 `switch_mlp` routed experts, 9 MTP `switch_mlp` |

> **Loading tip**:
> - `vision_tower.*` (333 tensors, 0.832 GiB) lives **exclusively in shards 3 and 4**.
> - PLE n-gram shards (384 tensors, 11.921 GiB) live in **shards 1, 2, and 3** — shards 1 and 2 are 100% pure PLE n-gram shards and can be skipped from GPU RAM when SSD n-gram offload is active (reducing resident RAM from 32.8 GiB to 20.9 GiB).

### Quantization Matrix (Verified Across All 3,260 Tensors)

Every quantized module stores 3 tensors: `.weight` (`U32`), `.scales` (`BF16`), `.biases` (`BF16`) under MLX affine quantization where `packed_last_dim = logical_in * bits / 32` and `scales_last_dim = logical_in / group_size`.

| Format | Modules / Tensors | Logical Params | Storage | Exact Scope |
|---|---:|---:|---:|---|
| **Affine 4-bit, g=64** (default) | 123 mods (369 tensors) | 33.018B | 17.297 GiB | **Only** `switch_mlp.{gate,up,down}_proj` (40 LM layers + 1 MTP layer) |
| **Affine 4-bit, g=32** | 128 mods (384 tensors) | 20.480B | 11.921 GiB | **Only** `layers.1.ple.ple_embedding.ngram_embedding.shards.{0..127}` |
| **Affine 6-bit, g=64** | 1 mod (3 tensors) | 0.509B | 0.385 GiB | **Only** `language_model.lm_head` |
| **Affine 8-bit, g=128** | 123 mods (369 tensors) | 0.129B | 0.124 GiB | **Only** `mlp.shared_expert.{gate,up,down}_proj` (40 LM + 1 MTP) |
| **Affine 8-bit, g=64** | 501 mods (1,503 tensors) | 2.218B | 2.195 GiB | `embed_tokens`, all `hyper_connection` linears, all `linear_attn` linears, all `self_attn` + `indexer` linears, `shared_expert_gate`, `ple.{key,value}_proj`, `mtp.fc_{embedding,hidden}` |
| **Unquantized BF16** | 629 tensors | 0.470B | 0.875 GiB | All 333 `vision_tower.*`, all 41 `mlp.gate.weight`, all RMSNorms, all `conv1d.weight`, all DeltaNet `A_log`/`dt_bias`, `ple...weight_scale` |
| **Unquantized I64** | 3 tensors | 35 vals | 280 B | PLE `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes` |

**Total**: 876 quantized modules (2,628 tensors) + 632 unquantized tensors = **3,260 tensors**.

> **Storage by component**: Language backbone (excl. PLE shards) = **19.569 GiB** (2,467 tensors); PLE n-gram shards = **11.921 GiB** (384 tensors); PLE non-shard = **0.021 GiB** (14 tensors); Vision tower = **0.832 GiB** (333 tensors); MTP head = **0.475 GiB** (76 tensors).

---

## 2. `language_model` Core (`embed_tokens`, `lm_head`, MoE `mlp`)

### Hybrid Layer Schedule (`num_hidden_layers = 40`, `full_attention_interval = 4`)
- **`linear_attn` (30 layers)**: `0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38`
- **`self_attn` + QSA `indexer` (10 layers)**: `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`
- **PLE attached to (1 layer)**: 0-indexed layer **`1`** (`config.text_config.ple_layer_ids = [2]` is **1-indexed**)
- **No final `model.norm`**: `language_model.model.hyper_connection_mixer` collapses the 4 streams (`8192 -> 2048`) directly into `lm_head`.

### Core Tensor Table

| Key Pattern | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape |
|---|---:|---|---|---|---|
| `language_model.model.embed_tokens.*` | 1 | 8b/g64 | `U32[248320, 512]` | `[248320, 32]` | `[248320, 2048]` |
| `language_model.lm_head.*` | 1 | **6b/g64** | `U32[248320, 384]` | `[248320, 32]` | `[248320, 2048]` |
| `language_model.model.layers.{L}.mlp.gate.weight` | 40 | **BF16** | `BF16[256, 2048]` | — | `[256, 2048]` |
| `language_model.model.layers.{L}.mlp.switch_mlp.gate_proj.*` | 40 | 4b/g64 | `U32[256, 512, 256]` | `[256, 512, 32]` | `[256, 512, 2048]` |
| `language_model.model.layers.{L}.mlp.switch_mlp.up_proj.*` | 40 | 4b/g64 | `U32[256, 512, 256]` | `[256, 512, 32]` | `[256, 512, 2048]` |
| `language_model.model.layers.{L}.mlp.switch_mlp.down_proj.*` | 40 | 4b/g64 | `U32[256, 2048, 64]` | `[256, 2048, 8]` | `[256, 2048, 512]` |
| `language_model.model.layers.{L}.mlp.shared_expert.gate_proj.*` | 40 | **8b/g128** | `U32[512, 512]` | `[512, 16]` | `[512, 2048]` |
| `language_model.model.layers.{L}.mlp.shared_expert.up_proj.*` | 40 | **8b/g128** | `U32[512, 512]` | `[512, 16]` | `[512, 2048]` |
| `language_model.model.layers.{L}.mlp.shared_expert.down_proj.*` | 40 | **8b/g128** | `U32[2048, 128]` | `[2048, 4]` | `[2048, 512]` |
| `language_model.model.layers.{L}.mlp.shared_expert_gate.*` | 40 | 8b/g64 | `U32[1, 512]` | `[1, 32]` | `[1, 2048]` |

**MoE Semantics** (`num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `norm_topk_prob=true`):
- Router: `probs = softmax(x @ gate.weight.T, dtype=f32)`, `top8_vals, top8_idx = topk(probs, 8)`, normalize `top8_vals /= sum(top8_vals)`.
- Routed experts: SwiGLU (`silu(gate_proj(x)) * up_proj(x) -> down_proj`), weighted sum over top-8.
- Shared expert: `sigmoid(shared_expert_gate(x)) * shared_expert(x)`, added to routed output.

### RMSNorm Centering Rule (Empirically Verified on Shard Weights)

| Norm Class | Formula | Checkpoint Keys | Empirical Mean |
|---|---|---|---:|
| **`Qwen4MoeTextRMSNorm` (zero-centered)** | `rms_norm(x.f32()) * (1.0 + w.f32())` | `*.hc_norm`, `*.q_norm`, `*.k_norm`, `*.indexer.{q,k}_layernorm`, `*.ple.norm_{key,query,conv}`, `mtp.pre_fc_norm_{embedding,hidden}` | `-0.86` to `+3.18` (has negative entries down to `-6.5`) |
| **`Qwen4MoeTextRMSNormGated` (one-centered)** | `rms_norm(x.f32()).cast(x) * w * sigmoid(gate.f32())` | `*.linear_attn.norm` | `+0.9513` (`[+0.859, +1.039]`) |
| **Vision `LayerNorm` (standard affine)** | `fast::layer_norm(x, w, b, 1e-6)` | `vision_tower.blocks.*.norm{1,2}`, `vision_tower.merger.norm` | `+0.47` to `+0.60` |

> **Warning**: Applying standard `* w` instead of `* (1.0 + w)` to `Qwen4MoeTextRMSNorm` (especially `mtp.pre_fc_norm_embedding.weight`, whose mean is `-0.8562`) will corrupt/negate activations!

---

## 3. `hyper_connection` (Gated Residual Streams)

At backbone entry, `inputs_embeds` `[B, L, 2048]` is tiled `hc_count = 4` times along the last axis to `[B, L, 8192]`. Every decoder layer wraps both its attention block (`attn_hyper_connection`) and MoE MLP block (`mlp_hyper_connection`) with a `Qwen4MoeTextGatedResidual` (`use_combine=true`), and the model finishes with `language_model.model.hyper_connection_mixer` (`use_combine=false`).

| Key Pattern (`{prefix}` = `layers.{0..39}.{attn,mlp}_hyper_connection`, or `hyper_connection_mixer`) | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape |
|---|---:|---|---|---|---|
| `language_model.model.{prefix}.hc_norm.weight` | 81 | BF16 | `BF16[8192]` | — | `[8192]` (**group_size=2048**, `(1+w)`) |
| `language_model.model.{prefix}.input_mix_weight_down.*` | 81 | 8b/g64 | `U32[256, 2048]` | `[256, 128]` | `[256, 8192]` |
| `language_model.model.{prefix}.input_mix_weight_up.*` | 81 | 8b/g64 | `U32[8192, 64]` | `[8192, 4]` | `[8192, 256]` |
| `language_model.model.layers.{L}.{attn,mlp}_hyper_connection.block_inject_weight.*` | 80 | 8b/g64 | `U32[4, 2048]` | `[4, 128]` | `[4, 8192]` |

**Exact Forward Math** (`hc_count = 4`, `hidden_size = 2048`, `hc_lowrank = 256`):
1. `h_norm = group_rms_norm_1plusw(h, weight=hc_norm, group_size=2048, eps=1e-6)` — each of the 4 streams is RMS-normalized independently over its 2048 dims, then scaled by `(1 + hc_norm)`.
2. `w_mix = sigmoid(input_mix_weight_up(silu(input_mix_weight_down(h_norm) / 4.0)))` reshaped to `[B, L, 4, 2048]`.
3. `mixed_input = mean(w_mix * h_norm.reshape(B, L, 4, 2048), axis=-2)` -> `[B, L, 2048]` (fed into `linear_attn` / `self_attn` / `mlp`, or into `lm_head` for `hyper_connection_mixer`).
4. If `use_combine=true`:
   - `inj = 2.0 * sigmoid(block_inject_weight(h_norm) / 4.0)` -> `[B, L, 4]`.
   - `h_next = h + (block_out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(B, L, 8192)`.

---

## 4. `linear_attn` (Gated DeltaNet — 30 Layers)

Active on layers `L` where `(L + 1) % 4 != 0` (30 layers). Hyperparameters: `linear_num_key_heads=16`, `linear_key_head_dim=128` (`key_dim=2048`), `linear_num_value_heads=32`, `linear_value_head_dim=128` (`value_dim=4096`), `conv_dim = 2*2048 + 4096 = 8192`, `linear_conv_kernel_dim=4`, **`output_gate_type="sigmoid"`**, `mamba_ssm_dtype="float32"`.

| Key Pattern (`L` in 30 linear layers) | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape |
|---|---:|---|---|---|---|
| `language_model.model.layers.{L}.linear_attn.in_proj_qkv.*` | 30 | 8b/g64 | `U32[8192, 512]` | `[8192, 32]` | `[8192, 2048]` |
| `language_model.model.layers.{L}.linear_attn.in_proj_z.*` | 30 | 8b/g64 | `U32[4096, 512]` | `[4096, 32]` | `[4096, 2048]` |
| `language_model.model.layers.{L}.linear_attn.in_proj_a.*` | 30 | 8b/g64 | `U32[32, 512]` | `[32, 32]` | `[32, 2048]` |
| `language_model.model.layers.{L}.linear_attn.in_proj_b.*` | 30 | 8b/g64 | `U32[32, 512]` | `[32, 32]` | `[32, 2048]` |
| `language_model.model.layers.{L}.linear_attn.out_proj.*` | 30 | 8b/g64 | `U32[2048, 1024]` | `[2048, 64]` | `[2048, 4096]` |
| `language_model.model.layers.{L}.linear_attn.conv1d.weight` | 30 | BF16 | `BF16[8192, 4, 1]` | — | MLX Conv1d `[C, K, 1]`, `groups=8192` |
| `language_model.model.layers.{L}.linear_attn.A_log` | 30 | BF16 | `BF16[32]` | — | Cast to F32: `g = -exp(A_log.f32()) * softplus(a.f32() + dt_bias.f32())` |
| `language_model.model.layers.{L}.linear_attn.dt_bias` | 30 | BF16 | `BF16[32]` | — | `[32]` |
| `language_model.model.layers.{L}.linear_attn.norm.weight` | 30 | BF16 | `BF16[128]` | — | **One-centered** RMSNormGated with **`sigmoid(z)`** |

**Key Implementation Notes**:
- `conv1d.weight` is **already in MLX layout `[8192, 4, 1]`** (do NOT transpose!). Causal depthwise conv1d followed by `silu`, then split `[2048, 2048, 4096]` into `Q [B,L,16,128]`, `K [B,L,16,128]`, `V [B,L,32,128]` (GQA repeat `K`/`Q` ×2 to match 32 V heads inside gated delta rule, with L2 norm on Q and K).
- `beta = sigmoid(b)`. Recurrent state `S` has shape `[B, 32, 128, 128]` in `float32`; conv state stores last `kernel_size - 1 = 3` frames `[B, 3, 8192]`.
- Output gate uses **`sigmoid(z)`** (`output_gate_type: "sigmoid"` in `config.json`), NOT `silu(z)`!

---

## 5. `self_attn` & QSA `indexer` (10 Indexed Full-Attention Layers)

Active on layers `L in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`. Even though `config.json` names them `"full_attention"`, every one of these 10 layers carries a **Qwen Sparse Attention (QSA) Indexer** (`self_attn.indexer.*`).
Hyperparameters: `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `attention_bias=false`; RoPE: `partial_rotary_factor=0.25` (`rotary_dim=64`), `rope_theta=10_000_000`, `mrope_interleaved=true`, `mrope_section=[11, 11, 10]`; QSA indexer: `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_compress_ratio=4`, `indexer_budget=2048` (`512` compressed groups).

| Key Pattern (`L in {3,7,11,15,19,23,27,31,35,39}`) | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape |
|---|---:|---|---|---|---|
| `language_model.model.layers.{L}.self_attn.q_proj.*` | 10 | 8b/g64 | `U32[8192, 512]` | `[8192, 32]` | `[8192, 2048]` (`16 * 256 * 2` = Q + gate!) |
| `language_model.model.layers.{L}.self_attn.k_proj.*` | 10 | 8b/g64 | `U32[512, 512]` | `[512, 32]` | `[512, 2048]` (`2 * 256`) |
| `language_model.model.layers.{L}.self_attn.v_proj.*` | 10 | 8b/g64 | `U32[512, 512]` | `[512, 32]` | `[512, 2048]` (`2 * 256`) |
| `language_model.model.layers.{L}.self_attn.o_proj.*` | 10 | 8b/g64 | `U32[2048, 1024]` | `[2048, 64]` | `[2048, 4096]` (`16 * 256 -> 2048`) |
| `language_model.model.layers.{L}.self_attn.q_norm.weight` | 10 | BF16 | `BF16[256]` | — | Zero-centered `(1+w)` RMSNorm |
| `language_model.model.layers.{L}.self_attn.k_norm.weight` | 10 | BF16 | `BF16[256]` | — | Zero-centered `(1+w)` RMSNorm |
| `language_model.model.layers.{L}.self_attn.indexer.index_qk_proj.*` | 10 | 8b/g64 | `U32[640, 512]` | `[640, 32]` | `[640, 2048]` (`(4 + 1) * 128`) |
| `language_model.model.layers.{L}.self_attn.indexer.q_layernorm.weight` | 10 | BF16 | `BF16[128]` | — | Zero-centered `(1+w)` RMSNorm |
| `language_model.model.layers.{L}.self_attn.indexer.k_layernorm.weight` | 10 | BF16 | `BF16[128]` | — | Zero-centered `(1+w)` RMSNorm |

**Attention & Indexer Semantics**:
- **Output-gated Q projection**: `q_proj(x)` reshaped `[B, L, 16, 512]` is chunked in half along last dim -> `q [B, L, 16, 256]` and `gate [B, L, 16, 256]`. After SDPA (`scale = 256^-0.5`, GQA 16/2), `attn_out = attn_out.reshape(B, L, 4096) * sigmoid(gate.reshape(B, L, 4096))`, then `o_proj`.
- **Partial Interleaved M-RoPE** (`rotary_dim = 64`, `32` pairs):
  - `mrope_section = [11, 11, 10]` maps frequency pairs `0..32` as `T: 0,3,6,...,30` (11), `H: 1,4,7,...,31` (11), `W: 2,5,8,...,29` (10); duplicated via `cat([f, f], -1)` to 64 dims. Applied to `q[..., :64]` and `k[..., :64]` (and identically to indexer `q_idx[..., :64]` and compressed `k_idx[..., :64]`).
- **QSA Indexer**:
  - Splits `index_qk_proj(x)` into `q_idx [B, L, 4, 128]` (`q_layernorm` + M-RoPE) and `k_idx [B, L, 128]`.
  - Non-overlapping groups of `compress_ratio = 4` consecutive valid keys are averaged in F32 -> `k_layernorm` -> rotated with the **group-start** M-RoPE `(cos[g*4], sin[g*4])`. Unfinished tail (`< 4` tokens) is cached and always included outside budget.
  - Group score: `sum_h(relu(q_idx @ k_compressed.T)) / sqrt(128)`. Top `2048 / 4 = 512` causal complete groups expand to `<= 2048` KV indices (plus up to 3 tail tokens). When total KV length `<= 2048`, all causal tokens fit within budget (exact dense causal attention!).

---

## 6. `ple` (Per-Layer N-Gram Embedding — Layer 1 Only)

> **Critical Indexing Note**: `config.text_config.ple_layer_ids = [2]` is **1-indexed** (`layer_idx + 1 in ple_layer_ids`), so PLE resides on **0-indexed `language_model.model.layers.1.ple`** (a `linear_attention` layer) and runs **before** `attn_hyper_connection`: `h = h + ple(h, ple_input_ids, cache)`.

Hyperparameters: `ple_embed_dim=2048`, `ngram_size=3` (bigrams + trigrams, `context_len=2`), `heads_per_ngram=8` (`ngram_heads = (3-1)*8 = 16`, `head_dim = 2048/16 = 128`), `ngram_vocab_size_base=10_000_000`, `make_ngram_vocab_size_divisible_by=512`, `split_ngram_parts=128`, `ple_conv_kernel_size=4`, `conv_dilation = ngram_size = 3`.

| Key (`prefix = language_model.model.layers.1.ple`) | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape / Exact Value |
|---|---:|---|---|---|---|
| `{prefix}.ple_embedding.ngram_embedding.shards.{0..127}.*` | 128 | **4b/g32** | `U32[1250028, 16]` | `[1250028, 4]` | `[1250028, 128]` each; **160,003,584 total rows** |
| `{prefix}.ple_embedding.ngram_embedding.weight_scale` | 1 | BF16 | `BF16[1]` | — | Exact value: **`[1.0]`** |
| `{prefix}.ple_embedding.layer_multipliers` | 1 | **I64** | `I64[3]` | — | `[23703573157769, 20109073645365, 8052911324071]` |
| `{prefix}.ple_embedding.ngram_heads_vocab_sizes` | 1 | **I64** | `I64[16]` | — | 16 primes after `9999999`: `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]` (sum = `160,003,086`, padded to multiple of `512` = `160,003,584 = 128 × 1,250,028`) |
| `{prefix}.ple_embedding.ngram_heads_offsets` | 1 | **I64** | `I64[16]` | — | Exclusive prefix sum of `vocab_sizes`: `[0, 10000019, 20000098, ..., 150002747]` |
| `{prefix}.key_proj.*` | 1 | 8b/g64 | `U32[8192, 512]` | `[8192, 32]` | `[8192, 2048]` |
| `{prefix}.value_proj.*` | 1 | 8b/g64 | `U32[2048, 512]` | `[2048, 32]` | `[2048, 2048]` |
| `{prefix}.norm_key.weight` | 1 | BF16 | `BF16[8192]` | — | Grouped `(1+w)` RMSNorm (`group_size=2048`) |
| `{prefix}.norm_query.weight` | 1 | BF16 | `BF16[8192]` | — | Grouped `(1+w)` RMSNorm (`group_size=2048`) |
| `{prefix}.norm_conv.weight` | 1 | BF16 | `BF16[8192]` | — | Grouped `(1+w)` RMSNorm (`group_size=2048`) |
| `{prefix}.conv1d.weight` | 1 | BF16 | `BF16[8192, 4, 1]` | — | MLX Conv1d `[8192, 4, 1]`, `groups=8192`, **`dilation=3`** |

**PLE Forward & Cache Semantics**:
1. Maintain 2 extra cache slots on layer 1 (in addition to DeltaNet's conv + recurrent state):
   - N-gram token history window (`context_len = 2` prior `i64` token IDs, initialized with `eos_token_id = 248044`).
   - PLE dilated conv1d state (`short_conv_state_len = (4 - 1) * 3 = 9` frames of `[B, 9, 8192]`).
2. N-gram hashing (`t` = shifted token history with EOS-reset boundaries):
   - Bigram (`ngram=2`, heads `0..8`): `hash2 = (t[0] * M[0]) ^ (t[1] * M[1])`, `idx = (hash2 % vocab_sizes[0..8]) + offsets[0..8]` (note unsigned/Python non-negative remainder `%`).
   - Trigram (`ngram=3`, heads `8..16`): `hash3 = hash2 ^ (t[2] * M[2])`, `idx = (hash3 % vocab_sizes[8..16]) + offsets[8..16]`.
   - Gather 16 rows of dim 128 from the 128 sharded tables (`shard = idx / 1250028`, `local = idx % 1250028`), multiply by `weight_scale` (`1.0`), flatten to `emb [B, L, 2048]`.
   - **Multimodal note**: `ple_input_ids` uses the **original `input_ids`** (including `<|image_pad|>` = `248056` tokens), NOT reversed embeddings.
3. Per-stream gated value + dilated causal conv:
   - `k = norm_key(key_proj(emb)).reshape(B, L, 4, 2048)`, `q = norm_query(h).reshape(B, L, 4, 2048)`, `v = value_proj(emb)`.
   - `g = sum(k * q, axis=-1, keepdim=true) / sqrt(2048)`, `g = sign(g) * sqrt(max(|g|, 1e-6))`, `gv = sigmoid(g) * v.unsqueeze(-2)` -> flatten `[B, L, 8192]`.
   - `out = gv + silu(causal_dilated_conv1d(norm_conv(gv), dilation=3))`.

---

## 7. `mtp` (Multi-Token Prediction — 76 Tensors, 0.475 GiB)

1 MTP layer (`mtp.layers.0`), `hybrid=true`, `layer_types=["full_attention"]` (uses QSA `indexer` + MoE + hyper-connections), `mtp_use_dedicated_embeddings=false` (shares `language_model.model.embed_tokens` and `language_model.lm_head`).

| Key Pattern | Count | Quant | Weight Shape (`dtype`) | Scales / Biases (`BF16`) | Logical Shape |
|---|---:|---|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | 1 | BF16 | `BF16[2048]` | — | `(1+w)` RMSNorm over `2048` |
| `mtp.pre_fc_norm_hidden.weight` | 1 | BF16 | `BF16[8192]` | — | **Global** `(1+w)` RMSNorm over all `8192` dims (NOT grouped!) |
| `mtp.fc_embedding.*` | 1 | 8b/g64 | `U32[2048, 512]` | `[2048, 32]` | `[2048, 2048]` |
| `mtp.fc_hidden.*` | 1 | 8b/g64 | `U32[2048, 512]` | `[2048, 32]` | `[2048, 2048]` (applied **per stream** to `[B,L,4,2048]`) |
| `mtp.layers.0.attn_hyper_connection.*` | 10 | 8b/g64 + BF16 | Same as LM `attn_hyper_connection` | Same | Same |
| `mtp.layers.0.mlp_hyper_connection.*` | 10 | 8b/g64 + BF16 | Same as LM `mlp_hyper_connection` | Same | Same |
| `mtp.layers.0.self_attn.*` (+ `indexer.*`) | 19 | 8b/g64 + BF16 | Same as LM `self_attn` + `indexer` | Same | Same |
| `mtp.layers.0.mlp.gate.weight` | 1 | **BF16** | `BF16[256, 2048]` | — | `[256, 2048]` |
| `mtp.layers.0.mlp.switch_mlp.*` | 9 | 4b/g64 | Same as LM `switch_mlp` | Same | Same |
| `mtp.layers.0.mlp.shared_expert.*` | 9 | **8b/g128** | Same as LM `shared_expert` | Same | Same |
| `mtp.layers.0.mlp.shared_expert_gate.*` | 3 | 8b/g64 | `U32[1, 512]` | `[1, 32]` | `[1, 2048]` |
| `mtp.hyper_connection_mixer.*` | 7 | 8b/g64 + BF16 | Same as LM `hyper_connection_mixer` | Same | Collapses `[B,L,8192] -> [B,L,2048]` |

**MTP Input Fusion & Autoregressive Drafting Semantics**:
1. Target backbone must expose its **pre-mixer 4-stream hidden state** `h_target: [B, L, 8192]` (output of layer 39, **before** `language_model.model.hyper_connection_mixer`).
2. `e = fc_embedding(pre_fc_norm_embedding(embed_tokens(next_token)))` -> `[B, L, 2048]`.
3. `h_s = fc_hidden(pre_fc_norm_hidden(h_target).reshape(B, L, 4, 2048))` -> `[B, L, 4, 2048]` (global RMSNorm over 8192, then independent per-stream linear `2048 -> 2048`).
4. `h_fused = (e.unsqueeze(-2) + h_s).reshape(B, L, 8192)`.
5. Run `mtp.layers.0` (with its own `QSAKVCache`) -> `h_mtp_hc [B, L, 8192]`.
6. Draft logits: `lm_head(mtp.hyper_connection_mixer(h_mtp_hc))`. For multi-step drafting (default up to 3 drafts / block size 4), feed `h_mtp_hc` and the sampled draft token back into step 2.

---

## 8. `vision_tower` (`qwen4_moe_vision` — 333 BF16 Tensors, 0.832 GiB)

All 333 tensors are **unquantized BF16** and reside exclusively in shards 3 (63 tensors) and 4 (270 tensors). There are **0 DeepStack mergers** (`deepstack_visual_indexes = []`).

| Key Pattern | Count | Dtype | Exact Shape | Notes |
|---|---:|---|---|---|
| `vision_tower.patch_embed.proj.weight` | 1 | BF16 | `[1152, 2, 16, 16, 3]` | MLX NDHWC Conv3d `[out, T_p, P_h, P_w, C]`; `moveaxis(4,1).reshape(1152, 1536)` for patch GEMM |
| `vision_tower.patch_embed.proj.bias` | 1 | BF16 | `[1152]` | |
| `vision_tower.pos_embed.weight` | 1 | BF16 | `[2304, 1152]` | `48 × 48` learned 2D grid, bilinear `align_corners=true` interpolation |
| `vision_tower.blocks.{0..26}.norm1.{weight,bias}` | 27×2 | BF16 | `[1152]` | Standard LayerNorm (`eps=1e-6`) |
| `vision_tower.blocks.{0..26}.attn.qkv.weight` | 27 | BF16 | `[3456, 1152]` | `[3 * 16 * 72, 1152]` (Q, K, V blocks) |
| `vision_tower.blocks.{0..26}.attn.qkv.bias` | 27 | BF16 | `[3456]` | |
| `vision_tower.blocks.{0..26}.attn.proj.weight` | 27 | BF16 | `[1152, 1152]` | |
| `vision_tower.blocks.{0..26}.attn.proj.bias` | 27 | BF16 | `[1152]` | |
| `vision_tower.blocks.{0..26}.norm2.{weight,bias}` | 27×2 | BF16 | `[1152]` | Standard LayerNorm (`eps=1e-6`) |
| `vision_tower.blocks.{0..26}.mlp.linear_fc1.weight` | 27 | BF16 | `[4304, 1152]` | Activation: **`gelu_pytorch_tanh`** (`nn::gelu_approximate`) |
| `vision_tower.blocks.{0..26}.mlp.linear_fc1.bias` | 27 | BF16 | `[4304]` | |
| `vision_tower.blocks.{0..26}.mlp.linear_fc2.weight` | 27 | BF16 | `[1152, 4304]` | |
| `vision_tower.blocks.{0..26}.mlp.linear_fc2.bias` | 27 | BF16 | `[1152]` | |
| `vision_tower.merger.norm.{weight,bias}` | 2 | BF16 | `[1152]` | **Pre-shuffle** LayerNorm (`use_postshuffle_norm=false`, `eps=1e-6`) |
| `vision_tower.merger.linear_fc1.{weight,bias}` | 2 | BF16 | `[4608, 4608]` / `[4608]` | `4 * 1152 = 4608`; activation: **exact `nn::gelu`** |
| `vision_tower.merger.linear_fc2.{weight,bias}` | 2 | BF16 | `[2048, 4608]` / `[2048]` | Projects directly to LM `hidden_size = 2048` |

**Vision Preprocessing & Forward Contract** (implemented in crate `qwen4-vision`):
- Image preprocessor (`Qwen2VLImageProcessorFast`): `patch_size=16`, `temporal_patch_size=2`, `merge_size=2` (`factor=32`), `shortest_edge=65536`, `longest_edge=16777216`, `mean=[0.5,0.5,0.5]`, `std=[0.5,0.5,0.5]`. Single images are duplicated `temporal_patch_size=2` times.
- Patches are ordered in **spatial-merge-block order** `(t, bh, bw, mh, mw)` with flat patch layout `(C, T_p, P_h, P_w)` (`1536` floats/patch).
- 2D axial vision RoPE: `head_dim=72`, `spatial_dim=36`, `inv_freq` of length 18 (`theta=10000.0`), applied in F32 to Q and K before per-frame block-diagonal non-causal SDPA (`cu_seqlens` splits each `(t, h, w)` into `t` independent segments of `h * w` tokens).
- Output `[sum(t*h*w) / 4, 2048]` replaces `<|image_pad|>` (`248056`) / `<|video_pad|>` (`248057`) embeddings in `inputs_embeds` **before** tiling ×4 for hyper-connections, while 3D M-RoPE `position_ids [3, B, L]` and `mrope_position_deltas` come from `get_rope_index`.

---

## 9. Implementation Pitfalls Checklist (For ms002 & ms003)

1. **Zero-centered vs One-centered Norms**: All `Qwen4MoeTextRMSNorm` weights use `(1.0 + w)`; ONLY `linear_attn.norm.weight` uses `w` directly; `vision_tower` uses standard affine `LayerNorm`.
2. **MTP `pre_fc_norm_hidden` is GLOBAL over 8192**, whereas `hc_norm` and `ple.norm_{key,query,conv}` are **GROUPED** with `group_size=2048`.
3. **1-indexed `ple_layer_ids`**: `[2]` in `config.json` maps to 0-indexed `layers.1.ple`.
4. **Mixed quantization group sizes**: `switch_mlp` = `4b/g64`, PLE shards = `4b/g32`, `lm_head` = `6b/g64`, `shared_expert` = `8b/g128`, all other quantized linears + `embed_tokens` = `8b/g64`, `mlp.gate` = unquantized `BF16`. Always read per-module overrides from `config.json["quantization"]`!
5. **DeltaNet output gate is `sigmoid`**, not `silu` (`output_gate_type: "sigmoid"`).
6. **Pre-transposed MLX conv weights**: `linear_attn.conv1d.weight [8192,4,1]`, `ple.conv1d.weight [8192,4,1]`, and `vision_tower.patch_embed.proj.weight [1152,2,16,16,3]` are already in MLX channel-last layout.
7. **No `tokenizer.json`**: Checkpoint uses `tiktoken.model` + `tokenizer_config.json` + Python segment encoder (`encoding_qwen4.py`).
