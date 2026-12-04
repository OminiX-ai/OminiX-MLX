//! `qwen4_moe_vision` — 27-layer ViT encoder matching exact `vision_tower.*` checkpoint keys.
//!
//! Architecture verified against `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (333 unquantized BF16
//! tensors across shards 3 and 4), HuggingFace `Qwen4MoeVisionModel`, and `mlx-vlm`.
//!
//! ```text
//! pixel_values [N, 1536] (spatial-merge-block ordered, flat C*T_p*P*P)
//!   |-> PatchEmbed (Conv3d kernel=stride=(2,16,16) as GEMM) -> [N, 1152]
//!   |-> + fast_pos_embed_interpolate(48x48 bilinear align_corners=true)
//!   |-> 27 x VisionBlock:
//!   |     norm1 (LN 1e-6) -> QKV -> 2D Axial RoPE (head_dim=72, theta=10000)
//!   |       -> per-frame cu_seqlens SDPA -> proj -> residual
//!   |     norm2 (LN 1e-6) -> fc1 (4304) -> gelu_pytorch_tanh -> fc2 (1152) -> residual
//!   |-> PatchMerger (pre-shuffle LN [1152] -> reshape [N/4, 4608]
//!                    -> fc1 [4608] -> exact GELU -> fc2 [2048])
//!   |-> visual_embeds [N/4, 2048]
//! ```

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mlx_rs::{fast, nn, ops, Array, Dtype};
use serde::Deserialize;

use crate::config::VisionConfig;
use crate::error::{Error, Result};
use crate::mrope::rotate_half;

/// Top-level safetensors key prefix in `Qwen4-35B-A3B` MLX checkpoints.
pub const VISION_PREFIX: &str = "vision_tower";

/// Output of [`Qwen4VisionTower::forward_with_hidden`].
#[derive(Debug)]
pub struct VisionOutput {
    /// Pre-merger ViT block output `[N_patches, hidden_size]`.
    pub last_hidden_state: Array,
    /// Post-merger visual token embeddings `[N_patches / merge^2, out_hidden_size]`.
    pub pooler_output: Array,
    /// Visual token count per entry in `grid_thw` (sum equals `pooler_output.shape()[0]`).
    pub split_sizes: Vec<i32>,
}

/// Return the exact sorted list of checkpoint tensor keys expected under `vision_tower.*`.
///
/// For the default `Qwen4-35B-A3B` config (`depth = 27`, no DeepStack), this returns **333** keys.
pub fn expected_tensor_keys(cfg: &VisionConfig) -> Vec<String> {
    let mut keys = Vec::with_capacity(9 + cfg.depth * 12);
    keys.push(format!("{VISION_PREFIX}.patch_embed.proj.weight"));
    keys.push(format!("{VISION_PREFIX}.patch_embed.proj.bias"));
    keys.push(format!("{VISION_PREFIX}.pos_embed.weight"));

    for i in 0..cfg.depth {
        let p = format!("{VISION_PREFIX}.blocks.{i}");
        keys.push(format!("{p}.norm1.weight"));
        keys.push(format!("{p}.norm1.bias"));
        keys.push(format!("{p}.attn.qkv.weight"));
        keys.push(format!("{p}.attn.qkv.bias"));
        keys.push(format!("{p}.attn.proj.weight"));
        keys.push(format!("{p}.attn.proj.bias"));
        keys.push(format!("{p}.norm2.weight"));
        keys.push(format!("{p}.norm2.bias"));
        keys.push(format!("{p}.mlp.linear_fc1.weight"));
        keys.push(format!("{p}.mlp.linear_fc1.bias"));
        keys.push(format!("{p}.mlp.linear_fc2.weight"));
        keys.push(format!("{p}.mlp.linear_fc2.bias"));
    }

    keys.push(format!("{VISION_PREFIX}.merger.norm.weight"));
    keys.push(format!("{VISION_PREFIX}.merger.norm.bias"));
    keys.push(format!("{VISION_PREFIX}.merger.linear_fc1.weight"));
    keys.push(format!("{VISION_PREFIX}.merger.linear_fc1.bias"));
    keys.push(format!("{VISION_PREFIX}.merger.linear_fc2.weight"));
    keys.push(format!("{VISION_PREFIX}.merger.linear_fc2.bias"));

    keys.sort();
    keys
}

fn take_checked(
    weights: &mut HashMap<String, Array>,
    key: &str,
    expected_shape: &[i32],
) -> Result<Array> {
    let arr = weights
        .remove(key)
        .ok_or_else(|| Error::WeightNotFound(key.to_string()))?;
    if arr.shape() != expected_shape {
        return Err(Error::ShapeMismatch {
            key: key.to_string(),
            expected: expected_shape.to_vec(),
            actual: arr.shape().to_vec(),
        });
    }
    Ok(arr)
}

/// Standard affine LayerNorm (`eps = 1e-6`).
#[derive(Debug)]
pub struct VisionLayerNorm {
    pub weight: Array,
    pub bias: Array,
    pub eps: f32,
}

impl VisionLayerNorm {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dim: i32,
        eps: f32,
    ) -> Result<Self> {
        let weight = take_checked(weights, &format!("{prefix}.weight"), &[dim])?;
        let bias = take_checked(weights, &format!("{prefix}.bias"), &[dim])?;
        Ok(Self { weight, bias, eps })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::layer_norm(x, Some(&self.weight), Some(&self.bias), self.eps)?)
    }
}

/// Dense linear projection with bias (`y = x @ W^T + b`).
#[derive(Debug)]
pub struct VisionLinear {
    pub weight: Array,
    pub bias: Array,
}

impl VisionLinear {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        out_features: i32,
        in_features: i32,
    ) -> Result<Self> {
        let weight = take_checked(
            weights,
            &format!("{prefix}.weight"),
            &[out_features, in_features],
        )?;
        let bias = take_checked(weights, &format!("{prefix}.bias"), &[out_features])?;
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(ops::addmm(&self.bias, x, self.weight.t(), None, None)?)
    }
}

/// 3D Conv Patch Embedding (`kernel_size = stride = [temporal_patch_size, patch_size, patch_size]`).
///
/// Since `stride == kernel_size`, the Conv3d over pre-patchified inputs `[N, C*T_p*P*P]` is
/// mathematically identical to a single GEMM `patches @ weight_flat.T + bias`.
///
/// Accepts both MLX safetensors layout `[hidden_size, T_p, P, P, C]` (canonical in
/// `Qwen4-35B-A3B-oQ4e-mtp`) and PyTorch layout `[hidden_size, C, T_p, P, P]`.
#[derive(Debug)]
pub struct PatchEmbed {
    /// Weight normalized to `[hidden_size, C * T_p * P * P]` with inner axis order `(C, T_p, P, P)`.
    pub weight_flat: Array,
    pub bias: Array,
    pub in_channels: i32,
    pub temporal_patch_size: i32,
    pub patch_size: i32,
    pub hidden_size: i32,
}

impl PatchEmbed {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &VisionConfig,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.proj.weight");
        let raw_w = weights
            .remove(&w_key)
            .ok_or_else(|| Error::WeightNotFound(w_key.clone()))?;
        let bias = take_checked(weights, &format!("{prefix}.proj.bias"), &[cfg.hidden_size])?;

        let mlx_shape = [
            cfg.hidden_size,
            cfg.temporal_patch_size,
            cfg.patch_size,
            cfg.patch_size,
            cfg.in_channels,
        ];
        let pt_shape = [
            cfg.hidden_size,
            cfg.in_channels,
            cfg.temporal_patch_size,
            cfg.patch_size,
            cfg.patch_size,
        ];
        let patch_dim = cfg.patch_dim();

        let weight_flat = if raw_w.shape() == mlx_shape {
            // MLX NDHWC [out, T_p, P_h, P_w, C] -> [out, C, T_p, P_h, P_w] -> [out, patch_dim]
            raw_w
                .transpose_axes(&[0, 4, 1, 2, 3])?
                .reshape(&[cfg.hidden_size, patch_dim])?
        } else if raw_w.shape() == pt_shape {
            raw_w.reshape(&[cfg.hidden_size, patch_dim])?
        } else {
            return Err(Error::ShapeMismatch {
                key: w_key,
                expected: mlx_shape.to_vec(),
                actual: raw_w.shape().to_vec(),
            });
        };

        Ok(Self {
            weight_flat,
            bias,
            in_channels: cfg.in_channels,
            temporal_patch_size: cfg.temporal_patch_size,
            patch_size: cfg.patch_size,
            hidden_size: cfg.hidden_size,
        })
    }

    pub fn dtype(&self) -> Dtype {
        self.weight_flat.dtype()
    }

    /// Project patchified pixels `[N, patch_dim]` (or 5D `[N, C, T_p, P, P]`) to `[N, hidden_size]`.
    pub fn forward(&self, pixel_values: &Array) -> Result<Array> {
        let patch_dim = self.in_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size;
        let flat = match pixel_values.shape() {
            [n, d] if *d == patch_dim => pixel_values.clone(),
            [n, c, tp, ph, pw]
                if *c == self.in_channels
                    && *tp == self.temporal_patch_size
                    && *ph == self.patch_size
                    && *pw == self.patch_size =>
            {
                pixel_values.reshape(&[*n, patch_dim])?
            }
            [n, tp, ph, pw, c]
                if *c == self.in_channels
                    && *tp == self.temporal_patch_size
                    && *ph == self.patch_size
                    && *pw == self.patch_size =>
            {
                pixel_values
                    .transpose_axes(&[0, 4, 1, 2, 3])?
                    .reshape(&[*n, patch_dim])?
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "PatchEmbed expected [N, {patch_dim}] or 5D patch tensor, got {other:?}"
                )));
            }
        };
        let x = flat.as_dtype(self.weight_flat.dtype())?;
        Ok(ops::addmm(&self.bias, &x, self.weight_flat.t(), None, None)?)
    }
}

/// 2D Axial Vision Rotary Position Embedding (`spatial_dim = head_dim / 2`, `theta = 10_000.0`).
#[derive(Debug, Clone)]
pub struct VisionRotaryEmbedding {
    pub inv_freq: Vec<f32>,
    pub head_dim: i32,
}

impl VisionRotaryEmbedding {
    pub fn new(head_dim: i32, theta: f32) -> Result<Self> {
        if head_dim <= 0 || head_dim % 4 != 0 {
            return Err(Error::InvalidInput(format!(
                "vision head_dim ({head_dim}) must be a positive multiple of 4"
            )));
        }
        let spatial_dim = (head_dim / 2) as usize;
        let half_spatial = spatial_dim / 2;
        let inv_freq = (0..half_spatial)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();
        Ok(Self { inv_freq, head_dim })
    }

    /// Compute `(cos, sin)` of shape `[N_total, 1, head_dim]` in `float32` for packed `grid_thw`
    /// in spatial-merge-block patch order.
    pub fn compute_cos_sin(
        &self,
        grid_thw: &[[i32; 3]],
        spatial_merge_size: i32,
    ) -> Result<(Array, Array)> {
        let total_tokens: usize = grid_thw
            .iter()
            .map(|&[t, h, w]| (t * h * w) as usize)
            .sum();
        let half_dim = (self.head_dim / 2) as usize; // 2 * inv_freq.len()
        let full_dim = self.head_dim as usize;
        let mut angles = Vec::with_capacity(total_tokens * full_dim);

        for &[t, h, w] in grid_thw {
            let bh_cnt = h / spatial_merge_size;
            let bw_cnt = w / spatial_merge_size;
            let frame_len = (h * w) as usize;
            let mut frame_angles = Vec::with_capacity(frame_len * full_dim);

            for bh in 0..bh_cnt {
                for bw in 0..bw_cnt {
                    for mh in 0..spatial_merge_size {
                        let row = (bh * spatial_merge_size + mh) as f32;
                        for mw in 0..spatial_merge_size {
                            let col = (bw * spatial_merge_size + mw) as f32;
                            // First half: [row * inv_freq, col * inv_freq] (length head_dim/2),
                            // duplicated to head_dim for NeoX rotate_half.
                            let start = frame_angles.len();
                            for &f in &self.inv_freq {
                                frame_angles.push(row * f);
                            }
                            for &f in &self.inv_freq {
                                frame_angles.push(col * f);
                            }
                            debug_assert_eq!(frame_angles.len() - start, half_dim);
                            for k in 0..half_dim {
                                let v = frame_angles[start + k];
                                frame_angles.push(v);
                            }
                        }
                    }
                }
            }

            for _ in 0..t {
                angles.extend_from_slice(&frame_angles);
            }
        }

        let angles_arr = Array::from_slice(&angles, &[total_tokens as i32, 1, self.head_dim]);
        Ok((angles_arr.cos()?, angles_arr.sin()?))
    }
}

/// Apply 2D axial vision RoPE to `q` and `k` (`[N, num_heads, head_dim]`) in `float32`,
/// casting back to their original dtype (matches `apply_rotary_pos_emb_vision`).
pub fn apply_rotary_pos_emb_vision(
    q: &Array,
    k: &Array,
    cos: &Array,
    sin: &Array,
) -> Result<(Array, Array)> {
    let q_dtype = q.dtype();
    let k_dtype = k.dtype();
    let q_f32 = q.as_dtype(Dtype::Float32)?;
    let k_f32 = k.as_dtype(Dtype::Float32)?;

    let q_rot = q_f32
        .multiply(cos)?
        .add(&rotate_half(&q_f32)?.multiply(sin)?)?
        .as_dtype(q_dtype)?;
    let k_rot = k_f32
        .multiply(cos)?
        .add(&rotate_half(&k_f32)?.multiply(sin)?)?
        .as_dtype(k_dtype)?;
    Ok((q_rot, k_rot))
}

/// Compute cumulative per-frame attention boundaries `cu_seqlens` (`[num_frames + 1]`).
///
/// Each `(t, h, w)` entry contributes `t` independent full-attention segments of length `h * w`.
pub fn compute_vision_cu_seqlens(grid_thw: &[[i32; 3]]) -> Vec<i32> {
    let mut cu = vec![0i32];
    let mut acc = 0i32;
    for &[t, h, w] in grid_thw {
        let frame_tokens = h * w;
        for _ in 0..t {
            acc += frame_tokens;
            cu.push(acc);
        }
    }
    cu
}

/// Multi-head full self-attention per frame segment (`cu_seqlens`) with 2D axial RoPE.
#[derive(Debug)]
pub struct VisionAttention {
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub qkv: VisionLinear,
    pub proj: VisionLinear,
}

impl VisionAttention {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &VisionConfig,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let qkv = VisionLinear::from_weights(weights, &format!("{prefix}.qkv"), 3 * hidden, hidden)?;
        let proj = VisionLinear::from_weights(weights, &format!("{prefix}.proj"), hidden, hidden)?;
        Ok(Self {
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            qkv,
            proj,
        })
    }

    pub fn forward(
        &self,
        x: &Array,
        cu_seqlens: &[i32],
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let seq_len = x.shape()[0];
        let hidden = x.shape()[1];

        // [N, 3 * hidden] -> [N, 3, num_heads, head_dim] -> split Q, K, V [N, num_heads, head_dim]
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[seq_len, 3, self.num_heads, self.head_dim])?;
        let parts = ops::split(&qkv, 3, 1)?;
        let q = parts[0].reshape(&[seq_len, self.num_heads, self.head_dim])?;
        let k = parts[1].reshape(&[seq_len, self.num_heads, self.head_dim])?;
        let v = parts[2].reshape(&[seq_len, self.num_heads, self.head_dim])?;

        let (q, k) = apply_rotary_pos_emb_vision(&q, &k, cos, sin)?;

        // [1, num_heads, N, head_dim]
        let q = q
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = k
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[1, seq_len, self.num_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let attn_out = if cu_seqlens.len() <= 2 {
            // Single frame/image fast path
            fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None)?
        } else {
            let split_pts = &cu_seqlens[1..cu_seqlens.len() - 1];
            let qs = ops::split_sections(&q, split_pts, 2)?;
            let ks = ops::split_sections(&k, split_pts, 2)?;
            let vs = ops::split_sections(&v, split_pts, 2)?;
            let mut seg_outs = Vec::with_capacity(qs.len());
            for ((qi, ki), vi) in qs.iter().zip(ks.iter()).zip(vs.iter()) {
                seg_outs.push(fast::scaled_dot_product_attention(
                    qi, ki, vi, self.scale, None,
                )?);
            }
            let refs: Vec<&Array> = seg_outs.iter().collect();
            ops::concatenate_axis(&refs, 2)?
        };

        let merged = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[seq_len, hidden])?;
        self.proj.forward(&merged)
    }
}

/// Vision MLP: `linear_fc1` -> `gelu_pytorch_tanh` (or `gelu`) -> `linear_fc2`.
#[derive(Debug)]
pub struct VisionMlp {
    pub linear_fc1: VisionLinear,
    pub linear_fc2: VisionLinear,
    pub use_tanh_approx: bool,
}

impl VisionMlp {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &VisionConfig,
    ) -> Result<Self> {
        let linear_fc1 = VisionLinear::from_weights(
            weights,
            &format!("{prefix}.linear_fc1"),
            cfg.intermediate_size,
            cfg.hidden_size,
        )?;
        let linear_fc2 = VisionLinear::from_weights(
            weights,
            &format!("{prefix}.linear_fc2"),
            cfg.hidden_size,
            cfg.intermediate_size,
        )?;
        let use_tanh_approx = cfg.hidden_act == "gelu_pytorch_tanh"
            || cfg.hidden_act == "gelu_new"
            || cfg.hidden_act == "gelu_approx";
        Ok(Self {
            linear_fc1,
            linear_fc2,
            use_tanh_approx,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.linear_fc1.forward(x)?;
        let dtype = h.dtype();
        let act = if self.use_tanh_approx {
            nn::gelu_approximate(&h)?
        } else {
            nn::gelu(&h)?
        }
        .as_dtype(dtype)?;
        self.linear_fc2.forward(&act)
    }
}

/// One ViT transformer block: pre-norm attention + pre-norm MLP.
#[derive(Debug)]
pub struct VisionBlock {
    pub norm1: VisionLayerNorm,
    pub attn: VisionAttention,
    pub norm2: VisionLayerNorm,
    pub mlp: VisionMlp,
}

impl VisionBlock {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &VisionConfig,
    ) -> Result<Self> {
        Ok(Self {
            norm1: VisionLayerNorm::from_weights(
                weights,
                &format!("{prefix}.norm1"),
                cfg.hidden_size,
                cfg.layer_norm_eps,
            )?,
            attn: VisionAttention::from_weights(weights, &format!("{prefix}.attn"), cfg)?,
            norm2: VisionLayerNorm::from_weights(
                weights,
                &format!("{prefix}.norm2"),
                cfg.hidden_size,
                cfg.layer_norm_eps,
            )?,
            mlp: VisionMlp::from_weights(weights, &format!("{prefix}.mlp"), cfg)?,
        })
    }

    pub fn forward(
        &self,
        x: &Array,
        cu_seqlens: &[i32],
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let h = x.add(&self.attn.forward(&self.norm1.forward(x)?, cu_seqlens, cos, sin)?)?;
        let out = h.add(&self.mlp.forward(&self.norm2.forward(&h)?)?)?;
        Ok(out)
    }
}

/// Spatial PatchMerger projecting `merge^2` adjacent patches to `out_hidden_size`.
///
/// For `Qwen4-35B-A3B` (`use_postshuffle_norm = false`):
/// `norm` (`[1152]`) -> reshape `[N/4, 4608]` -> `linear_fc1 [4608, 4608]` -> exact `nn::gelu`
/// -> `linear_fc2 [2048, 4608]`.
#[derive(Debug)]
pub struct PatchMerger {
    pub norm: VisionLayerNorm,
    pub linear_fc1: VisionLinear,
    pub linear_fc2: VisionLinear,
    pub merged_hidden_size: i32,
    pub use_postshuffle_norm: bool,
}

impl PatchMerger {
    pub fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &VisionConfig,
        use_postshuffle_norm: bool,
    ) -> Result<Self> {
        let merged_hidden_size = cfg.merged_hidden_size();
        let norm_dim = if use_postshuffle_norm {
            merged_hidden_size
        } else {
            cfg.hidden_size
        };
        let norm =
            VisionLayerNorm::from_weights(weights, &format!("{prefix}.norm"), norm_dim, cfg.layer_norm_eps)?;
        let linear_fc1 = VisionLinear::from_weights(
            weights,
            &format!("{prefix}.linear_fc1"),
            merged_hidden_size,
            merged_hidden_size,
        )?;
        let linear_fc2 = VisionLinear::from_weights(
            weights,
            &format!("{prefix}.linear_fc2"),
            cfg.out_hidden_size,
            merged_hidden_size,
        )?;
        Ok(Self {
            norm,
            linear_fc1,
            linear_fc2,
            merged_hidden_size,
            use_postshuffle_norm,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let total = x.shape()[0] * x.shape()[1];
        if total % self.merged_hidden_size != 0 {
            return Err(Error::InvalidInput(format!(
                "merger input elements ({total}) not divisible by merged_hidden_size ({})",
                self.merged_hidden_size
            )));
        }
        let n_merged = total / self.merged_hidden_size;
        let normed = if self.use_postshuffle_norm {
            self.norm.forward(&x.reshape(&[n_merged, self.merged_hidden_size])?)?
        } else {
            self.norm.forward(x)?.reshape(&[n_merged, self.merged_hidden_size])?
        };
        let h = self.linear_fc1.forward(&normed)?;
        let dtype = h.dtype();
        // Exact GELU in PatchMerger (matches HF Qwen4MoeVisionPatchMerger & mlx-vlm PatchMerger)
        let act = nn::gelu(&h)?.as_dtype(dtype)?;
        self.linear_fc2.forward(&act)
    }
}

/// Complete `qwen4_moe_vision` encoder (`vision_tower.*`).
#[derive(Debug)]
pub struct Qwen4VisionTower {
    pub config: VisionConfig,
    pub patch_embed: PatchEmbed,
    /// Learned 2D position table `[num_position_embeddings, hidden_size]` (`[2304, 1152]`).
    pub pos_embed: Array,
    pub rotary_emb: VisionRotaryEmbedding,
    pub blocks: Vec<VisionBlock>,
    pub merger: PatchMerger,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

impl Qwen4VisionTower {
    /// Construct `Qwen4VisionTower` from a weight map containing exact `vision_tower.*` keys.
    ///
    /// Every tensor shape is checked against `config`.
    pub fn from_weights(weights: &mut HashMap<String, Array>, config: VisionConfig) -> Result<Self> {
        config.validate()?;
        let patch_embed = PatchEmbed::from_weights(
            weights,
            &format!("{VISION_PREFIX}.patch_embed"),
            &config,
        )?;
        let pos_embed = take_checked(
            weights,
            &format!("{VISION_PREFIX}.pos_embed.weight"),
            &[config.num_position_embeddings, config.hidden_size],
        )?;
        let rotary_emb = VisionRotaryEmbedding::new(config.head_dim(), config.vision_rope_theta)?;

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            blocks.push(VisionBlock::from_weights(
                weights,
                &format!("{VISION_PREFIX}.blocks.{i}"),
                &config,
            )?);
        }

        let merger = PatchMerger::from_weights(
            weights,
            &format!("{VISION_PREFIX}.merger"),
            &config,
            false,
        )?;

        Ok(Self {
            config,
            patch_embed,
            pos_embed,
            rotary_emb,
            blocks,
            merger,
        })
    }

    /// Load `vision_tower.*` directly from a checkpoint directory containing `config.json` and
    /// either `model.safetensors.index.json` (sharded) or `model.safetensors` (single-file).
    ///
    /// For sharded checkpoints (e.g., `Qwen4-35B-A3B-oQ4e-mtp`), **only** the shards containing
    /// `vision_tower.*` keys (shards 3 and 4 of 7) are opened, skipping the ~23 GiB of language/PLE
    /// shards.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let config = VisionConfig::from_model_dir(model_dir)?;
        let index_path = model_dir.join("model.safetensors.index.json");

        let mut vision_weights: HashMap<String, Array> = HashMap::new();
        let prefix_dot = format!("{VISION_PREFIX}.");

        if index_path.exists() {
            let idx: SafetensorsIndex =
                serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
            let needed_shards: HashSet<&str> = idx
                .weight_map
                .iter()
                .filter(|(k, _)| k.starts_with(&prefix_dot))
                .map(|(_, shard)| shard.as_str())
                .collect();
            if needed_shards.is_empty() {
                return Err(Error::WeightNotFound(format!(
                    "no keys starting with '{prefix_dot}' found in {}",
                    index_path.display()
                )));
            }
            let mut sorted_shards: Vec<&str> = needed_shards.into_iter().collect();
            sorted_shards.sort_unstable();

            for shard in sorted_shards {
                let loaded = Array::load_safetensors(model_dir.join(shard))?;
                for (k, v) in loaded {
                    if k.starts_with(&prefix_dot) {
                        vision_weights.insert(k, v);
                    }
                }
            }
        } else {
            let single = model_dir.join("model.safetensors");
            let loaded = Array::load_safetensors(&single)?;
            for (k, v) in loaded {
                if k.starts_with(&prefix_dot) {
                    vision_weights.insert(k, v);
                }
            }
        }

        Self::from_weights(&mut vision_weights, config)
    }

    /// Bilinear (`align_corners = true`) interpolation of the learned `num_grid_per_side × num_grid_per_side`
    /// `pos_embed` table into spatial-merge-block patch order for `grid_thw`.
    ///
    /// Matches both HuggingFace `get_vision_interpolation_indices_and_weights(..., mode="bilinear",
    /// align_corners=True, spatial_merge_size=merge)` and `mlx-vlm` `fast_pos_embed_interpolate`.
    pub fn fast_pos_embed_interpolate(&self, grid_thw: &[[i32; 3]]) -> Result<Array> {
        let side = self.config.num_grid_per_side();
        let merge = self.config.spatial_merge_size;
        let total_tokens: usize = grid_thw
            .iter()
            .map(|&[t, h, w]| (t * h * w) as usize)
            .sum();

        let mut idx0 = Vec::with_capacity(total_tokens);
        let mut idx1 = Vec::with_capacity(total_tokens);
        let mut idx2 = Vec::with_capacity(total_tokens);
        let mut idx3 = Vec::with_capacity(total_tokens);
        let mut w0 = Vec::with_capacity(total_tokens);
        let mut w1 = Vec::with_capacity(total_tokens);
        let mut w2 = Vec::with_capacity(total_tokens);
        let mut w3 = Vec::with_capacity(total_tokens);

        let axis_taps = |size: i32| -> Vec<(i32, i32, f32)> {
            (0..size)
                .map(|i| {
                    let src = if size <= 1 {
                        0.0f32
                    } else {
                        (i as f32) * ((side - 1) as f32) / ((size - 1) as f32)
                    };
                    let floor = (src.floor() as i32).clamp(0, side - 1);
                    let ceil = (floor + 1).min(side - 1);
                    let d = src - (floor as f32);
                    (floor, ceil, d)
                })
                .collect()
        };

        for &[t, h, w] in grid_thw {
            let h_taps = axis_taps(h);
            let w_taps = axis_taps(w);
            let bh_cnt = h / merge;
            let bw_cnt = w / merge;

            // Emit one frame in spatial-merge-block order, then repeat t times.
            let frame_len = (h * w) as usize;
            let mut fi0 = Vec::with_capacity(frame_len);
            let mut fi1 = Vec::with_capacity(frame_len);
            let mut fi2 = Vec::with_capacity(frame_len);
            let mut fi3 = Vec::with_capacity(frame_len);
            let mut fw0 = Vec::with_capacity(frame_len);
            let mut fw1 = Vec::with_capacity(frame_len);
            let mut fw2 = Vec::with_capacity(frame_len);
            let mut fw3 = Vec::with_capacity(frame_len);

            for bh in 0..bh_cnt {
                for bw in 0..bw_cnt {
                    for mh in 0..merge {
                        let row = (bh * merge + mh) as usize;
                        let (hf, hc, dh) = h_taps[row];
                        let base_f = hf * side;
                        let base_c = hc * side;
                        let one_minus_dh = 1.0 - dh;
                        for mw in 0..merge {
                            let col = (bw * merge + mw) as usize;
                            let (wf, wc, dw) = w_taps[col];
                            let one_minus_dw = 1.0 - dw;
                            fi0.push(base_f + wf);
                            fi1.push(base_f + wc);
                            fi2.push(base_c + wf);
                            fi3.push(base_c + wc);
                            fw0.push(one_minus_dh * one_minus_dw);
                            fw1.push(one_minus_dh * dw);
                            fw2.push(dh * one_minus_dw);
                            fw3.push(dh * dw);
                        }
                    }
                }
            }

            for _ in 0..t {
                idx0.extend_from_slice(&fi0);
                idx1.extend_from_slice(&fi1);
                idx2.extend_from_slice(&fi2);
                idx3.extend_from_slice(&fi3);
                w0.extend_from_slice(&fw0);
                w1.extend_from_slice(&fw1);
                w2.extend_from_slice(&fw2);
                w3.extend_from_slice(&fw3);
            }
        }

        let n = total_tokens as i32;
        let target_dtype = self.pos_embed.dtype();
        let table_f32 = self.pos_embed.as_dtype(Dtype::Float32)?;

        let g0 = table_f32
            .take_axis(&Array::from_slice(&idx0, &[n]), 0)?
            .multiply(&Array::from_slice(&w0, &[n, 1]))?;
        let g1 = table_f32
            .take_axis(&Array::from_slice(&idx1, &[n]), 0)?
            .multiply(&Array::from_slice(&w1, &[n, 1]))?;
        let g2 = table_f32
            .take_axis(&Array::from_slice(&idx2, &[n]), 0)?
            .multiply(&Array::from_slice(&w2, &[n, 1]))?;
        let g3 = table_f32
            .take_axis(&Array::from_slice(&idx3, &[n]), 0)?
            .multiply(&Array::from_slice(&w3, &[n, 1]))?;

        let summed = g0.add(&g1)?.add(&g2)?.add(&g3)?;
        Ok(summed.as_dtype(target_dtype)?)
    }

    fn validate_grid_thw(&self, pixel_values: &Array, grid_thw: &[[i32; 3]]) -> Result<Vec<i32>> {
        if grid_thw.is_empty() {
            return Err(Error::InvalidInput("grid_thw must be non-empty".into()));
        }
        let merge = self.config.spatial_merge_size;
        let merge_unit = self.config.spatial_merge_unit();
        let mut expected_patches = 0i32;
        let mut split_sizes = Vec::with_capacity(grid_thw.len());

        for &[t, h, w] in grid_thw {
            if t <= 0 || h <= 0 || w <= 0 {
                return Err(Error::InvalidInput(format!(
                    "grid_thw entries must be positive, got [{t}, {h}, {w}]"
                )));
            }
            if h % merge != 0 || w % merge != 0 {
                return Err(Error::InvalidInput(format!(
                    "grid_thw [{t}, {h}, {w}] spatial dims must be divisible by spatial_merge_size={merge}"
                )));
            }
            let count = t * h * w;
            expected_patches += count;
            split_sizes.push(count / merge_unit);
        }

        let actual_patches = pixel_values.shape().first().copied().unwrap_or(0);
        if actual_patches != expected_patches {
            return Err(Error::InvalidInput(format!(
                "pixel_values patch count ({actual_patches}) != sum(grid_thw) ({expected_patches})"
            )));
        }

        Ok(split_sizes)
    }

    /// Encode packed image/video patches and return both pre-merger and post-merger features.
    pub fn forward_with_hidden(
        &self,
        pixel_values: &Array,
        grid_thw: &[[i32; 3]],
    ) -> Result<VisionOutput> {
        let split_sizes = self.validate_grid_thw(pixel_values, grid_thw)?;

        let mut hidden = self.patch_embed.forward(pixel_values)?;
        let pos_embeds = self
            .fast_pos_embed_interpolate(grid_thw)?
            .as_dtype(hidden.dtype())?;
        hidden = hidden.add(&pos_embeds)?;

        let (cos, sin) = self
            .rotary_emb
            .compute_cos_sin(grid_thw, self.config.spatial_merge_size)?;
        let cu_seqlens = compute_vision_cu_seqlens(grid_thw);

        for block in &self.blocks {
            hidden = block.forward(&hidden, &cu_seqlens, &cos, &sin)?;
        }

        let pooler_output = self.merger.forward(&hidden)?;
        Ok(VisionOutput {
            last_hidden_state: hidden,
            pooler_output,
            split_sizes,
        })
    }

    /// Encode packed image/video patches into LM-space visual tokens `[N_visual, out_hidden_size]`.
    pub fn forward(&self, pixel_values: &Array, grid_thw: &[[i32; 3]]) -> Result<Array> {
        Ok(self.forward_with_hidden(pixel_values, grid_thw)?.pooler_output)
    }
}
