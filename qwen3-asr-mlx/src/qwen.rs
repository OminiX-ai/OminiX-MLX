//! Qwen3 LLM decoder for Qwen3-ASR.
//!
//! Config-driven: supports Qwen3-0.6B (hidden=1024) through Qwen3-1.7B (hidden=2048).
//! All dimensions are parsed from `config.json`.

use crate::error::Result;
use mlx_rs_core::{initialize_rope, KeyValueCache, KVCache};
use mlx_rs::fast::ScaledDotProductAttentionMask;
use mlx_rs::builder::Builder;
use mlx_rs::macros::ModuleParameters;
use mlx_rs::module::Module;
use mlx_rs::nn;
use mlx_rs::quantization::MaybeQuantized;
use mlx_rs::Array;
use std::collections::HashMap;

/// Qwen3 text decoder configuration.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct QwenConfig {
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: i32,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Default for QwenConfig {
    fn default() -> Self {
        // Qwen3-1.7B (from Qwen3-ASR-1.7B)
        Self {
            hidden_size: 2048,
            num_hidden_layers: 28,
            intermediate_size: 6144,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151936,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 65536,
            rope_theta: 1000000.0,
            rope_scaling: None,
            tie_word_embeddings: true,
        }
    }
}

/// Convert serde_json rope_scaling map to mlx_rs_core FloatOrString map.
pub fn convert_rope_scaling(
    rope_scaling: &Option<HashMap<String, serde_json::Value>>,
) -> Option<HashMap<String, mlx_rs_core::FloatOrString>> {
    rope_scaling.as_ref().map(|m| {
        m.iter()
            .map(|(k, v)| {
                let fos = match v {
                    serde_json::Value::Number(n) => {
                        mlx_rs_core::FloatOrString::Float(n.as_f64().unwrap_or(1.0) as f32)
                    }
                    serde_json::Value::String(s) => {
                        mlx_rs_core::FloatOrString::String(s.clone())
                    }
                    _ => mlx_rs_core::FloatOrString::Float(1.0),
                };
                (k.clone(), fos)
            })
            .collect()
    })
}

/// Qwen attention with GQA, Q/K RMSNorm, and fused QKV + Metal QK-Norm/RoPE fast path.
#[derive(Debug, ModuleParameters)]
pub struct QwenAttention {
    #[param]
    pub q_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub k_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub v_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub o_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub q_norm: nn::RmsNorm,
    #[param]
    pub k_norm: nn::RmsNorm,
    #[param]
    pub rope: nn::Rope,

    /// Merged Q+K+V projection populated at load time (1 matmul instead of 3).
    pub fused_qkv_proj: Option<MaybeQuantized<nn::Linear>>,
    pub rope_theta: f32,
    pub qk_norm_eps: f32,
    pub has_rope_scaling: bool,

    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}

impl QwenAttention {
    pub fn new(config: &QwenConfig) -> Result<Self> {
        let dim = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;

        let rope_scaling_map = convert_rope_scaling(&config.rope_scaling);
        let rope = initialize_rope(
            head_dim,
            config.rope_theta,
            false,
            &rope_scaling_map,
            config.max_position_embeddings,
        )?;

        Ok(Self {
            q_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(dim, n_heads * head_dim).bias(false).build()?
            ),
            k_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(dim, n_kv_heads * head_dim).bias(false).build()?
            ),
            v_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(dim, n_kv_heads * head_dim).bias(false).build()?
            ),
            o_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(n_heads * head_dim, dim).bias(false).build()?
            ),
            q_norm: nn::RmsNormBuilder::new(head_dim).eps(config.rms_norm_eps).build()?,
            k_norm: nn::RmsNormBuilder::new(head_dim).eps(config.rms_norm_eps).build()?,
            rope,
            fused_qkv_proj: None,
            rope_theta: config.rope_theta,
            qk_norm_eps: config.rms_norm_eps,
            has_rope_scaling: config.rope_scaling.is_some(),
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        cache: &mut Option<KVCache>,
        mask: Option<&Array>,
    ) -> std::result::Result<Array, mlx_rs::error::Exception> {
        let shape = x.shape();
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

        let (q, k, v) = if let (Some(qkv_proj), false) = (&mut self.fused_qkv_proj, self.has_rope_scaling) {
            let qkv = qkv_proj.forward(x)?;
            let offset = cache.as_ref().map(|c| c.offset()).unwrap_or(0);
            let (q, k, v) = mlx_rs_core::fused_qkv_qknorm_rope(
                &qkv,
                &self.q_norm.weight,
                &self.k_norm.weight,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                offset,
                self.rope_theta,
                self.qk_norm_eps,
            )?;
            let (k, v) = if let Some(cache) = cache.as_mut() {
                cache.update_and_fetch(k, v)?
            } else {
                (k, v)
            };
            (q, k, v)
        } else {
            let q = self.q_proj.forward(x)?;
            let k = self.k_proj.forward(x)?;
            let v = self.v_proj.forward(x)?;

            let q = q.reshape(&[batch, seq_len, self.n_heads, self.head_dim])?;
            let k = k.reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])?;
            let v = v.reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])?;

            let q = self.q_norm.forward(&q)?;
            let k = self.k_norm.forward(&k)?;

            let q = q.transpose_axes(&[0, 2, 1, 3])?;
            let k = k.transpose_axes(&[0, 2, 1, 3])?;
            let v = v.transpose_axes(&[0, 2, 1, 3])?;

            if let Some(cache) = cache.as_mut() {
                let offset = cache.offset();
                let q = self.rope.forward(
                    nn::RopeInputBuilder::new(&q).offset(offset).build()?,
                )?;
                let k = self.rope.forward(
                    nn::RopeInputBuilder::new(&k).offset(offset).build()?,
                )?;
                let (k, v) = cache.update_and_fetch(k, v)?;
                (q, k, v)
            } else {
                let q = self.rope.forward(nn::RopeInput::new(&q))?;
                let k = self.rope.forward(nn::RopeInput::new(&k))?;
                (q, k, v)
            }
        };

        let attn_out = match mask {
            Some(m) => mlx_rs::fast::scaled_dot_product_attention(
                q, k, v, self.scale, ScaledDotProductAttentionMask::Array(m),
            )?,
            None if seq_len > 1 => mlx_rs::fast::scaled_dot_product_attention(
                q, k, v, self.scale, ScaledDotProductAttentionMask::Causal,
            )?,
            None => mlx_rs::fast::scaled_dot_product_attention(
                q, k, v, self.scale, None::<ScaledDotProductAttentionMask>,
            )?,
        };

        let attn_out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, seq_len, self.n_heads * self.head_dim])?;

        self.o_proj.forward(&attn_out)
    }
}

/// Qwen MLP with SwiGLU and fused gate_up fast path.
#[derive(Debug, ModuleParameters)]
pub struct QwenMLP {
    #[param]
    pub gate_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub up_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub down_proj: MaybeQuantized<nn::Linear>,

    /// Merged gate+up projection populated at load time (1 matmul + fused_swiglu_split).
    pub fused_gate_up_proj: Option<MaybeQuantized<nn::Linear>>,
}

impl QwenMLP {
    pub fn new(config: &QwenConfig) -> Result<Self> {
        let dim = config.hidden_size;
        let hidden_dim = config.intermediate_size;

        Ok(Self {
            gate_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(dim, hidden_dim).bias(false).build()?
            ),
            up_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(dim, hidden_dim).bias(false).build()?
            ),
            down_proj: MaybeQuantized::Original(
                nn::LinearBuilder::new(hidden_dim, dim).bias(false).build()?
            ),
            fused_gate_up_proj: None,
        })
    }
}

impl Module<&Array> for QwenMLP {
    type Output = Array;
    type Error = mlx_rs::error::Exception;

    fn training_mode(&mut self, _mode: bool) {}

    fn forward(&mut self, x: &Array) -> std::result::Result<Array, Self::Error> {
        if let Some(gate_up_proj) = &mut self.fused_gate_up_proj {
            let gate_up = gate_up_proj.forward(x)?;
            let activated = mlx_rs_core::fused_swiglu_split(&gate_up)?;
            return self.down_proj.forward(&activated);
        }
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let activated = mlx_rs_core::fused_swiglu(&up, &gate)?;
        self.down_proj.forward(&activated)
    }
}

/// Qwen transformer block.
#[derive(Debug, ModuleParameters)]
pub struct QwenBlock {
    #[param]
    pub self_attn: QwenAttention,
    #[param]
    pub mlp: QwenMLP,
    #[param]
    pub input_layernorm: nn::RmsNorm,
    #[param]
    pub post_attention_layernorm: nn::RmsNorm,
}

impl QwenBlock {
    pub fn new(config: &QwenConfig) -> Result<Self> {
        Ok(Self {
            self_attn: QwenAttention::new(config)?,
            mlp: QwenMLP::new(config)?,
            input_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            post_attention_layernorm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
        })
    }

    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        cache: &mut Option<KVCache>,
        mask: Option<&Array>,
    ) -> std::result::Result<Array, mlx_rs::error::Exception> {
        let normed = self.input_layernorm.forward(x)?;
        let (h, mlp_out) = self.forward_prenormed(x, &normed, cache, mask)?;
        h.add(&mlp_out)
    }

    pub fn forward_prenormed(
        &mut self,
        x: &Array,
        normed: &Array,
        cache: &mut Option<KVCache>,
        mask: Option<&Array>,
    ) -> std::result::Result<(Array, Array), mlx_rs::error::Exception> {
        let attn_out = self.self_attn.forward_with_cache(normed, cache, mask)?;
        let (h, post_normed) = mlx_rs_core::fused_residual_rmsnorm(
            &attn_out,
            x,
            &self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )?;
        let mlp_out = self.mlp.forward(&post_normed)?;
        Ok((h, mlp_out))
    }
}

/// Qwen3 text decoder model.
#[derive(Debug, ModuleParameters)]
pub struct QwenModel {
    #[param]
    pub embed_tokens: MaybeQuantized<nn::Embedding>,
    #[param]
    pub layers: Vec<QwenBlock>,
    #[param]
    pub norm: nn::RmsNorm,

    pub config: QwenConfig,
}

impl QwenModel {
    pub fn new(config: QwenConfig) -> Result<Self> {
        let n_layers = config.num_hidden_layers as usize;

        let layers: Result<Vec<_>> = (0..n_layers)
            .map(|_| QwenBlock::new(&config))
            .collect();

        Ok(Self {
            embed_tokens: MaybeQuantized::Original(
                nn::Embedding::new(config.vocab_size, config.hidden_size)?
            ),
            layers: layers?,
            norm: nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()?,
            config,
        })
    }

    /// Forward pass with embedding inputs. Returns hidden states (not logits).
    pub fn forward_embeddings(
        &mut self,
        embeddings: &Array,
        cache: &mut Vec<Option<KVCache>>,
    ) -> std::result::Result<Array, mlx_rs::error::Exception> {
        self.forward_embeddings_masked(embeddings, cache, None)
    }

    /// Forward pass with an explicit attention mask.
    ///
    /// Batched decoding left-pads prompts to a common length, so the model must
    /// be told not to attend to the pad region. `mask` is an additive float mask
    /// broadcastable to `[batch, n_heads, q_len, k_len]` — `0.0` where attention
    /// is allowed and a large negative value where it is not. Passing `None`
    /// keeps the single-sequence behaviour (causal for a prompt, unmasked for a
    /// one-token decode step).
    pub fn forward_embeddings_masked(
        &mut self,
        embeddings: &Array,
        cache: &mut Vec<Option<KVCache>>,
        mask: Option<&Array>,
    ) -> std::result::Result<Array, mlx_rs::error::Exception> {
        if cache.len() != self.layers.len() {
            cache.resize_with(self.layers.len(), || Some(KVCache::new()));
        }

        let n = self.layers.len();
        if n == 0 {
            return self.norm.forward(embeddings);
        }

        // Inter-block chained fused residual + rmsnorm across all 28 layers + final norm
        let mut h = embeddings.clone();
        let mut normed = self.layers[0].input_layernorm.forward(&h)?;
        for i in 0..n {
            let (h_mid, mlp_out) =
                self.layers[i].forward_prenormed(&h, &normed, &mut cache[i], mask)?;
            let (next_h, next_normed) = if i + 1 < n {
                mlx_rs_core::fused_residual_rmsnorm(
                    &mlp_out,
                    &h_mid,
                    &self.layers[i + 1].input_layernorm.weight,
                    self.layers[i + 1].input_layernorm.eps,
                )?
            } else {
                mlx_rs_core::fused_residual_rmsnorm(
                    &mlp_out,
                    &h_mid,
                    &self.norm.weight,
                    self.norm.eps,
                )?
            };
            h = next_h;
            normed = next_normed;
        }
        Ok(normed)
    }

    /// Get token embeddings.
    pub fn get_token_embeddings(&mut self, tokens: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
        self.embed_tokens.forward(tokens)
    }

    /// Compute logits from hidden states (using tied weights).
    pub fn compute_logits(&self, hidden_states: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
        match &self.embed_tokens {
            MaybeQuantized::Original(embed) => embed.as_linear(hidden_states),
            MaybeQuantized::Quantized(qembed) => qembed.as_linear(hidden_states),
        }
    }
}
