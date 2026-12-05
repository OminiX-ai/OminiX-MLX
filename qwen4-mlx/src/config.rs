//! Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`) configuration types and parser.
//!
//! Supports both:
//! - Full HuggingFace multimodal configs (`Qwen/Qwen4-35B-A3B/config.json`)
//! - Mixed-precision quantized MLX configs (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp/config.json`)
//! - Standalone text-only configs (`model_type == "qwen4_moe_text"`)

use std::collections::HashMap;
use std::path::Path;

use mlx_rs_core::error::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ============================================================================
// EOS Token ID (single int or list of ints)
// ============================================================================

/// Token ID field that may appear as either a single integer or a list of integers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenId {
    /// Primary EOS token ID (matches HF / mlx-lm convention: first entry when list).
    pub fn primary(&self) -> Option<i32> {
        match self {
            EosTokenId::Single(id) => Some(*id),
            EosTokenId::Multiple(ids) => ids.first().copied(),
        }
    }

    /// All configured EOS token IDs.
    pub fn as_vec(&self) -> Vec<i32> {
        match self {
            EosTokenId::Single(id) => vec![*id],
            EosTokenId::Multiple(ids) => ids.clone(),
        }
    }
}

// ============================================================================
// Layer Type
// ============================================================================

/// Attention mechanism type for each decoder layer.
///
/// Note: Original Qwen4 checkpoints label QSA layers as `"full_attention"`,
/// while HuggingFace `Qwen4MoeTextConfig` normalizes them to `"indexed_attention"`.
/// Both deserialize to [`LayerType::FullAttention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerType {
    #[serde(rename = "linear_attention")]
    LinearAttention,
    #[serde(rename = "full_attention", alias = "indexed_attention")]
    FullAttention,
}

// ============================================================================
// RoPE Parameters
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// HuggingFace uses `"rope_type"`, MLX conversions often use `"type"`.
    #[serde(default, alias = "type")]
    pub rope_type: Option<String>,
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<i32>,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_type: Some("default".to_string()),
            mrope_interleaved: true,
            mrope_section: default_mrope_section(),
        }
    }
}

// ============================================================================
// MTP Configuration
// ============================================================================

/// Multi-Token Prediction (MTP) draft head configuration.
///
/// Consumed by the MTP extension module (implemented via [`crate::model::MtpHook`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default = "default_true")]
    pub hybrid: bool,
    #[serde(default = "default_mtp_layer_types")]
    pub layer_types: Vec<LayerType>,
    #[serde(default)]
    pub mtp_use_hidden_state_from_layer: Option<i32>,
    #[serde(default = "default_mtp_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            hybrid: true,
            layer_types: default_mtp_layer_types(),
            mtp_use_hidden_state_from_layer: None,
            num_hidden_layers: default_mtp_num_hidden_layers(),
            rope_theta: default_rope_theta(),
        }
    }
}

// ============================================================================
// Quantization Configuration (Mixed-Precision Affine 4/6/8-bit)
// ============================================================================

/// Affine quantization specification for a single module or model-wide default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleQuantConfig {
    #[serde(default = "default_quant_bits")]
    pub bits: i32,
    #[serde(default = "default_quant_group_size")]
    pub group_size: i32,
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

impl Default for ModuleQuantConfig {
    fn default() -> Self {
        Self {
            bits: default_quant_bits(),
            group_size: default_quant_group_size(),
            mode: default_quant_mode(),
        }
    }
}

/// Model-wide quantization config with exact per-module overrides.
///
/// Parses MLX `config.json` quantization sections like `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`:
/// ```json
/// "quantization": {
///   "group_size": 64,
///   "bits": 4,
///   "mode": "affine",
///   "language_model.lm_head": { "bits": 6, "group_size": 64, "mode": "affine" },
///   "language_model.model.layers.0.linear_attn.in_proj_qkv": { "bits": 8, "group_size": 64, "mode": "affine" }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct QuantConfig {
    pub default: ModuleQuantConfig,
    /// Exact module key prefix (without `.weight`/`.scales`/`.biases`) -> quant spec.
    pub overrides: HashMap<String, ModuleQuantConfig>,
}

impl QuantConfig {
    /// Parse a `QuantConfig` from a JSON object (`config["quantization"]` or `config["quantization_config"]`).
    pub fn from_json_value(val: &Value) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| Error::InvalidConfig("quantization must be a JSON object".into()))?;

        let default_bits = obj
            .get("bits")
            .and_then(|v| v.as_i64())
            .unwrap_or(default_quant_bits() as i64) as i32;
        let default_group_size = obj
            .get("group_size")
            .and_then(|v| v.as_i64())
            .unwrap_or(default_quant_group_size() as i64) as i32;
        let default_mode = obj
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("affine")
            .to_string();

        let mut overrides = HashMap::new();
        for (k, v) in obj {
            if let Some(sub) = v.as_object() {
                if let (Some(bits), Some(group_size)) = (
                    sub.get("bits").and_then(|x| x.as_i64()),
                    sub.get("group_size").and_then(|x| x.as_i64()),
                ) {
                    let mode = sub
                        .get("mode")
                        .and_then(|x| x.as_str())
                        .unwrap_or(&default_mode)
                        .to_string();
                    overrides.insert(
                        k.clone(),
                        ModuleQuantConfig {
                            bits: bits as i32,
                            group_size: group_size as i32,
                            mode,
                        },
                    );
                }
            }
        }

        Ok(Self {
            default: ModuleQuantConfig {
                bits: default_bits,
                group_size: default_group_size,
                mode: default_mode,
            },
            overrides,
        })
    }

    /// Resolve quantization parameters for a module key prefix (without `.weight`).
    ///
    /// Checks the exact prefix first, then common prefix aliases
    /// (`language_model.<k>` / stripped `language_model.`) before falling back to defaults.
    pub fn quant_for(&self, module_prefix: &str) -> ModuleQuantConfig {
        if let Some(spec) = self.overrides.get(module_prefix) {
            return spec.clone();
        }
        if let Some(stripped) = module_prefix.strip_prefix("language_model.") {
            if let Some(spec) = self.overrides.get(stripped) {
                return spec.clone();
            }
        } else {
            let with_lm = format!("language_model.{module_prefix}");
            if let Some(spec) = self.overrides.get(&with_lm) {
                return spec.clone();
            }
        }
        self.default.clone()
    }
}

// ============================================================================
// Vision Config (preserved for config.json parity)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4VisionConfig {
    #[serde(default = "default_vision_model_type")]
    pub model_type: String,
    #[serde(default = "default_vision_depth")]
    pub depth: i32,
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_vision_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_vision_num_heads")]
    pub num_heads: i32,
    #[serde(default = "default_in_channels")]
    pub in_channels: i32,
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: i32,
    #[serde(default = "default_hidden_size")]
    pub out_hidden_size: i32,
    #[serde(default = "default_num_pos_embed")]
    pub num_position_embeddings: i32,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<i32>,
}

// ============================================================================
// Text Model Configuration (`qwen4_moe_text`)
// ============================================================================

/// Configuration for the Qwen4 MoE text backbone (`model_type = "qwen4_moe_text"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4TextConfig {
    #[serde(default = "default_text_model_type")]
    pub model_type: String,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: i32,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f32,
    #[serde(default = "default_initializer_range")]
    pub initializer_range: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub mamba_ssm_dtype: Option<String>,
    #[serde(default)]
    pub bos_token_id: Option<i32>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,

    // Layer schedule (30 Gated DeltaNet + 10 QSA in 3:1 pattern)
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: i32,
    #[serde(default)]
    pub layer_types: Vec<LayerType>,

    // 4-branch Hyper-Connections (Gated Residual)
    #[serde(default = "default_hc_count")]
    pub hc_count: i32,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: i32,

    // Gated DeltaNet (linear attention)
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: i32,
    #[serde(default = "default_linear_head_dim")]
    pub linear_key_head_dim: i32,
    #[serde(default = "default_linear_head_dim")]
    pub linear_value_head_dim: i32,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: i32,
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: i32,
    #[serde(default)]
    pub output_gate_type: Option<String>,

    // Qwen Sparse Attention (QSA) & MQA Lightning Indexer
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: i32,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: i32,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: i32,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: i32,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: i32,

    // RoPE
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub rope_parameters: RopeParameters,

    // SwitchGLU MoE + Shared Expert
    #[serde(default = "default_num_experts")]
    pub num_experts: i32,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: i32,
    #[serde(default = "default_moe_intermediate_size")]
    pub shared_expert_intermediate_size: i32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub output_router_logits: bool,
    #[serde(default = "default_router_aux_loss_coef")]
    pub router_aux_loss_coef: f32,

    // Per-Layer Embedding (PLE / n-gram table — 1-indexed layer IDs)
    #[serde(default)]
    pub ple_layer_ids: Vec<i32>,
    #[serde(default)]
    pub ple_embed_dim: Option<i32>,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: i32,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: i32,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: i32,
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: i64,
    #[serde(default = "default_ngram_vocab_divisor")]
    pub make_ngram_vocab_size_divisible_by: i32,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: i32,
    #[serde(default = "default_ngram_seed")]
    pub seed: i64,

    // Multi-Token Prediction (MTP)
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default, alias = "num_mtp_layers")]
    pub mtp_num_hidden_layers: Option<i32>,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
}

impl Qwen4TextConfig {
    /// Return the resolved per-layer schedule of length `num_hidden_layers`.
    ///
    /// If `layer_types` is empty, constructs the default `full_attention_interval` schedule
    /// (every `k`-th layer is `FullAttention`, others are `LinearAttention`).
    pub fn effective_layer_types(&self) -> Vec<LayerType> {
        if !self.layer_types.is_empty() {
            return self.layer_types.clone();
        }
        let interval = self.full_attention_interval.max(1);
        (0..self.num_hidden_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect()
    }

    /// Partial rotary factor (`rope_parameters.partial_rotary_factor`, falling back to
    /// top-level `partial_rotary_factor`).
    pub fn effective_partial_rotary_factor(&self) -> f32 {
        self.partial_rotary_factor
            .unwrap_or(self.rope_parameters.partial_rotary_factor)
    }

    /// Number of rotary dimensions per attention head (64 for Qwen4-35B-A3B).
    pub fn rotary_dim(&self) -> i32 {
        (self.head_dim as f32 * self.effective_partial_rotary_factor()) as i32
    }

    /// Output gate activation for Gated DeltaNet (`output_gate_type` or `hidden_act`).
    pub fn effective_output_gate_type(&self) -> &str {
        self.output_gate_type
            .as_deref()
            .unwrap_or(&self.hidden_act)
    }

    /// Effective PLE embedding dimension (defaults to `hidden_size`).
    pub fn effective_ple_embed_dim(&self) -> i32 {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// If 0-based `layer_idx` has PLE enabled (remember `ple_layer_ids` is 1-indexed!),
    /// returns its 0-based index into the sorted `ple_layer_ids` list.
    pub fn ple_layer_index(&self, layer_idx: usize) -> Option<usize> {
        let one_based = (layer_idx + 1) as i32;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// Returns true if 0-based `layer_idx` has a PLE module configured.
    pub fn has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_index(layer_idx).is_some()
    }

    /// Validate architectural invariants matching HuggingFace `Qwen4MoeTextConfig`.
    pub fn validate(&self) -> Result<()> {
        if self.num_hidden_layers <= 0 {
            return Err(Error::InvalidConfig(format!(
                "num_hidden_layers must be > 0, got {}",
                self.num_hidden_layers
            )));
        }
        let layers = self.effective_layer_types();
        if layers.len() != self.num_hidden_layers as usize {
            return Err(Error::InvalidConfig(format!(
                "layer_types length ({}) != num_hidden_layers ({})",
                layers.len(),
                self.num_hidden_layers
            )));
        }
        if self.hc_count <= 1 {
            return Err(Error::InvalidConfig(format!(
                "Qwen4 requires hc_count > 1, got {}",
                self.hc_count
            )));
        }
        if self.hc_lowrank <= 0 {
            return Err(Error::InvalidConfig(format!(
                "hc_lowrank must be > 0, got {}",
                self.hc_lowrank
            )));
        }
        let gate_act = self.effective_output_gate_type();
        if gate_act != "sigmoid" && gate_act != "silu" {
            return Err(Error::InvalidConfig(format!(
                "Unsupported output_gate_type: {gate_act}"
            )));
        }
        if self.num_attention_heads <= 0
            || self.num_key_value_heads <= 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err(Error::InvalidConfig(format!(
                "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.linear_num_key_heads <= 0
            || self.linear_num_value_heads <= 0
            || self.linear_num_value_heads % self.linear_num_key_heads != 0
        {
            return Err(Error::InvalidConfig(format!(
                "linear_num_value_heads ({}) must be a positive multiple of linear_num_key_heads ({})",
                self.linear_num_value_heads, self.linear_num_key_heads
            )));
        }
        if self.num_experts <= 0
            || self.num_experts_per_tok <= 0
            || self.num_experts_per_tok > self.num_experts
        {
            return Err(Error::InvalidConfig(format!(
                "Invalid MoE routing: num_experts_per_tok={} must be in 1..={}",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        if self.moe_intermediate_size <= 0 || self.shared_expert_intermediate_size <= 0 {
            return Err(Error::InvalidConfig(
                "moe_intermediate_size and shared_expert_intermediate_size must be > 0".into(),
            ));
        }
        if self.indexer_kv_heads != 1 {
            return Err(Error::InvalidConfig(format!(
                "Qwen4 QSA requires indexer_kv_heads=1, got {}",
                self.indexer_kv_heads
            )));
        }
        if self.indexer_compress_ratio <= 0
            || self.indexer_budget <= 0
            || self.indexer_budget % self.indexer_compress_ratio != 0
        {
            return Err(Error::InvalidConfig(format!(
                "indexer_budget ({}) must be positive and divisible by indexer_compress_ratio ({})",
                self.indexer_budget, self.indexer_compress_ratio
            )));
        }
        let rotary_dim = self.rotary_dim();
        if rotary_dim <= 0 || rotary_dim > self.indexer_head_dim || rotary_dim % 2 != 0 {
            return Err(Error::InvalidConfig(format!(
                "rotary_dim ({rotary_dim}) must be positive, even, and <= indexer_head_dim ({})",
                self.indexer_head_dim
            )));
        }
        for &layer_id in &self.ple_layer_ids {
            if layer_id < 1 || layer_id > self.num_hidden_layers {
                return Err(Error::InvalidConfig(format!(
                    "ple_layer_ids must be 1-indexed in 1..={}, got {layer_id}",
                    self.num_hidden_layers
                )));
            }
            if layers[(layer_id - 1) as usize] != LayerType::LinearAttention {
                return Err(Error::InvalidConfig(format!(
                    "PLE is only supported on linear_attention layers, got layer {layer_id}"
                )));
            }
        }
        Ok(())
    }
}

// ============================================================================
// Top-Level Model Config (`qwen4_moe`)
// ============================================================================

/// Top-level configuration for `Qwen/Qwen4-35B-A3B` and quantized MLX checkpoints.
#[derive(Debug, Clone)]
pub struct Qwen4MoeConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub text_config: Qwen4TextConfig,
    pub vision_config: Option<Qwen4VisionConfig>,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    pub language_model_only: bool,
    pub tie_word_embeddings: bool,
    pub eos_token_id: Option<EosTokenId>,
    pub quantization: Option<QuantConfig>,
}

#[derive(Deserialize)]
struct RawRootConfig {
    #[serde(default = "default_root_model_type")]
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    text_config: Option<Qwen4TextConfig>,
    #[serde(default)]
    vision_config: Option<Qwen4VisionConfig>,
    #[serde(default = "default_image_token_id")]
    image_token_id: i32,
    #[serde(default = "default_video_token_id")]
    video_token_id: i32,
    #[serde(default = "default_vision_start_token_id")]
    vision_start_token_id: i32,
    #[serde(default = "default_vision_end_token_id")]
    vision_end_token_id: i32,
    #[serde(default)]
    language_model_only: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    eos_token_id: Option<EosTokenId>,
}

impl Qwen4MoeConfig {
    /// Load and validate `config.json` from a model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let s = std::fs::read_to_string(path)?;
        Self::from_json_str(&s)
    }

    /// Parse and validate from a `config.json` string.
    ///
    /// Supports both composite `qwen4_moe` configs (with nested `text_config`)
    /// and standalone `qwen4_moe_text` configs.
    pub fn from_json_str(s: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(s)?;
        let quantization = value
            .get("quantization")
            .or_else(|| value.get("quantization_config"))
            .or_else(|| {
                value
                    .get("text_config")
                    .and_then(|tc| tc.get("quantization").or_else(|| tc.get("quantization_config")))
            })
            .map(QuantConfig::from_json_value)
            .transpose()?;

        let cfg = if value.get("text_config").is_some() {
            let raw: RawRootConfig = serde_json::from_value(value)?;
            let mut text_config = raw
                .text_config
                .ok_or_else(|| Error::InvalidConfig("missing text_config".into()))?;
            if text_config.layer_types.is_empty() {
                text_config.layer_types = text_config.effective_layer_types();
            }
            let tie_word_embeddings = raw.tie_word_embeddings || text_config.tie_word_embeddings;
            let eos_token_id = raw
                .eos_token_id
                .or_else(|| text_config.eos_token_id.clone());
            Self {
                model_type: raw.model_type,
                architectures: raw.architectures,
                text_config,
                vision_config: raw.vision_config,
                image_token_id: raw.image_token_id,
                video_token_id: raw.video_token_id,
                vision_start_token_id: raw.vision_start_token_id,
                vision_end_token_id: raw.vision_end_token_id,
                language_model_only: raw.language_model_only,
                tie_word_embeddings,
                eos_token_id,
                quantization,
            }
        } else {
            // Standalone qwen4_moe_text config at root level
            let mut text_config: Qwen4TextConfig = serde_json::from_value(value)?;
            if text_config.layer_types.is_empty() {
                text_config.layer_types = text_config.effective_layer_types();
            }
            let tie = text_config.tie_word_embeddings;
            let eos = text_config.eos_token_id.clone();
            Self {
                model_type: text_config.model_type.clone(),
                architectures: Vec::new(),
                text_config,
                vision_config: None,
                image_token_id: default_image_token_id(),
                video_token_id: default_video_token_id(),
                vision_start_token_id: default_vision_start_token_id(),
                vision_end_token_id: default_vision_end_token_id(),
                language_model_only: true,
                tie_word_embeddings: tie,
                eos_token_id: eos,
                quantization,
            }
        };

        cfg.text_config.validate()?;
        Ok(cfg)
    }

    /// Wrap a `Qwen4TextConfig` (e.g. for synthetic unit tests).
    pub fn from_text_config(mut text_config: Qwen4TextConfig) -> Result<Self> {
        if text_config.layer_types.is_empty() {
            text_config.layer_types = text_config.effective_layer_types();
        }
        text_config.validate()?;
        let tie = text_config.tie_word_embeddings;
        let eos = text_config.eos_token_id.clone();
        Ok(Self {
            model_type: "qwen4_moe".to_string(),
            architectures: vec!["Qwen4MoeForConditionalGeneration".to_string()],
            text_config,
            vision_config: None,
            image_token_id: default_image_token_id(),
            video_token_id: default_video_token_id(),
            vision_start_token_id: default_vision_start_token_id(),
            vision_end_token_id: default_vision_end_token_id(),
            language_model_only: true,
            tie_word_embeddings: tie,
            eos_token_id: eos,
            quantization: None,
        })
    }
}

// ============================================================================
// Defaults matching Qwen/Qwen4-35B-A3B
// ============================================================================

fn default_root_model_type() -> String {
    "qwen4_moe".to_string()
}
fn default_text_model_type() -> String {
    "qwen4_moe_text".to_string()
}
fn default_vision_model_type() -> String {
    "qwen4_moe_vision".to_string()
}
fn default_hidden_size() -> i32 {
    2048
}
fn default_num_hidden_layers() -> i32 {
    40
}
fn default_num_attention_heads() -> i32 {
    16
}
fn default_num_key_value_heads() -> i32 {
    2
}
fn default_head_dim() -> i32 {
    256
}
fn default_vocab_size() -> i32 {
    248320
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_max_position_embeddings() -> i32 {
    1_048_576
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_initializer_range() -> f32 {
    0.02
}
fn default_true() -> bool {
    true
}
fn default_full_attention_interval() -> i32 {
    4
}
fn default_hc_count() -> i32 {
    4
}
fn default_hc_lowrank() -> i32 {
    256
}
fn default_linear_conv_kernel_dim() -> i32 {
    4
}
fn default_linear_head_dim() -> i32 {
    128
}
fn default_linear_num_key_heads() -> i32 {
    16
}
fn default_linear_num_value_heads() -> i32 {
    32
}
fn default_indexer_n_heads() -> i32 {
    4
}
fn default_indexer_kv_heads() -> i32 {
    1
}
fn default_indexer_head_dim() -> i32 {
    128
}
fn default_indexer_budget() -> i32 {
    2048
}
fn default_indexer_compress_ratio() -> i32 {
    4
}
fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.25
}
fn default_mrope_section() -> Vec<i32> {
    vec![11, 11, 10]
}
fn default_num_experts() -> i32 {
    256
}
fn default_num_experts_per_tok() -> i32 {
    8
}
fn default_moe_intermediate_size() -> i32 {
    512
}
fn default_router_aux_loss_coef() -> f32 {
    0.001
}
fn default_ple_conv_kernel_size() -> i32 {
    4
}
fn default_ngram_size() -> i32 {
    3
}
fn default_heads_per_ngram() -> i32 {
    8
}
fn default_ngram_vocab_size_base() -> i64 {
    10_000_000
}
fn default_ngram_vocab_divisor() -> i32 {
    512
}
fn default_split_ngram_parts() -> i32 {
    128
}
fn default_ngram_seed() -> i64 {
    1234
}
fn default_mtp_layer_types() -> Vec<LayerType> {
    vec![LayerType::FullAttention]
}
fn default_mtp_num_hidden_layers() -> i32 {
    1
}
fn default_quant_bits() -> i32 {
    4
}
fn default_quant_group_size() -> i32 {
    64
}
fn default_quant_mode() -> String {
    "affine".to_string()
}
fn default_image_token_id() -> i32 {
    248056
}
fn default_video_token_id() -> i32 {
    248057
}
fn default_vision_start_token_id() -> i32 {
    248053
}
fn default_vision_end_token_id() -> i32 {
    248054
}
fn default_vision_depth() -> i32 {
    27
}
fn default_vision_hidden_size() -> i32 {
    1152
}
fn default_vision_intermediate_size() -> i32 {
    4304
}
fn default_vision_num_heads() -> i32 {
    16
}
fn default_in_channels() -> i32 {
    3
}
fn default_patch_size() -> i32 {
    16
}
fn default_spatial_merge_size() -> i32 {
    2
}
fn default_temporal_patch_size() -> i32 {
    2
}
fn default_num_pos_embed() -> i32 {
    2304
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_qwen4_35b_a3b_config() {
        let json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 248056,
            "language_model_only": false,
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "attention_bias": false,
                "bos_token_id": 248044,
                "dtype": "bfloat16",
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "make_ngram_vocab_size_divisible_by": 512,
                "mamba_ssm_dtype": "float32",
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "mtp": {
                    "hybrid": true,
                    "layer_types": ["full_attention"],
                    "mtp_use_hidden_state_from_layer": null,
                    "num_hidden_layers": 1,
                    "rope_theta": 10000000
                },
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3,
                "ngram_vocab_size_base": 10000000,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "tie_word_embeddings": false,
                "use_cache": true,
                "vocab_size": 248320
            }
        }"#;

        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        let tc = &cfg.text_config;
        assert_eq!(cfg.model_type, "qwen4_moe");
        assert_eq!(tc.num_hidden_layers, 40);
        assert_eq!(tc.hc_count, 4);
        assert_eq!(tc.hc_lowrank, 256);
        assert_eq!(tc.rotary_dim(), 64);
        assert_eq!(tc.effective_output_gate_type(), "sigmoid");
        assert_eq!(tc.num_experts, 256);
        assert_eq!(tc.num_experts_per_tok, 8);
        assert!(tc.has_ple(1)); // ple_layer_ids=[2] -> 0-based index 1
        assert!(!tc.has_ple(0));
        assert!(!tc.has_ple(2));

        let layers = tc.effective_layer_types();
        let linear_cnt = layers
            .iter()
            .filter(|&&t| t == LayerType::LinearAttention)
            .count();
        let full_cnt = layers
            .iter()
            .filter(|&&t| t == LayerType::FullAttention)
            .count();
        assert_eq!(linear_cnt, 30);
        assert_eq!(full_cnt, 10);
        assert_eq!(layers[3], LayerType::FullAttention);
        assert_eq!(layers[39], LayerType::FullAttention);

        let mtp = tc.mtp.as_ref().unwrap();
        assert!(mtp.hybrid);
        assert_eq!(mtp.num_hidden_layers, 1);
        assert_eq!(mtp.layer_types, vec![LayerType::FullAttention]);
    }

    #[test]
    fn parses_mlx_mixed_precision_quant_config() {
        let json = r#"{
            "model_type": "qwen4_moe",
            "eos_token_id": [248046, 248044],
            "text_config": {
                "num_hidden_layers": 4,
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 128,
                "hc_count": 4,
                "hc_lowrank": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "output_gate_type": "sigmoid",
                "rope_parameters": {
                    "type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                },
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "indexed_attention"
                ]
            },
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "language_model.lm_head": {"bits": 6, "group_size": 64, "mode": "affine"},
                "language_model.model.embed_tokens": {"bits": 8, "group_size": 64, "mode": "affine"},
                "language_model.model.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128, "mode": "affine"}
            }
        }"#;

        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.eos_token_id.as_ref().unwrap().primary(), Some(248046));
        assert_eq!(cfg.text_config.layer_types[3], LayerType::FullAttention);
        assert_eq!(
            cfg.text_config.rope_parameters.rope_type.as_deref(),
            Some("default")
        );

        let q = cfg.quantization.as_ref().unwrap();
        assert_eq!(q.quant_for("language_model.lm_head").bits, 6);
        assert_eq!(q.quant_for("lm_head").bits, 6);
        assert_eq!(q.quant_for("language_model.model.embed_tokens").bits, 8);
        let shared = q.quant_for("language_model.model.layers.0.mlp.shared_expert.down_proj");
        assert_eq!(shared.bits, 8);
        assert_eq!(shared.group_size, 128);
        let def = q.quant_for("language_model.model.layers.0.mlp.switch_mlp.gate_proj");
        assert_eq!(def.bits, 4);
        assert_eq!(def.group_size, 64);
    }

    #[test]
    fn parses_standalone_text_config() {
        let json = r#"{
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 4,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "hc_count": 4,
            "hc_lowrank": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "output_gate_type": "sigmoid"
        }"#;
        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.text_config.num_hidden_layers, 4);
        assert_eq!(cfg.text_config.layer_types.len(), 4);
    }

    #[test]
    fn rejects_invalid_qwen4_invariants() {
        // hc_count <= 1 rejected
        let bad_hc = r#"{"num_hidden_layers": 1, "hc_count": 1}"#;
        assert!(Qwen4MoeConfig::from_json_str(bad_hc).is_err());

        // indexer_kv_heads != 1 rejected
        let bad_kv = r#"{"num_hidden_layers": 1, "indexer_kv_heads": 2}"#;
        assert!(Qwen4MoeConfig::from_json_str(bad_kv).is_err());

        // PLE on full_attention layer (1-based layer 4) rejected
        let bad_ple = r#"{"num_hidden_layers": 4, "ple_layer_ids": [4]}"#;
        assert!(Qwen4MoeConfig::from_json_str(bad_ple).is_err());
    }
}
