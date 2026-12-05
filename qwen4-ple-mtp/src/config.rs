//! Qwen4-35B-A3B configuration parsing (text, PLE, MTP, and per-module quantization).
//!
//! Supports both official HuggingFace `Qwen/Qwen4-35B-A3B/config.json` and
//! MLX mixed-precision `mlx-community/Qwen4-35B-A3B-oQ4e-mtp/config.json`.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::error::{Error, Result};

/// Default RoPE theta for Qwen4 full attention and MTP layers (`1e7`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
/// Default partial rotary factor for Qwen4 (`0.25` -> 64 rotary dims for `head_dim=256`).
pub const DEFAULT_PARTIAL_ROTARY_FACTOR: f32 = 0.25;
/// Default RMSNorm epsilon.
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
/// Default deterministic seed for PLE n-gram hash multipliers.
pub const DEFAULT_PLE_SEED: u64 = 1234;

fn default_rope_theta() -> f32 {
    DEFAULT_ROPE_THETA
}
fn default_partial_rotary_factor() -> f32 {
    DEFAULT_PARTIAL_ROTARY_FACTOR
}
fn default_rope_type() -> String {
    "default".to_string()
}
fn default_rms_norm_eps() -> f32 {
    DEFAULT_RMS_NORM_EPS
}
fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    256
}
fn default_head_dim() -> usize {
    256
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}
fn default_make_ngram_vocab_size_divisible_by() -> usize {
    512
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_ple_conv_kernel_size() -> usize {
    4
}
fn default_ple_seed() -> u64 {
    DEFAULT_PLE_SEED
}
fn default_max_position_embeddings() -> usize {
    1_048_576
}
fn default_num_experts() -> usize {
    256
}
fn default_num_experts_per_tok() -> usize {
    8
}
fn default_moe_intermediate_size() -> usize {
    512
}
fn default_shared_expert_intermediate_size() -> usize {
    512
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_compress_ratio() -> usize {
    4
}
fn default_true() -> bool {
    true
}
fn default_mtp_num_hidden_layers() -> usize {
    1
}
fn default_mtp_layer_types() -> Vec<String> {
    vec!["full_attention".to_string()]
}

/// Deserialize an `eos_token_id` that may be null, an integer, or a list of integers.
fn deserialize_eos_token_ids<'de, D>(deserializer: D) -> std::result::Result<Vec<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    let val: Option<Value> = Option::deserialize(deserializer)?;
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(|id| vec![id])
            .ok_or_else(|| serde::de::Error::custom("eos_token_id must be an integer")),
        Some(Value::Array(arr)) => arr
            .into_iter()
            .map(|v| {
                v.as_i64()
                    .ok_or_else(|| serde::de::Error::custom("eos_token_id array element must be an integer"))
            })
            .collect(),
        Some(other) => Err(serde::de::Error::custom(format!(
            "unexpected eos_token_id value: {other}"
        ))),
    }
}

/// RoPE configuration inside `text_config.rope_parameters`.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// HF uses `"rope_type"`, MLX conversions use `"type"`.
    #[serde(default = "default_rope_type", alias = "type")]
    pub rope_type: String,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: DEFAULT_ROPE_THETA,
            partial_rotary_factor: DEFAULT_PARTIAL_ROTARY_FACTOR,
            rope_type: "default".to_string(),
            mrope_interleaved: true,
            mrope_section: vec![11, 11, 10],
        }
    }
}

/// Multi-Token Prediction (`text_config.mtp`) configuration block.
#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    #[serde(default = "default_true")]
    pub hybrid: bool,
    #[serde(default = "default_mtp_layer_types")]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub mtp_use_hidden_state_from_layer: Option<usize>,
    #[serde(default = "default_mtp_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional override for MTP routed expert count (defaults to `text_config.num_experts`).
    #[serde(default)]
    pub num_experts: Option<usize>,
    /// Optional override for MTP top-k experts (defaults to `text_config.num_experts_per_tok`).
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            hybrid: true,
            layer_types: vec!["full_attention".to_string()],
            mtp_use_hidden_state_from_layer: None,
            num_hidden_layers: 1,
            rope_theta: DEFAULT_ROPE_THETA,
            num_experts: None,
            num_experts_per_tok: None,
        }
    }
}

/// Text backbone, PLE, QSA, MoE, and MTP configuration (`text_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_eos_token_ids")]
    pub eos_token_id: Vec<i64>,

    // Hyper-connection (4-stream GatedResidual)
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,

    // MoE
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_shared_expert_intermediate_size")]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // QSA sparse attention indexer
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,

    // PLE (Per-Layer N-gram Embedding)
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_make_ngram_vocab_size_divisible_by")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    #[serde(default = "default_ple_seed")]
    pub seed: u64,

    // MTP
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
}

impl Qwen4TextConfig {
    /// Effective PLE embedding dimension (defaults to `hidden_size`).
    pub fn effective_ple_embed_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Primary EOS token id used for PLE n-gram boundary resets.
    pub fn primary_eos_token_id(&self) -> i64 {
        self.eos_token_id.first().copied().unwrap_or(248_044)
    }

    /// Effective rotary dimension for full attention and MTP layers.
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        ((self.head_dim as f32) * factor).round() as usize
    }

    /// Returns the 0-based `ple_layer_index` if 0-based decoder `layer_idx` has PLE.
    ///
    /// Note: `ple_layer_ids` in Qwen4 `config.json` is 1-indexed (`[2]` -> `layers.1.ple`).
    pub fn ple_layer_index_for(&self, layer_idx: usize) -> Option<usize> {
        let one_indexed = layer_idx + 1;
        self.ple_layer_ids.iter().position(|&id| id == one_indexed)
    }

    /// Effective MTP configuration if MTP is enabled on this checkpoint.
    pub fn effective_mtp(&self) -> Option<MtpConfig> {
        if let Some(mtp) = &self.mtp {
            if mtp.num_hidden_layers > 0 {
                return Some(mtp.clone());
            }
        }
        self.mtp_num_hidden_layers.filter(|&n| n > 0).map(|n| MtpConfig {
            num_hidden_layers: n,
            layer_types: vec!["full_attention".to_string(); n],
            ..MtpConfig::default()
        })
    }
}

/// Per-module affine quantization specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantSpec {
    pub bits: i32,
    pub group_size: i32,
}

/// Quantization config supporting default parameters and per-module overrides
/// (as emitted by oQ / mlx-lm in `mlx-community/Qwen4-35B-A3B-oQ4e-mtp/config.json`).
#[derive(Debug, Clone)]
pub struct QuantConfig {
    pub default_bits: i32,
    pub default_group_size: i32,
    pub mode: String,
    overrides: HashMap<String, QuantSpec>,
}

impl QuantConfig {
    /// Parse `quantization` or `quantization_config` from a `config.json` string.
    pub fn from_config_str(s: &str) -> Result<Option<Self>> {
        let v: Value = serde_json::from_str(s)?;
        Self::from_json_value(&v)
    }

    /// Parse from an already-decoded root JSON object.
    pub fn from_json_value(v: &Value) -> Result<Option<Self>> {
        let q = v.get("quantization").or_else(|| v.get("quantization_config"));
        let Some(q) = q else {
            return Ok(None);
        };
        if q.is_null() {
            return Ok(None);
        }
        let obj = q
            .as_object()
            .ok_or_else(|| Error::Config("quantization field must be a JSON object".into()))?;

        let default_bits = obj.get("bits").and_then(Value::as_i64).unwrap_or(4) as i32;
        let default_group_size = obj.get("group_size").and_then(Value::as_i64).unwrap_or(64) as i32;
        let mode = obj
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("affine")
            .to_string();

        let mut overrides = HashMap::new();
        for (k, val) in obj {
            if let Some(o) = val.as_object() {
                if let (Some(bits), Some(group_size)) = (
                    o.get("bits").and_then(Value::as_i64),
                    o.get("group_size").and_then(Value::as_i64),
                ) {
                    overrides.insert(
                        k.clone(),
                        QuantSpec {
                            bits: bits as i32,
                            group_size: group_size as i32,
                        },
                    );
                }
            }
        }

        Ok(Some(Self {
            default_bits,
            default_group_size,
            mode,
            overrides,
        }))
    }

    /// Return the effective `(bits, group_size)` for a module prefix (without `.weight`/`.scales`/`.biases`).
    pub fn quant_for(&self, prefix: &str) -> QuantSpec {
        self.overrides.get(prefix).copied().unwrap_or(QuantSpec {
            bits: self.default_bits,
            group_size: self.default_group_size,
        })
    }

    /// Number of per-module overrides parsed from the checkpoint config.
    pub fn num_overrides(&self) -> usize {
        self.overrides.len()
    }
}

/// Top-level `config.json` container for Qwen4-35B-A3B (multimodal or text-only).
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
    pub tie_word_embeddings: bool,
    pub quantization: Option<QuantConfig>,
}

impl Qwen4Config {
    /// Load and parse `config.json` from a model directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(model_dir.join("config.json"))?;
        Self::from_json_str(&raw)
    }

    /// Parse a Qwen4 `config.json` string (accepts both wrapped `text_config` and flat text config).
    pub fn from_json_str(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s)?;
        let model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("qwen4_moe")
            .to_string();
        let quantization = QuantConfig::from_json_value(&root)?;
        let top_tie = root
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let text_val = root.get("text_config").unwrap_or(&root);
        let mut text_config: Qwen4TextConfig = serde_json::from_value(text_val.clone())?;
        if top_tie {
            text_config.tie_word_embeddings = true;
        }
        // Inherit top-level eos_token_id if absent on text_config.
        if text_config.eos_token_id.is_empty() {
            if let Some(eos) = root.get("eos_token_id") {
                if let Some(id) = eos.as_i64() {
                    text_config.eos_token_id = vec![id];
                } else if let Some(arr) = eos.as_array() {
                    text_config.eos_token_id = arr.iter().filter_map(Value::as_i64).collect();
                }
            }
        }

        Ok(Self {
            model_type,
            tie_word_embeddings: text_config.tie_word_embeddings,
            text_config,
            quantization,
        })
    }
}
