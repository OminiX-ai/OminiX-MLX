//! GLM-5.3 (`GlmMoeDsaForCausalLM`) configuration loader.
//! Derives all model limits (context window, max output tokens, indexer schedule,
//! rope parameters) strictly from `<model_dir>/config.json` and `generation_config.json`.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub mscale_all_dim: Option<f32>,
}

fn default_rope_theta() -> f32 {
    8_000_000.0
}

fn default_rope_type() -> String {
    "default".to_string()
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            rope_type: default_rope_type(),
            factor: None,
            original_max_position_embeddings: None,
            mscale_all_dim: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm53Config {
    pub model_type: String,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub intermediate_size: i32,
    pub moe_intermediate_size: i32,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default)]
    pub n_routed_experts: Option<i32>,
    #[serde(default)]
    pub n_shared_experts: Option<i32>,
    #[serde(default = "default_experts_per_tok")]
    pub num_experts_per_tok: i32,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_one_i32")]
    pub n_group: i32,
    #[serde(default = "default_one_i32")]
    pub topk_group: i32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_topk_method")]
    pub topk_method: String,

    // MLA dimensions
    pub q_lora_rank: i32,
    pub kv_lora_rank: i32,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    #[serde(default)]
    pub attention_bias: bool,

    // DSA Lightning Indexer
    pub index_n_heads: i32,
    pub index_head_dim: i32,
    pub index_topk: i32,
    #[serde(default = "default_one")]
    pub index_topk_freq: usize,
    #[serde(default)]
    pub index_skip_topk_offset: usize,
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub indexer_rope_interleave: bool,
    #[serde(default = "default_true")]
    pub index_share_for_mtp_iteration: bool,

    // RoPE & Norms
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f32>,

    // MTP & Token IDs
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,

    // Derived runtime metadata (not necessarily in config.json)
    #[serde(skip)]
    pub max_output_tokens: Option<usize>,
    #[serde(skip)]
    pub default_temperature: f32,
    #[serde(skip)]
    pub default_top_p: f32,
}

fn default_one() -> usize {
    1
}
fn default_one_i32() -> i32 {
    1
}
fn default_experts_per_tok() -> i32 {
    8
}
fn default_routed_scaling() -> f32 {
    2.5
}
fn default_true() -> bool {
    true
}
fn default_rms_eps() -> f32 {
    1e-5
}
fn default_scoring_func() -> String {
    "sigmoid".to_string()
}
fn default_topk_method() -> String {
    "noaux_tc".to_string()
}

impl Glm53Config {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let mut cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;

        // Check generation_config.json for max_new_tokens / temperature / top_p / eos_token_id
        cfg.default_temperature = 1.0;
        cfg.default_top_p = 0.95;
        let gen_path = model_dir.join("generation_config.json");
        if let Ok(gen_raw) = fs::read_to_string(&gen_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&gen_raw) {
                if let Some(m) = v
                    .get("max_new_tokens")
                    .or_else(|| v.get("max_length"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.max_output_tokens = Some(m as usize);
                }
                if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                    cfg.default_temperature = t as f32;
                }
                if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
                    cfg.default_top_p = p as f32;
                }
                if cfg.eos_token_id.is_none() {
                    cfg.eos_token_id = v.get("eos_token_id").cloned();
                }
            }
        }
        Ok(cfg)
    }

    /// Context window derived from config.json (plus optional explicit operator env override).
    pub fn context_window(&self) -> usize {
        if let Ok(v) = std::env::var("GLM53_MAX_MODEL_LEN") {
            if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
        let mut ctx = self.max_position_embeddings;
        if let Some(rp) = self.rope_params_ref() {
            if let (Some(orig), Some(fac)) = (rp.original_max_position_embeddings, rp.factor) {
                let scaled = ((orig as f64) * (fac as f64)).round() as usize;
                if scaled > ctx {
                    ctx = scaled;
                }
            }
        }
        ctx
    }

    pub fn rope_params_ref(&self) -> Option<&RopeParameters> {
        self.rope_parameters.as_ref().or(self.rope_scaling.as_ref())
    }

    pub fn effective_rope_theta(&self) -> f32 {
        if let Some(rp) = self.rope_params_ref() {
            return rp.rope_theta;
        }
        self.rope_theta.unwrap_or(8_000_000.0)
    }

    pub fn q_head_dim(&self) -> i32 {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn attention_scale(&self) -> f32 {
        let mut scale = (self.q_head_dim() as f32).powf(-0.5);
        if let Some(rp) = self.rope_params_ref() {
            if let (Some(ms), Some(fac)) = (rp.mscale_all_dim, rp.factor) {
                if ms != 0.0 && fac > 1.0 {
                    let s = 0.1 * ms * fac.ln() + 1.0;
                    scale *= s * s;
                }
            }
        }
        scale
    }

    /// Whether main layer `layer_idx` owns its own Lightning Indexer ("full") or reuses
    /// the preceding full layer's `topk_indices` ("shared").
    pub fn is_full_indexer(&self, layer_idx: usize) -> bool {
        if layer_idx >= self.num_hidden_layers {
            // MTP layer 78 always has its own full indexer weights
            return true;
        }
        if let Some(ref types) = self.indexer_types {
            if let Some(t) = types.get(layer_idx) {
                return t == "full";
            }
        }
        let f = self.index_topk_freq.max(1);
        let o = self.index_skip_topk_offset;
        let idx = (layer_idx + 1).saturating_sub(o);
        idx % f == 0
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if let Some(ref types) = self.mlp_layer_types {
            if let Some(t) = types.get(layer_idx) {
                return t == "sparse";
            }
        }
        self.n_routed_experts.is_some()
            && layer_idx >= self.first_k_dense_replace
            && (layer_idx % self.moe_layer_freq.max(1) == 0)
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        let mut out = Vec::new();
        match &self.eos_token_id {
            Some(Value::Number(n)) => {
                if let Some(id) = n.as_i64() {
                    out.push(id as i32);
                }
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        out.push(id as i32);
                    }
                }
            }
            _ => {}
        }
        out
    }
}
