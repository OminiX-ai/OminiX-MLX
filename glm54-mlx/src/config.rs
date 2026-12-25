//! GLM-5.4 (`GlmLoopForConditionalGeneration`, `model_type: "glm_loop"`) configuration loader.
//!
//! Strictly derives all limits (`context_window`, `max_output_tokens`, loop region geometry,
//! MRoPE sections, vision parameters) from `<model_dir>/config.json`, `generation_config.json`,
//! and `processor_config.json` — never hardcodes model limits.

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
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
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
            partial_rotary_factor: Some(1.0),
            mrope_section: Some(vec![8, 12, 12]),
            factor: None,
            original_max_position_embeddings: None,
            mscale_all_dim: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm54TextConfig {
    #[serde(default = "default_text_model_type")]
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

    // DSA Lightning Indexer (with Walsh-Hadamard rotation)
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

    // Loop Transformer geometry (26 prelude + 28 * 2 loop + 24 coda = 106 effective layers)
    #[serde(default = "default_loop_prelude")]
    pub loop_prelude_layers: usize,
    #[serde(default = "default_loop_layers")]
    pub loop_layers: usize,
    #[serde(default = "default_loop_cycles")]
    pub loop_cycles: usize,
    #[serde(default = "default_loop_coda")]
    pub loop_coda_layers: usize,
    #[serde(default = "default_loop_swa_window")]
    pub loop_swa_window: i32,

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
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionRopeParameters {
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_vision_rope_type")]
    pub rope_type: String,
}

fn default_vision_rope_theta() -> f32 {
    10_000.0
}
fn default_vision_rope_type() -> String {
    "axial".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm54VisionConfig {
    #[serde(default = "default_vis_depth")]
    pub depth: usize,
    #[serde(default = "default_vis_hidden")]
    pub hidden_size: i32,
    #[serde(default = "default_vis_heads")]
    pub num_heads: i32,
    #[serde(default = "default_vis_inter")]
    pub intermediate_size: i32,
    #[serde(default = "default_vis_out_hidden")]
    pub out_hidden_size: i32,
    #[serde(default = "default_vis_proj_inter")]
    pub projection_intermediate_size: i32,
    #[serde(default = "default_vis_in_ch")]
    pub in_channels: i32,
    #[serde(default = "default_vis_patch")]
    pub patch_size: i32,
    #[serde(default = "default_vis_spatial_merge")]
    pub spatial_merge_size: i32,
    #[serde(default = "default_vis_temporal_patch")]
    pub temporal_patch_size: i32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(default)]
    pub swiglu_limit: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<VisionRopeParameters>,
}

impl Glm54VisionConfig {
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(default_vision_rope_theta(), |r| r.rope_theta)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageProcessorConfig {
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
    #[serde(default = "default_vis_patch")]
    pub patch_size: i32,
    #[serde(default = "default_vis_spatial_merge")]
    pub merge_size: i32,
    #[serde(default = "default_vis_temporal_patch")]
    pub temporal_patch_size: i32,
    #[serde(default = "default_min_image_tokens")]
    pub min_image_tokens: usize,
    #[serde(default = "default_max_image_tokens")]
    pub max_image_tokens: usize,
}

impl Default for ImageProcessorConfig {
    fn default() -> Self {
        Self {
            image_mean: default_image_mean(),
            image_std: default_image_std(),
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            min_image_tokens: 16,
            max_image_tokens: 8000,
        }
    }
}

/// Top-level GLM-5.4 multimodal configuration (`GlmLoopForConditionalGeneration`).
#[derive(Debug, Clone)]
pub struct Glm54Config {
    pub model_type: String,
    pub text: Glm54TextConfig,
    pub vision: Option<Glm54VisionConfig>,
    pub image_processor: ImageProcessorConfig,
    pub image_start_token_id: i32,
    pub image_token_id: i32,
    pub image_end_token_id: i32,
    pub video_start_token_id: i32,
    pub video_token_id: i32,
    pub video_end_token_id: i32,
    pub eos_token_id: Option<Value>,
    pub max_output_tokens: Option<usize>,
    pub default_temperature: f32,
    pub default_top_p: f32,
}

#[derive(Debug, Deserialize)]
struct RawTopConfig {
    #[serde(default = "default_top_model_type")]
    model_type: String,
    text_config: Option<Glm54TextConfig>,
    vision_config: Option<Glm54VisionConfig>,
    #[serde(default = "default_img_start")]
    image_start_token_id: i32,
    #[serde(default = "default_img_tok")]
    image_token_id: i32,
    #[serde(default = "default_img_end")]
    image_end_token_id: i32,
    #[serde(default = "default_vid_start")]
    video_start_token_id: i32,
    #[serde(default = "default_vid_tok")]
    video_token_id: i32,
    #[serde(default = "default_vid_end")]
    video_end_token_id: i32,
    eos_token_id: Option<Value>,
}

fn default_top_model_type() -> String {
    "glm_loop".to_string()
}
fn default_text_model_type() -> String {
    "glm_loop_text".to_string()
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
fn default_loop_prelude() -> usize {
    26
}
fn default_loop_layers() -> usize {
    28
}
fn default_loop_cycles() -> usize {
    2
}
fn default_loop_coda() -> usize {
    24
}
fn default_loop_swa_window() -> i32 {
    128
}
fn default_vis_depth() -> usize {
    24
}
fn default_vis_hidden() -> i32 {
    1024
}
fn default_vis_heads() -> i32 {
    16
}
fn default_vis_inter() -> i32 {
    4096
}
fn default_vis_out_hidden() -> i32 {
    6144
}
fn default_vis_proj_inter() -> i32 {
    10240
}
fn default_vis_in_ch() -> i32 {
    3
}
fn default_vis_patch() -> i32 {
    14
}
fn default_vis_spatial_merge() -> i32 {
    2
}
fn default_vis_temporal_patch() -> i32 {
    2
}
fn default_img_start() -> i32 {
    154830
}
fn default_img_tok() -> i32 {
    154854
}
fn default_img_end() -> i32 {
    154831
}
fn default_vid_start() -> i32 {
    154832
}
fn default_vid_tok() -> i32 {
    154855
}
fn default_vid_end() -> i32 {
    154833
}
fn default_image_mean() -> [f32; 3] {
    [0.48145466, 0.4578275, 0.40821073]
}
fn default_image_std() -> [f32; 3] {
    [0.26862954, 0.26130258, 0.27577711]
}
fn default_min_image_tokens() -> usize {
    16
}
fn default_max_image_tokens() -> usize {
    8000
}

impl Glm54Config {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let top: RawTopConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;

        // Support both official nested `text_config` and flat synthetic test configs
        let text = match top.text_config {
            Some(tc) => tc,
            None => serde_json::from_str::<Glm54TextConfig>(&raw)
                .map_err(|e| format!("failed to parse text config {}: {e}", cfg_path.display()))?,
        };

        if text.loop_prelude_layers + text.loop_layers + text.loop_coda_layers
            != text.num_hidden_layers
        {
            return Err(format!(
                "invalid loop geometry: prelude({}) + loop({}) + coda({}) != num_hidden_layers({})",
                text.loop_prelude_layers,
                text.loop_layers,
                text.loop_coda_layers,
                text.num_hidden_layers
            ));
        }
        if text.loop_cycles < 1 {
            return Err(format!("loop_cycles must be >= 1, got {}", text.loop_cycles));
        }

        let mut eos_token_id = top.eos_token_id.or_else(|| text.eos_token_id.clone());
        let mut max_output_tokens = None;
        let mut default_temperature = 1.0f32;
        let mut default_top_p = 0.95f32;

        let gen_path = model_dir.join("generation_config.json");
        if let Ok(gen_raw) = fs::read_to_string(&gen_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&gen_raw) {
                if let Some(m) = v
                    .get("max_new_tokens")
                    .or_else(|| v.get("max_length"))
                    .and_then(|x| x.as_u64())
                {
                    max_output_tokens = Some(m as usize);
                }
                if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                    default_temperature = t as f32;
                }
                if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
                    default_top_p = p as f32;
                }
                if eos_token_id.is_none() {
                    eos_token_id = v.get("eos_token_id").cloned();
                }
            }
        }

        let mut image_processor = ImageProcessorConfig::default();
        let proc_path = model_dir.join("processor_config.json");
        if let Ok(proc_raw) = fs::read_to_string(&proc_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&proc_raw) {
                if let Some(ip) = v.get("image_processor") {
                    if let Ok(parsed) = serde_json::from_value::<ImageProcessorConfig>(ip.clone()) {
                        image_processor = parsed;
                    }
                }
            }
        }

        Ok(Self {
            model_type: top.model_type,
            text,
            vision: top.vision_config,
            image_processor,
            image_start_token_id: top.image_start_token_id,
            image_token_id: top.image_token_id,
            image_end_token_id: top.image_end_token_id,
            video_start_token_id: top.video_start_token_id,
            video_token_id: top.video_token_id,
            video_end_token_id: top.video_end_token_id,
            eos_token_id,
            max_output_tokens,
            default_temperature,
            default_top_p,
        })
    }

    /// Context window derived strictly from `config.json` (+ optional `GLM54_MAX_MODEL_LEN` override).
    pub fn context_window(&self) -> usize {
        if let Ok(v) = std::env::var("GLM54_MAX_MODEL_LEN") {
            if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
        let mut ctx = self.text.max_position_embeddings;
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

    pub fn effective_num_hidden_layers(&self) -> usize {
        self.text.loop_prelude_layers
            + self.text.loop_cycles * self.text.loop_layers
            + self.text.loop_coda_layers
    }

    pub fn rope_params_ref(&self) -> Option<&RopeParameters> {
        self.text
            .rope_parameters
            .as_ref()
            .or(self.text.rope_scaling.as_ref())
    }

    pub fn effective_rope_theta(&self) -> f32 {
        if let Some(rp) = self.rope_params_ref() {
            return rp.rope_theta;
        }
        self.text.rope_theta.unwrap_or(8_000_000.0)
    }

    pub fn mrope_section(&self) -> [usize; 3] {
        if let Some(rp) = self.rope_params_ref() {
            if let Some(ref sec) = rp.mrope_section {
                if sec.len() == 3 {
                    return [sec[0], sec[1], sec[2]];
                }
            }
        }
        // Derive proportional 3-section fallback summing to qk_rope_head_dim / 2
        let half = (self.text.qk_rope_head_dim / 2) as usize;
        if half == 32 {
            [8, 12, 12]
        } else {
            let t = (half / 4).max(1);
            let rem = half - t;
            let h = rem / 2;
            let w = rem - h;
            [t, h, w]
        }
    }

    pub fn q_head_dim(&self) -> i32 {
        self.text.qk_nope_head_dim + self.text.qk_rope_head_dim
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

    pub fn is_full_indexer(&self, layer_idx: usize) -> bool {
        if layer_idx >= self.text.num_hidden_layers {
            return true;
        }
        if let Some(ref types) = self.text.indexer_types {
            if let Some(t) = types.get(layer_idx) {
                return t == "full";
            }
        }
        let f = self.text.index_topk_freq.max(1);
        let o = self.text.index_skip_topk_offset;
        let idx = (layer_idx + 1).saturating_sub(o);
        idx % f == 0
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if layer_idx >= self.text.num_hidden_layers {
            return self.text.n_routed_experts.is_some();
        }
        if let Some(ref types) = self.text.mlp_layer_types {
            if let Some(t) = types.get(layer_idx) {
                return t == "sparse";
            }
        }
        self.text.n_routed_experts.is_some()
            && layer_idx >= self.text.first_k_dense_replace
            && (layer_idx % self.text.moe_layer_freq.max(1) == 0)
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
