//! MAGI-2 model & evaluation configuration parsed directly from `config.json` / `configs/magi2.json`.

use std::path::Path;

use mlx_rs::error::Exception;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct MhcConfig {
    pub num_stream: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoEConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub num_heads: usize,
    pub moe_layers: Vec<usize>,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub modality_specific_expert_intermediate_size: usize,
    pub split_merge_intermediate_size: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArchConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub intermediate_size: usize,
    pub mm_layers: Vec<usize>,
    pub use_multimodal_rope: bool,
    pub mhc_config: MhcConfig,
    pub moe_config: MoEConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DataProxyConfig {
    pub time_channel_dim: usize,
    pub audio_latent_fps: f64,
    pub time_pos_fps: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EvalConfig {
    pub vae_stride: [usize; 3],
    pub z_dim: usize,
    pub num_inference_steps: usize,
    pub shift: f32,
    pub audio_shift: f32,
    pub data_proxy_config: DataProxyConfig,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_seed() -> u64 {
    42
}

#[derive(Debug, Clone, Deserialize)]
pub struct Magi2Config {
    pub arch_config: ArchConfig,
    pub evaluation_config: EvalConfig,
}

impl Magi2Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Exception> {
        let txt = std::fs::read_to_string(path.as_ref())
            .map_err(|e| Exception::custom(format!("read magi2 config: {e}")))?;
        serde_json::from_str(&txt)
            .map_err(|e| Exception::custom(format!("parse magi2 config: {e}")))
    }
}
