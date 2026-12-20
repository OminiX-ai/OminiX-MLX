//! Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) configuration derived strictly from `params.json`.

use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub has_indexer: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpDecayConfig {
    pub activation: String,
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: i32,
    pub n_v_heads: i32,
    pub qk_head_dim: i32,
    pub v_head_dim: i32,
    pub conv_kernel_size: i32,
    pub output_gate: String,
    pub decay: GdpDecayConfig,
    pub num_householder: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    pub topk: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    #[serde(default)]
    pub rope_head_dim: i32,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default = "default_dsa_norm_eps")]
    pub norm_eps: f32,
    pub sharing: Option<String>,
    #[serde(default = "default_true")]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

fn default_dsa_norm_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: i32,
    pub num_experts_per_tok: i32,
    pub routed_scale: f32,
    pub expert_hidden_dim: i32,
    pub num_shared_experts: i32,
    pub expert_latent_dim: i32,
    #[serde(default = "default_true")]
    pub expert_latent_rms_norm: bool,
    #[serde(default = "default_true")]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default = "default_renorm")]
    pub renorm_strategy: String,
    #[serde(default = "default_true")]
    pub use_load_balancing_bias: bool,
    #[serde(default = "default_bias_space")]
    pub router_bias_space: String,
}

fn default_renorm() -> String {
    "NORMALIZED_SIGMOID".to_string()
}
fn default_bias_space() -> String {
    "logit".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualRetention {
    pub init: f32,
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: i32,
    #[serde(default)]
    pub wide_embedding: bool,
    pub retention: WideResidualRetention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualConfig {
    pub wide_residual: WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub n_layers: i32,
    pub depth: i32,
    #[serde(default = "default_megatron")]
    pub norm_strategy: String,
    #[serde(default = "default_true")]
    pub is_moe: bool,
    #[serde(default)]
    pub shortcut_moe: bool,
    pub dsa: Option<DsaConfig>,
}

fn default_megatron() -> String {
    "megatron".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionEncoderConfig {
    pub image_token_id: i32,
    pub image_break_token_id: i32,
    pub image_end_token_id: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub spatial_merge_size: i32,
    pub hidden_size: i32,
    pub num_channels: i32,
    pub image_size: i32,
    pub max_image_size: i32,
    pub patch_size: i32,
    pub rope_theta: f32,
    #[serde(default = "default_true")]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default = "default_true")]
    pub projector_gelu_tanh_approximate: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5Params {
    pub dim: i32,
    pub n_layers: i32,
    pub head_dim: i32,
    pub hidden_dim: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub norm_eps: f32,
    pub vocab_size: i32,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: Option<usize>,
    pub max_seq_len: Option<usize>,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub vision_encoder: Option<VisionEncoderConfig>,
    pub mtp: Option<MtpConfig>,
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_clamp_scale")]
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default = "default_true")]
    pub unemb_logits_in_fp32: bool,
    pub gdp: GdpConfig,
    pub residual: ResidualConfig,
}

fn default_clamp_scale() -> f32 {
    16.0
}

#[derive(Debug, Clone)]
pub struct Mistral5Config {
    pub params: Mistral5Params,
    pub blocks: Vec<BlockSpec>,
    pub max_model_len: usize,
}

impl Mistral5Config {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let params: Mistral5Params = serde_json::from_str(&txt)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        Self::from_params(params)
    }

    pub fn from_params(params: Mistral5Params) -> Result<Self, String> {
        let pat = &params.hybrid_layer_pattern;
        if pat.len() != params.n_layers as usize {
            return Err(format!(
                "hybrid_layer_pattern len {} != n_layers {}",
                pat.len(),
                params.n_layers
            ));
        }

        // Parse sharing pattern across sublayers
        let sub_sharing: Vec<String> = match &params.dsa.sharing {
            Some(s) => s.split(',').map(|x| x.trim().to_string()).collect(),
            None => vec![],
        };

        let mut blocks: Vec<BlockSpec> = Vec::new();
        for (sub_idx, ch) in pat.chars().enumerate() {
            match ch {
                'M' => {
                    blocks.push(BlockSpec {
                        block_idx: blocks.len(),
                        mixer: MixerKind::Gdp,
                        ffn: FfnKind::None,
                        has_indexer: false,
                    });
                }
                '*' => {
                    let has_indexer = if sub_sharing.len() == pat.len() {
                        sub_sharing[sub_idx] == "full"
                    } else {
                        true
                    };
                    blocks.push(BlockSpec {
                        block_idx: blocks.len(),
                        mixer: MixerKind::Dsa,
                        ffn: FfnKind::None,
                        has_indexer,
                    });
                }
                '-' => {
                    let last = blocks
                        .last_mut()
                        .ok_or_else(|| "'-' without preceding mixer".to_string())?;
                    if last.ffn != FfnKind::None {
                        return Err(format!("duplicate FFN at sublayer {sub_idx}"));
                    }
                    last.ffn = FfnKind::Dense;
                }
                'E' => {
                    let last = blocks
                        .last_mut()
                        .ok_or_else(|| "'E' without preceding mixer".to_string())?;
                    if last.ffn != FfnKind::None {
                        return Err(format!("duplicate FFN at sublayer {sub_idx}"));
                    }
                    last.ffn = FfnKind::Moe;
                }
                other => {
                    return Err(format!(
                        "unexpected hybrid_layer_pattern char {other:?} at {sub_idx}"
                    ));
                }
            }
        }

        let max_model_len = params
            .max_position_embeddings
            .or(params.max_seq_len)
            .ok_or_else(|| "params.json missing max_position_embeddings / max_seq_len".to_string())?;

        Ok(Self {
            params,
            blocks,
            max_model_len,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_residual_streams(&self) -> i32 {
        self.params.residual.wide_residual.num_residuals
    }

    pub fn wide_residual_max_forget(&self) -> f32 {
        self.params.residual.wide_residual.retention.max_forget
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_real_params_json() {
        let p = Path::new("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4/meta/params.json");
        if !p.exists() {
            return;
        }
        let cfg = Mistral5Config::from_file(p).expect("parse params.json");
        assert_eq!(cfg.num_blocks(), 52);
        assert_eq!(cfg.max_model_len, 1_048_576);
        assert_eq!(cfg.blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(), 40);
        assert_eq!(cfg.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count(), 12);
        assert_eq!(cfg.blocks.iter().filter(|b| b.has_indexer).count(), 12);
        assert_eq!(cfg.blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(cfg.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 36);
        assert_eq!(cfg.blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 12);
    }
}
