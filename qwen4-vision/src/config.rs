//! Configuration types for `qwen4_moe_vision`, M-RoPE, and image preprocessing.
//!
//! Defaults match the ground-truth `Qwen4-35B-A3B` (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`)
//! checkpoint verified from `config.json`, `preprocessor_config.json`, and safetensors headers.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Vision encoder configuration (`config.json["vision_config"]`).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct VisionConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_num_heads")]
    pub num_heads: i32,
    #[serde(default = "default_in_channels")]
    pub in_channels: i32,
    #[serde(default = "default_patch_size")]
    pub patch_size: i32,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: i32,
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: i32,
    #[serde(default = "default_num_position_embeddings")]
    pub num_position_embeddings: i32,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "default_vision_rope_theta")]
    pub vision_rope_theta: f32,
}

fn default_model_type() -> String {
    "qwen4_moe_vision".to_string()
}
fn default_depth() -> usize {
    27
}
fn default_hidden_size() -> i32 {
    1152
}
fn default_intermediate_size() -> i32 {
    4304
}
fn default_num_heads() -> i32 {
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
fn default_out_hidden_size() -> i32 {
    2048
}
fn default_num_position_embeddings() -> i32 {
    2304
}
fn default_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn default_layer_norm_eps() -> f32 {
    1e-6
}
fn default_vision_rope_theta() -> f32 {
    10_000.0
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            depth: default_depth(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_heads: default_num_heads(),
            in_channels: default_in_channels(),
            patch_size: default_patch_size(),
            spatial_merge_size: default_spatial_merge_size(),
            temporal_patch_size: default_temporal_patch_size(),
            out_hidden_size: default_out_hidden_size(),
            num_position_embeddings: default_num_position_embeddings(),
            hidden_act: default_hidden_act(),
            deepstack_visual_indexes: Vec::new(),
            layer_norm_eps: default_layer_norm_eps(),
            vision_rope_theta: default_vision_rope_theta(),
        }
    }
}

impl VisionConfig {
    /// Per-head dimension (`hidden_size / num_heads`, default `72`).
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    /// Square side length of the learned 2D position embedding grid (`sqrt(2304) = 48`).
    pub fn num_grid_per_side(&self) -> i32 {
        (self.num_position_embeddings as f64).sqrt().round() as i32
    }

    /// Number of patches merged into one visual token (`spatial_merge_size^2 = 4`).
    pub fn spatial_merge_unit(&self) -> i32 {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Hidden width entering the merger MLP (`hidden_size * spatial_merge_size^2 = 4608`).
    pub fn merged_hidden_size(&self) -> i32 {
        self.hidden_size * self.spatial_merge_unit()
    }

    /// Flattened elements per raw 3D patch (`in_channels * temporal_patch_size * patch_size^2 = 1536`).
    pub fn patch_dim(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Validate architectural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.depth == 0 {
            return Err(Error::InvalidInput("vision depth must be > 0".into()));
        }
        if self.hidden_size <= 0 || self.num_heads <= 0 || self.hidden_size % self.num_heads != 0 {
            return Err(Error::InvalidInput(format!(
                "hidden_size ({}) must be a positive multiple of num_heads ({})",
                self.hidden_size, self.num_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim % 4 != 0 {
            return Err(Error::InvalidInput(format!(
                "vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE"
            )));
        }
        if self.patch_size <= 0 || self.temporal_patch_size <= 0 || self.in_channels <= 0 {
            return Err(Error::InvalidInput(
                "patch_size, temporal_patch_size, and in_channels must be positive".into(),
            ));
        }
        if self.spatial_merge_size <= 0 {
            return Err(Error::InvalidInput(
                "spatial_merge_size must be positive".into(),
            ));
        }
        let side = self.num_grid_per_side();
        if side <= 0 || side * side != self.num_position_embeddings {
            return Err(Error::InvalidInput(format!(
                "num_position_embeddings ({}) must be a perfect square",
                self.num_position_embeddings
            )));
        }
        if self.intermediate_size <= 0 || self.out_hidden_size <= 0 {
            return Err(Error::InvalidInput(
                "intermediate_size and out_hidden_size must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Parse `VisionConfig` from either a top-level `config.json` (containing `vision_config`)
    /// or a standalone `vision_config` JSON object.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(json)?;
        let target = value.get("vision_config").unwrap_or(&value);
        let cfg: Self = serde_json::from_value(target.clone())?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load `VisionConfig` from a model directory's `config.json`.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(model_dir.join("config.json"))?;
        Self::from_json_str(&content)
    }
}

/// 3D Multimodal RoPE (M-RoPE) configuration for Qwen4-MoE text attention layers.
///
/// Defaults match `Qwen4-35B-A3B`: `head_dim=256`, `partial_rotary_factor=0.25` (64 rotary dims = 32 pairs),
/// `mrope_interleaved=true`, `mrope_section=[11, 11, 10]`, `rope_theta=10_000_000`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct MropeConfig {
    #[serde(default = "default_mrope_interleaved")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_text_head_dim")]
    pub head_dim: i32,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: i32,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: i32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: i32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: i32,
}

fn default_mrope_interleaved() -> bool {
    true
}
fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}
fn default_partial_rotary_factor() -> f32 {
    0.25
}
fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_text_head_dim() -> i32 {
    256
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

impl Default for MropeConfig {
    fn default() -> Self {
        Self {
            mrope_interleaved: default_mrope_interleaved(),
            mrope_section: default_mrope_section(),
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_theta: default_rope_theta(),
            head_dim: default_text_head_dim(),
            spatial_merge_size: default_spatial_merge_size(),
            image_token_id: default_image_token_id(),
            video_token_id: default_video_token_id(),
            vision_start_token_id: default_vision_start_token_id(),
            vision_end_token_id: default_vision_end_token_id(),
        }
    }
}

impl MropeConfig {
    /// Number of rotated dimensions (`head_dim * partial_rotary_factor = 64`).
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    /// Number of rotary frequency pairs (`rotary_dim / 2 = 32 = 11 + 11 + 10`).
    pub fn num_freq_pairs(&self) -> usize {
        self.rotary_dim() / 2
    }

    /// Validate M-RoPE section sum and partial rotary bounds.
    pub fn validate(&self) -> Result<()> {
        let rdim = self.rotary_dim();
        if rdim == 0 || rdim % 2 != 0 || rdim > self.head_dim as usize {
            return Err(Error::InvalidInput(format!(
                "invalid rotary_dim ({rdim}) for head_dim ({}) and partial_rotary_factor ({})",
                self.head_dim, self.partial_rotary_factor
            )));
        }
        let sec_sum: usize = self.mrope_section.iter().sum();
        if sec_sum != rdim / 2 {
            return Err(Error::InvalidInput(format!(
                "sum(mrope_section) = {sec_sum} must equal rotary_dim / 2 = {}",
                rdim / 2
            )));
        }
        if self.spatial_merge_size <= 0 {
            return Err(Error::InvalidInput(
                "spatial_merge_size must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Parse `MropeConfig` from top-level `config.json`.
    pub fn from_model_config_json(json: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(json)?;
        let mut cfg = Self::default();

        if let Some(id) = v.get("image_token_id").and_then(|x| x.as_i64()) {
            cfg.image_token_id = id as i32;
        }
        if let Some(id) = v.get("video_token_id").and_then(|x| x.as_i64()) {
            cfg.video_token_id = id as i32;
        }
        if let Some(id) = v.get("vision_start_token_id").and_then(|x| x.as_i64()) {
            cfg.vision_start_token_id = id as i32;
        }
        if let Some(id) = v.get("vision_end_token_id").and_then(|x| x.as_i64()) {
            cfg.vision_end_token_id = id as i32;
        }
        if let Some(vc) = v.get("vision_config") {
            if let Some(m) = vc.get("spatial_merge_size").and_then(|x| x.as_i64()) {
                cfg.spatial_merge_size = m as i32;
            }
        }
        if let Some(tc) = v.get("text_config") {
            if let Some(hd) = tc.get("head_dim").and_then(|x| x.as_i64()) {
                cfg.head_dim = hd as i32;
            }
            if let Some(prf) = tc.get("partial_rotary_factor").and_then(|x| x.as_f64()) {
                cfg.partial_rotary_factor = prf as f32;
            }
            if let Some(rp) = tc.get("rope_parameters") {
                if let Some(inter) = rp.get("mrope_interleaved").and_then(|x| x.as_bool()) {
                    cfg.mrope_interleaved = inter;
                }
                if let Some(theta) = rp.get("rope_theta").and_then(|x| x.as_f64()) {
                    cfg.rope_theta = theta;
                }
                if let Some(prf) = rp.get("partial_rotary_factor").and_then(|x| x.as_f64()) {
                    cfg.partial_rotary_factor = prf as f32;
                }
                if let Some(sec) = rp.get("mrope_section").and_then(|x| x.as_array()) {
                    if sec.len() == 3 {
                        cfg.mrope_section = [
                            sec[0].as_u64().unwrap_or(11) as usize,
                            sec[1].as_u64().unwrap_or(11) as usize,
                            sec[2].as_u64().unwrap_or(10) as usize,
                        ];
                    }
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Image preprocessing configuration matching `preprocessor_config.json` (`Qwen2VLImageProcessorFast`).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct PreprocessorSize {
    #[serde(default = "default_shortest_edge")]
    pub shortest_edge: u32,
    #[serde(default = "default_longest_edge")]
    pub longest_edge: u32,
}

fn default_shortest_edge() -> u32 {
    65_536
}
fn default_longest_edge() -> u32 {
    16_777_216
}

impl Default for PreprocessorSize {
    fn default() -> Self {
        Self {
            shortest_edge: default_shortest_edge(),
            longest_edge: default_longest_edge(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct PreprocessorConfig {
    #[serde(default)]
    pub size: PreprocessorSize,
    #[serde(default = "default_patch_u32")]
    pub patch_size: u32,
    #[serde(default = "default_temporal_u32")]
    pub temporal_patch_size: u32,
    #[serde(default = "default_merge_u32")]
    pub merge_size: u32,
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
}

fn default_patch_u32() -> u32 {
    16
}
fn default_temporal_u32() -> u32 {
    2
}
fn default_merge_u32() -> u32 {
    2
}
fn default_image_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_image_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}

impl Default for PreprocessorConfig {
    fn default() -> Self {
        Self {
            size: PreprocessorSize::default(),
            patch_size: default_patch_u32(),
            temporal_patch_size: default_temporal_u32(),
            merge_size: default_merge_u32(),
            image_mean: default_image_mean(),
            image_std: default_image_std(),
        }
    }
}

impl PreprocessorConfig {
    /// Grid alignment factor (`patch_size * merge_size = 32`).
    pub fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    /// Load from `preprocessor_config.json` in a model directory, falling back to defaults if absent.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("preprocessor_config.json");
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }
}
