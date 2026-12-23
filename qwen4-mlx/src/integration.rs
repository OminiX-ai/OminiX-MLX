//! End-to-end integration wiring `qwen4-ple-mtp` (PLE SSD/RAM n-gram embeddings,
//! 1-layer MTP speculative drafter/verifier, native Tiktoken tokenizer & chat encoder)
//! and `qwen4-vision` (27-layer ViT encoder, preprocessing, 3D interleaved M-RoPE)
//! into [`Qwen4Model`].

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    module::Module,
    nn,
    ops::{concatenate_axis, indexing::take_axis},
    quantization::MaybeQuantized,
    transforms::eval,
    Array, Dtype,
};
use mlx_rs_core::error::{Error, Result as CoreResult};
use qwen4_ple_mtp::{
    MtpTargetModel, PleCache, PleConfig, PleLoadMode, Qwen4Config as PleMtpConfig, Qwen4MtpModule,
    Qwen4PleLayer, Qwen4Tokenizer, TargetForwardOutput, TrimmableKvCache,
};
use qwen4_vision::{
    compute_mrope_cos_sin, get_rope_index, preprocess_image_bytes, preprocess_image_rgb,
    MropeConfig, PreprocessorConfig, Qwen4VisionTower, VisionConfig,
};

use crate::cache::{PleLayerCache, Qwen4Cache};
use crate::config::Qwen4MoeConfig;
use crate::model::{
    is_core_text_weight_key, load_model_from_weights_mut, load_weights_matching, ForwardOutput,
    MtpHook, PleHook, Qwen4Model,
};

// ============================================================================
// Loading Options & Weight Key Classification
// ============================================================================

/// Storage policy for Per-Layer N-gram Embedding (PLE) tables (`layers.1.ple`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleMode {
    /// Disable PLE even when configured in `config.json`.
    Off,
    /// Keep the 128 n-gram shards (~11.9 GiB in `oQ4e-mtp`) on SSD via read-only mmap
    /// and fetch only the 16 indexed rows per token on demand. Resident RAM stays ~20 GiB.
    #[default]
    Ssd,
    /// Load all 128 n-gram shards into RAM (~32 GiB total resident RAM).
    InRam,
}

impl PleMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ssd => "ssd",
            Self::InRam => "ram",
        }
    }
}

/// Options controlling which subsystems [`load_model_with_options`] attaches to [`Qwen4Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4LoadOptions {
    /// PLE n-gram storage mode (default: [`PleMode::Ssd`]).
    pub ple_mode: PleMode,
    /// Load the 1-layer Multi-Token Prediction head (`mtp.*`, ~0.48 GiB).
    pub load_mtp: bool,
    /// Load the 27-layer Vision Transformer encoder (`vision_tower.*`, ~0.83 GiB).
    pub load_vision: bool,
}

impl Default for Qwen4LoadOptions {
    fn default() -> Self {
        Self {
            ple_mode: PleMode::Ssd,
            load_mtp: false,
            load_vision: false,
        }
    }
}

impl Qwen4LoadOptions {
    /// Text backbone + SSD-offloaded PLE (default, ~20 GiB RAM).
    pub fn ssd_text() -> Self {
        Self::default()
    }

    /// Text backbone + SSD-offloaded PLE + MTP speculative head (~20.5 GiB RAM).
    pub fn ssd_with_mtp() -> Self {
        Self {
            ple_mode: PleMode::Ssd,
            load_mtp: true,
            load_vision: false,
        }
    }

    /// Full multimodal + speculative stack with SSD-offloaded PLE (~21.3 GiB RAM).
    pub fn full_ssd() -> Self {
        Self {
            ple_mode: PleMode::Ssd,
            load_mtp: true,
            load_vision: true,
        }
    }
}

/// Returns `true` for the 128 multi-GB PLE n-gram table shards (`*.ngram_embedding.shards.*`,
/// `shard_*`, etc.), excluding the 2-byte scalar `weight_scale`.
pub fn is_ple_ngram_shard_key(key: &str) -> bool {
    let Some((_, rest)) = key.split_once(".ple_embedding.ngram_embedding.") else {
        return false;
    };
    rest != "weight_scale"
}

/// Returns `true` for the small non-shard PLE projection/norm/conv/buffer tensors
/// (~21 MiB total across 14 tensors in `oQ4e-mtp`).
pub fn is_ple_small_weight_key(key: &str) -> bool {
    key.contains(".ple.") && !is_ple_ngram_shard_key(key)
}

/// Returns `true` for Multi-Token Prediction (`mtp.*`) tensor keys.
pub fn is_mtp_weight_key(key: &str) -> bool {
    key.starts_with("mtp.")
        || key.starts_with("language_model.mtp.")
        || key.starts_with("model.mtp.")
}

/// Returns `true` for Vision Transformer (`vision_tower.*` / `visual.*`) tensor keys.
pub fn is_vision_weight_key(key: &str) -> bool {
    key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("visual.")
        || key.starts_with("model.visual.")
}

/// Normalize vision checkpoint key prefixes to canonical `vision_tower.*`.
fn normalize_vision_key(key: &str) -> Option<String> {
    if key.starts_with("vision_tower.") {
        Some(key.to_string())
    } else if let Some(rest) = key.strip_prefix("model.vision_tower.") {
        Some(format!("vision_tower.{rest}"))
    } else if let Some(rest) = key.strip_prefix("model.visual.") {
        Some(format!("vision_tower.{rest}"))
    } else if let Some(rest) = key.strip_prefix("visual.") {
        Some(format!("vision_tower.{rest}"))
    } else {
        None
    }
}

// ============================================================================
// Wired PLE & MTP Hook Adapters
// ============================================================================

/// Production [`PleHook`] bridging [`qwen4_ple_mtp::Qwen4PleLayer`] (SSD or In-RAM)
/// into [`Qwen4Model`] decoder layers with full per-cache isolation and speculative rollback.
#[derive(Debug)]
pub struct WiredPleHook {
    layers: HashMap<usize, Qwen4PleLayer>,
}

impl WiredPleHook {
    pub fn new(layers: HashMap<usize, Qwen4PleLayer>) -> Self {
        Self { layers }
    }

    pub fn from_single_layer(layer: Qwen4PleLayer) -> Self {
        let mut layers = HashMap::with_capacity(1);
        layers.insert(layer.config.layer_idx, layer);
        Self { layers }
    }

    pub fn layer(&self, layer_idx: usize) -> Option<&Qwen4PleLayer> {
        self.layers.get(&layer_idx)
    }

    pub fn layer_indices(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = self.layers.keys().copied().collect();
        idx.sort_unstable();
        idx
    }
}

impl PleHook for WiredPleHook {
    fn has_layer(&self, layer_idx: usize) -> bool {
        self.layers.contains_key(&layer_idx)
    }

    fn forward_layer(
        &mut self,
        layer_idx: usize,
        hidden_states: &Array,
        input_ids: &Array,
        cache: &mut PleLayerCache,
    ) -> Result<Array, Exception> {
        self.forward_layer_with_verify(layer_idx, hidden_states, input_ids, cache, false)
    }

    fn forward_layer_with_verify(
        &mut self,
        layer_idx: usize,
        hidden_states: &Array,
        input_ids: &Array,
        cache: &mut PleLayerCache,
        target_verify: bool,
    ) -> Result<Array, Exception> {
        let ple = self.layers.get_mut(&layer_idx).ok_or_else(|| {
            Exception::custom(format!("WiredPleHook has no PLE layer for index {layer_idx}"))
        })?;
        let ple_cache = cache.ple_state.get_or_insert_with(PleCache::new);
        let delta = ple
            .forward(hidden_states, input_ids, Some(ple_cache), None, target_verify)
            .map_err(|e| Exception::custom(format!("PLE layer {layer_idx} forward error: {e}")))?;
        cache.conv_state = ple_cache.conv_state.clone();
        Ok(delta)
    }
}

/// Stateful [`MtpHook`] adapter wrapping [`qwen4_ple_mtp::Qwen4MtpModule`] and its
/// trimmable KV cache for callers using [`Qwen4Model::predict_mtp`].
#[derive(Debug)]
pub struct WiredMtpHook {
    pub mtp: Qwen4MtpModule,
    pub cache: Vec<TrimmableKvCache>,
}

impl WiredMtpHook {
    pub fn new(mtp: Qwen4MtpModule) -> Self {
        let cache = mtp.make_cache();
        Self { mtp, cache }
    }

    pub fn into_inner(self) -> Qwen4MtpModule {
        self.mtp
    }
}

impl MtpHook for WiredMtpHook {
    fn predict_next(
        &mut self,
        trunk_output: &ForwardOutput,
        next_token_ids: &Array,
        embed_tokens: &mut MaybeQuantized<nn::Embedding>,
        lm_head: Option<&mut MaybeQuantized<nn::Linear>>,
    ) -> Result<Array, Exception> {
        let tok_emb = embed_tokens.forward(next_token_ids)?;
        let (mixed, _) = self
            .mtp
            .forward(
                &trunk_output.pre_mixer_hidden_states,
                &tok_emb,
                &mut self.cache,
            )
            .map_err(|e| Exception::custom(format!("WiredMtpHook forward error: {e}")))?;
        match lm_head {
            Some(head) => head.forward(&mixed),
            None => match embed_tokens {
                MaybeQuantized::Original(e) => e.as_linear(&mixed),
                MaybeQuantized::Quantized(qe) => qe.as_linear(&mixed),
            },
        }
    }

    fn reset_cache(&mut self) {
        for c in &mut self.cache {
            c.reset();
        }
    }
}

// ============================================================================
// MtpTargetModel Implementation for Qwen4Model (Exact Hybrid Rollback!)
// ============================================================================

impl MtpTargetModel for Qwen4Model {
    type Cache = Qwen4Cache;

    fn embed_tokens(&mut self, token_ids: &Array) -> qwen4_ple_mtp::Result<Array> {
        Ok(self.text_model.embed_tokens.forward(token_ids)?)
    }

    fn lm_head(&mut self, hidden: &Array) -> qwen4_ple_mtp::Result<Array> {
        Ok(self.apply_lm_head(hidden)?)
    }

    fn forward_with_hidden(
        &mut self,
        input_ids: &Array,
        cache: &mut Self::Cache,
    ) -> qwen4_ple_mtp::Result<TargetForwardOutput> {
        // Capture rollback snapshots ONLY during multi-token speculative verification
        // on an already-prefilled cache (zero overhead during initial prompt prefill!).
        let seq_len = input_ids.shape().get(1).copied().unwrap_or(0);
        let capture_verify = seq_len > 1 && cache.offset() > 0;
        let out = self.forward_detailed_with_verify(input_ids, cache, capture_verify)?;
        Ok(TargetForwardOutput {
            logits: out.logits,
            hc_hidden: out.pre_mixer_hidden_states,
        })
    }

    fn rollback_cache(
        &mut self,
        cache: &mut Self::Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> qwen4_ple_mtp::Result<()> {
        Ok(Qwen4Model::rollback_cache(self, cache, accepted, num_drafts)?)
    }
}

// ============================================================================
// Unified Single-Pass Checkpoint Loader & Tokenizer Loader
// ============================================================================

/// Load the native Qwen4 Tiktoken tokenizer (`tiktoken.model` + `tokenizer_config.json`,
/// with HF `tokenizer-compat/tokenizer.json` fallback) from `model_dir`.
pub fn load_qwen4_tokenizer(model_dir: impl AsRef<Path>) -> CoreResult<Qwen4Tokenizer> {
    Qwen4Tokenizer::from_dir(model_dir.as_ref())
        .map_err(|e| Error::Tokenizer(format!("failed to load Qwen4 tokenizer: {e}")))
}

/// Load a [`Qwen4Model`] with configurable PLE (SSD / RAM / Off), MTP, and Vision subsystems
/// in a **single pass** over the required safetensors shards.
///
/// With default [`Qwen4LoadOptions`] (`PleMode::Ssd`, `load_mtp = false`, `load_vision = false`)
/// on `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`:
/// - Shards 1 and 2 (100% pure PLE n-gram shards, ~9.3 GiB) are **never loaded into RAM**.
/// - Shards 3–7 are each opened once in sorted order with `clear_cache()` between shards.
/// - Resident memory stays ~20–23 GiB while PLE n-gram lookups stream on demand from SSD.
pub fn load_model_with_options(
    model_dir: impl AsRef<Path>,
    options: Qwen4LoadOptions,
) -> CoreResult<Qwen4Model> {
    let model_dir = model_dir.as_ref();
    let config_path = model_dir.join("config.json");
    let raw_config = std::fs::read_to_string(&config_path)?;
    let config = Qwen4MoeConfig::from_json_str(&raw_config)?;

    let want_ple =
        options.ple_mode != PleMode::Off && !config.text_config.ple_layer_ids.is_empty();
    let ple_mtp_cfg = if want_ple || options.load_mtp {
        Some(
            PleMtpConfig::from_json_str(&raw_config)
                .map_err(|e| Error::InvalidConfig(format!("PLE/MTP config parse error: {e}")))?,
        )
    } else {
        None
    };

    // Single-pass selective shard load across all requested subsystems.
    let mut weights = load_weights_matching(model_dir, |k| {
        if is_core_text_weight_key(k) {
            return true;
        }
        if want_ple {
            match options.ple_mode {
                PleMode::Ssd if is_ple_small_weight_key(k) => return true,
                PleMode::InRam if k.contains(".ple.") => return true,
                _ => {}
            }
        }
        if options.load_mtp && is_mtp_weight_key(k) {
            return true;
        }
        if options.load_vision && is_vision_weight_key(k) {
            return true;
        }
        false
    })?;

    // 1. Core text backbone + lm_head (drops consumed layer weights incrementally to avoid 2x RAM peak!)
    let mut model = load_model_from_weights_mut(config, &mut weights)?;

    // 2. Wire PLE layer(s) (SSD mmap or In-RAM)
    if want_ple {
        let pm_cfg = ple_mtp_cfg.as_ref().expect("parsed above");
        let mut ple_layers = HashMap::new();
        for &layer_id in &model.config.text_config.ple_layer_ids {
            let layer_idx = (layer_id - 1) as usize;
            let ple_cfg = PleConfig::from_text_config(&pm_cfg.text_config, layer_idx)
                .map_err(|e| Error::InvalidConfig(format!("PLE config error: {e}")))?;
            let ple_layer = match options.ple_mode {
                PleMode::Ssd => Qwen4PleLayer::load_ssd_from_weights(
                    ple_cfg,
                    model_dir,
                    &weights,
                    pm_cfg.quantization.as_ref(),
                )
                .map_err(|e| Error::Model(format!("failed to load SSD PLE layer {layer_idx}: {e}")))?,
                PleMode::InRam => Qwen4PleLayer::load_in_ram(
                    ple_cfg,
                    &weights,
                    pm_cfg.quantization.as_ref(),
                )
                .map_err(|e| {
                    Error::Model(format!("failed to load in-RAM PLE layer {layer_idx}: {e}"))
                })?,
                PleMode::Off => unreachable!(),
            };
            ple_layers.insert(layer_idx, ple_layer);
        }
        if !ple_layers.is_empty() {
            model.set_ple_hook(Some(Box::new(WiredPleHook::new(ple_layers))));
        }
    }

    // 3. Wire optional 1-layer MTP speculative draft module
    if options.load_mtp {
        let pm_cfg = ple_mtp_cfg.as_ref().expect("parsed above");
        let mtp = Qwen4MtpModule::load_from_weights(
            &pm_cfg.text_config,
            &weights,
            pm_cfg.quantization.as_ref(),
        )
        .map_err(|e| Error::Model(format!("failed to load MTP module: {e}")))?;
        model.set_mtp_module(Some(mtp));
    }

    // 4. Wire optional 27-layer Vision Transformer tower
    if options.load_vision {
        let vis_cfg = VisionConfig::from_json_str(&raw_config)
            .map_err(|e| Error::InvalidConfig(format!("Vision config error: {e}")))?;
        let mut vis_weights: HashMap<String, Array> = HashMap::new();
        let vis_keys: Vec<String> = weights
            .keys()
            .filter(|k| is_vision_weight_key(k))
            .cloned()
            .collect();
        for k in vis_keys {
            if let Some(arr) = weights.remove(&k) {
                if let Some(norm_k) = normalize_vision_key(&k) {
                    vis_weights.insert(norm_k, arr);
                }
            }
        }
        let tower = Qwen4VisionTower::from_weights(&mut vis_weights, vis_cfg)
            .map_err(|e| Error::Model(format!("failed to load vision_tower: {e}")))?;
        let preproc = PreprocessorConfig::from_model_dir(model_dir)
            .map_err(|e| Error::InvalidConfig(format!("preprocessor_config.json error: {e}")))?;
        model.set_vision_tower(Some(tower), Some(preproc));
    }

    drop(weights);
    mlx_rs_core::memory::clear_cache();
    Ok(model)
}

/// Convert [`PleMode`] to [`qwen4_ple_mtp::PleLoadMode`] when PLE is enabled.
pub fn to_ple_load_mode(mode: PleMode) -> Option<PleLoadMode> {
    match mode {
        PleMode::Off => None,
        PleMode::Ssd => Some(PleLoadMode::Ssd),
        PleMode::InRam => Some(PleLoadMode::InRam),
    }
}

// ============================================================================
// Multimodal (Vision + 3D Interleaved M-RoPE) Forward Support on Qwen4Model
// ============================================================================

impl Qwen4Model {
    /// Derive [`qwen4_vision::MropeConfig`] from this model's `config.json`.
    pub fn mrope_config(&self) -> MropeConfig {
        let tc = &self.config.text_config;
        let rp = &tc.rope_parameters;
        let mrope_section = if rp.mrope_section.len() == 3 {
            [
                rp.mrope_section[0] as usize,
                rp.mrope_section[1] as usize,
                rp.mrope_section[2] as usize,
            ]
        } else {
            let half = (tc.rotary_dim() / 2) as usize;
            let a = half / 3;
            let b = (half - a) / 2;
            let c = half - a - b;
            [a, b, c]
        };
        let spatial_merge_size = self
            .config
            .vision_config
            .as_ref()
            .map(|v| v.spatial_merge_size)
            .unwrap_or(2);
        MropeConfig {
            head_dim: tc.head_dim,
            partial_rotary_factor: tc.effective_partial_rotary_factor(),
            rope_theta: rp.rope_theta as f64,
            mrope_section,
            mrope_interleaved: rp.mrope_interleaved,
            spatial_merge_size,
            image_token_id: self.config.image_token_id,
            video_token_id: self.config.video_token_id,
            vision_start_token_id: self.config.vision_start_token_id,
            vision_end_token_id: self.config.vision_end_token_id,
        }
    }

    /// Preprocess and encode encoded image bytes (PNG/JPEG/WebP) with `vision_tower`,
    /// returning `(image_embeds [N_vis_tokens, hidden_size], grid_thw [1, H_p, W_p])`.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> CoreResult<(Array, [i32; 3])> {
        let tower = self.vision_tower.as_ref().ok_or_else(|| {
            Error::Model(
                "vision_tower not loaded; load with Qwen4LoadOptions { load_vision: true, .. }"
                    .into(),
            )
        })?;
        let default_preproc = PreprocessorConfig::default();
        let preproc = self.preprocessor_config.as_ref().unwrap_or(&default_preproc);
        let prep = preprocess_image_bytes(bytes, preproc)
            .map_err(|e| Error::Model(format!("image preprocessing failed: {e}")))?;
        let embeds = tower
            .forward(&prep.pixel_values, &[prep.grid_thw])
            .map_err(|e| Error::Model(format!("vision_tower forward failed: {e}")))?;
        Ok((embeds, prep.grid_thw))
    }

    /// Preprocess and encode raw RGB8 image pixels (`height * width * 3`) with `vision_tower`.
    pub fn encode_image_rgb(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        resize: bool,
    ) -> CoreResult<(Array, [i32; 3])> {
        let tower = self.vision_tower.as_ref().ok_or_else(|| {
            Error::Model(
                "vision_tower not loaded; load with Qwen4LoadOptions { load_vision: true, .. }"
                    .into(),
            )
        })?;
        let default_preproc = PreprocessorConfig::default();
        let preproc = self.preprocessor_config.as_ref().unwrap_or(&default_preproc);
        let prep = preprocess_image_rgb(rgb, width, height, preproc, resize)
            .map_err(|e| Error::Model(format!("RGB preprocessing failed: {e}")))?;
        let embeds = tower
            .forward(&prep.pixel_values, &[prep.grid_thw])
            .map_err(|e| Error::Model(format!("vision_tower forward failed: {e}")))?;
        Ok((embeds, prep.grid_thw))
    }

    /// Multimodal prefill forward pass:
    /// 1. Embeds `input_ids` (`[B, L]`) with `embed_tokens`.
    /// 2. Replaces `<|image_pad|>` and `<|video_pad|>` slots with `image_embeds` / `video_embeds`
    ///    BEFORE 4-stream hyper-connection expansion.
    /// 3. Computes 3D interleaved M-RoPE `(cos, sin)` and saves `mrope_position_delta` on `cache`
    ///    so subsequent 1D autoregressive decode steps (`forward`) stay position-aligned.
    /// 4. Passes original `input_ids` as `ple_input_ids` to PLE layer 1.
    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        image_embeds: Option<&Array>,
        image_grid_thw: &[[i32; 3]],
        video_embeds: Option<&Array>,
        video_grid_thw: &[[i32; 3]],
        cache: &mut Qwen4Cache,
    ) -> Result<ForwardOutput, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        if input_ids.ndim() != 2 {
            return Err(Exception::custom(format!(
                "forward_multimodal expects 2D input_ids [B, L], got shape {:?}",
                input_ids.shape()
            )));
        }
        let b = input_ids.shape()[0] as usize;
        let l = input_ids.shape()[1] as usize;

        let ids_i32 = input_ids.as_dtype(Dtype::Int32)?;
        eval([&ids_i32])?;
        let flat_ids = ids_i32.as_slice::<i32>();
        let nested_ids: Vec<Vec<i32>> = (0..b)
            .map(|bi| flat_ids[bi * l..(bi + 1) * l].to_vec())
            .collect();

        let mut inputs_embeds = self.text_model.embed_tokens.forward(input_ids)?;
        if let Some(img_emb) = image_embeds {
            inputs_embeds = scatter_media_embeds(
                &inputs_embeds,
                flat_ids,
                self.config.image_token_id,
                img_emb,
            )?;
        }
        if let Some(vid_emb) = video_embeds {
            inputs_embeds = scatter_media_embeds(
                &inputs_embeds,
                flat_ids,
                self.config.video_token_id,
                vid_emb,
            )?;
        }

        let mrope_cfg = self.mrope_config();
        let rope_out = get_rope_index(
            &nested_ids,
            None,
            image_grid_thw,
            video_grid_thw,
            None,
            &mrope_cfg,
        )
        .map_err(|e| Exception::custom(format!("get_rope_index error: {e}")))?;
        let (cos, sin) = compute_mrope_cos_sin(&rope_out.position_ids, &mrope_cfg)
            .map_err(|e| Exception::custom(format!("compute_mrope_cos_sin error: {e}")))?;

        let deltas = rope_out.mrope_position_deltas.as_dtype(Dtype::Int32)?;
        eval([&deltas])?;
        let delta_slice = deltas.as_slice::<i32>();
        if delta_slice.iter().any(|&d| d != delta_slice[0]) {
            return Err(Exception::custom(
                "forward_multimodal with B > 1 requires equal mrope_position_deltas per row",
            ));
        }
        cache.mrope_position_delta = delta_slice.first().copied().unwrap_or(0);

        self.forward_with_embeddings_and_options(
            &inputs_embeds,
            Some(input_ids),
            cache,
            Some((&cos, &sin)),
            false,
        )
    }
}

/// Scatter `[M, D]` visual embeddings into `[B, L, D]` text embeddings at every position
/// where `flat_ids[i] == media_token_id`, preserving `inputs_embeds.dtype()`.
fn scatter_media_embeds(
    inputs_embeds: &Array,
    flat_ids: &[i32],
    media_token_id: i32,
    media_embeds: &Array,
) -> Result<Array, Exception> {
    let shape = inputs_embeds.shape();
    let b = shape[0];
    let l = shape[1];
    let d = shape[2];
    let n = (b * l) as usize;
    let m = media_embeds.shape()[0] as usize;
    if media_embeds.ndim() != 2 || media_embeds.shape()[1] != d {
        return Err(Exception::custom(format!(
            "media_embeds shape {:?} incompatible with hidden_size {d}",
            media_embeds.shape()
        )));
    }

    let mut src_indices = Vec::with_capacity(n);
    let mut media_cursor = 0usize;
    for (i, &tok) in flat_ids.iter().enumerate() {
        if tok == media_token_id {
            src_indices.push((n + media_cursor) as i32);
            media_cursor += 1;
        } else {
            src_indices.push(i as i32);
        }
    }
    if media_cursor != m {
        return Err(Exception::custom(format!(
            "placeholder token {media_token_id} count ({media_cursor}) != media_embeds rows ({m})"
        )));
    }

    let base_flat = inputs_embeds.reshape(&[n as i32, d])?;
    let media_cast = if media_embeds.dtype() == inputs_embeds.dtype() {
        media_embeds.clone()
    } else {
        media_embeds.as_dtype(inputs_embeds.dtype())?
    };
    let combined = concatenate_axis(&[&base_flat, &media_cast], 0)?;
    let idx_arr = Array::from_slice(&src_indices, &[n as i32]);
    take_axis(&combined, &idx_arr, 0)?.reshape(&[b, l, d])
}

// ============================================================================
// End-to-End Wiring Unit Tests (Tiny Synthetic Tensors Only)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::{
        array,
        ops::{indexing::IndexOp, quantize},
    };
    use qwen4_ple_mtp::{
        ple::build_synthetic_ple_layer, MtpSpeculativeDecoder, SpeculativeConfig,
    };

    fn tiny_wired_config_json() -> &'static str {
        r#"{
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "eos_token_id": [62, 63],
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 64,
                "hc_count": 4,
                "hc_lowrank": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 8,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "default",
                    "mrope_interleaved": true,
                    "mrope_section": [1, 1, 0]
                },
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "ple_layer_ids": [2],
                "ple_embed_dim": 32,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 16,
                "make_ngram_vocab_size_divisible_by": 4,
                "split_ngram_parts": 4,
                "eos_token_id": 63,
                "rms_norm_eps": 1e-6,
                "mtp": {
                    "hybrid": true,
                    "layer_types": ["full_attention"],
                    "mtp_use_hidden_state_from_layer": null,
                    "num_hidden_layers": 1,
                    "rope_theta": 10000000.0
                }
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 4,
                "in_channels": 3,
                "patch_size": 4,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 32,
                "num_position_embeddings": 16,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": []
            }
        }"#
    }

    fn build_tiny_mtp_weights(text_cfg: &qwen4_ple_mtp::Qwen4TextConfig) -> HashMap<String, Array> {
        let d = text_cfg.hidden_size as i32;
        let hc = text_cfg.hc_count as i32;
        let hc_dim = hc * d;
        let lowrank = text_cfg.hc_lowrank as i32;
        let nh = text_cfg.num_attention_heads as i32;
        let nkv = text_cfg.num_key_value_heads as i32;
        let hd = text_cfg.head_dim as i32;
        let e = text_cfg.num_experts as i32;
        let inter = text_cfg.moe_intermediate_size as i32;
        let shared = text_cfg.shared_expert_intermediate_size as i32;
        let idx_h = text_cfg.indexer_n_heads as i32;
        let idx_d = text_cfg.indexer_head_dim as i32;

        let rnd = |shape: &[i32]| {
            mlx_rs::random::normal::<f32>(shape, None, None, None)
                .unwrap()
                .multiply(array!(0.05f32))
                .unwrap()
        };
        let z = |n: i32| Array::zeros::<f32>(&[n]).unwrap();

        let mut w = HashMap::new();
        w.insert("mtp.pre_fc_norm_embedding.weight".into(), z(d));
        w.insert("mtp.pre_fc_norm_hidden.weight".into(), z(hc_dim));
        w.insert("mtp.fc_embedding.weight".into(), rnd(&[d, d]));
        w.insert("mtp.fc_hidden.weight".into(), rnd(&[d, d]));

        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hp = format!("mtp.layers.0.{hc_name}");
            w.insert(format!("{hp}.hc_norm.weight"), z(hc_dim));
            w.insert(format!("{hp}.input_mix_weight_down.weight"), rnd(&[lowrank, hc_dim]));
            w.insert(format!("{hp}.input_mix_weight_up.weight"), rnd(&[hc_dim, lowrank]));
            w.insert(format!("{hp}.block_inject_weight.weight"), rnd(&[hc, hc_dim]));
        }
        w.insert("mtp.hyper_connection_mixer.hc_norm.weight".into(), z(hc_dim));
        w.insert(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            rnd(&[lowrank, hc_dim]),
        );
        w.insert(
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            rnd(&[hc_dim, lowrank]),
        );

        let ap = "mtp.layers.0.self_attn";
        w.insert(format!("{ap}.q_proj.weight"), rnd(&[nh * hd * 2, d]));
        w.insert(format!("{ap}.k_proj.weight"), rnd(&[nkv * hd, d]));
        w.insert(format!("{ap}.v_proj.weight"), rnd(&[nkv * hd, d]));
        w.insert(format!("{ap}.o_proj.weight"), rnd(&[d, nh * hd]));
        w.insert(format!("{ap}.q_norm.weight"), z(hd));
        w.insert(format!("{ap}.k_norm.weight"), z(hd));
        w.insert(
            format!("{ap}.indexer.index_qk_proj.weight"),
            rnd(&[(idx_h + 1) * idx_d, d]),
        );
        w.insert(format!("{ap}.indexer.q_layernorm.weight"), z(idx_d));
        w.insert(format!("{ap}.indexer.k_layernorm.weight"), z(idx_d));

        let mp = "mtp.layers.0.mlp";
        w.insert(format!("{mp}.gate.weight"), rnd(&[e, d]));
        w.insert(format!("{mp}.switch_mlp.gate_proj.weight"), rnd(&[e, inter, d]));
        w.insert(format!("{mp}.switch_mlp.up_proj.weight"), rnd(&[e, inter, d]));
        w.insert(format!("{mp}.switch_mlp.down_proj.weight"), rnd(&[e, d, inter]));
        w.insert(format!("{mp}.shared_expert.gate_proj.weight"), rnd(&[shared, d]));
        w.insert(format!("{mp}.shared_expert.up_proj.weight"), rnd(&[shared, d]));
        w.insert(format!("{mp}.shared_expert.down_proj.weight"), rnd(&[d, shared]));
        w.insert(format!("{mp}.shared_expert_gate.weight"), rnd(&[1, d]));
        w
    }

    fn build_tiny_vision_weights(cfg: &VisionConfig) -> HashMap<String, Array> {
        let rnd = |shape: &[i32]| {
            mlx_rs::random::normal::<f32>(shape, None, None, None)
                .unwrap()
                .multiply(array!(0.05f32))
                .unwrap()
        };
        let ones = |n: i32| Array::ones::<f32>(&[n]).unwrap();
        let zeros = |n: i32| Array::zeros::<f32>(&[n]).unwrap();

        let mut w = HashMap::new();
        w.insert(
            "vision_tower.patch_embed.proj.weight".into(),
            rnd(&[
                cfg.hidden_size,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
                cfg.in_channels,
            ]),
        );
        w.insert("vision_tower.patch_embed.proj.bias".into(), zeros(cfg.hidden_size));
        w.insert(
            "vision_tower.pos_embed.weight".into(),
            rnd(&[cfg.num_position_embeddings, cfg.hidden_size]),
        );
        for i in 0..cfg.depth {
            let p = format!("vision_tower.blocks.{i}");
            w.insert(format!("{p}.norm1.weight"), ones(cfg.hidden_size));
            w.insert(format!("{p}.norm1.bias"), zeros(cfg.hidden_size));
            w.insert(format!("{p}.attn.qkv.weight"), rnd(&[3 * cfg.hidden_size, cfg.hidden_size]));
            w.insert(format!("{p}.attn.qkv.bias"), zeros(3 * cfg.hidden_size));
            w.insert(format!("{p}.attn.proj.weight"), rnd(&[cfg.hidden_size, cfg.hidden_size]));
            w.insert(format!("{p}.attn.proj.bias"), zeros(cfg.hidden_size));
            w.insert(format!("{p}.norm2.weight"), ones(cfg.hidden_size));
            w.insert(format!("{p}.norm2.bias"), zeros(cfg.hidden_size));
            w.insert(
                format!("{p}.mlp.linear_fc1.weight"),
                rnd(&[cfg.intermediate_size, cfg.hidden_size]),
            );
            w.insert(format!("{p}.mlp.linear_fc1.bias"), zeros(cfg.intermediate_size));
            w.insert(
                format!("{p}.mlp.linear_fc2.weight"),
                rnd(&[cfg.hidden_size, cfg.intermediate_size]),
            );
            w.insert(format!("{p}.mlp.linear_fc2.bias"), zeros(cfg.hidden_size));
        }
        let merged = cfg.merged_hidden_size();
        w.insert("vision_tower.merger.norm.weight".into(), ones(cfg.hidden_size));
        w.insert("vision_tower.merger.norm.bias".into(), zeros(cfg.hidden_size));
        w.insert("vision_tower.merger.linear_fc1.weight".into(), rnd(&[merged, merged]));
        w.insert("vision_tower.merger.linear_fc1.bias".into(), zeros(merged));
        w.insert(
            "vision_tower.merger.linear_fc2.weight".into(),
            rnd(&[cfg.out_hidden_size, merged]),
        );
        w.insert("vision_tower.merger.linear_fc2.bias".into(), zeros(cfg.out_hidden_size));
        w
    }

    #[test]
    fn wired_ple_and_mtp_speculative_decoding_matches_exact_greedy_autoregressive() {
        let _lock = crate::test_mlx_lock();
        let json = tiny_wired_config_json();
        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        let pm_cfg = PleMtpConfig::from_json_str(json).unwrap();

        let mut model = Qwen4Model::new(cfg).unwrap();

        // Wire real Qwen4PleLayer on layer 1 (ple_layer_ids = [2])
        let ple_cfg = PleConfig::from_text_config(&pm_cfg.text_config, 1).unwrap();
        let (_, _, _, _, shard_sizes) = ple_cfg.table_layout().unwrap();
        let shard_weights: Vec<Array> = shard_sizes
            .iter()
            .map(|&rows| {
                mlx_rs::random::normal::<f32>(
                    &[rows as i32, ple_cfg.head_dim() as i32],
                    None,
                    None,
                    None,
                )
                .unwrap()
                .multiply(array!(0.05f32))
                .unwrap()
            })
            .collect();
        let ple_layer = build_synthetic_ple_layer(
            ple_cfg.clone(),
            shard_weights,
            mlx_rs::random::normal::<f32>(
                &[ple_cfg.hc_hidden_size() as i32, ple_cfg.ple_embed_dim as i32],
                None,
                None,
                None,
            )
            .unwrap()
            .multiply(array!(0.05f32))
            .unwrap(),
            mlx_rs::random::normal::<f32>(
                &[ple_cfg.hidden_size as i32, ple_cfg.ple_embed_dim as i32],
                None,
                None,
                None,
            )
            .unwrap()
            .multiply(array!(0.05f32))
            .unwrap(),
            Array::ones::<f32>(&[
                ple_cfg.hc_hidden_size() as i32,
                ple_cfg.conv_kernel_size as i32,
                1,
            ])
            .unwrap()
            .multiply(array!(0.1f32))
            .unwrap(),
        )
        .unwrap();
        model.set_ple_hook(Some(Box::new(WiredPleHook::from_single_layer(ple_layer))));

        // Wire real Qwen4MtpModule
        let mtp_weights = build_tiny_mtp_weights(&pm_cfg.text_config);
        let mtp = Qwen4MtpModule::load_from_weights(&pm_cfg.text_config, &mtp_weights, None)
            .unwrap();

        // 1. Baseline exact greedy autoregressive decode (6 new tokens, crossing QSA budget=8!)
        let prompt_u32 = [1u32, 3, 5, 7, 9, 11];
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&t| t as i32).collect();
        let mut baseline_cache = model.make_cache();
        let prompt_arr = Array::from_slice(&prompt_i32, &[1, prompt_i32.len() as i32]);
        let mut logits = model.forward(&prompt_arr, &mut baseline_cache).unwrap();
        let mut baseline_tokens = Vec::new();
        for _ in 0..6 {
            let last = logits.index((.., -1, ..));
            let tok = crate::sample(&last, 0.0).unwrap().item::<i32>() as u32;
            baseline_tokens.push(tok);
            if baseline_tokens.len() < 6 {
                let step_in = Array::from_slice(&[tok as i32], &[1, 1]);
                logits = model.forward(&step_in, &mut baseline_cache).unwrap();
            }
        }

        // 2. Speculative MTP decode with exact hybrid DeltaNet + QSA + PLE rollback!
        let mut spec_decoder = MtpSpeculativeDecoder::new(
            mtp,
            SpeculativeConfig {
                num_draft_tokens: 2,
                temperature: 0.0,
                stop_token_ids: vec![62, 63],
                ..SpeculativeConfig::default()
            },
        );
        let mut spec_cache = model.make_cache();
        let (spec_tokens, stats) = spec_decoder
            .generate(&mut model, &mut spec_cache, &prompt_u32, 6)
            .unwrap();

        assert_eq!(
            spec_tokens, baseline_tokens,
            "MTP speculative greedy tokens must match exact autoregressive baseline (stats={stats:?})"
        );
        assert!(stats.rounds >= 1);
    }

    #[test]
    fn wired_vision_multimodal_prefill_and_decode_with_mrope_delta() {
        let _lock = crate::test_mlx_lock();
        let json = tiny_wired_config_json();
        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        let vis_cfg = VisionConfig::from_json_str(json).unwrap();

        let mut model = Qwen4Model::new(cfg).unwrap();
        let mut vis_weights = build_tiny_vision_weights(&vis_cfg);
        let tower = Qwen4VisionTower::from_weights(&mut vis_weights, vis_cfg.clone()).unwrap();
        let preproc = PreprocessorConfig {
            patch_size: 4,
            temporal_patch_size: 2,
            merge_size: 2,
            size: qwen4_vision::PreprocessorSize {
                shortest_edge: 64,
                longest_edge: 256,
            },
            ..PreprocessorConfig::default()
        };
        model.set_vision_tower(Some(tower), Some(preproc));

        // Encode a tiny synthetic 8x8 RGB image -> grid_thw=[1, 2, 2] -> 1 merged visual token!
        let rgb = vec![128u8; 8 * 8 * 3];
        let (img_embeds, grid_thw) = model.encode_image_rgb(&rgb, 8, 8, false).unwrap();
        let n_vis = ((grid_thw[0] * grid_thw[1] * grid_thw[2]) / 4) as usize;
        assert_eq!(img_embeds.shape(), &[n_vis as i32, 32]);

        // Build multimodal prompt with `<|image_pad|>` (248056) slots inside a tiny vocab?
        // Use image_token_id=248056 replaced in scatter — remap text token ids < 64,
        // and use image_token_id=60 for this tiny vocab=64 model.
        model.config.image_token_id = 60;
        let mut prompt_ids = vec![1i32, 2];
        prompt_ids.extend(std::iter::repeat_n(60i32, n_vis));
        prompt_ids.extend([3i32, 4]);
        let prompt_arr = Array::from_slice(&prompt_ids, &[1, prompt_ids.len() as i32]);

        let mut cache = model.make_cache();
        let out = model
            .forward_multimodal(&prompt_arr, Some(&img_embeds), &[grid_thw], None, &[], &mut cache)
            .unwrap();
        assert_eq!(out.logits.shape(), &[1, prompt_ids.len() as i32, 64]);

        // Subsequent 1D decode steps automatically apply `cache.mrope_position_delta`!
        let next_tok = Array::from_slice(&[5i32], &[1, 1]);
        let dec = model.forward(&next_tok, &mut cache).unwrap();
        assert_eq!(dec.shape(), &[1, 1, 64]);
        assert_eq!(cache.offset(), prompt_ids.len() as i32 + 1);
    }

    #[test]
    fn single_pass_loader_with_ssd_ple_mtp_and_vision_roundtrip() {
        let _lock = crate::test_mlx_lock();
        let dir = std::env::temp_dir().join(format!(
            "qwen4_mlx_wired_full_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let json = tiny_wired_config_json();
        std::fs::write(dir.join("config.json"), json).unwrap();
        let pm_cfg = PleMtpConfig::from_json_str(json).unwrap();
        let vis_cfg = VisionConfig::from_json_str(json).unwrap();
        let ple_cfg = PleConfig::from_text_config(&pm_cfg.text_config, 1).unwrap();
        let (_, _, _, _, shard_sizes) = ple_cfg.table_layout().unwrap();

        let rnd = |shape: &[i32]| {
            mlx_rs::random::normal::<f32>(shape, None, None, None)
                .unwrap()
                .multiply(array!(0.05f32))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
        };
        let z = |n: i32| Array::zeros::<f32>(&[n]).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
        let ones = |n: i32| Array::ones::<f32>(&[n]).unwrap().as_dtype(Dtype::Bfloat16).unwrap();

        // Shard 1: ONLY affine 4-bit PLE n-gram shards (stays on SSD!)
        let mut shard1: HashMap<String, Array> = HashMap::new();
        let ngram_base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding";
        for (i, &rows) in shard_sizes.iter().enumerate() {
            let dense = rnd(&[rows as i32, ple_cfg.head_dim() as i32]);
            // Note head_dim=8 < 32 so keep dense BF16 for tiny synthetic SSD test!
            shard1.insert(format!("{ngram_base}.shards.{i}.weight"), dense);
        }

        // Shard 2: Core LM + small PLE tensors + MTP + Vision Tower
        let mut shard2: HashMap<String, Array> = HashMap::new();
        let d = 32;
        let hc_dim = 128;
        shard2.insert("language_model.model.embed_tokens.weight".into(), rnd(&[64, d]));
        shard2.insert("language_model.lm_head.weight".into(), rnd(&[64, d]));
        shard2.insert(
            "language_model.model.hyper_connection_mixer.hc_norm.weight".into(),
            z(hc_dim),
        );
        shard2.insert(
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            rnd(&[16, hc_dim]),
        );
        shard2.insert(
            "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            rnd(&[hc_dim, 16]),
        );

        for i in 0..4 {
            let lp = format!("language_model.model.layers.{i}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                shard2.insert(format!("{lp}.{hc}.hc_norm.weight"), z(hc_dim));
                shard2.insert(format!("{lp}.{hc}.input_mix_weight_down.weight"), rnd(&[16, hc_dim]));
                shard2.insert(format!("{lp}.{hc}.input_mix_weight_up.weight"), rnd(&[hc_dim, 16]));
                shard2.insert(format!("{lp}.{hc}.block_inject_weight.weight"), rnd(&[4, hc_dim]));
            }
            if i < 3 {
                let ap = format!("{lp}.linear_attn");
                shard2.insert(format!("{ap}.in_proj_qkv.weight"), rnd(&[64, d]));
                shard2.insert(format!("{ap}.in_proj_z.weight"), rnd(&[32, d]));
                shard2.insert(format!("{ap}.in_proj_a.weight"), rnd(&[4, d]));
                shard2.insert(format!("{ap}.in_proj_b.weight"), rnd(&[4, d]));
                shard2.insert(format!("{ap}.out_proj.weight"), rnd(&[d, 32]));
                shard2.insert(format!("{ap}.conv1d.weight"), ones(64 * 4).reshape(&[64, 4, 1]).unwrap());
                shard2.insert(format!("{ap}.A_log"), z(4));
                shard2.insert(format!("{ap}.dt_bias"), ones(4));
                shard2.insert(format!("{ap}.norm.weight"), ones(8));
            } else {
                let ap = format!("{lp}.self_attn");
                shard2.insert(format!("{ap}.q_proj.weight"), rnd(&[128, d]));
                shard2.insert(format!("{ap}.k_proj.weight"), rnd(&[32, d]));
                shard2.insert(format!("{ap}.v_proj.weight"), rnd(&[32, d]));
                shard2.insert(format!("{ap}.o_proj.weight"), rnd(&[d, 64]));
                shard2.insert(format!("{ap}.q_norm.weight"), z(16));
                shard2.insert(format!("{ap}.k_norm.weight"), z(16));
                shard2.insert(format!("{ap}.indexer.index_qk_proj.weight"), rnd(&[24, d]));
                shard2.insert(format!("{ap}.indexer.q_layernorm.weight"), z(8));
                shard2.insert(format!("{ap}.indexer.k_layernorm.weight"), z(8));
            }
            let mp = format!("{lp}.mlp");
            shard2.insert(format!("{mp}.gate.weight"), rnd(&[4, d]));
            // Test quantized 4-bit switch_mlp too!
            let (gw, gs, gb) = quantize(&rnd(&[4, 32, d]), 32, 4, Some("affine")).unwrap();
            shard2.insert(format!("{mp}.switch_mlp.gate_proj.weight"), gw);
            shard2.insert(format!("{mp}.switch_mlp.gate_proj.scales"), gs);
            shard2.insert(format!("{mp}.switch_mlp.gate_proj.biases"), gb);
            let (uw, us, ub) = quantize(&rnd(&[4, 32, d]), 32, 4, Some("affine")).unwrap();
            shard2.insert(format!("{mp}.switch_mlp.up_proj.weight"), uw);
            shard2.insert(format!("{mp}.switch_mlp.up_proj.scales"), us);
            shard2.insert(format!("{mp}.switch_mlp.up_proj.biases"), ub);
            let (dw, ds, db) = quantize(&rnd(&[4, d, 32]), 32, 4, Some("affine")).unwrap();
            shard2.insert(format!("{mp}.switch_mlp.down_proj.weight"), dw);
            shard2.insert(format!("{mp}.switch_mlp.down_proj.scales"), ds);
            shard2.insert(format!("{mp}.switch_mlp.down_proj.biases"), db);
            shard2.insert(format!("{mp}.shared_expert.gate_proj.weight"), rnd(&[32, d]));
            shard2.insert(format!("{mp}.shared_expert.up_proj.weight"), rnd(&[32, d]));
            shard2.insert(format!("{mp}.shared_expert.down_proj.weight"), rnd(&[d, 32]));
            shard2.insert(format!("{mp}.shared_expert_gate.weight"), rnd(&[1, d]));
        }

        // Small PLE tensors (layer 1)
        let pp = "language_model.model.layers.1.ple";
        shard2.insert(format!("{ngram_base}.weight_scale"), ones(1));
        shard2.insert(format!("{pp}.key_proj.weight"), rnd(&[hc_dim, d]));
        shard2.insert(format!("{pp}.value_proj.weight"), rnd(&[d, d]));
        shard2.insert(format!("{pp}.norm_key.weight"), z(hc_dim));
        shard2.insert(format!("{pp}.norm_query.weight"), z(hc_dim));
        shard2.insert(format!("{pp}.norm_conv.weight"), z(hc_dim));
        shard2.insert(
            format!("{pp}.conv1d.weight"),
            ones(hc_dim * 4).reshape(&[hc_dim, 4, 1]).unwrap(),
        );

        // MTP + Vision tensors in shard 2
        shard2.extend(build_tiny_mtp_weights(&pm_cfg.text_config));
        shard2.extend(build_tiny_vision_weights(&vis_cfg));

        Array::save_safetensors(
            shard1.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            dir.join("model-00001-of-00002.safetensors"),
        )
        .unwrap();
        Array::save_safetensors(
            shard2.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            dir.join("model-00002-of-00002.safetensors"),
        )
        .unwrap();

        let mut wm = HashMap::new();
        for k in shard1.keys() {
            wm.insert(k.clone(), "model-00001-of-00002.safetensors".to_string());
        }
        for k in shard2.keys() {
            wm.insert(k.clone(), "model-00002-of-00002.safetensors".to_string());
        }
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&serde_json::json!({"metadata": {}, "weight_map": wm}))
                .unwrap(),
        )
        .unwrap();

        // Load full stack with SSD PLE + MTP + Vision in ONE pass!
        let mut model = load_model_with_options(&dir, Qwen4LoadOptions::full_ssd()).unwrap();
        assert!(model.has_ple());
        assert!(model.has_mtp());
        assert!(model.has_vision());

        let mut cache = model.make_cache();
        let prompt = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
        let out = model.forward_detailed(&prompt, &mut cache).unwrap();
        assert_eq!(out.logits.shape(), &[1, 4, 64]);

        let next_ids = Array::from_slice(&[2i32, 3, 4, 5], &[1, 4]);
        let mtp_logits = model.predict_mtp(&out, &next_ids).unwrap().unwrap();
        assert_eq!(mtp_logits.shape(), &[1, 4, 64]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
