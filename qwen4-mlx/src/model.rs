//! Full Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`) model, extension hook traits
//! for PLE and MTP, and mixed-precision affine 4/6/8-bit + BF16 safetensors loader.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mlx_rs::{
    builder::Builder,
    error::Exception,
    module::{Module, ModuleParameters as ModuleParametersTrait, Param},
    nn,
    ops::stack_axis,
    quantization::MaybeQuantized,
    Array,
};
use mlx_rs_core::cache::KeyValueCache;
use mlx_rs_core::error::Error;
type CoreResult<T> = mlx_rs_core::error::Result<T>;
use serde::Deserialize;

use crate::cache::{LayerCache, PleLayerCache, Qwen4Cache};
use crate::config::{LayerType, ModuleQuantConfig, QuantConfig, Qwen4MoeConfig, Qwen4TextConfig};
use crate::deltanet::{normalize_conv1d_weight, GatedDeltaNet};
use crate::hc::{expand_streams, inject_residual, GatedResidual};
use crate::moe::{SharedMlp, SparseMoeBlock, SwitchGlu, SwitchLinear};
use crate::norm::{OutputGateAct, Qwen4RmsNorm, RmsNormGated};
use crate::qsa::{build_qsa_rope, QsaAttention, QsaIndexer, QsaRopeInput};

// ============================================================================
// Extension Hooks for PLE (Layer 1/2 N-gram) and MTP (Speculative Draft Head)
// ============================================================================

/// Extension hook for Per-Layer Embedding (PLE / hashed n-gram lookup) modules.
///
/// Qwen4-35B-A3B enables PLE at 1-indexed `ple_layer_ids = [2]` (0-indexed layer 1).
/// When attached to [`Qwen4Model`], [`PleHook::forward_layer`] is called at the entry
/// of each matching decoder layer on the 4-branch hidden state `[B, L, hc_count * hidden_size]`
/// BEFORE `attn_hyper_connection`, and its returned tensor is added residually.
pub trait PleHook: Send {
    /// Returns `true` if this PLE implementation handles 0-based `layer_idx`.
    fn has_layer(&self, layer_idx: usize) -> bool;

    /// Compute the PLE residual `[B, L, hc_count * hidden_size]` for `layer_idx`.
    fn forward_layer(
        &mut self,
        layer_idx: usize,
        hidden_states: &Array,
        input_ids: &Array,
        cache: &mut PleLayerCache,
    ) -> Result<Array, Exception>;

    /// Compute the PLE residual with optional speculative verification snapshot capture.
    ///
    /// Default implementation delegates to [`Self::forward_layer`].
    fn forward_layer_with_verify(
        &mut self,
        layer_idx: usize,
        hidden_states: &Array,
        input_ids: &Array,
        cache: &mut PleLayerCache,
        _target_verify: bool,
    ) -> Result<Array, Exception> {
        self.forward_layer(layer_idx, hidden_states, input_ids, cache)
    }
}

/// Detailed forward output exposing intermediate hidden states required by
/// Multi-Token Prediction (MTP) draft heads and speculative decoding.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Output vocabulary logits `[B, L, vocab_size]`.
    pub logits: Array,
    /// Post-mixer single-stream hidden state `[B, L, hidden_size]` (fed into `lm_head`).
    pub hidden_states: Array,
    /// Pre-mixer multi-stream hyper-connection state `[B, L, hc_count * hidden_size]`
    /// (after the last decoder layer, or after `mtp.mtp_use_hidden_state_from_layer`
    /// when configured).
    pub pre_mixer_hidden_states: Array,
}

/// Extension hook for Multi-Token Prediction (MTP) speculative draft heads.
///
/// The MTP head in Qwen4-35B-A3B consumes the pre-mixer 4-stream hidden state
/// (`[B, L, 8192]` via `mtp.pre_fc_norm_hidden`) and the next-token embeddings
/// (`[B, L, 2048]` via shared `embed_tokens` + `mtp.pre_fc_norm_embedding`),
/// runs its own Qwen4 decoder layer + `hyper_connection_mixer`, and projects via
/// the shared `lm_head`.
pub trait MtpHook: Send {
    /// Run an MTP prediction step using the trunk's [`ForwardOutput`], the
    /// candidate/shifted `next_token_ids`, and shared embedding / LM head access.
    fn predict_next(
        &mut self,
        trunk_output: &ForwardOutput,
        next_token_ids: &Array,
        embed_tokens: &mut MaybeQuantized<nn::Embedding>,
        lm_head: Option<&mut MaybeQuantized<nn::Linear>>,
    ) -> Result<Array, Exception>;

    /// Reset any internal MTP caches (KV, indexer, or recurrent states).
    fn reset_cache(&mut self);
}

// ============================================================================
// Decoder Layer & Text Backbone
// ============================================================================

/// Attention sub-block of a Qwen4 decoder layer.
#[derive(Debug, Clone)]
pub enum AttentionBlock {
    Linear(GatedDeltaNet),
    Full(QsaAttention),
}

/// Single Qwen4 MoE decoder layer (`Qwen4MoeTextDecoderLayer`).
///
/// Forward order:
/// 1. Optional PLE residual addition on the 4-branch stream (`h = h + ple(h, ids)`)
/// 2. `attn_hyper_connection` mixes 4 streams -> `[B, L, hidden_size]` + injection weights
/// 3. Gated DeltaNet (30 layers) or QSA (10 layers)
/// 4. Residual injection back into all 4 streams
/// 5. `mlp_hyper_connection` mixes 4 streams -> `[B, L, hidden_size]` + injection weights
/// 6. 256-expert SwitchGLU MoE + gated shared expert
/// 7. Residual injection back into all 4 streams
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub layer_idx: usize,
    pub layer_type: LayerType,
    pub attention: AttentionBlock,
    pub mlp: SparseMoeBlock,
    pub attn_hyper_connection: GatedResidual,
    pub mlp_hyper_connection: GatedResidual,
}

impl DecoderLayer {
    /// Create a freshly initialized `DecoderLayer` from config (for tests or scratch init).
    pub fn new(config: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, Exception> {
        let layer_types = config.effective_layer_types();
        let layer_type = layer_types[layer_idx];
        let attention = match layer_type {
            LayerType::LinearAttention => AttentionBlock::Linear(GatedDeltaNet::new(config)?),
            LayerType::FullAttention => AttentionBlock::Full(QsaAttention::new(config)?),
        };
        let mlp = SparseMoeBlock::new(config)?;
        let attn_hyper_connection = GatedResidual::new(config, true)?;
        let mlp_hyper_connection = GatedResidual::new(config, true)?;
        Ok(Self {
            layer_idx,
            layer_type,
            attention,
            mlp,
            attn_hyper_connection,
            mlp_hyper_connection,
        })
    }

    /// Run one decoder layer on 4-branch `hidden_states` (`[B, L, hc_count * hidden_size]`).
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        input_ids: Option<&Array>,
        cache: &mut LayerCache,
        ple_hook: Option<&mut dyn PleHook>,
    ) -> Result<Array, Exception> {
        self.forward_with_options(hidden_states, input_ids, cache, ple_hook, None, 0, false)
    }

    /// Run one decoder layer with optional 3D M-RoPE `(cos, sin)`, post-multimodal M-RoPE
    /// position delta, and optional speculative verification rollback snapshot capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &mut self,
        hidden_states: &Array,
        input_ids: Option<&Array>,
        cache: &mut LayerCache,
        ple_hook: Option<&mut dyn PleHook>,
        mrope_cos_sin: Option<(&Array, &Array)>,
        mrope_position_delta: i32,
        capture_verify: bool,
    ) -> Result<Array, Exception> {
        // 1. Optional PLE hook before attn_hyper_connection
        let h = if let (Some(hook), Some(ids)) = (ple_hook, input_ids) {
            if hook.has_layer(self.layer_idx) {
                let ple_cache = match cache {
                    LayerCache::Linear(c) => c.ple_mut(),
                    LayerCache::Full(_) => {
                        return Err(Exception::custom(
                            "PLE is only supported on linear_attention layers",
                        ));
                    }
                };
                let delta = hook.forward_layer_with_verify(
                    self.layer_idx,
                    hidden_states,
                    ids,
                    ple_cache,
                    capture_verify,
                )?;
                hidden_states.add(&delta)?
            } else {
                hidden_states.clone()
            }
        } else {
            hidden_states.clone()
        };

        // 2. Attention branch with 4-stream hyper-connection
        let (attn_in, attn_inject) = self.attn_hyper_connection.forward_branch(&h)?;
        let attn_out = match (&mut self.attention, cache) {
            (AttentionBlock::Linear(dn), LayerCache::Linear(c)) => {
                dn.forward_with_snapshot(&attn_in, c, capture_verify)?
            }
            (AttentionBlock::Full(qsa), LayerCache::Full(c)) => {
                let rope_input = match mrope_cos_sin {
                    Some((cos, sin)) => QsaRopeInput::MRope { cos, sin },
                    None => QsaRopeInput::Offset(c.kv.offset() + mrope_position_delta),
                };
                qsa.forward_with_options(
                    &attn_in,
                    c,
                    rope_input,
                    mrope_position_delta,
                    capture_verify,
                )?
            }
            _ => {
                return Err(Exception::custom(format!(
                    "Cache type mismatch at layer {} ({:?})",
                    self.layer_idx, self.layer_type
                )));
            }
        };
        let h = inject_residual(&h, &attn_out, &attn_inject)?;

        // 3. MoE MLP branch with 4-stream hyper-connection
        let (mlp_in, mlp_inject) = self.mlp_hyper_connection.forward_branch(&h)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        inject_residual(&h, &mlp_out, &mlp_inject)
    }
}

/// Qwen4 text backbone (`Qwen4MoeTextModel`).
#[derive(Debug, Clone)]
pub struct Qwen4TextModel {
    pub embed_tokens: MaybeQuantized<nn::Embedding>,
    pub layers: Vec<DecoderLayer>,
    pub hyper_connection_mixer: GatedResidual,
    pub hc_count: i32,
    pub mtp_hidden_layer_idx: Option<usize>,
}

impl Qwen4TextModel {
    /// Create a freshly initialized text backbone from config (for tests).
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        for i in 0..config.num_hidden_layers as usize {
            layers.push(DecoderLayer::new(config, i)?);
        }
        let hyper_connection_mixer = GatedResidual::new(config, false)?;
        let mtp_hidden_layer_idx = config
            .mtp
            .as_ref()
            .and_then(|m| m.mtp_use_hidden_state_from_layer)
            .map(|idx| idx as usize);

        Ok(Self {
            embed_tokens: MaybeQuantized::Original(embed_tokens),
            layers,
            hyper_connection_mixer,
            hc_count: config.hc_count,
            mtp_hidden_layer_idx,
        })
    }

    /// Run all decoder layers and final `hyper_connection_mixer`.
    ///
    /// Returns `(post_mixer_hidden_states [B, L, D], pre_mixer_hidden_states [B, L, hc*D])`.
    pub fn forward_embeddings(
        &mut self,
        inputs_embeds: &Array,
        ple_input_ids: Option<&Array>,
        cache: &mut Qwen4Cache,
        ple_hook: Option<&mut dyn PleHook>,
    ) -> Result<(Array, Array), Exception> {
        self.forward_embeddings_with_options(
            inputs_embeds,
            ple_input_ids,
            cache,
            ple_hook,
            None,
            false,
        )
    }

    /// Run all decoder layers with optional 3D M-RoPE `(cos, sin)` and optional speculative
    /// verification rollback snapshot capture.
    pub fn forward_embeddings_with_options(
        &mut self,
        inputs_embeds: &Array,
        ple_input_ids: Option<&Array>,
        cache: &mut Qwen4Cache,
        mut ple_hook: Option<&mut dyn PleHook>,
        mrope_cos_sin: Option<(&Array, &Array)>,
        capture_verify: bool,
    ) -> Result<(Array, Array), Exception> {
        if cache.layers.len() != self.layers.len() {
            return Err(Exception::custom(format!(
                "Qwen4Cache has {} layers, expected {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }

        let mut h = expand_streams(inputs_embeds, self.hc_count)?;
        let mut captured_pre_mixer: Option<Array> = None;
        let mrope_delta = cache.mrope_position_delta;

        for (i, (layer, layer_cache)) in self.layers.iter_mut().zip(cache.layers.iter_mut()).enumerate()
        {
            let hook_ref = ple_hook.as_mut().map(|h| &mut **h as &mut dyn PleHook);
            h = layer.forward_with_options(
                &h,
                ple_input_ids,
                layer_cache,
                hook_ref,
                mrope_cos_sin,
                mrope_delta,
                capture_verify,
            )?;
            if self.mtp_hidden_layer_idx == Some(i) {
                captured_pre_mixer = Some(h.clone());
            }
        }

        let pre_mixer = captured_pre_mixer.unwrap_or_else(|| h.clone());
        let post_mixer = self.hyper_connection_mixer.forward_mix(&h)?;
        Ok((post_mixer, pre_mixer))
    }
}

// ============================================================================
// Top-Level Qwen4Model
// ============================================================================

/// Complete Qwen4-35B-A3B causal multimodal & speculative language model with wired
/// PLE (`qwen4-ple-mtp`), MTP (`qwen4-ple-mtp`), and Vision (`qwen4-vision`) subsystems.
pub struct Qwen4Model {
    pub config: Qwen4MoeConfig,
    pub text_model: Qwen4TextModel,
    pub lm_head: Option<MaybeQuantized<nn::Linear>>,
    pub ple_hook: Option<Box<dyn PleHook>>,
    pub mtp_hook: Option<Box<dyn MtpHook>>,
    /// Loaded native 1-layer Qwen4 MTP module (`mtp.*`), ready for [`Self::take_mtp_module`]
    /// with [`qwen4_ple_mtp::MtpSpeculativeDecoder`] or single-step [`Self::predict_mtp`].
    pub mtp_module: Option<qwen4_ple_mtp::Qwen4MtpModule>,
    /// Loaded 27-layer `qwen4_moe_vision` ViT encoder (`vision_tower.*`).
    pub vision_tower: Option<qwen4_vision::Qwen4VisionTower>,
    /// Image/video preprocessing config (`preprocessor_config.json`).
    pub preprocessor_config: Option<qwen4_vision::PreprocessorConfig>,
}

impl Qwen4Model {
    /// Create a freshly initialized `Qwen4Model` from config (for tiny synthetic tests).
    pub fn new(config: Qwen4MoeConfig) -> CoreResult<Self> {
        config.text_config.validate()?;
        let text_model = Qwen4TextModel::new(&config.text_config)?;
        let lm_head = if !config.tie_word_embeddings {
            Some(MaybeQuantized::Original(
                nn::LinearBuilder::new(
                    config.text_config.hidden_size,
                    config.text_config.vocab_size,
                )
                .bias(false)
                .build()?,
            ))
        } else {
            None
        };
        Ok(Self {
            config,
            text_model,
            lm_head,
            ple_hook: None,
            mtp_hook: None,
            mtp_module: None,
            vision_tower: None,
            preprocessor_config: None,
        })
    }

    /// Allocate a fresh hybrid [`Qwen4Cache`] matching this model's layer schedule.
    pub fn make_cache(&self) -> Qwen4Cache {
        Qwen4Cache::new(&self.config.text_config)
    }

    /// Returns `true` if a PLE hook is attached.
    pub fn has_ple(&self) -> bool {
        self.ple_hook.is_some()
    }

    /// Returns `true` if an MTP module or hook is attached.
    pub fn has_mtp(&self) -> bool {
        self.mtp_module.is_some() || self.mtp_hook.is_some()
    }

    /// Returns `true` if a vision encoder tower is loaded.
    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some()
    }

    /// Attach a [`PleHook`] (builder style).
    pub fn with_ple_hook(mut self, hook: Box<dyn PleHook>) -> Self {
        self.ple_hook = Some(hook);
        self
    }

    /// Set or replace the [`PleHook`].
    pub fn set_ple_hook(&mut self, hook: Option<Box<dyn PleHook>>) {
        self.ple_hook = hook;
    }

    /// Attach an [`MtpHook`] (builder style).
    pub fn with_mtp_hook(mut self, hook: Box<dyn MtpHook>) -> Self {
        self.mtp_hook = Some(hook);
        self
    }

    /// Set or replace the [`MtpHook`].
    pub fn set_mtp_hook(&mut self, hook: Option<Box<dyn MtpHook>>) {
        self.mtp_hook = hook;
    }

    /// Set or replace the native [`qwen4_ple_mtp::Qwen4MtpModule`].
    pub fn set_mtp_module(&mut self, mtp: Option<qwen4_ple_mtp::Qwen4MtpModule>) {
        self.mtp_module = mtp;
    }

    /// Take the loaded [`qwen4_ple_mtp::Qwen4MtpModule`] out of the model (e.g., to construct
    /// a [`qwen4_ple_mtp::MtpSpeculativeDecoder`] that borrows `&mut Qwen4Model` as target).
    pub fn take_mtp_module(&mut self) -> Option<qwen4_ple_mtp::Qwen4MtpModule> {
        self.mtp_module.take()
    }

    /// Attach a [`qwen4_vision::Qwen4VisionTower`] and optional preprocessor config.
    pub fn set_vision_tower(
        &mut self,
        tower: Option<qwen4_vision::Qwen4VisionTower>,
        preprocessor: Option<qwen4_vision::PreprocessorConfig>,
    ) {
        self.vision_tower = tower;
        self.preprocessor_config = preprocessor;
    }

    /// Project a single-stream hidden state `[B, L, hidden_size]` to vocabulary logits.
    pub fn apply_lm_head(&mut self, hidden: &Array) -> Result<Array, Exception> {
        match self.lm_head.as_mut() {
            Some(head) => head.forward(hidden),
            None => match &self.text_model.embed_tokens {
                MaybeQuantized::Original(e) => e.as_linear(hidden),
                MaybeQuantized::Quantized(qe) => qe.as_linear(hidden),
            },
        }
    }

    /// Standard causal LM forward pass returning logits `[B, L, vocab_size]`.
    ///
    /// Automatically initializes `cache` if it is empty.
    pub fn forward(&mut self, input_ids: &Array, cache: &mut Qwen4Cache) -> Result<Array, Exception> {
        Ok(self.forward_detailed(input_ids, cache)?.logits)
    }

    /// Detailed forward pass returning logits plus post-mixer and pre-mixer hidden states
    /// (used by MTP draft heads and speculative decoding).
    pub fn forward_detailed(
        &mut self,
        input_ids: &Array,
        cache: &mut Qwen4Cache,
    ) -> Result<ForwardOutput, Exception> {
        self.forward_detailed_with_verify(input_ids, cache, false)
    }

    /// Detailed forward pass with optional transactional cache snapshot capture for
    /// exact MTP speculative verification rollback.
    pub fn forward_detailed_with_verify(
        &mut self,
        input_ids: &Array,
        cache: &mut Qwen4Cache,
        capture_verify: bool,
    ) -> Result<ForwardOutput, Exception> {
        let inputs_embeds = self.text_model.embed_tokens.forward(input_ids)?;
        self.forward_with_embeddings_and_options(
            &inputs_embeds,
            Some(input_ids),
            cache,
            None,
            capture_verify,
        )
    }

    /// Forward pass from pre-computed `inputs_embeds` `[B, L, hidden_size]`
    /// (with optional `ple_input_ids` for PLE layers).
    pub fn forward_with_embeddings(
        &mut self,
        inputs_embeds: &Array,
        ple_input_ids: Option<&Array>,
        cache: &mut Qwen4Cache,
    ) -> Result<ForwardOutput, Exception> {
        self.forward_with_embeddings_and_options(inputs_embeds, ple_input_ids, cache, None, false)
    }

    /// Forward pass from pre-computed `inputs_embeds` with optional 3D M-RoPE `(cos, sin)`
    /// and optional speculative verification rollback snapshot capture.
    pub fn forward_with_embeddings_and_options(
        &mut self,
        inputs_embeds: &Array,
        ple_input_ids: Option<&Array>,
        cache: &mut Qwen4Cache,
        mrope_cos_sin: Option<(&Array, &Array)>,
        capture_verify: bool,
    ) -> Result<ForwardOutput, Exception> {
        if cache.is_empty() {
            *cache = self.make_cache();
        }
        let ple_ref = self
            .ple_hook
            .as_mut()
            .map(|b| &mut **b as &mut dyn PleHook);
        let (hidden_states, pre_mixer_hidden_states) =
            self.text_model.forward_embeddings_with_options(
                inputs_embeds,
                ple_input_ids,
                cache,
                ple_ref,
                mrope_cos_sin,
                capture_verify,
            )?;
        let logits = self.apply_lm_head(&hidden_states)?;
        Ok(ForwardOutput {
            logits,
            hidden_states,
            pre_mixer_hidden_states,
        })
    }

    /// Roll back all hybrid layer caches (`DeltaNet`, `QSA KV + Indexer`, and `PLE`) after a
    /// speculative verify window of length `num_drafts + 1` in which `accepted` draft tokens
    /// (`0..=num_drafts`) were accepted.
    pub fn rollback_cache(
        &mut self,
        cache: &mut Qwen4Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<(), Exception> {
        if accepted > num_drafts {
            return Err(Exception::custom(format!(
                "rollback_cache accepted ({accepted}) > num_drafts ({num_drafts})"
            )));
        }
        let rejected = (num_drafts - accepted) as i32;
        let mrope_delta = cache.mrope_position_delta;

        for (layer, layer_cache) in self.text_model.layers.iter_mut().zip(cache.layers.iter_mut()) {
            match (&mut layer.attention, layer_cache) {
                (AttentionBlock::Linear(_), LayerCache::Linear(dn_cache)) => {
                    if dn_cache.speculative_snapshot.is_some() {
                        dn_cache.rollback(accepted)?;
                    }
                    if let Some(ple) = dn_cache.ple.as_mut() {
                        if let Some(st) = ple.ple_state.as_mut() {
                            if st.speculative_snapshot.is_some() {
                                st.rollback(accepted).map_err(|e| {
                                    Exception::custom(format!("PLE rollback error: {e}"))
                                })?;
                            }
                        }
                    }
                }
                (AttentionBlock::Full(qsa), LayerCache::Full(qsa_cache)) => {
                    qsa_cache.kv.trim(rejected);
                    if qsa_cache.indexer.speculative_snapshot.is_some() {
                        qsa.indexer
                            .rollback_cache(&mut qsa_cache.indexer, accepted, mrope_delta)?;
                    }
                }
                _ => {
                    return Err(Exception::custom(format!(
                        "Cache type mismatch during rollback at layer {}",
                        layer.layer_idx
                    )));
                }
            }
        }
        Ok(())
    }

    /// Run the attached [`MtpHook`] or native [`Self::mtp_module`] using shared
    /// `embed_tokens` and `lm_head`.
    pub fn predict_mtp(
        &mut self,
        trunk_output: &ForwardOutput,
        next_token_ids: &Array,
    ) -> Result<Option<Array>, Exception> {
        if let Some(mtp) = self.mtp_hook.as_mut() {
            let logits = mtp.predict_next(
                trunk_output,
                next_token_ids,
                &mut self.text_model.embed_tokens,
                self.lm_head.as_mut(),
            )?;
            return Ok(Some(logits));
        }
        if let Some(mut mtp) = self.mtp_module.take() {
            let emb = self.text_model.embed_tokens.forward(next_token_ids)?;
            let res = mtp
                .forward(&trunk_output.pre_mixer_hidden_states, &emb, &mut [])
                .map_err(|e| Exception::custom(format!("MTP forward error: {e}")));
            self.mtp_module = Some(mtp);
            let (mixed, _) = res?;
            let logits = self.apply_lm_head(&mixed)?;
            return Ok(Some(logits));
        }
        Ok(None)
    }
}

// ============================================================================
// Mixed-Precision (4/6/8-bit Affine + BF16) Safetensors Loader
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct WeightIndex {
    weight_map: HashMap<String, String>,
}

/// Returns `true` if `key` belongs to the core Qwen4 text language model
/// (excluding vision tower, PLE n-gram tables, and MTP head weights).
pub fn is_core_text_weight_key(key: &str) -> bool {
    if key.starts_with("vision_tower.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("model.visual.")
        || key.starts_with("visual.")
        || key.starts_with("mtp.")
        || key.starts_with("model.mtp.")
        || key.contains(".ple.")
    {
        return false;
    }
    true
}

/// Load only safetensors weights whose key satisfies `predicate`.
///
/// For sharded checkpoints (`model.safetensors.index.json`), only shard files that
/// contain at least one matching key are opened, and non-matching keys inside those
/// shards are dropped immediately — skipping ~10–20 GB of PLE shards when loading
/// the core text trunk (or allowing `ms003` to load only `mtp.*` / `*.ple.*` shards).
pub fn load_weights_matching(
    model_dir: &Path,
    predicate: impl Fn(&str) -> bool,
) -> CoreResult<HashMap<String, Array>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let json = std::fs::read_to_string(index_path)?;
        let index: WeightIndex = serde_json::from_str(&json)?;
        let mut needed_shards: Vec<&String> = index
            .weight_map
            .iter()
            .filter(|(k, _)| predicate(k))
            .map(|(_, shard)| shard)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        needed_shards.sort();

        let mut selected = HashMap::new();
        for shard in needed_shards {
            let shard_path = model_dir.join(shard);
            let mut shard_kept: Vec<(String, Array)> = Vec::new();
            {
                let loaded = Array::load_safetensors(&shard_path)?;
                for (k, v) in loaded {
                    if predicate(&k) {
                        shard_kept.push((k, v));
                    }
                }
            }
            if !shard_kept.is_empty() {
                mlx_rs::transforms::eval(shard_kept.iter().map(|(_, v)| v))?;
                for (k, v) in shard_kept {
                    selected.insert(k, v);
                }
            }
            mlx_rs_core::memory::clear_cache();
        }
        Ok(selected)
    } else {
        let single_path = model_dir.join("model.safetensors");
        let loaded = Array::load_safetensors(&single_path)?;
        let selected: HashMap<String, Array> =
            loaded.into_iter().filter(|(k, _)| predicate(k)).collect();
        if !selected.is_empty() {
            mlx_rs::transforms::eval(selected.values())?;
        }
        Ok(selected)
    }
}

/// Detect model backbone and `lm_head` key prefixes across checkpoint conventions:
/// - `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`: `("language_model.model", "language_model.lm_head")`
/// - HuggingFace `Qwen/Qwen4-35B-A3B`: `("model.language_model", "lm_head")`
/// - Standalone text-only: `("model", "lm_head")`
pub fn detect_weight_prefixes(weights: &HashMap<String, Array>) -> (&'static str, &'static str) {
    let model_prefix = if weights
        .keys()
        .any(|k| k.starts_with("language_model.model."))
    {
        "language_model.model"
    } else if weights
        .keys()
        .any(|k| k.starts_with("model.language_model."))
    {
        "model.language_model"
    } else {
        "model"
    };

    let lm_head_prefix = if weights.contains_key("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else {
        "lm_head"
    };

    (model_prefix, lm_head_prefix)
}

/// Detect whether Qwen4 RMSNorm weights in `weights` store zero-centered `w`
/// (requiring `1.0 + w` folding) or already hold pre-folded `1.0 + w`.
///
/// Both original HuggingFace (`model.language_model.*`) and `mlx-vlm` / oMLX
/// (`language_model.model.*`, e.g. `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) store
/// raw zero-centered `w`. Only `mlx-lm` sanitized text-only exports (which strip
/// `language_model.` and merge `block_inject_weight`) pre-fold `1.0 + w`.
pub fn should_fold_one_rms_norm(weights: &HashMap<String, Array>) -> bool {
    weights.keys().any(|k| {
        k.starts_with("model.language_model.")
            || k.starts_with("language_model.")
            || k.ends_with("block_inject_weight.weight")
    })
}

fn get_weight(weights: &HashMap<String, Array>, key: &str) -> CoreResult<Array> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| Error::WeightNotFound(key.to_string()))
}

/// Resolve `(bits, group_size)` for a quantized module, using `QuantConfig` overrides
/// and cross-checking / falling back against exact packed tensor shapes.
pub fn resolve_quant_spec(
    prefix: &str,
    weight: &Array,
    scales: &Array,
    in_features: i32,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<(i32, i32)> {
    let w_packed = *weight.shape().last().ok_or_else(|| {
        Error::Model(format!("Quantized weight {prefix}.weight has empty shape"))
    })?;
    let n_groups = *scales.shape().last().ok_or_else(|| {
        Error::Model(format!("Quantized scales {prefix}.scales has empty shape"))
    })?;

    if n_groups <= 0 || in_features % n_groups != 0 {
        return Err(Error::Model(format!(
            "Invalid quantization scales shape for {prefix}: in_features={in_features}, num_groups={n_groups}"
        )));
    }
    let inferred_group_size = in_features / n_groups;
    let total_bits = (w_packed as i64) * 32;
    if total_bits % (in_features as i64) != 0 {
        return Err(Error::Model(format!(
            "Invalid quantized weight width for {prefix}: packed={w_packed}, in_features={in_features}"
        )));
    }
    let inferred_bits = (total_bits / in_features as i64) as i32;

    if let Some(qc) = quant_config {
        let ModuleQuantConfig {
            bits,
            group_size,
            mode,
        } = qc.quant_for(prefix);
        if mode != "affine" {
            return Err(Error::InvalidConfig(format!(
                "Unsupported quantization mode '{mode}' for {prefix} (only 'affine' is supported)"
            )));
        }
        // If the config entry matches the packed tensor shapes, use it directly;
        // if an override key used a different prefix alias, trust the actual tensor shapes!
        if bits == inferred_bits && group_size == inferred_group_size {
            return Ok((bits, group_size));
        }
    }

    Ok((inferred_bits, inferred_group_size))
}

/// Load a linear projection that may be either affine quantized (4/6/8-bit) or dense BF16/F32.
pub fn load_linear(
    weights: &HashMap<String, Array>,
    prefix: &str,
    in_features: i32,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<MaybeQuantized<nn::Linear>> {
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    let bias = weights.get(&format!("{prefix}.bias")).cloned();
    let scales_key = format!("{prefix}.scales");

    if let Some(scales) = weights.get(&scales_key).cloned() {
        let biases = get_weight(weights, &format!("{prefix}.biases"))?;
        let (bits, group_size) =
            resolve_quant_spec(prefix, &weight, &scales, in_features, quant_config)?;
        let inner = nn::Linear {
            weight: Param::new(weight),
            bias: Param::new(bias),
        };
        let mut ql = nn::QuantizedLinear {
            group_size,
            bits,
            scales: Param::new(scales),
            biases: Param::new(biases),
            inner,
        };
        ql.freeze_parameters(true);
        Ok(MaybeQuantized::Quantized(ql))
    } else {
        Ok(MaybeQuantized::Original(nn::Linear {
            weight: Param::new(weight),
            bias: Param::new(bias),
        }))
    }
}

/// Load an embedding table that may be either affine quantized (4/6/8-bit) or dense BF16/F32.
pub fn load_embedding(
    weights: &HashMap<String, Array>,
    prefix: &str,
    embed_dim: i32,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<MaybeQuantized<nn::Embedding>> {
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    let scales_key = format!("{prefix}.scales");

    if let Some(scales) = weights.get(&scales_key).cloned() {
        let biases = get_weight(weights, &format!("{prefix}.biases"))?;
        let (bits, group_size) =
            resolve_quant_spec(prefix, &weight, &scales, embed_dim, quant_config)?;
        let inner = nn::Embedding {
            weight: Param::new(weight),
        };
        let mut qe = nn::QuantizedEmbedding {
            group_size,
            bits,
            scales: Param::new(scales),
            biases: Param::new(biases),
            inner,
        };
        qe.freeze_parameters(true);
        Ok(MaybeQuantized::Quantized(qe))
    } else {
        Ok(MaybeQuantized::Original(nn::Embedding {
            weight: Param::new(weight),
        }))
    }
}

/// Load a [`Qwen4RmsNorm`] weight (folding `1.0 + w` when `fold_one` is true).
pub fn load_rms_norm(
    weights: &HashMap<String, Array>,
    key: &str,
    group_size: Option<i32>,
    eps: f32,
    fold_one: bool,
) -> CoreResult<Qwen4RmsNorm> {
    let raw = get_weight(weights, key)?;
    let norm = Qwen4RmsNorm::from_weight(raw, group_size, eps, fold_one)?;
    if fold_one {
        mlx_rs::transforms::eval([norm.weight.as_ref()])?;
    }
    Ok(norm)
}

/// Tiny 4-byte placeholder linear used to free duplicate weights once a module's
/// projections have been bit-exactly super-fused into a single combined matrix.
fn dummy_empty_linear() -> MaybeQuantized<nn::Linear> {
    let w = Array::zeros::<f32>(&[1, 1]).expect("dummy 1x1 array");
    MaybeQuantized::Original(nn::Linear {
        weight: Param::new(w),
        bias: Param::new(None),
    })
}

/// Tiny 4-byte placeholder `SwitchLinear` used once `gate_proj + up_proj` are super-fused.
fn dummy_empty_switch_linear() -> SwitchLinear {
    let w = Array::zeros::<f32>(&[1, 1, 1]).expect("dummy 1x1x1 array");
    SwitchLinear::Dense {
        weight_t: Param::new(w),
    }
}

/// Bit-exact load-time super-fusion of identically parameterized bias-free linears along axis 0.
///
/// Works for both `Quantized` (matching `bits`, `group_size`, packed input width, and `scales`/`biases`
/// dtype) and `Original` dense linears (matching dtype and input width). Evaluates the concatenated
/// arrays immediately so caller can drop the originals and avoid peak RAM bloat.
fn try_fuse_linears(
    linears: &[&MaybeQuantized<nn::Linear>],
) -> CoreResult<Option<MaybeQuantized<nn::Linear>>> {
    if linears.len() < 2 {
        return Ok(None);
    }
    match linears[0] {
        MaybeQuantized::Quantized(first) => {
            if first.inner.bias.as_ref().is_some() {
                return Ok(None);
            }
            let bits = first.bits;
            let group_size = first.group_size;
            let in_packed = first.inner.weight.as_ref().shape()[1];
            let s_dtype = first.scales.as_ref().dtype();
            let mut ws = Vec::with_capacity(linears.len());
            let mut ss = Vec::with_capacity(linears.len());
            let mut bs = Vec::with_capacity(linears.len());
            for lin in linears {
                match lin {
                    MaybeQuantized::Quantized(ql)
                        if ql.bits == bits
                            && ql.group_size == group_size
                            && ql.inner.bias.as_ref().is_none()
                            && ql.inner.weight.as_ref().shape()[1] == in_packed
                            && ql.scales.as_ref().dtype() == s_dtype =>
                    {
                        ws.push(ql.inner.weight.as_ref());
                        ss.push(ql.scales.as_ref());
                        bs.push(ql.biases.as_ref());
                    }
                    _ => return Ok(None),
                }
            }
            let w = mlx_rs::ops::concatenate_axis(&ws, 0)?;
            let s = mlx_rs::ops::concatenate_axis(&ss, 0)?;
            let b = mlx_rs::ops::concatenate_axis(&bs, 0)?;
            mlx_rs::transforms::eval([&w, &s, &b])?;
            let mut ql = nn::QuantizedLinear {
                group_size,
                bits,
                scales: Param::new(s),
                biases: Param::new(b),
                inner: nn::Linear {
                    weight: Param::new(w),
                    bias: Param::new(None),
                },
            };
            ql.freeze_parameters(true);
            Ok(Some(MaybeQuantized::Quantized(ql)))
        }
        MaybeQuantized::Original(first) => {
            if first.bias.as_ref().is_some() {
                return Ok(None);
            }
            let in_w = first.weight.as_ref().shape()[1];
            let dt = first.weight.as_ref().dtype();
            let mut ws = Vec::with_capacity(linears.len());
            for lin in linears {
                match lin {
                    MaybeQuantized::Original(l)
                        if l.bias.as_ref().is_none()
                            && l.weight.as_ref().shape()[1] == in_w
                            && l.weight.as_ref().dtype() == dt =>
                    {
                        ws.push(l.weight.as_ref());
                    }
                    _ => return Ok(None),
                }
            }
            let w = mlx_rs::ops::concatenate_axis(&ws, 0)?;
            mlx_rs::transforms::eval([&w])?;
            Ok(Some(MaybeQuantized::Original(nn::Linear {
                weight: Param::new(w),
                bias: Param::new(None),
            })))
        }
    }
}

/// Bit-exact load-time super-fusion of `SwitchLinear` `gate_proj` and `up_proj` along output dim.
fn try_fuse_switch_linears(
    a: &SwitchLinear,
    b: &SwitchLinear,
) -> CoreResult<Option<SwitchLinear>> {
    match (a, b) {
        (
            SwitchLinear::Quantized {
                weight: wa,
                scales: sa,
                biases: ba,
                group_size: gsa,
                bits: bitsa,
            },
            SwitchLinear::Quantized {
                weight: wb,
                scales: sb,
                biases: bb,
                group_size: gsb,
                bits: bitsb,
            },
        ) if gsa == gsb
            && bitsa == bitsb
            && wa.as_ref().shape()[0] == wb.as_ref().shape()[0]
            && wa.as_ref().shape()[2] == wb.as_ref().shape()[2]
            && sa.as_ref().dtype() == sb.as_ref().dtype() =>
        {
            let w = mlx_rs::ops::concatenate_axis(&[wa.as_ref(), wb.as_ref()], 1)?;
            let s = mlx_rs::ops::concatenate_axis(&[sa.as_ref(), sb.as_ref()], 1)?;
            let bi = mlx_rs::ops::concatenate_axis(&[ba.as_ref(), bb.as_ref()], 1)?;
            mlx_rs::transforms::eval([&w, &s, &bi])?;
            Ok(Some(SwitchLinear::from_quantized(w, s, bi, *gsa, *bitsa)))
        }
        (
            SwitchLinear::Dense { weight_t: wta },
            SwitchLinear::Dense { weight_t: wtb },
        ) if wta.as_ref().shape()[0] == wtb.as_ref().shape()[0]
            && wta.as_ref().shape()[1] == wtb.as_ref().shape()[1]
            && wta.as_ref().dtype() == wtb.as_ref().dtype() =>
        {
            let wt = mlx_rs::ops::concatenate_axis(&[wta.as_ref(), wtb.as_ref()], 2)?;
            mlx_rs::transforms::eval([&wt])?;
            Ok(Some(SwitchLinear::Dense {
                weight_t: Param::new(wt),
            }))
        }
        _ => Ok(None),
    }
}

/// Load a [`GatedResidual`] hyper-connection module (`attn_hyper_connection`,
/// `mlp_hyper_connection`, or `hyper_connection_mixer`).
pub fn load_gated_residual(
    weights: &HashMap<String, Array>,
    prefix: &str,
    tc: &Qwen4TextConfig,
    use_combine: bool,
    fold_one: bool,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<GatedResidual> {
    let hc_dim = tc.hc_count * tc.hidden_size;
    let hc_norm = load_rms_norm(
        weights,
        &format!("{prefix}.hc_norm.weight"),
        Some(tc.hidden_size),
        tc.rms_norm_eps,
        fold_one,
    )?;
    let mut input_mix_weight_down = load_linear(
        weights,
        &format!("{prefix}.input_mix_weight_down"),
        hc_dim,
        quant_config,
    )?;
    let input_mix_weight_up = load_linear(
        weights,
        &format!("{prefix}.input_mix_weight_up"),
        tc.hc_lowrank,
        quant_config,
    )?;
    let mut block_inject_weight = if use_combine {
        let inject_prefix = format!("{prefix}.block_inject_weight");
        if weights.contains_key(&format!("{inject_prefix}.weight")) {
            Some(load_linear(weights, &inject_prefix, hc_dim, quant_config)?)
        } else {
            // Merged into input_mix_weight_down (mlx-lm sanitized layout)
            None
        }
    } else {
        None
    };

    // Bit-exact super-fusion: fuse input_mix_weight_down [256, 8192] + block_inject_weight [4, 8192]
    // into a single [260, 8192] Q8 matmul (eliminates 80 QMM launches/tok and halves 8192-wide input reads!).
    if use_combine {
        if let Some(ref inj) = block_inject_weight {
            if let Some(fused) = try_fuse_linears(&[&input_mix_weight_down, inj])? {
                input_mix_weight_down = fused;
                block_inject_weight = None;
            }
        }
    }

    Ok(GatedResidual {
        hc_count: tc.hc_count,
        hidden_size: tc.hidden_size,
        hc_lowrank: tc.hc_lowrank,
        use_combine,
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

/// Load a [`GatedDeltaNet`] linear attention layer (`{layer_prefix}.linear_attn`).
pub fn load_deltanet(
    weights: &HashMap<String, Array>,
    layer_prefix: &str,
    tc: &Qwen4TextConfig,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<GatedDeltaNet> {
    let p = format!("{layer_prefix}.linear_attn");
    let num_k_heads = tc.linear_num_key_heads;
    let num_v_heads = tc.linear_num_value_heads;
    let key_head_dim = tc.linear_key_head_dim;
    let value_head_dim = tc.linear_value_head_dim;
    let key_dim = num_k_heads * key_head_dim;
    let value_dim = num_v_heads * value_head_dim;
    let conv_dim = key_dim * 2 + value_dim;
    let conv_kernel_size = tc.linear_conv_kernel_dim;

    let conv_raw = get_weight(weights, &format!("{p}.conv1d.weight"))?;
    let conv1d_weight = normalize_conv1d_weight(conv_raw, conv_dim, conv_kernel_size)?;
    let act = OutputGateAct::from_name(tc.effective_output_gate_type())?;
    // NOTE: linear_attn.norm.weight is ALWAYS 1-centered (never fold +1.0!)
    let norm = RmsNormGated::from_weight(
        get_weight(weights, &format!("{p}.norm.weight"))?,
        tc.rms_norm_eps,
        act,
    );

    let a_log = get_weight(weights, &format!("{p}.A_log"))?.as_dtype(mlx_rs::Dtype::Float32)?;
    let dt_bias = get_weight(weights, &format!("{p}.dt_bias"))?.as_dtype(mlx_rs::Dtype::Float32)?;
    mlx_rs::transforms::eval([&a_log, &dt_bias])?;

    let mut in_proj_qkv = load_linear(
        weights,
        &format!("{p}.in_proj_qkv"),
        tc.hidden_size,
        quant_config,
    )?;
    let mut in_proj_z = load_linear(
        weights,
        &format!("{p}.in_proj_z"),
        tc.hidden_size,
        quant_config,
    )?;
    let mut in_proj_a = load_linear(
        weights,
        &format!("{p}.in_proj_a"),
        tc.hidden_size,
        quant_config,
    )?;
    let mut in_proj_b = load_linear(
        weights,
        &format!("{p}.in_proj_b"),
        tc.hidden_size,
        quant_config,
    )?;

    // Bit-exact super-fusion: fuse [qkv(8192) | z(4096) | a(32) | b(32)] -> 1 [12352, 2048] Q8 matmul!
    let in_proj_fused = try_fuse_linears(&[&in_proj_qkv, &in_proj_z, &in_proj_a, &in_proj_b])?;
    if in_proj_fused.is_some() {
        in_proj_qkv = dummy_empty_linear();
        in_proj_z = dummy_empty_linear();
        in_proj_a = dummy_empty_linear();
        in_proj_b = dummy_empty_linear();
    }

    Ok(GatedDeltaNet {
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        in_proj_fused,
        conv1d_weight: Param::new(conv1d_weight),
        a_log: Param::new(a_log),
        dt_bias: Param::new(dt_bias),
        norm,
        out_proj: load_linear(weights, &format!("{p}.out_proj"), value_dim, quant_config)?,
        num_k_heads,
        num_v_heads,
        key_head_dim,
        value_head_dim,
        key_dim,
        value_dim,
        conv_dim,
        conv_kernel_size,
    })
}

/// Load a [`QsaAttention`] layer and its MQA Lightning Indexer (`{layer_prefix}.self_attn`).
pub fn load_qsa_attention(
    weights: &HashMap<String, Array>,
    layer_prefix: &str,
    tc: &Qwen4TextConfig,
    fold_one: bool,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<QsaAttention> {
    let p = format!("{layer_prefix}.self_attn");
    let ip = format!("{p}.indexer");
    let rotary_dim = tc.rotary_dim();

    let mut q_proj = load_linear(weights, &format!("{p}.q_proj"), tc.hidden_size, quant_config)?;
    let mut k_proj = load_linear(weights, &format!("{p}.k_proj"), tc.hidden_size, quant_config)?;
    let mut v_proj = load_linear(weights, &format!("{p}.v_proj"), tc.hidden_size, quant_config)?;
    let mut index_qk_proj = load_linear(
        weights,
        &format!("{ip}.index_qk_proj"),
        tc.hidden_size,
        quant_config,
    )?;

    // Bit-exact super-fusion: fuse [q(8192) | k(512) | v(512) | index_qk(640)] -> 1 [9856, 2048] Q8 matmul!
    let qkv_idx_proj = try_fuse_linears(&[&q_proj, &k_proj, &v_proj, &index_qk_proj])?;
    if qkv_idx_proj.is_some() {
        q_proj = dummy_empty_linear();
        k_proj = dummy_empty_linear();
        v_proj = dummy_empty_linear();
        index_qk_proj = dummy_empty_linear();
    }

    let indexer = QsaIndexer {
        n_heads: tc.indexer_n_heads,
        kv_heads: tc.indexer_kv_heads,
        head_dim: tc.indexer_head_dim,
        token_budget: tc.indexer_budget,
        compress_ratio: tc.indexer_compress_ratio,
        block_topk: tc.indexer_budget / tc.indexer_compress_ratio,
        index_qk_proj,
        q_layernorm: load_rms_norm(
            weights,
            &format!("{ip}.q_layernorm.weight"),
            None,
            tc.rms_norm_eps,
            fold_one,
        )?,
        k_layernorm: load_rms_norm(
            weights,
            &format!("{ip}.k_layernorm.weight"),
            None,
            tc.rms_norm_eps,
            fold_one,
        )?,
        rope: build_qsa_rope(rotary_dim, tc.rope_parameters.rope_theta, 1.0)?,
        block_rope: build_qsa_rope(
            rotary_dim,
            tc.rope_parameters.rope_theta,
            tc.indexer_compress_ratio as f32,
        )?,
    };

    Ok(QsaAttention {
        n_heads: tc.num_attention_heads,
        n_kv_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        scale: (tc.head_dim as f32).sqrt().recip(),
        sparse_prefill_min_context: 32_768,
        q_proj,
        k_proj,
        v_proj,
        qkv_idx_proj,
        o_proj: load_linear(
            weights,
            &format!("{p}.o_proj"),
            tc.num_attention_heads * tc.head_dim,
            quant_config,
        )?,
        q_norm: load_rms_norm(
            weights,
            &format!("{p}.q_norm.weight"),
            None,
            tc.rms_norm_eps,
            fold_one,
        )?,
        k_norm: load_rms_norm(
            weights,
            &format!("{p}.k_norm.weight"),
            None,
            tc.rms_norm_eps,
            fold_one,
        )?,
        rope: build_qsa_rope(rotary_dim, tc.rope_parameters.rope_theta, 1.0)?,
        indexer,
    })
}

fn load_switch_linear(
    weights: &HashMap<String, Array>,
    prefix: &str,
    in_features: i32,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<SwitchLinear> {
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    if let Some(scales) = weights.get(&format!("{prefix}.scales")).cloned() {
        let biases = get_weight(weights, &format!("{prefix}.biases"))?;
        let (bits, group_size) =
            resolve_quant_spec(prefix, &weight, &scales, in_features, quant_config)?;
        Ok(SwitchLinear::from_quantized(
            weight, scales, biases, group_size, bits,
        ))
    } else {
        Ok(SwitchLinear::from_dense_weight(weight)?)
    }
}

/// Load a [`SparseMoeBlock`] (`{layer_prefix}.mlp`), supporting:
/// 1. Stacked MLX `switch_mlp.{gate_proj, up_proj, down_proj}` (quantized 4/6/8-bit or dense)
/// 2. HuggingFace fused BF16 `experts.gate_up_proj` + `experts.down_proj`
/// 3. Individual per-expert `experts.{e}.{gate_proj, up_proj, down_proj}.weight`
pub fn load_sparse_moe(
    weights: &HashMap<String, Array>,
    layer_prefix: &str,
    tc: &Qwen4TextConfig,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<SparseMoeBlock> {
    let p = format!("{layer_prefix}.mlp");

    let gate = load_linear(weights, &format!("{p}.gate"), tc.hidden_size, quant_config)?;

    let switch_mlp = if weights.contains_key(&format!("{p}.switch_mlp.gate_proj.weight")) {
        let mut gate_proj = load_switch_linear(
            weights,
            &format!("{p}.switch_mlp.gate_proj"),
            tc.hidden_size,
            quant_config,
        )?;
        let mut up_proj = load_switch_linear(
            weights,
            &format!("{p}.switch_mlp.up_proj"),
            tc.hidden_size,
            quant_config,
        )?;
        let gate_up_proj = try_fuse_switch_linears(&gate_proj, &up_proj)?;
        if gate_up_proj.is_some() {
            gate_proj = dummy_empty_switch_linear();
            up_proj = dummy_empty_switch_linear();
        }
        SwitchGlu {
            gate_proj,
            up_proj,
            gate_up_proj,
            down_proj: load_switch_linear(
                weights,
                &format!("{p}.switch_mlp.down_proj"),
                tc.moe_intermediate_size,
                quant_config,
            )?,
        }
    } else if let Some(gate_up) = weights.get(&format!("{p}.experts.gate_up_proj")) {
        // HuggingFace Qwen4MoeTextExperts: [E, 2 * inter, hidden] -> keep super-fused directly!
        let down_w = get_weight(weights, &format!("{p}.experts.down_proj"))?;
        SwitchGlu {
            gate_proj: dummy_empty_switch_linear(),
            up_proj: dummy_empty_switch_linear(),
            gate_up_proj: Some(SwitchLinear::from_dense_weight(gate_up.clone())?),
            down_proj: SwitchLinear::from_dense_weight(down_w)?,
        }
    } else {
        // Fallback: individual experts.{e}.{gate_proj,up_proj,down_proj}.weight
        let mut gates = Vec::with_capacity(tc.num_experts as usize);
        let mut ups = Vec::with_capacity(tc.num_experts as usize);
        let mut downs = Vec::with_capacity(tc.num_experts as usize);
        for e in 0..tc.num_experts {
            gates.push(get_weight(
                weights,
                &format!("{p}.experts.{e}.gate_proj.weight"),
            )?);
            ups.push(get_weight(
                weights,
                &format!("{p}.experts.{e}.up_proj.weight"),
            )?);
            downs.push(get_weight(
                weights,
                &format!("{p}.experts.{e}.down_proj.weight"),
            )?);
        }
        let gp = SwitchLinear::from_dense_weight(stack_axis(&gates, 0)?)?;
        let up = SwitchLinear::from_dense_weight(stack_axis(&ups, 0)?)?;
        let gate_up_proj = try_fuse_switch_linears(&gp, &up)?;
        let (gate_proj, up_proj) = if gate_up_proj.is_some() {
            (dummy_empty_switch_linear(), dummy_empty_switch_linear())
        } else {
            (gp, up)
        };
        SwitchGlu {
            gate_proj,
            up_proj,
            gate_up_proj,
            down_proj: SwitchLinear::from_dense_weight(stack_axis(&downs, 0)?)?,
        }
    };

    let sp = format!("{p}.shared_expert");
    let mut shared_gate_proj = load_linear(
        weights,
        &format!("{sp}.gate_proj"),
        tc.hidden_size,
        quant_config,
    )?;
    let mut shared_up_proj = load_linear(
        weights,
        &format!("{sp}.up_proj"),
        tc.hidden_size,
        quant_config,
    )?;
    let shared_gate_up_proj = try_fuse_linears(&[&shared_gate_proj, &shared_up_proj])?;
    if shared_gate_up_proj.is_some() {
        shared_gate_proj = dummy_empty_linear();
        shared_up_proj = dummy_empty_linear();
    }
    let shared_expert = SharedMlp {
        gate_proj: shared_gate_proj,
        up_proj: shared_up_proj,
        gate_up_proj: shared_gate_up_proj,
        down_proj: load_linear(
            weights,
            &format!("{sp}.down_proj"),
            tc.shared_expert_intermediate_size,
            quant_config,
        )?,
    };

    let shared_expert_gate = load_linear(
        weights,
        &format!("{p}.shared_expert_gate"),
        tc.hidden_size,
        quant_config,
    )?;

    Ok(SparseMoeBlock {
        num_experts: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        norm_topk_prob: tc.norm_topk_prob,
        gate,
        switch_mlp,
        shared_expert,
        shared_expert_gate,
    })
}

/// Load a complete [`DecoderLayer`] at `layer_prefix` (also reusable by MTP for `mtp.layers.0`).
pub fn load_decoder_layer(
    weights: &HashMap<String, Array>,
    layer_prefix: &str,
    layer_idx: usize,
    layer_type: LayerType,
    tc: &Qwen4TextConfig,
    fold_one: bool,
    quant_config: Option<&QuantConfig>,
) -> CoreResult<DecoderLayer> {
    let attention = match layer_type {
        LayerType::LinearAttention => {
            AttentionBlock::Linear(load_deltanet(weights, layer_prefix, tc, quant_config)?)
        }
        LayerType::FullAttention => AttentionBlock::Full(load_qsa_attention(
            weights,
            layer_prefix,
            tc,
            fold_one,
            quant_config,
        )?),
    };
    let mlp = load_sparse_moe(weights, layer_prefix, tc, quant_config)?;
    let attn_hyper_connection = load_gated_residual(
        weights,
        &format!("{layer_prefix}.attn_hyper_connection"),
        tc,
        true,
        fold_one,
        quant_config,
    )?;
    let mlp_hyper_connection = load_gated_residual(
        weights,
        &format!("{layer_prefix}.mlp_hyper_connection"),
        tc,
        true,
        fold_one,
        quant_config,
    )?;

    Ok(DecoderLayer {
        layer_idx,
        layer_type,
        attention,
        mlp,
        attn_hyper_connection,
        mlp_hyper_connection,
    })
}

/// Build a [`Qwen4Model`] from a parsed [`Qwen4MoeConfig`] and pre-loaded weight map.
pub fn load_model_from_weights(
    config: Qwen4MoeConfig,
    weights: &HashMap<String, Array>,
) -> CoreResult<Qwen4Model> {
    config.text_config.validate()?;
    let tc = &config.text_config;
    let qc = config.quantization.as_ref();
    let (model_prefix, lm_head_prefix) = detect_weight_prefixes(weights);
    let fold_one = should_fold_one_rms_norm(weights);
    let layer_types = tc.effective_layer_types();

    let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
    for (i, &lt) in layer_types.iter().enumerate() {
        let layer_prefix = format!("{model_prefix}.layers.{i}");
        layers.push(load_decoder_layer(
            weights,
            &layer_prefix,
            i,
            lt,
            tc,
            fold_one,
            qc,
        )?);
    }

    let embed_tokens = load_embedding(
        weights,
        &format!("{model_prefix}.embed_tokens"),
        tc.hidden_size,
        qc,
    )?;
    let hyper_connection_mixer = load_gated_residual(
        weights,
        &format!("{model_prefix}.hyper_connection_mixer"),
        tc,
        false,
        fold_one,
        qc,
    )?;
    let lm_head = if !config.tie_word_embeddings {
        Some(load_linear(weights, lm_head_prefix, tc.hidden_size, qc)?)
    } else {
        None
    };

    let hc_count = tc.hc_count;
    let mtp_hidden_layer_idx = tc
        .mtp
        .as_ref()
        .and_then(|m| m.mtp_use_hidden_state_from_layer)
        .map(|idx| idx as usize);

    Ok(Qwen4Model {
        config,
        text_model: Qwen4TextModel {
            embed_tokens,
            layers,
            hyper_connection_mixer,
            hc_count,
            mtp_hidden_layer_idx,
        },
        lm_head,
        ple_hook: None,
        mtp_hook: None,
        mtp_module: None,
        vision_tower: None,
        preprocessor_config: None,
    })
}

/// Memory-efficient version of [`load_model_from_weights`] that removes each layer's core
/// unfused weight tensors from `weights` immediately after constructing and super-fusing that
/// layer (preventing transient 2x peak RAM spikes during super-fusion on constrained nodes).
pub fn load_model_from_weights_mut(
    config: Qwen4MoeConfig,
    weights: &mut HashMap<String, Array>,
) -> CoreResult<Qwen4Model> {
    config.text_config.validate()?;
    let tc = &config.text_config;
    let qc = config.quantization.as_ref();
    let (model_prefix, lm_head_prefix) = detect_weight_prefixes(weights);
    let fold_one = should_fold_one_rms_norm(weights);
    let layer_types = tc.effective_layer_types();

    let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
    for (i, &lt) in layer_types.iter().enumerate() {
        let layer_prefix = format!("{model_prefix}.layers.{i}");
        layers.push(load_decoder_layer(
            weights,
            &layer_prefix,
            i,
            lt,
            tc,
            fold_one,
            qc,
        )?);
        let dot_prefix = format!("{layer_prefix}.");
        // Drop consumed core weights for this layer immediately (keep any `.ple.` keys for PLE wiring)
        weights.retain(|k, _| !k.starts_with(&dot_prefix) || k.contains(".ple."));
        if (i + 1) % 4 == 0 {
            mlx_rs_core::memory::clear_cache();
        }
    }

    let embed_tokens = load_embedding(
        weights,
        &format!("{model_prefix}.embed_tokens"),
        tc.hidden_size,
        qc,
    )?;
    let hyper_connection_mixer = load_gated_residual(
        weights,
        &format!("{model_prefix}.hyper_connection_mixer"),
        tc,
        false,
        fold_one,
        qc,
    )?;
    let lm_head = if !config.tie_word_embeddings {
        Some(load_linear(weights, lm_head_prefix, tc.hidden_size, qc)?)
    } else {
        None
    };

    let hc_count = tc.hc_count;
    let mtp_hidden_layer_idx = tc
        .mtp
        .as_ref()
        .and_then(|m| m.mtp_use_hidden_state_from_layer)
        .map(|idx| idx as usize);

    Ok(Qwen4Model {
        config,
        text_model: Qwen4TextModel {
            embed_tokens,
            layers,
            hyper_connection_mixer,
            hc_count,
            mtp_hidden_layer_idx,
        },
        lm_head,
        ple_hook: None,
        mtp_hook: None,
        mtp_module: None,
        vision_tower: None,
        preprocessor_config: None,
    })
}

/// Load a [`Qwen4Model`] from a HuggingFace / MLX checkpoint directory with default options:
/// - Core mixed-precision affine 4/6/8-bit + BF16 text backbone
/// - Automatic **SSD-offloaded PLE** whenever `ple_layer_ids` is configured (keeps ~11.9 GiB
///   n-gram shards on SSD; resident RAM ~20 GiB)
/// - MTP and Vision opt-in via [`crate::load_model_with_options`].
pub fn load_model(model_dir: impl AsRef<Path>) -> CoreResult<Qwen4Model> {
    crate::integration::load_model_with_options(
        model_dir,
        crate::integration::Qwen4LoadOptions::default(),
    )
}

// ============================================================================
// Unit Tests (Tiny Synthetic Tensors Only)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::{
        array,
        ops::{concatenate_axis, indexing::IndexOp, quantize},
    };

    fn tiny_4layer_config() -> Qwen4MoeConfig {
        let json = r#"{
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": 4,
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
                    "rope_type": "default"
                },
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "ple_layer_ids": [2],
                "eos_token_id": 1,
                "rms_norm_eps": 1e-6,
                "mtp": {
                    "hybrid": true,
                    "layer_types": ["full_attention"],
                    "mtp_use_hidden_state_from_layer": null,
                    "num_hidden_layers": 1,
                    "rope_theta": 10000000.0
                }
            }
        }"#;
        Qwen4MoeConfig::from_json_str(json).unwrap()
    }

    #[test]
    fn four_layer_hybrid_prefill_matches_incremental_decode() {
        let _lock = crate::test_mlx_lock();
        // 3 DeltaNet layers (0, 1, 2) + 1 QSA layer (3), with sparse indexer active (> budget 8)
        let cfg = tiny_4layer_config();
        let mut model = Qwen4Model::new(cfg).unwrap();
        let ids = Array::from_slice(&[1i32, 5, 12, 3, 7, 20, 4, 9, 15, 2, 11, 6], &[1, 12]);

        // Full prefill
        let mut cache_full = model.make_cache();
        let out_full = model.forward_detailed(&ids, &mut cache_full).unwrap();
        assert_eq!(out_full.logits.shape(), &[1, 12, 64]);
        assert_eq!(out_full.hidden_states.shape(), &[1, 12, 32]);
        assert_eq!(out_full.pre_mixer_hidden_states.shape(), &[1, 12, 128]);
        assert_eq!(cache_full.offset(), 12);

        // Prefill first 9 tokens, then decode 3 tokens one by one
        let mut cache_inc = model.make_cache();
        let y0 = model.forward(&ids.index((.., 0..9)), &mut cache_inc).unwrap();
        let mut parts = vec![y0];
        for t in 9..12 {
            parts.push(
                model
                    .forward(&ids.index((.., t..t + 1)), &mut cache_inc)
                    .unwrap(),
            );
        }
        let logits_inc = concatenate_axis(&parts, 1).unwrap();
        assert_eq!(cache_inc.offset(), 12);

        // Across 4 full layers (32+ matmuls), Metal TF32/NAX GEMM vs GEMV differs by ~1e-3..1e-2.
        let max_diff = out_full
            .logits
            .subtract(&logits_inc)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(max_diff < 2e-2, "full vs incremental logits max diff = {max_diff}");
    }

    struct RecordingPleHook {
        calls: Vec<(usize, Vec<i32>)>,
    }

    impl PleHook for RecordingPleHook {
        fn has_layer(&self, layer_idx: usize) -> bool {
            layer_idx == 1 // ple_layer_ids = [2]
        }

        fn forward_layer(
            &mut self,
            layer_idx: usize,
            hidden_states: &Array,
            input_ids: &Array,
            cache: &mut PleLayerCache,
        ) -> Result<Array, Exception> {
            self.calls.push((layer_idx, input_ids.shape().to_vec()));
            cache.ngram_context = Some(input_ids.clone());
            // Return small constant residual delta
            Array::ones::<f32>(hidden_states.shape())?.multiply(array!(0.01f32))
        }
    }

    struct DummyMtpHook {
        seen_pre_mixer_shape: Vec<i32>,
    }

    impl MtpHook for DummyMtpHook {
        fn predict_next(
            &mut self,
            trunk_output: &ForwardOutput,
            next_token_ids: &Array,
            embed_tokens: &mut MaybeQuantized<nn::Embedding>,
            lm_head: Option<&mut MaybeQuantized<nn::Linear>>,
        ) -> Result<Array, Exception> {
            self.seen_pre_mixer_shape = trunk_output.pre_mixer_hidden_states.shape().to_vec();
            let emb = embed_tokens.forward(next_token_ids)?;
            let fused = trunk_output.hidden_states.add(&emb)?;
            match lm_head {
                Some(head) => head.forward(&fused),
                None => match embed_tokens {
                    MaybeQuantized::Original(e) => e.as_linear(&fused),
                    MaybeQuantized::Quantized(qe) => qe.as_linear(&fused),
                },
            }
        }

        fn reset_cache(&mut self) {
            self.seen_pre_mixer_shape.clear();
        }
    }

    #[test]
    fn ple_and_mtp_hooks_integrate_cleanly() {
        let _lock = crate::test_mlx_lock();
        let cfg = tiny_4layer_config();
        let mut model = Qwen4Model::new(cfg).unwrap();
        let ids = Array::from_slice(&[2i32, 4, 6], &[1, 3]);

        let mut cache_no_ple = model.make_cache();
        let base_out = model.forward_detailed(&ids, &mut cache_no_ple).unwrap();

        model.set_ple_hook(Some(Box::new(RecordingPleHook { calls: Vec::new() })));
        model.set_mtp_hook(Some(Box::new(DummyMtpHook {
            seen_pre_mixer_shape: Vec::new(),
        })));

        let mut cache_ple = model.make_cache();
        let ple_out = model.forward_detailed(&ids, &mut cache_ple).unwrap();
        // PLE delta changed outputs and populated layer 1's PleLayerCache
        let diff = base_out
            .logits
            .subtract(&ple_out.logits)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(diff > 1e-5, "PLE hook should modify logits, got diff={diff}");
        assert!(cache_ple.layers[1]
            .as_linear_mut()
            .unwrap()
            .ple
            .as_ref()
            .unwrap()
            .ngram_context
            .is_some());

        // MTP draft prediction works via shared embed_tokens + lm_head
        let next_ids = Array::from_slice(&[4i32, 6, 8], &[1, 3]);
        let mtp_logits = model.predict_mtp(&ple_out, &next_ids).unwrap().unwrap();
        assert_eq!(mtp_logits.shape(), &[1, 3, 64]);
    }

    fn insert_quantized_linear(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        out_dim: i32,
        in_dim: i32,
        group_size: i32,
        bits: i32,
    ) {
        let w = mlx_rs::random::normal::<f32>(&[out_dim, in_dim], None, None, None)
            .unwrap()
            .multiply(array!(0.05f32))
            .unwrap();
        let (wq, s, b) = quantize(&w, group_size, bits, Some("affine")).unwrap();
        map.insert(format!("{prefix}.weight"), wq);
        map.insert(format!("{prefix}.scales"), s);
        map.insert(format!("{prefix}.biases"), b);
    }

    fn insert_quantized_switch(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        num_experts: i32,
        out_dim: i32,
        in_dim: i32,
        group_size: i32,
        bits: i32,
    ) {
        let w = mlx_rs::random::normal::<f32>(&[num_experts, out_dim, in_dim], None, None, None)
            .unwrap()
            .multiply(array!(0.05f32))
            .unwrap();
        let (wq, s, b) = quantize(&w, group_size, bits, Some("affine")).unwrap();
        map.insert(format!("{prefix}.weight"), wq);
        map.insert(format!("{prefix}.scales"), s);
        map.insert(format!("{prefix}.biases"), b);
    }

    struct TestTempDir(std::path::PathBuf);
    impl TestTempDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "qwen4_mlx_{tag}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn mixed_precision_4_6_8_bit_and_bf16_safetensors_loader_roundtrip() {
        let _lock = crate::test_mlx_lock();
        // Build a synthetic checkpoint matching mlx-community/Qwen4-35B-A3B-oQ4e-mtp:
        // - language_model.model.* prefix + language_model.lm_head (6-bit!)
        // - embed_tokens (8-bit, group 32)
        // - switch_mlp (4-bit, group 32)
        // - shared_expert (8-bit, group 32)
        // - mlp.gate.weight (unquantized BF16!)
        // - hyper_connections & attention (8-bit, group 32)
        // - zero-centered RMSNorms + 1-centered linear_attn.norm
        // - conv1d.weight in MLX [C, K, 1] shape
        // - dummy PLE & vision & MTP keys in a separate skipped shard!
        let dir = TestTempDir::new("mixed_prec");
        let config_json = r#"{
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 64,
                "hc_count": 4,
                "hc_lowrank": 32,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "type": "default",
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                },
                "layer_types": ["linear_attention", "full_attention"],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "rms_norm_eps": 1e-6
            },
            "quantization": {
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "language_model.lm_head": {"bits": 6, "group_size": 32, "mode": "affine"},
                "language_model.model.embed_tokens": {"bits": 8, "group_size": 32, "mode": "affine"},
                "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 32, "mode": "affine"},
                "language_model.model.layers.1.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "affine"}
            }
        }"#;
        std::fs::write(dir.path().join("config.json"), config_json).unwrap();

        let mut core_weights: HashMap<String, Array> = HashMap::new();
        let d = 32;
        let hc_dim = 4 * d; // 128

        // 8-bit embed_tokens, 6-bit lm_head
        insert_quantized_linear(&mut core_weights, "language_model.model.embed_tokens", 64, d, 32, 8);
        insert_quantized_linear(&mut core_weights, "language_model.lm_head", 64, d, 32, 6);

        // Final hyper_connection_mixer
        core_weights.insert(
            "language_model.model.hyper_connection_mixer.hc_norm.weight".into(),
            Array::zeros::<f32>(&[hc_dim]).unwrap(),
        );
        insert_quantized_linear(
            &mut core_weights,
            "language_model.model.hyper_connection_mixer.input_mix_weight_down",
            32,
            hc_dim,
            32,
            8,
        );
        insert_quantized_linear(
            &mut core_weights,
            "language_model.model.hyper_connection_mixer.input_mix_weight_up",
            hc_dim,
            32,
            32,
            8,
        );

        for layer_idx in 0..2 {
            let lp = format!("language_model.model.layers.{layer_idx}");
            for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hp = format!("{lp}.{hc_name}");
                core_weights.insert(
                    format!("{hp}.hc_norm.weight"),
                    Array::zeros::<f32>(&[hc_dim]).unwrap(),
                );
                insert_quantized_linear(
                    &mut core_weights,
                    &format!("{hp}.input_mix_weight_down"),
                    32,
                    hc_dim,
                    32,
                    8,
                );
                insert_quantized_linear(
                    &mut core_weights,
                    &format!("{hp}.input_mix_weight_up"),
                    hc_dim,
                    32,
                    32,
                    8,
                );
                insert_quantized_linear(
                    &mut core_weights,
                    &format!("{hp}.block_inject_weight"),
                    4,
                    hc_dim,
                    32,
                    8,
                );
            }

            if layer_idx == 0 {
                // Linear attention (Gated DeltaNet)
                let ap = format!("{lp}.linear_attn");
                insert_quantized_linear(&mut core_weights, &format!("{ap}.in_proj_qkv"), 64, d, 32, 8);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.in_proj_z"), 32, d, 32, 4);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.in_proj_a"), 2, d, 32, 4);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.in_proj_b"), 2, d, 32, 4);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.out_proj"), d, 32, 32, 4);
                // MLX [conv_dim, kernel, 1] layout
                core_weights.insert(
                    format!("{ap}.conv1d.weight"),
                    Array::ones::<f32>(&[64, 4, 1]).unwrap(),
                );
                core_weights.insert(format!("{ap}.A_log"), Array::zeros::<f32>(&[2]).unwrap());
                core_weights.insert(format!("{ap}.dt_bias"), Array::ones::<f32>(&[2]).unwrap());
                core_weights.insert(format!("{ap}.norm.weight"), Array::ones::<f32>(&[16]).unwrap());
            } else {
                // QSA full attention + MQA Lightning Indexer
                let ap = format!("{lp}.self_attn");
                insert_quantized_linear(&mut core_weights, &format!("{ap}.q_proj"), 64, d, 32, 8);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.k_proj"), 16, d, 32, 4);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.v_proj"), 16, d, 32, 4);
                insert_quantized_linear(&mut core_weights, &format!("{ap}.o_proj"), d, 32, 32, 4);
                core_weights.insert(format!("{ap}.q_norm.weight"), Array::zeros::<f32>(&[16]).unwrap());
                core_weights.insert(format!("{ap}.k_norm.weight"), Array::zeros::<f32>(&[16]).unwrap());
                insert_quantized_linear(
                    &mut core_weights,
                    &format!("{ap}.indexer.index_qk_proj"),
                    48,
                    d,
                    32,
                    4,
                );
                core_weights.insert(
                    format!("{ap}.indexer.q_layernorm.weight"),
                    Array::zeros::<f32>(&[16]).unwrap(),
                );
                core_weights.insert(
                    format!("{ap}.indexer.k_layernorm.weight"),
                    Array::zeros::<f32>(&[16]).unwrap(),
                );
            }

            // MoE: BF16 gate + 4-bit switch_mlp + 8-bit shared_expert + 4-bit shared_expert_gate
            let mp = format!("{lp}.mlp");
            core_weights.insert(
                format!("{mp}.gate.weight"),
                mlx_rs::random::normal::<f32>(&[4, d], None, None, None)
                    .unwrap()
                    .as_dtype(mlx_rs::Dtype::Bfloat16)
                    .unwrap(),
            );
            insert_quantized_switch(&mut core_weights, &format!("{mp}.switch_mlp.gate_proj"), 4, 32, d, 32, 4);
            insert_quantized_switch(&mut core_weights, &format!("{mp}.switch_mlp.up_proj"), 4, 32, d, 32, 4);
            insert_quantized_switch(&mut core_weights, &format!("{mp}.switch_mlp.down_proj"), 4, d, 32, 32, 4);
            insert_quantized_linear(&mut core_weights, &format!("{mp}.shared_expert.gate_proj"), 32, d, 32, 8);
            insert_quantized_linear(&mut core_weights, &format!("{mp}.shared_expert.up_proj"), 32, d, 32, 8);
            insert_quantized_linear(&mut core_weights, &format!("{mp}.shared_expert.down_proj"), d, 32, 32, 8);
            insert_quantized_linear(&mut core_weights, &format!("{mp}.shared_expert_gate"), 1, d, 32, 4);
        }

        // Write core weights to shard 2 and put skipped PLE/vision/MTP keys in a
        // NON-EXISTENT shard 1 to prove the loader skips non-core shards completely!
        let core_shard_path = dir.path().join("model-00002-of-00002.safetensors");
        Array::save_safetensors(core_weights.iter().map(|(k, v)| (k.as_str(), v)), None, &core_shard_path).unwrap();

        let mut weight_map: HashMap<String, String> = core_weights
            .keys()
            .map(|k| (k.clone(), "model-00002-of-00002.safetensors".to_string()))
            .collect();
        weight_map.insert(
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight".into(),
            "model-00001-of-00002.safetensors".into(),
        );
        weight_map.insert(
            "vision_tower.blocks.0.attn.qkv.weight".into(),
            "model-00001-of-00002.safetensors".into(),
        );
        weight_map.insert(
            "mtp.fc_embedding.weight".into(),
            "model-00001-of-00002.safetensors".into(),
        );
        let index_json = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json).unwrap(),
        )
        .unwrap();

        // Load model from directory and run prefill + decode!
        let mut loaded = load_model(dir.path()).unwrap();
        // Verify 6-bit lm_head and 8-bit embed_tokens were loaded with exact bit widths
        match loaded.lm_head.as_ref().unwrap() {
            MaybeQuantized::Quantized(ql) => {
                assert_eq!(ql.bits, 6);
                assert_eq!(ql.group_size, 32);
            }
            _ => panic!("expected 6-bit quantized lm_head"),
        }
        match &loaded.text_model.embed_tokens {
            MaybeQuantized::Quantized(qe) => {
                assert_eq!(qe.bits, 8);
                assert_eq!(qe.group_size, 32);
            }
            _ => panic!("expected 8-bit quantized embed_tokens"),
        }

        let mut cache = loaded.make_cache();
        let prompt = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
        let logits = loaded.forward(&prompt, &mut cache).unwrap();
        assert_eq!(logits.shape(), &[1, 5, 64]);

        let next_tok = Array::from_slice(&[6i32], &[1, 1]);
        let decode_logits = loaded.forward(&next_tok, &mut cache).unwrap();
        assert_eq!(decode_logits.shape(), &[1, 1, 64]);
        assert_eq!(cache.offset(), 6);
    }

    #[test]
    fn hf_bf16_safetensors_loader_roundtrip_with_fused_experts() {
        let _lock = crate::test_mlx_lock();
        // Exercises HuggingFace Qwen/Qwen4-35B-A3B layout:
        // - model.language_model.* + lm_head.weight (unquantized BF16)
        // - mlp.experts.gate_up_proj [E, 2*inter, hidden] + mlp.experts.down_proj [E, hidden, inter]
        // - conv1d.weight in PyTorch [C, 1, K] layout
        let dir = TestTempDir::new("hf_bf16");
        let config_json = r#"{
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 32,
                "hc_count": 4,
                "hc_lowrank": 8,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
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
                    "rope_type": "default",
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                },
                "layer_types": ["linear_attention", "full_attention"],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "rms_norm_eps": 1e-6
            }
        }"#;
        std::fs::write(dir.path().join("config.json"), config_json).unwrap();

        let bf16 = |shape: &[i32]| {
            mlx_rs::random::normal::<f32>(shape, None, None, None)
                .unwrap()
                .multiply(array!(0.05f32))
                .unwrap()
                .as_dtype(mlx_rs::Dtype::Bfloat16)
                .unwrap()
        };
        let bf16_zeros = |shape: &[i32]| {
            Array::zeros::<f32>(shape)
                .unwrap()
                .as_dtype(mlx_rs::Dtype::Bfloat16)
                .unwrap()
        };
        let bf16_ones = |shape: &[i32]| {
            Array::ones::<f32>(shape)
                .unwrap()
                .as_dtype(mlx_rs::Dtype::Bfloat16)
                .unwrap()
        };

        let mut w: HashMap<String, Array> = HashMap::new();
        let d = 16;
        let hc_dim = 64;
        w.insert("model.language_model.embed_tokens.weight".into(), bf16(&[32, d]));
        w.insert("lm_head.weight".into(), bf16(&[32, d]));
        w.insert("model.language_model.hyper_connection_mixer.hc_norm.weight".into(), bf16_zeros(&[hc_dim]));
        w.insert("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(), bf16(&[8, hc_dim]));
        w.insert("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(), bf16(&[hc_dim, 8]));

        for i in 0..2 {
            let lp = format!("model.language_model.layers.{i}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                w.insert(format!("{lp}.{hc}.hc_norm.weight"), bf16_zeros(&[hc_dim]));
                w.insert(format!("{lp}.{hc}.input_mix_weight_down.weight"), bf16(&[8, hc_dim]));
                w.insert(format!("{lp}.{hc}.input_mix_weight_up.weight"), bf16(&[hc_dim, 8]));
                w.insert(format!("{lp}.{hc}.block_inject_weight.weight"), bf16(&[4, hc_dim]));
            }
            if i == 0 {
                let ap = format!("{lp}.linear_attn");
                w.insert(format!("{ap}.in_proj_qkv.weight"), bf16(&[32, d]));
                w.insert(format!("{ap}.in_proj_z.weight"), bf16(&[16, d]));
                w.insert(format!("{ap}.in_proj_a.weight"), bf16(&[2, d]));
                w.insert(format!("{ap}.in_proj_b.weight"), bf16(&[2, d]));
                w.insert(format!("{ap}.out_proj.weight"), bf16(&[d, 16]));
                w.insert(format!("{ap}.conv1d.weight"), bf16_ones(&[32, 1, 4])); // PyTorch layout!
                w.insert(format!("{ap}.A_log"), bf16_zeros(&[2]));
                w.insert(format!("{ap}.dt_bias"), bf16_ones(&[2]));
                w.insert(format!("{ap}.norm.weight"), bf16_ones(&[8]));
            } else {
                let ap = format!("{lp}.self_attn");
                w.insert(format!("{ap}.q_proj.weight"), bf16(&[64, d]));
                w.insert(format!("{ap}.k_proj.weight"), bf16(&[16, d]));
                w.insert(format!("{ap}.v_proj.weight"), bf16(&[16, d]));
                w.insert(format!("{ap}.o_proj.weight"), bf16(&[d, 32]));
                w.insert(format!("{ap}.q_norm.weight"), bf16_zeros(&[16]));
                w.insert(format!("{ap}.k_norm.weight"), bf16_zeros(&[16]));
                w.insert(format!("{ap}.indexer.index_qk_proj.weight"), bf16(&[24, d]));
                w.insert(format!("{ap}.indexer.q_layernorm.weight"), bf16_zeros(&[8]));
                w.insert(format!("{ap}.indexer.k_layernorm.weight"), bf16_zeros(&[8]));
            }
            let mp = format!("{lp}.mlp");
            w.insert(format!("{mp}.gate.weight"), bf16(&[4, d]));
            w.insert(format!("{mp}.experts.gate_up_proj"), bf16(&[4, 32, d]));
            w.insert(format!("{mp}.experts.down_proj"), bf16(&[4, d, 16]));
            w.insert(format!("{mp}.shared_expert.gate_proj.weight"), bf16(&[16, d]));
            w.insert(format!("{mp}.shared_expert.up_proj.weight"), bf16(&[16, d]));
            w.insert(format!("{mp}.shared_expert.down_proj.weight"), bf16(&[d, 16]));
            w.insert(format!("{mp}.shared_expert_gate.weight"), bf16(&[1, d]));
        }

        let shard_path = dir.path().join("model.safetensors");
        Array::save_safetensors(w.iter().map(|(k, v)| (k.as_str(), v)), None, &shard_path).unwrap();

        let mut model = load_model(dir.path()).unwrap();
        let mut cache = model.make_cache();
        let ids = Array::from_slice(&[1i32, 3, 5, 7], &[1, 4]);
        let logits = model.forward(&ids, &mut cache).unwrap();
        assert_eq!(logits.shape(), &[1, 4, 32]);
        assert_eq!(logits.dtype(), mlx_rs::Dtype::Bfloat16);
    }

    #[test]
    fn forty_layer_schedule_forward_and_generate_smoke() {
        let _lock = crate::test_mlx_lock();
        // Verifies exact 40-layer 30-DeltaNet / 10-QSA schedule end-to-end with tiny dims
        let json = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 8,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": 16,
                "hc_count": 4,
                "hc_lowrank": 4,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 4,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                },
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
                "rms_norm_eps": 1e-6
            }
        }"#;
        let cfg = Qwen4MoeConfig::from_json_str(json).unwrap();
        let mut model = Qwen4Model::new(cfg).unwrap();
        assert_eq!(model.text_model.layers.len(), 40);
        let n_lin = model
            .text_model
            .layers
            .iter()
            .filter(|l| matches!(l.attention, AttentionBlock::Linear(_)))
            .count();
        let n_qsa = model
            .text_model
            .layers
            .iter()
            .filter(|l| matches!(l.attention, AttentionBlock::Full(_)))
            .count();
        assert_eq!(n_lin, 30);
        assert_eq!(n_qsa, 10);

        let prompt = Array::from_slice(&[1i32, 2, 3], &[1, 3]);
        let gen = crate::Generate::new(&mut model, 0.0, &prompt);
        let tokens: Vec<i32> = gen
            .take(3)
            .map(|r| r.unwrap().item::<i32>())
            .collect();
        assert_eq!(tokens.len(), 3);
        for tok in tokens {
            assert!((0..16).contains(&tok));
        }
    }
}
