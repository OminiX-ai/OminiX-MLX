//! Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`) core inference crate for Apple Silicon with MLX.
//!
//! Architecture summary:
//! - **4-branch Gated Residual / Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`)
//!   with `attn_hyper_connection`, `mlp_hyper_connection`, and final `hyper_connection_mixer`
//! - **30 Gated DeltaNet layers** (`16` QK / `32` V heads, `head_dim = 128`, `conv_kernel = 4`,
//!   sigmoid output gate)
//! - **10 Qwen Sparse Attention (QSA) layers** (`16` Q / `2` KV heads, `head_dim = 256`,
//!   partial RoPE `0.25`, `rope_theta = 1e7`, MQA Lightning Indexer `4Q/1K` `head_dim = 128`,
//!   `indexer_budget = 2048`, `indexer_compress_ratio = 4`)
//! - **256-expert SwitchGLU MoE** (`8` routed + `1` shared expert with `shared_expert_gate`,
//!   `moe_intermediate_size = 512`)
//! - **Mixed-precision affine 4/6/8-bit + BF16 safetensors loader** matching
//!   `language_model.model.*` (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) and
//!   `model.language_model.*` (`Qwen/Qwen4-35B-A3B`)
//! - **Extension hooks** ([`PleHook`], [`MtpHook`], [`ForwardOutput`]) for Per-Layer
//!   Embedding (PLE) and Multi-Token Prediction (MTP) draft heads.

pub mod cache;
pub mod config;
pub mod deltanet;
pub mod fastk;
pub mod hc;
pub mod integration;
pub mod model;
pub mod moe;
pub mod norm;
pub mod qsa;

pub use cache::{
    DeltaNetCache, DeltaNetSpeculativeSnapshot, LayerCache, PleLayerCache, QsaCache,
    QsaIndexerCache, QsaIndexerSpeculativeSnapshot, QsaKvCache, Qwen4Cache,
};
pub use config::{
    EosTokenId, LayerType, ModuleQuantConfig, MtpConfig, QuantConfig, Qwen4MoeConfig,
    Qwen4TextConfig, Qwen4VisionConfig, RopeParameters,
};
pub use deltanet::GatedDeltaNet;
pub use hc::{expand_streams, inject_residual, GatedResidual};
pub use integration::{
    is_mtp_weight_key, is_ple_ngram_shard_key, is_ple_small_weight_key, is_vision_weight_key,
    load_model_with_options, load_qwen4_tokenizer, to_ple_load_mode, PleMode, Qwen4LoadOptions,
    WiredMtpHook, WiredPleHook,
};
pub use mlx_rs_core::{
    error::{Error, Result},
    load_tokenizer,
};
pub use model::{
    load_model, load_model_from_weights, load_weights_matching, AttentionBlock, DecoderLayer,
    ForwardOutput, MtpHook, PleHook, Qwen4Model, Qwen4TextModel,
};
pub use moe::{SharedMlp, SparseMoeBlock, SwitchGlu, SwitchLinear};
pub use norm::{OutputGateAct, Qwen4RmsNorm, RmsNormGated};
pub use qsa::{QsaAttention, QsaIndexer, QsaRopeInput, QsaSelection};

// Re-export wired `qwen4-ple-mtp` and `qwen4-vision` public surfaces for single-crate callers.
pub use qwen4_ple_mtp::tokenizer::{IMAGE_PAD_ID, VIDEO_PAD_ID, VISION_END_ID, VISION_START_ID};
pub use qwen4_ple_mtp::{
    parse_assistant_response_ids, parse_assistant_response_text, stop_token_ids, ChatMessage,
    ChatOptions, ChatRole, ContentPart, MessageContent, MtpDecoderSnapshot, MtpSpeculativeDecoder,
    MtpTargetModel, ParsedAssistantResponse, ParsedToolCall, PleCache, PleConfig, PleLoadMode,
    Qwen4ChatEncoder, Qwen4MtpModule, Qwen4PleLayer, Qwen4Tokenizer, Qwen4TokenizerProtocol,
    ReasoningEffort, SpeculativeConfig, SpeculativeRoundResult, SpeculativeStats, StreamingDelta,
    StreamingResponseParser, ToolArguments, ToolCall, ToolDefinition, ENDOFTEXT_ID, IM_END_ID,
    IM_START_ID, THINK_END_ID, THINK_START_ID,
};
pub use qwen4_vision::{
    MropeConfig, PreprocessedVision, PreprocessorConfig, Qwen4VisionTower, VisionConfig,
    VisionOutput,
};

use mlx_rs::{
    argmax_axis, array, categorical,
    error::Exception,
    ops::indexing::{IndexOp, NewAxis},
    transforms::{async_eval, eval},
    Array,
};
use mlx_rs_core::memory::MemoryGuard;

// ============================================================================
// Sampling & Autoregressive Generation Iterator
// ============================================================================

/// Sample a token ID from logits `[B, vocab_size]` (`temp == 0.0` for greedy argmax).
pub fn sample(logits: &Array, temp: f32) -> std::result::Result<Array, Exception> {
    if temp == 0.0 {
        argmax_axis!(logits, -1).map_err(Into::into)
    } else {
        let scaled = logits.multiply(array!(1.0 / temp))?;
        categorical!(scaled).map_err(Into::into)
    }
}

/// Pipelined autoregressive token generator for [`Qwen4Model`].
pub struct Generate<'a> {
    model: &'a mut Qwen4Model,
    cache: Qwen4Cache,
    temp: f32,
    state: GenerateState<'a>,
    prefetched: Option<Array>,
    token_count: usize,
    mem_guard: MemoryGuard,
}

enum GenerateState<'a> {
    Prefill { prompt: &'a Array },
    Decode,
}

impl<'a> Generate<'a> {
    pub fn new(model: &'a mut Qwen4Model, temp: f32, prompt: &'a Array) -> Self {
        let cache = model.make_cache();
        Self {
            model,
            cache,
            temp,
            state: GenerateState::Prefill { prompt },
            prefetched: None,
            token_count: 0,
            mem_guard: MemoryGuard::default_guard(),
        }
    }

    pub fn token_count(&self) -> usize {
        self.token_count
    }

    pub fn cache(&self) -> &Qwen4Cache {
        &self.cache
    }

    fn compute_next(&mut self, y: &Array) -> std::result::Result<Array, Exception> {
        let inputs = y.index((.., NewAxis)); // [B, 1]
        let logits = self.model.forward(&inputs, &mut self.cache)?;
        sample(&logits.index((.., -1, ..)), self.temp)
    }
}

macro_rules! tri {
    ($expr:expr) => {
        match $expr {
            Ok(val) => val,
            Err(e) => return Some(Err(e.into())),
        }
    };
}

impl Iterator for Generate<'_> {
    type Item = std::result::Result<Array, Exception>;

    fn next(&mut self) -> Option<Self::Item> {
        match &self.state {
            GenerateState::Prefill { prompt } => {
                let prompt = *prompt;
                let logits = tri!(self.model.forward(prompt, &mut self.cache));
                let y = tri!(sample(&logits.index((.., -1, ..)), self.temp));

                let _ = async_eval([&y]);
                let next_y = tri!(self.compute_next(&y));
                let _ = async_eval([&next_y]);
                let _ = eval([&y]);

                self.prefetched = Some(next_y);
                self.state = GenerateState::Decode;
                self.token_count = 1;

                Some(Ok(y))
            }
            GenerateState::Decode => {
                let current = self.prefetched.take()?;
                let next_y = tri!(self.compute_next(&current));
                let _ = async_eval([&next_y]);

                self.prefetched = Some(next_y);
                self.token_count += 1;
                self.mem_guard.step();

                Some(Ok(current))
            }
        }
    }
}

/// Global mutex serializing MLX Metal stream execution across Rust's parallel test threads.
///
/// Resets MLX's global PRNG key on the current thread under the lock so lazy RNG states
/// created on one test thread's `Stream(gpu, k)` are never inherited by another thread.
#[cfg(test)]
pub(crate) fn test_mlx_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    mlx_rs::random::seed(42).expect("seed MLX RNG");
    guard
}

