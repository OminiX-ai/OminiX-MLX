//! Hybrid cache types for Qwen4-35B-A3B.
//!
//! Qwen4 combines two attention mechanisms across its 40 layers (plus optional PLE
//! per-layer n-gram state on layers configured in `ple_layer_ids`):
//! - **30 Gated DeltaNet layers** (`LayerCache::Linear`): fixed-size recurrent delta
//!   state `[B, num_v_heads, k_dim, v_dim]`, causal conv1d buffer `[B, conv_dim, K-1]`,
//!   and optional [`PleLayerCache`] for PLE dilated conv + n-gram token context.
//! - **10 Qwen Sparse Attention (QSA) layers** (`LayerCache::Full`): step-allocated
//!   attention [`KVCache`] plus [`QsaIndexerCache`] storing compressed block keys
//!   `[B, num_blocks, indexer_head_dim]` and incomplete trailing raw keys.

use mlx_rs::{
    error::Exception,
    ops::{
        concatenate_axis,
        indexing::{Ellipsis, IndexMutOp, IndexOp},
        zeros_dtype,
    },
    Array,
};
use mlx_rs_core::cache::{KVCache, KeyValueCache};

use crate::config::{LayerType, Qwen4TextConfig};

// ============================================================================
// PLE Extension Cache (Hook Point for ms003)
// ============================================================================

/// Per-layer cache state for Per-Layer Embedding (PLE / n-gram lookup) layers.
///
/// Passed to [`crate::model::PleHook::forward_layer`] on layers listed in
/// `config.ple_layer_ids` (e.g., layer 1 for `ple_layer_ids = [2]`).
#[derive(Debug, Clone, Default)]
pub struct PleLayerCache {
    /// Dilated depthwise conv1d sliding state
    /// (length `(ple_conv_kernel_size - 1) * ngram_size`).
    pub conv_state: Option<Array>,
    /// Previous `ngram_size - 1` token IDs for causal n-gram hashing.
    pub ngram_context: Option<Array>,
}

impl PleLayerCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.conv_state = None;
        self.ngram_context = None;
    }
}

// ============================================================================
// Gated DeltaNet Recurrent Cache
// ============================================================================

/// Fixed-size recurrent cache for a Gated DeltaNet linear attention layer.
#[derive(Debug, Clone, Default)]
pub struct DeltaNetCache {
    /// Delta-rule associative memory state: `[B, num_v_heads, key_head_dim, value_head_dim]` (Float32).
    pub state: Option<Array>,
    /// Causal conv1d sliding window: `[B, conv_dim, conv_kernel_size - 1]`.
    pub conv_state: Option<Array>,
    /// Optional PLE cache state when this layer has PLE enabled.
    pub ple: Option<PleLayerCache>,
    /// Total tokens processed so far.
    pub step: i32,
}

impl DeltaNetCache {
    pub fn new(with_ple: bool) -> Self {
        Self {
            state: None,
            conv_state: None,
            ple: if with_ple {
                Some(PleLayerCache::new())
            } else {
                None
            },
            step: 0,
        }
    }

    pub fn reset(&mut self) {
        self.state = None;
        self.conv_state = None;
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        self.step = 0;
    }

    /// Ensure a [`PleLayerCache`] exists and return a mutable reference to it.
    pub fn ple_mut(&mut self) -> &mut PleLayerCache {
        self.ple.get_or_insert_with(PleLayerCache::new)
    }
}

// ============================================================================
// QSA Lightning Indexer Cache + Full QSA Layer Cache
// ============================================================================

/// Step-allocated compressed block-key cache for a QSA MQA Lightning Indexer.
///
/// Stores:
/// - `block_keys_buf`: pre-pooled, `k_layernorm`'d, RoPE'd compressed keys for every
///   complete block of `compress_ratio` tokens (`[B, block_count, indexer_head_dim]`).
/// - `tail`: 0..`compress_ratio - 1` raw (pre-norm, pre-RoPE) keys from the current
///   incomplete trailing block (`[B, tail_len, indexer_head_dim]`).
#[derive(Debug, Clone)]
pub struct QsaIndexerCache {
    block_keys_buf: Option<Array>,
    block_count: i32,
    step: i32,
    pub tail: Option<Array>,
    pub total_len: i32,
}

impl Default for QsaIndexerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl QsaIndexerCache {
    pub fn new() -> Self {
        Self::with_step(256)
    }

    pub fn with_step(step: i32) -> Self {
        Self {
            block_keys_buf: None,
            block_count: 0,
            step: step.max(1),
            tail: None,
            total_len: 0,
        }
    }

    /// Number of complete compressed blocks currently cached.
    pub fn num_blocks(&self) -> i32 {
        self.block_count
    }

    /// Append `new_blocks` of shape `[B, num_new_blocks, head_dim]` to the step-allocated
    /// buffer and return the active slice `[B, total_blocks, head_dim]`.
    pub fn append_blocks(&mut self, new_blocks: &Array) -> Result<Array, Exception> {
        let shape = new_blocks.shape();
        let b = shape[0];
        let num_new = shape[1];
        let d = shape[2];

        if num_new == 0 {
            return self.active_blocks().ok_or_else(|| {
                Exception::custom("QsaIndexerCache has no blocks yet")
            });
        }

        let prev = self.block_count;
        let needs_grow = match &self.block_keys_buf {
            None => true,
            Some(buf) => prev + num_new > buf.shape()[1],
        };

        if needs_grow {
            let n_steps = (self.step + num_new - 1) / self.step;
            let grow_size = n_steps * self.step;
            let new_chunk = zeros_dtype(&[b, grow_size, d], new_blocks.dtype())?;
            match self.block_keys_buf.take() {
                Some(old) => {
                    let old_trimmed = if prev % self.step != 0 {
                        old.index((.., ..prev, ..))
                    } else {
                        old
                    };
                    self.block_keys_buf = Some(concatenate_axis(&[old_trimmed, new_chunk], 1)?);
                }
                None => {
                    self.block_keys_buf = Some(new_chunk);
                }
            }
        }

        self.block_count += num_new;
        let buf = self.block_keys_buf.as_mut().unwrap();
        buf.index_mut((Ellipsis, prev..self.block_count, ..), new_blocks);
        Ok(buf.index((.., ..self.block_count, ..)))
    }

    /// Return all cached complete block keys `[B, block_count, head_dim]`, if any.
    pub fn active_blocks(&self) -> Option<Array> {
        if self.block_count == 0 {
            return None;
        }
        self.block_keys_buf
            .as_ref()
            .map(|buf| buf.index((.., ..self.block_count, ..)))
    }

    pub fn reset(&mut self) {
        self.block_keys_buf = None;
        self.block_count = 0;
        self.tail = None;
        self.total_len = 0;
    }
}

/// Combined KV + Lightning Indexer cache for a Qwen Sparse Attention (QSA) layer.
#[derive(Debug, Clone, Default)]
pub struct QsaCache {
    pub kv: KVCache,
    pub indexer: QsaIndexerCache,
}

impl QsaCache {
    pub fn new() -> Self {
        Self {
            kv: KVCache::new(),
            indexer: QsaIndexerCache::new(),
        }
    }

    pub fn offset(&self) -> i32 {
        self.kv.offset()
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.indexer.reset();
    }
}

// ============================================================================
// Unified Layer & Model Cache
// ============================================================================

/// Per-layer cache for a Qwen4 decoder layer.
#[derive(Debug, Clone)]
pub enum LayerCache {
    Linear(DeltaNetCache),
    Full(QsaCache),
}

impl LayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            LayerCache::Linear(c) => c.step,
            LayerCache::Full(c) => c.offset(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            LayerCache::Linear(c) => c.reset(),
            LayerCache::Full(c) => c.reset(),
        }
    }

    pub fn as_linear_mut(&mut self) -> Option<&mut DeltaNetCache> {
        match self {
            LayerCache::Linear(c) => Some(c),
            LayerCache::Full(_) => None,
        }
    }

    pub fn as_full_mut(&mut self) -> Option<&mut QsaCache> {
        match self {
            LayerCache::Full(c) => Some(c),
            LayerCache::Linear(_) => None,
        }
    }
}

/// Complete hybrid cache across all layers of [`crate::model::Qwen4Model`].
#[derive(Debug, Clone, Default)]
pub struct Qwen4Cache {
    pub layers: Vec<LayerCache>,
}

impl Qwen4Cache {
    /// Allocate an empty cache matching the layer schedule (and PLE markers) of `config`.
    pub fn new(config: &Qwen4TextConfig) -> Self {
        let layer_types = config.effective_layer_types();
        let layers = layer_types
            .iter()
            .enumerate()
            .map(|(idx, lt)| match lt {
                LayerType::LinearAttention => {
                    LayerCache::Linear(DeltaNetCache::new(config.has_ple(idx)))
                }
                LayerType::FullAttention => LayerCache::Full(QsaCache::new()),
            })
            .collect();
        Self { layers }
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Number of tokens processed so far (reads from the first layer cache).
    pub fn offset(&self) -> i32 {
        self.layers.first().map(|c| c.offset()).unwrap_or(0)
    }

    /// Reset all layer caches back to position 0.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }
}
