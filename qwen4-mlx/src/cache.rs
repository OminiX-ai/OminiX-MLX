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
use mlx_rs_core::cache::KeyValueCache;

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
    /// Native `qwen4-ple-mtp` recurrent + speculative rollback state used by [`crate::WiredPleHook`].
    pub ple_state: Option<qwen4_ple_mtp::PleCache>,
}

impl PleLayerCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.conv_state = None;
        self.ngram_context = None;
        if let Some(st) = &mut self.ple_state {
            st.reset();
        }
    }
}

// ============================================================================
// Gated DeltaNet Recurrent Cache
// ============================================================================

/// Snapshot captured during a speculative verify window so [`DeltaNetCache`] can roll back
/// cleanly to any accepted draft count `accepted in 0..window` (retaining `accepted + 1` tokens).
#[derive(Debug, Clone)]
pub struct DeltaNetSpeculativeSnapshot {
    /// Concatenated `[prev_conv_state, new_qkv_cf]` (`[B, conv_dim, state_len + window]`),
    /// populated by the fallback path (unused when `lazy_conv` is `Some`).
    pub conv_combined: Array,
    /// Deferred conv rollback inputs `(prev_conv_state [B, C, state_len], qkv_src [B, L, stride], conv_dim)`
    /// avoiding 30x upfront slice+transpose+concat on every verify round (and 0 ops when all drafts accept!).
    pub lazy_conv: Option<(Array, Array, i32)>,
    pub conv_state_len: i32,
    /// Per-step recurrent state `[B, num_v_heads, K, V]` after each token `0..window`.
    pub step_states: Vec<Array>,
    /// `DeltaNetCache::step` immediately before the verify window.
    pub prev_step: i32,
}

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
    /// Optional snapshot captured during MTP speculative verification.
    pub speculative_snapshot: Option<DeltaNetSpeculativeSnapshot>,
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
            speculative_snapshot: None,
        }
    }

    pub fn reset(&mut self) {
        self.state = None;
        self.conv_state = None;
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        self.step = 0;
        self.speculative_snapshot = None;
    }

    /// Ensure a [`PleLayerCache`] exists and return a mutable reference to it.
    pub fn ple_mut(&mut self) -> &mut PleLayerCache {
        self.ple.get_or_insert_with(PleLayerCache::new)
    }

    /// Roll back DeltaNet recurrent & conv state after accepting `accepted` draft tokens
    /// out of a verify window of length `window` (retaining `accepted + 1` tokens).
    pub fn rollback(&mut self, accepted: usize) -> Result<(), Exception> {
        let snap = self.speculative_snapshot.take().ok_or_else(|| {
            Exception::custom("DeltaNetCache::rollback called without active speculative snapshot")
        })?;
        if accepted >= snap.step_states.len() {
            return Err(Exception::custom(format!(
                "DeltaNetCache::rollback accepted ({accepted}) >= verify window ({})",
                snap.step_states.len()
            )));
        }
        let retained = (accepted + 1) as i32;
        let window = snap.step_states.len() as i32;
        if retained < window {
            self.state = Some(snap.step_states[accepted].clone());
            if let Some((prev_conv, qkv_src, conv_dim)) = snap.lazy_conv {
                let qkv_ret = qkv_src
                    .index((.., ..retained, ..conv_dim))
                    .transpose_axes(&[0, 2, 1])?;
                let combined = concatenate_axis(&[&prev_conv, &qkv_ret], -1)?;
                self.conv_state = Some(combined.index((.., .., retained..(retained + snap.conv_state_len))));
            } else {
                self.conv_state = Some(
                    snap.conv_combined
                        .index((.., .., retained..(retained + snap.conv_state_len))),
                );
            }
        }
        // When retained == window (all drafts accepted), `self.state` and `self.conv_state`
        // already hold the exact post-window state (zero extra ops!).
        self.step = snap.prev_step + retained;
        Ok(())
    }
}

// ============================================================================
// QSA Lightning Indexer Cache + Full QSA Layer Cache
// ============================================================================

/// Snapshot captured during a speculative verify window so [`QsaIndexerCache`] can roll back
/// cleanly even across `compress_ratio = 4` block boundaries.
#[derive(Debug, Clone)]
pub struct QsaIndexerSpeculativeSnapshot {
    pub prev_block_count: i32,
    pub prev_tail: Option<Array>,
    pub prev_total_len: i32,
    /// Raw pre-norm, pre-RoPE indexer keys `[B, window, indexer_head_dim]` from the verify window.
    pub raw_k_window: Array,
}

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
    /// Optional snapshot captured during MTP speculative verification.
    pub speculative_snapshot: Option<QsaIndexerSpeculativeSnapshot>,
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
            speculative_snapshot: None,
        }
    }

    /// Truncate cached block count to `new_count` (used by speculative rollback).
    pub(crate) fn restore_pre_verify(
        &mut self,
        prev_block_count: i32,
        prev_tail: Option<Array>,
        prev_total_len: i32,
    ) {
        self.block_count = prev_block_count.min(self.block_count);
        self.tail = prev_tail;
        self.total_len = prev_total_len;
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
        self.speculative_snapshot = None;
    }
}

/// Step-allocated, trimmable KV cache for QSA full-attention layers.
#[derive(Debug, Clone)]
pub struct QsaKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
    step: i32,
}

impl Default for QsaKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl QsaKvCache {
    pub fn new() -> Self {
        Self::with_step(256)
    }

    pub fn with_step(step: i32) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            step: step.max(1),
        }
    }

    /// Trim `n` trailing tokens from the KV cache (for speculative rollback).
    pub fn trim(&mut self, n: i32) -> i32 {
        let trimmed = n.max(0).min(self.offset);
        self.offset -= trimmed;
        trimmed
    }

    /// Roll back cache length to `target_offset`.
    pub fn rollback_to(&mut self, target_offset: i32) {
        if target_offset < self.offset {
            self.offset = target_offset.max(0);
        }
    }
}

impl KeyValueCache for QsaKvCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn max_size(&self) -> Option<i32> {
        None
    }

    fn reset(&mut self) {
        self.offset = 0;
    }

    fn update_and_fetch(&mut self, keys: Array, values: Array) -> Result<(Array, Array), Exception> {
        let prev = self.offset;
        let keys_shape = keys.shape();
        let values_shape = values.shape();
        let num_new = keys_shape[2];

        let needs_grow = match &self.keys {
            None => true,
            Some(k) => (prev + num_new) > k.shape()[2],
        };

        if needs_grow {
            let b = keys_shape[0];
            let n_kv_heads = keys_shape[1];
            let k_head_dim = keys_shape[3];
            let v_head_dim = values_shape[3];

            let n_steps = (self.step + num_new - 1) / self.step;
            let new_size = n_steps * self.step;

            let new_k = zeros_dtype(&[b, n_kv_heads, new_size, k_head_dim], keys.dtype())?;
            let new_v = zeros_dtype(&[b, n_kv_heads, new_size, v_head_dim], values.dtype())?;

            match (self.keys.take(), self.values.take()) {
                (Some(old_k), Some(old_v)) => {
                    let old_k_valid = old_k.index((Ellipsis, ..prev, ..));
                    let old_v_valid = old_v.index((Ellipsis, ..prev, ..));
                    self.keys = Some(concatenate_axis(&[old_k_valid, new_k], 2)?);
                    self.values = Some(concatenate_axis(&[old_v_valid, new_v], 2)?);
                }
                _ => {
                    self.keys = Some(new_k);
                    self.values = Some(new_v);
                }
            }
        }

        self.offset += num_new;

        let k = self.keys.as_mut().unwrap();
        let v = self.values.as_mut().unwrap();
        k.index_mut((Ellipsis, prev..self.offset, ..), &keys);
        v.index_mut((Ellipsis, prev..self.offset, ..), &values);

        Ok((
            k.index((Ellipsis, ..self.offset, ..)),
            v.index((Ellipsis, ..self.offset, ..)),
        ))
    }
}

/// Combined KV + Lightning Indexer cache for a Qwen Sparse Attention (QSA) layer.
#[derive(Debug, Clone, Default)]
pub struct QsaCache {
    pub kv: QsaKvCache,
    pub indexer: QsaIndexerCache,
}

impl QsaCache {
    pub fn new() -> Self {
        Self {
            kv: QsaKvCache::new(),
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
    /// Per-sequence 3D M-RoPE position delta (`max_pos + 1 - seq_len`) saved after a
    /// multimodal prefill so subsequent 1D decode steps stay position-aligned.
    pub mrope_position_delta: i32,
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
        Self {
            layers,
            mrope_position_delta: 0,
        }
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
        self.mrope_position_delta = 0;
    }

    /// Materialize all live cache state tensors and drop speculative rollback snapshots so this
    /// cache can be safely stored in a multi-turn prefix cache without retaining lazy graphs.
    pub fn materialize_for_snapshot(&mut self) -> Result<(), Exception> {
        let mut to_eval: Vec<&Array> = Vec::new();
        for layer in &mut self.layers {
            match layer {
                LayerCache::Linear(dn) => {
                    dn.speculative_snapshot = None;
                    if let Some(ref s) = dn.state {
                        to_eval.push(s);
                    }
                    if let Some(ref c) = dn.conv_state {
                        to_eval.push(c);
                    }
                    if let Some(ref mut ple) = dn.ple {
                        if let Some(ref c) = ple.conv_state {
                            to_eval.push(c);
                        }
                        if let Some(ref mut st) = ple.ple_state {
                            st.speculative_snapshot = None;
                            if let Some(ref c) = st.conv_state {
                                to_eval.push(c);
                            }
                        }
                    }
                }
                LayerCache::Full(qsa) => {
                    qsa.indexer.speculative_snapshot = None;
                    if let Some(ref k) = qsa.kv.keys {
                        to_eval.push(k);
                    }
                    if let Some(ref v) = qsa.kv.values {
                        to_eval.push(v);
                    }
                    if let Some(ref b) = qsa.indexer.block_keys_buf {
                        to_eval.push(b);
                    }
                    if let Some(ref t) = qsa.indexer.tail {
                        to_eval.push(t);
                    }
                }
            }
        }
        if !to_eval.is_empty() {
            mlx_rs::transforms::eval(to_eval)?;
        }
        Ok(())
    }
}
