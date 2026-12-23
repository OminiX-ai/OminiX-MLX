//! Per-Layer N-gram Embedding (PLE) for Qwen4-35B-A3B.
//!
//! Matches `language_model.model.layers.1.ple.*` (MLX oQ4e checkpoints) and
//! `model.language_model.layers.1.ple.*` (HuggingFace BF16 checkpoints):
//!
//! - `ngram_size = 3` (bigrams + trigrams, `context_len = 2`)
//! - `heads_per_ngram = 8` (`ngram_heads = 16`, `head_dim = ple_embed_dim / 16 = 128`)
//! - `ngram_vocab_size_base = 10_000_000` (prime vocab sizes per head)
//! - `make_ngram_vocab_size_divisible_by = 512`, `split_ngram_parts = 128`
//! - SplitMix64 `layer_multipliers`, EOS-boundary-aware right shifts
//! - `key_proj`, `value_proj`, grouped zero-centered `norm_key` / `norm_query` / `norm_conv`
//! - Signed-sqrt sigmoid gating into all `hc_count` residual streams
//! - Dilated depthwise causal `conv1d` (`kernel_size = 4`, `dilation = ngram_size = 3`) + SiLU
//! - **Dual storage backends**:
//!   1. `InRamShardedEmbedding`: dense or affine-quantized shards resident in memory
//!   2. `SsdShardedEmbedding`: zero-load `memmap2` SSD on-demand row lookup directly from
//!      sharded `.safetensors` files (supports dense `BF16`/`F16`/`F32`/`F8_E4M3` and
//!      affine-quantized `U32`+`scales`+`biases`, dequantizing only gathered rows).
//! - Speculative verification rollback via [`PleCache::rollback`].

use std::collections::HashMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use half::{bf16, f16};
use mlx_rs::{
    module::{Module, Param},
    nn,
    ops::{concatenate_axis, dequantize, maximum, sigmoid, sign, sqrt},
    ops::indexing::{take_axis, IndexOp, NewAxis},
    quantization::MaybeQuantized,
    transforms::eval,
    Array, Dtype,
};

use crate::config::{QuantConfig, QuantSpec, Qwen4TextConfig};
use crate::error::{Error, Result};
use crate::norm::Qwen4RmsNorm;
use crate::weights::{
    get_weight, infer_affine_quant_spec, load_maybe_quantized_linear, load_weight_map,
    parse_safetensors_entries, SafetensorEntry,
};

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 multipliers & prime vocabulary sizing
// ---------------------------------------------------------------------------

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// SplitMix64 mixing function matching Qwen4's `_splitmix64`.
#[inline]
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministically derive per-layer odd hash multipliers matching Qwen4's
/// `_build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed)`.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));

    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            let m = 2u64
                .wrapping_mul(splitmix64(value) % half_bound)
                .wrapping_add(1);
            m as i64
        })
        .collect()
}

/// Exact primality test matching Qwen4's `_is_prime`.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64;
    let mut divisor = 3u64;
    while divisor <= limit {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Return the `count`-th prime strictly greater than `start` (1-indexed `count`),
/// matching Qwen4's `_find_nth_prime_after`.
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Partition `num_embeddings` rows as evenly as possible across `num_shards` shards
/// (first `remainder` shards receive `base + 1`, remaining receive `base`).
pub fn even_shard_sizes(num_embeddings: usize, num_shards: usize) -> Result<Vec<usize>> {
    if num_shards == 0 || num_shards > num_embeddings {
        return Err(Error::Ple(format!(
            "num_shards ({num_shards}) must be in [1, num_embeddings ({num_embeddings})]"
        )));
    }
    let base = num_embeddings / num_shards;
    let remainder = num_embeddings % num_shards;
    Ok((0..num_shards)
        .map(|i| base + usize::from(i < remainder))
        .collect())
}

/// Shift `token_history` (`[batch, seq_len]`) right by `shift` positions without crossing
/// `eos_token_id` boundaries; out-of-segment positions are filled with `eos_token_id`.
///
/// Matches `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` exactly.
pub fn shift_right_ignore_eos(
    token_history: &[i64],
    batch: usize,
    seq_len: usize,
    shift: usize,
    eos_token_id: i64,
) -> Vec<i64> {
    if shift == 0 {
        return token_history.to_vec();
    }
    let mut out = vec![eos_token_id; batch * seq_len];
    for b in 0..batch {
        let row = &token_history[b * seq_len..(b + 1) * seq_len];
        let out_row = &mut out[b * seq_len..(b + 1) * seq_len];
        let mut prev_eos: i64 = -1;
        for t in 0..seq_len {
            let segment_start = (prev_eos + 1) as usize;
            let pos_in_seg = t - segment_start;
            if pos_in_seg >= shift && t >= shift {
                out_row[t] = row[t - shift];
            } else {
                out_row[t] = eos_token_id;
            }
            if row[t] == eos_token_id {
                prev_eos = t as i64;
            }
        }
    }
    out
}

/// Compute hashed flat n-gram table row indices for the trailing `output_len` positions of
/// `token_history` (`[batch, hist_len]`).
///
/// Output layout: `[batch, output_len, ngram_heads]` flattened row-major.
#[allow(clippy::too_many_arguments)]
pub fn compute_ngram_indices(
    token_history: &[i64],
    batch: usize,
    hist_len: usize,
    output_len: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: i64,
    layer_multipliers: &[i64],
    head_vocab_sizes: &[i64],
    head_offsets: &[i64],
) -> Vec<i64> {
    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let shifted: Vec<Vec<i64>> = (0..ngram_size)
        .map(|s| shift_right_ignore_eos(token_history, batch, hist_len, s, eos_token_id))
        .collect();

    let start_t = hist_len - output_len;
    let mut out = vec![0i64; batch * output_len * ngram_heads];

    for b in 0..batch {
        for out_t in 0..output_len {
            let t = start_t + out_t;
            let cell = b * hist_len + t;
            let dst_base = (b * output_len + out_t) * ngram_heads;

            for ngram in 2..=ngram_size {
                let start_h = (ngram - 2) * heads_per_ngram;
                let end_h = start_h + heads_per_ngram;
                let mut mixed = shifted[0][cell].wrapping_mul(layer_multipliers[0]);
                for pos in 1..ngram {
                    mixed ^= shifted[pos][cell].wrapping_mul(layer_multipliers[pos]);
                }
                for h in start_h..end_h {
                    let row = mixed.rem_euclid(head_vocab_sizes[h]) + head_offsets[h];
                    out[dst_base + h] = row;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// PLE Configuration & Cache (with Speculative Rollback)
// ---------------------------------------------------------------------------

/// Configuration for a single Qwen4 PLE layer (e.g., `layers.1.ple`).
#[derive(Debug, Clone)]
pub struct PleConfig {
    pub layer_idx: usize,
    pub ple_layer_index: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub unigram_vocab_size: usize,
    pub eos_token_id: i64,
    pub seed: u64,
    pub rms_norm_eps: f32,
}

impl PleConfig {
    /// Extract a `PleConfig` for 0-based `layer_idx` from `Qwen4TextConfig`.
    pub fn from_text_config(cfg: &Qwen4TextConfig, layer_idx: usize) -> Result<Self> {
        let ple_layer_index = cfg.ple_layer_index_for(layer_idx).ok_or_else(|| {
            Error::Config(format!(
                "layer_idx {layer_idx} (1-indexed {}) is not in ple_layer_ids {:?}",
                layer_idx + 1,
                cfg.ple_layer_ids
            ))
        })?;
        let ple = Self {
            layer_idx,
            ple_layer_index,
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            ple_embed_dim: cfg.effective_ple_embed_dim(),
            conv_kernel_size: cfg.ple_conv_kernel_size,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            ngram_vocab_size_base: cfg.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: cfg.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: cfg.split_ngram_parts,
            unigram_vocab_size: cfg.vocab_size,
            eos_token_id: cfg.primary_eos_token_id(),
            seed: cfg.seed,
            rms_norm_eps: cfg.rms_norm_eps,
        };
        ple.validate()?;
        Ok(ple)
    }

    /// Validate PLE invariants.
    pub fn validate(&self) -> Result<()> {
        if self.ngram_size < 2 {
            return Err(Error::Config(format!(
                "ngram_size must be >= 2, got {}",
                self.ngram_size
            )));
        }
        if self.heads_per_ngram == 0 {
            return Err(Error::Config("heads_per_ngram must be > 0".into()));
        }
        let heads = self.ngram_heads();
        if self.ple_embed_dim == 0 || self.ple_embed_dim % heads != 0 {
            return Err(Error::Config(format!(
                "ple_embed_dim ({}) must be divisible by ngram_heads ({heads})",
                self.ple_embed_dim
            )));
        }
        if self.conv_kernel_size == 0 {
            return Err(Error::Config("conv_kernel_size must be > 0".into()));
        }
        if self.hc_count == 0 || self.hidden_size == 0 {
            return Err(Error::Config("hc_count and hidden_size must be > 0".into()));
        }
        if self.make_ngram_vocab_size_divisible_by == 0 {
            return Err(Error::Config(
                "make_ngram_vocab_size_divisible_by must be > 0".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    #[inline]
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    #[inline]
    pub fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn conv_dilation(&self) -> usize {
        self.ngram_size
    }

    #[inline]
    pub fn short_conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.conv_dilation()
    }

    /// Compute `(head_vocab_sizes, head_offsets, total_vocab_size, padded_vocab_size, shard_sizes)`.
    pub fn table_layout(&self) -> Result<(Vec<i64>, Vec<i64>, usize, usize, Vec<usize>)> {
        let heads = self.ngram_heads();
        let mut head_vocab_sizes = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        let mut total_vocab_size = 0usize;
        for head_idx in 0..heads {
            let global_head_idx = self.ple_layer_index * heads + head_idx;
            let size = find_nth_prime_after(
                self.ngram_vocab_size_base.saturating_sub(1) as u64,
                global_head_idx + 1,
            ) as usize;
            head_vocab_sizes.push(size as i64);
            head_offsets.push(total_vocab_size as i64);
            total_vocab_size += size;
        }
        let div = self.make_ngram_vocab_size_divisible_by;
        let padded_vocab_size = total_vocab_size.div_ceil(div) * div;
        let shard_sizes = even_shard_sizes(padded_vocab_size, self.split_ngram_parts)?;
        Ok((
            head_vocab_sizes,
            head_offsets,
            total_vocab_size,
            padded_vocab_size,
            shard_sizes,
        ))
    }
}

/// Snapshot captured during a speculative verify window so `PleCache` can be
/// rolled back cleanly to any accepted prefix count `accepted in 0..window`.
#[derive(Debug, Clone)]
pub struct PleSpeculativeSnapshot {
    /// Previous n-gram token history before the verify window (`[B, context_len]`).
    pub history: Vec<i64>,
    /// Verify window token IDs (`[B, window]`).
    pub input_ids: Vec<i64>,
    pub batch: usize,
    pub context_len: usize,
    pub window: usize,
    /// Previous dilated conv state before the verify window (`[B, state_len, C]`).
    pub conv_state: Array,
    /// Normalized gated values fed to conv1d during the verify window (`[B, window, C]`).
    pub conv_inputs: Array,
}

/// Per-layer recurrent cache for PLE (`token_history` + dilated `conv_state`).
#[derive(Debug, Clone, Default)]
pub struct PleCache {
    /// Trailing `context_len` token IDs per batch row (`[B * context_len]`).
    pub token_history: Option<Vec<i64>>,
    pub batch_size: usize,
    /// Trailing `(conv_kernel_size - 1) * conv_dilation` normalized gated frames (`[B, state_len, C]`).
    pub conv_state: Option<Array>,
    /// Optional snapshot captured on `forward(..., target_verify = true)`.
    pub speculative_snapshot: Option<PleSpeculativeSnapshot>,
}

impl PleCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.token_history = None;
        self.batch_size = 0;
        self.conv_state = None;
        self.speculative_snapshot = None;
    }

    /// Restore `token_history` and `conv_state` after accepting `accepted` draft tokens
    /// out of a verify window of length `window = num_drafts + 1` (retaining `accepted + 1` tokens).
    ///
    /// Matches `LanguageModel._restore_ple_state` in oMLX.
    pub fn rollback(&mut self, accepted: usize) -> Result<()> {
        let Some(snap) = self.speculative_snapshot.take() else {
            return Err(Error::Ple(
                "PleCache::rollback called without an active speculative snapshot".into(),
            ));
        };
        if accepted >= snap.window {
            return Err(Error::Ple(format!(
                "accepted ({accepted}) must be < verify window ({})",
                snap.window
            )));
        }
        let retained = accepted + 1;

        // Restore n-gram token history: take slice [retained .. retained + context_len]
        // from concat(snap.history, snap.input_ids).
        let mut restored_history = Vec::with_capacity(snap.batch * snap.context_len);
        for b in 0..snap.batch {
            let mut full = Vec::with_capacity(snap.context_len + snap.window);
            full.extend_from_slice(&snap.history[b * snap.context_len..(b + 1) * snap.context_len]);
            full.extend_from_slice(&snap.input_ids[b * snap.window..(b + 1) * snap.window]);
            restored_history.extend_from_slice(&full[retained..retained + snap.context_len]);
        }
        self.token_history = Some(restored_history);
        self.batch_size = snap.batch;

        // Restore dilated conv state: slice [retained .. retained + state_len]
        // from concat(snap.conv_state, snap.conv_inputs, axis=1).
        let state_len = snap.conv_state.shape()[1] as usize;
        if state_len > 0 {
            let combined = concatenate_axis(&[&snap.conv_state, &snap.conv_inputs], 1)?;
            let start = retained as i32;
            let end = (retained + state_len) as i32;
            self.conv_state = Some(combined.index((.., start..end, ..)));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Sharded Embedding Backends: In-RAM & SSD On-Demand (memmap2)
// ---------------------------------------------------------------------------

/// One shard held in RAM (either dense float or affine-quantized `U32` + `scales` + `biases`).
#[derive(Debug, Clone)]
pub enum InRamShard {
    Dense {
        weight: Array, // [shard_rows, head_dim]
    },
    AffineQuantized {
        weight: Array, // [shard_rows, packed_cols] U32
        scales: Array, // [shard_rows, num_groups]
        biases: Array, // [shard_rows, num_groups]
        bits: i32,
        group_size: i32,
    },
}

impl InRamShard {
    pub fn num_rows(&self) -> usize {
        match self {
            InRamShard::Dense { weight } | InRamShard::AffineQuantized { weight, .. } => {
                weight.shape()[0] as usize
            }
        }
    }

    /// Gather `local_rows` (`[M]` int32) from this shard and dequantize if affine-quantized.
    pub fn gather(&self, local_rows: &Array) -> Result<Array> {
        match self {
            InRamShard::Dense { weight } => {
                let vals = take_axis(weight, local_rows, 0)?;
                Ok(vals)
            }
            InRamShard::AffineQuantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => {
                let w = take_axis(weight, local_rows, 0)?;
                let s = take_axis(scales, local_rows, 0)?;
                let b = take_axis(biases, local_rows, 0)?;
                let dq = dequantize(&w, &s, &b, *group_size, *bits, Some("affine"))?;
                Ok(dq)
            }
        }
    }
}

/// In-RAM sharded n-gram embedding table.
///
/// Groups requested row indices by shard on the host so a decode step only touches
/// the shards hit by the 16 n-gram head rows (never all 128 shards).
#[derive(Debug, Clone)]
pub struct InRamShardedEmbedding {
    pub shards: Vec<InRamShard>,
    pub shard_offsets: Vec<usize>,
    pub head_dim: usize,
    pub weight_scale: Option<Array>,
}

impl InRamShardedEmbedding {
    pub fn new(
        shards: Vec<InRamShard>,
        head_dim: usize,
        weight_scale: Option<Array>,
    ) -> Result<Self> {
        if shards.is_empty() {
            return Err(Error::Ple("InRamShardedEmbedding requires >= 1 shard".into()));
        }
        let mut shard_offsets = Vec::with_capacity(shards.len() + 1);
        shard_offsets.push(0);
        for s in &shards {
            shard_offsets.push(shard_offsets.last().unwrap() + s.num_rows());
        }
        Ok(Self {
            shards,
            shard_offsets,
            head_dim,
            weight_scale,
        })
    }

    pub fn total_rows(&self) -> usize {
        *self.shard_offsets.last().unwrap()
    }

    /// Gather rows at flat `indices` (`[N]`) and return `[N, head_dim]`.
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<Array> {
        let total = self.total_rows() as i64;
        if indices.is_empty() {
            let dtype = self
                .weight_scale
                .as_ref()
                .map(|w| w.dtype())
                .unwrap_or(Dtype::Float32);
            return Ok(mlx_rs::ops::zeros_dtype(&[0, self.head_dim as i32], dtype)?);
        }

        // Group requested positions by shard index.
        let mut by_shard: HashMap<usize, (Vec<usize>, Vec<i32>)> = HashMap::new();
        for (pos, &row) in indices.iter().enumerate() {
            if row < 0 || row >= total {
                return Err(Error::Ple(format!(
                    "n-gram row index {row} out of range [0, {total})"
                )));
            }
            let shard_idx = find_shard(&self.shard_offsets, row as usize);
            let local_row = (row as usize - self.shard_offsets[shard_idx]) as i32;
            let entry = by_shard.entry(shard_idx).or_default();
            entry.0.push(pos);
            entry.1.push(local_row);
        }

        let mut shard_ids: Vec<usize> = by_shard.keys().copied().collect();
        shard_ids.sort_unstable();

        let mut gathered_parts = Vec::with_capacity(shard_ids.len());
        let mut inverse_pos = vec![0i32; indices.len()];
        let mut running = 0i32;

        for sid in shard_ids {
            let (positions, local_rows) = &by_shard[&sid];
            let idx_arr = Array::from_slice(local_rows, &[local_rows.len() as i32]);
            let part = self.shards[sid].gather(&idx_arr)?;
            for &orig_pos in positions {
                inverse_pos[orig_pos] = running;
                running += 1;
            }
            gathered_parts.push(part);
        }

        let merged = if gathered_parts.len() == 1 {
            gathered_parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = gathered_parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };

        let inv_arr = Array::from_slice(&inverse_pos, &[inverse_pos.len() as i32]);
        let ordered = take_axis(&merged, &inv_arr, 0)?;

        apply_optional_weight_scale(ordered, self.weight_scale.as_ref())
    }

    /// Optionally fuse homogeneous affine-quantized shards into a single shard in RAM.
    pub fn fuse_quantized_shards(&mut self) -> Result<bool> {
        if self.shards.len() <= 1 {
            return Ok(false);
        }
        let (bits, group_size, w_dt, s_dt, b_dt) = match &self.shards[0] {
            InRamShard::AffineQuantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => (*bits, *group_size, weight.dtype(), scales.dtype(), biases.dtype()),
            InRamShard::Dense { .. } => return Ok(false),
        };
        let mut ws = Vec::with_capacity(self.shards.len());
        let mut ss = Vec::with_capacity(self.shards.len());
        let mut bs = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            match shard {
                InRamShard::AffineQuantized {
                    weight,
                    scales,
                    biases,
                    bits: b,
                    group_size: g,
                } if *b == bits
                    && *g == group_size
                    && weight.dtype() == w_dt
                    && scales.dtype() == s_dt
                    && biases.dtype() == b_dt =>
                {
                    ws.push(weight);
                    ss.push(scales);
                    bs.push(biases);
                }
                _ => return Ok(false),
            }
        }
        let fused_w = concatenate_axis(&ws, 0)?;
        let fused_s = concatenate_axis(&ss, 0)?;
        let fused_b = concatenate_axis(&bs, 0)?;
        eval([&fused_w, &fused_s, &fused_b])?;

        let total = fused_w.shape()[0] as usize;
        self.shards = vec![InRamShard::AffineQuantized {
            weight: fused_w,
            scales: fused_s,
            biases: fused_b,
            bits,
            group_size,
        }];
        self.shard_offsets = vec![0, total];
        Ok(true)
    }
}

/// Supported safetensors scalar dtypes for SSD row reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SsdDtype {
    F32,
    F16,
    Bf16,
    U32,
    F8E4M3,
}

impl SsdDtype {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "U32" => Ok(Self::U32),
            "F8_E4M3" => Ok(Self::F8E4M3),
            other => Err(Error::Ple(format!(
                "SSD-backed PLE does not support safetensors dtype {other:?}"
            ))),
        }
    }

    fn item_size(self) -> usize {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::F8E4M3 => 1,
        }
    }
}

/// Safe RAII read-only memory mapping over `libc::mmap` / `libc::munmap` (Unix)
/// so SSD-backed PLE needs zero external mmap crate dependencies.
struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: Read-only mapping of an immutable checkpoint file; never mutated.
unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    #[cfg(unix)]
    fn map_file(file: &File) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::dangling().as_ptr(),
                len: 0,
            });
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::Io(std::io::Error::last_os_error()));
        }
        unsafe {
            let _ = libc::madvise(ptr, len, libc::MADV_RANDOM);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Memory-mapped + raw-fd handle to a single `.safetensors` shard file.
struct SafetensorFileMmap {
    _path: PathBuf,
    _file: File,
    #[cfg(unix)]
    raw_fd: libc::c_int,
    mmap: ReadOnlyMmap,
    data_start: usize,
    entries: HashMap<String, SafetensorEntry>,
}

impl SafetensorFileMmap {
    fn open(path: &Path) -> Result<Self> {
        let (data_start, entries) = parse_safetensors_entries(path)?;
        let file = File::open(path)?;
        #[cfg(unix)]
        let raw_fd = file.as_raw_fd();
        let mmap = ReadOnlyMmap::map_file(&file)?;

        Ok(Self {
            _path: path.to_path_buf(),
            _file: file,
            #[cfg(unix)]
            raw_fd,
            mmap,
            data_start,
            entries,
        })
    }

    fn entry(&self, key: &str) -> Result<&SafetensorEntry> {
        self.entries
            .get(key)
            .ok_or_else(|| Error::WeightNotFound(key.to_string()))
    }

    /// Issue `MADV_WILLNEED` for pages covering `local_rows` so the kernel prefetches
    /// missing SSD pages concurrently.
    fn advise_rows(&self, key: &str, local_rows: &[usize]) -> Result<()> {
        let entry = self.entry(key)?;
        if entry.shape.len() != 2 || entry.shape[0] == 0 {
            return Ok(());
        }
        let start = self.data_start + entry.data_offsets[0];
        let row_bytes = (entry.data_offsets[1] - entry.data_offsets[0]) / entry.shape[0];
        if row_bytes == 0 {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            for &r in local_rows {
                let off = start + r * row_bytes;
                let page_off = (off / page_size) * page_size;
                let end = (off + row_bytes).min(self.mmap.len());
                if page_off < end {
                    unsafe {
                        let _ = libc::madvise(
                            self.mmap.as_ptr().add(page_off) as *mut libc::c_void,
                            end - page_off,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (start, row_bytes, local_rows);
        Ok(())
    }

    /// Copy an entire small tensor (any rank, e.g. 1D `[1]` `weight_scale`) directly from mmap.
    fn copy_tensor_array(&self, key: &str) -> Result<Array> {
        let entry = self.entry(key)?;
        let dtype = SsdDtype::parse(&entry.dtype)?;
        let num_elems: usize = entry.shape.iter().copied().product();
        let expected_bytes = num_elems * dtype.item_size();
        let actual_bytes = entry.data_offsets[1] - entry.data_offsets[0];
        if actual_bytes != expected_bytes {
            return Err(Error::Ple(format!(
                "PLE tensor {key} byte size mismatch: expected {expected_bytes}, got {actual_bytes}"
            )));
        }
        let start = self.data_start + entry.data_offsets[0];
        let end = self.data_start + entry.data_offsets[1];
        let bytes = &self.mmap.as_slice()[start..end];
        let shape: Vec<i32> = entry.shape.iter().map(|&d| d as i32).collect();
        bytes_to_mlx_array_with_shape(bytes, dtype, &shape)
    }

    /// Copy only the bytes for `local_rows` out of the mmap into a contiguous buffer.
    fn copy_rows(&self, key: &str, local_rows: &[usize]) -> Result<(Vec<u8>, SsdDtype, usize)> {
        let entry = self.entry(key)?;
        if entry.shape.len() != 2 {
            return Err(Error::Ple(format!(
                "PLE tensor {key} must be rank 2, got shape {:?}",
                entry.shape
            )));
        }
        let dtype = SsdDtype::parse(&entry.dtype)?;
        let rows_total = entry.shape[0];
        let cols = entry.shape[1];
        let row_bytes = cols * dtype.item_size();
        let expected_bytes = rows_total * row_bytes;
        let actual_bytes = entry.data_offsets[1] - entry.data_offsets[0];
        if actual_bytes != expected_bytes {
            return Err(Error::Ple(format!(
                "PLE tensor {key} byte size mismatch: expected {expected_bytes}, got {actual_bytes}"
            )));
        }
        let base = self.data_start + entry.data_offsets[0];
        let mut buf = vec![0u8; local_rows.len() * row_bytes];
        for (i, &r) in local_rows.iter().enumerate() {
            if r >= rows_total {
                return Err(Error::Ple(format!(
                    "row {r} out of bounds for {key} ({rows_total} rows)"
                )));
            }
            let src_start = base + r * row_bytes;
            let src_end = src_start + row_bytes;
            buf[i * row_bytes..(i + 1) * row_bytes]
                .copy_from_slice(&self.mmap.as_slice()[src_start..src_end]);
        }
        Ok((buf, dtype, cols))
    }
}

/// Convert raw little-endian bytes copied from a safetensors mmap into an `mlx_rs::Array`.
fn bytes_to_mlx_array(bytes: &[u8], dtype: SsdDtype, rows: usize, cols: usize) -> Result<Array> {
    bytes_to_mlx_array_with_shape(bytes, dtype, &[rows as i32, cols as i32])
}

/// Convert raw little-endian bytes copied from a safetensors mmap into an `mlx_rs::Array`
/// of arbitrary `shape`.
fn bytes_to_mlx_array_with_shape(
    bytes: &[u8],
    dtype: SsdDtype,
    shape: &[i32],
) -> Result<Array> {
    match dtype {
        SsdDtype::F32 => {
            let vals: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(Array::from_slice(&vals, shape))
        }
        SsdDtype::F16 => {
            let vals: Vec<f16> = bytes
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(Array::from_slice(&vals, shape))
        }
        SsdDtype::Bf16 => {
            let vals: Vec<bf16> = bytes
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(Array::from_slice(&vals, shape))
        }
        SsdDtype::U32 => {
            let vals: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(Array::from_slice(&vals, shape))
        }
        SsdDtype::F8E4M3 => {
            // Decode IEEE E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, 0x7f/0xff = NaN) to bf16.
            let vals: Vec<bf16> = bytes
                .iter()
                .map(|&b| bf16::from_f32(decode_f8_e4m3fn(b)))
                .collect();
            Ok(Array::from_slice(&vals, shape))
        }
    }
}

#[inline]
fn decode_f8_e4m3fn(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}

#[derive(Debug, Clone)]
struct SsdShardSpec {
    weight_key: String,
    weight_file: String,
    quant: Option<SsdQuantSpec>,
}

#[derive(Debug, Clone)]
struct SsdQuantSpec {
    scales_key: String,
    scales_file: String,
    biases_key: String,
    biases_file: String,
    spec: QuantSpec,
}

/// Telemetry from the most recent SSD on-demand lookup.
#[derive(Debug, Clone, Default)]
pub struct SsdLookupStats {
    pub last_rows_read: usize,
    pub total_rows_read: usize,
    pub last_touched_shards: Vec<usize>,
}

/// SSD on-demand sharded n-gram embedding table backed by read-only `memmap2`
/// mappings of the `.safetensors` shard files.
///
/// Only the header metadata and file mappings are opened at initialization — the
/// multi-GB n-gram weight tables are NEVER loaded into RAM. On each forward pass,
/// only the exact rows indexed by the current tokens are read and (if affine-quantized)
/// dequantized.
pub struct SsdShardedEmbedding {
    shard_specs: Vec<SsdShardSpec>,
    shard_offsets: Vec<usize>,
    mmaps: HashMap<String, Arc<SafetensorFileMmap>>,
    head_dim: usize,
    weight_scale: Option<Array>,
    pub stats: std::sync::Mutex<SsdLookupStats>,
}

impl std::fmt::Debug for SsdShardedEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SsdShardedEmbedding")
            .field("num_shards", &self.shard_specs.len())
            .field("total_rows", &self.total_rows())
            .field("head_dim", &self.head_dim)
            .field("open_files", &self.mmaps.len())
            .finish()
    }
}

impl SsdShardedEmbedding {
    /// Open sharded PLE n-gram tensors on SSD from `model_dir`.
    ///
    /// Automatically resolves any of the checkpoint key layouts:
    /// - `language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shards.{i}.*`
    /// - `model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{i}.*`
    /// - `model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{i}.*`
    pub fn open(
        model_dir: &Path,
        layer_idx: usize,
        shard_sizes: &[usize],
        head_dim: usize,
    ) -> Result<Self> {
        let weight_map = load_weight_map(model_dir)?;
        let prefixes = candidate_ngram_prefixes(layer_idx);
        let mut mmaps: HashMap<String, Arc<SafetensorFileMmap>> = HashMap::new();

        let mut get_mmap = |fname: &str| -> Result<Arc<SafetensorFileMmap>> {
            if let Some(existing) = mmaps.get(fname) {
                return Ok(Arc::clone(existing));
            }
            let opened = Arc::new(SafetensorFileMmap::open(&model_dir.join(fname))?);
            mmaps.insert(fname.to_string(), Arc::clone(&opened));
            Ok(opened)
        };

        let mut shard_specs = Vec::with_capacity(shard_sizes.len());
        let mut shard_offsets = Vec::with_capacity(shard_sizes.len() + 1);
        shard_offsets.push(0);

        for (shard_idx, &expected_rows) in shard_sizes.iter().enumerate() {
            let base = resolve_shard_base(&weight_map, &prefixes, shard_idx).ok_or_else(|| {
                Error::WeightNotFound(format!(
                    "SSD PLE shard {shard_idx} for layer {layer_idx} not found in weight map"
                ))
            })?;
            let weight_key = format!("{base}.weight");
            let scales_key = format!("{base}.scales");
            let biases_key = format!("{base}.biases");

            let weight_file = weight_map[&weight_key].clone();
            let w_mmap = get_mmap(&weight_file)?;
            let w_entry = w_mmap.entry(&weight_key)?;
            if w_entry.shape.len() != 2 || w_entry.shape[0] != expected_rows {
                return Err(Error::Ple(format!(
                    "unexpected shape for {weight_key}: expected [{expected_rows}, _], got {:?}",
                    w_entry.shape
                )));
            }

            let quant = match (weight_map.get(&scales_key), weight_map.get(&biases_key)) {
                (Some(s_file), Some(b_file)) => {
                    if w_entry.dtype != "U32" {
                        return Err(Error::Ple(format!(
                            "affine quantized shard {weight_key} must have dtype U32, got {}",
                            w_entry.dtype
                        )));
                    }
                    let s_mmap = get_mmap(s_file)?;
                    let b_mmap = get_mmap(b_file)?;
                    let s_entry = s_mmap.entry(&scales_key)?;
                    let b_entry = b_mmap.entry(&biases_key)?;
                    if s_entry.shape != b_entry.shape || s_entry.shape.len() != 2 || s_entry.shape[0] != expected_rows {
                        return Err(Error::Ple(format!(
                            "invalid affine scale/bias shape for {base}: scales={:?}, biases={:?}",
                            s_entry.shape, b_entry.shape
                        )));
                    }
                    let w_shape_i32: Vec<i32> = w_entry.shape.iter().map(|&d| d as i32).collect();
                    let s_shape_i32: Vec<i32> = s_entry.shape.iter().map(|&d| d as i32).collect();
                    let spec = infer_affine_quant_spec(&w_shape_i32, &s_shape_i32, head_dim)?;
                    Some(SsdQuantSpec {
                        scales_key,
                        scales_file: s_file.clone(),
                        biases_key,
                        biases_file: b_file.clone(),
                        spec,
                    })
                }
                (None, None) => {
                    if w_entry.shape[1] != head_dim {
                        return Err(Error::Ple(format!(
                            "unexpected dense width for {weight_key}: expected {head_dim}, got {}",
                            w_entry.shape[1]
                        )));
                    }
                    let _ = SsdDtype::parse(&w_entry.dtype)?;
                    None
                }
                _ => {
                    return Err(Error::Ple(format!(
                        "incomplete affine tensors for {base}: both scales and biases required"
                    )));
                }
            };

            shard_specs.push(SsdShardSpec {
                weight_key,
                weight_file,
                quant,
            });
            shard_offsets.push(shard_offsets.last().unwrap() + expected_rows);
        }

        // Load optional shared weight_scale scalar ([1]) directly from mmap (zero shard load).
        let mut weight_scale = None;
        for p in &prefixes {
            let ws_key = format!("{p}.weight_scale");
            if let Some(fname) = weight_map.get(&ws_key) {
                let ws_mmap = get_mmap(fname)?;
                weight_scale = Some(ws_mmap.copy_tensor_array(&ws_key)?);
                break;
            }
        }

        Ok(Self {
            shard_specs,
            shard_offsets,
            mmaps,
            head_dim,
            weight_scale,
            stats: std::sync::Mutex::new(SsdLookupStats::default()),
        })
    }

    pub fn total_rows(&self) -> usize {
        *self.shard_offsets.last().unwrap()
    }

    pub fn open_shard_files(&self) -> usize {
        self.mmaps.len()
    }

    /// Gather rows at flat `indices` directly from SSD mmap, dequantizing only gathered rows.
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<Array> {
        let total = self.total_rows() as i64;
        if indices.is_empty() {
            let dtype = self
                .weight_scale
                .as_ref()
                .map(|w| w.dtype())
                .unwrap_or(Dtype::Float32);
            return Ok(mlx_rs::ops::zeros_dtype(&[0, self.head_dim as i32], dtype)?);
        }

        let mut by_shard: HashMap<usize, (Vec<usize>, Vec<usize>)> = HashMap::new();
        for (pos, &row) in indices.iter().enumerate() {
            if row < 0 || row >= total {
                return Err(Error::Ple(format!(
                    "SSD n-gram row index {row} out of range [0, {total})"
                )));
            }
            let shard_idx = find_shard(&self.shard_offsets, row as usize);
            let local_row = row as usize - self.shard_offsets[shard_idx];
            let entry = by_shard.entry(shard_idx).or_default();
            entry.0.push(pos);
            entry.1.push(local_row);
        }

        let mut touched: Vec<usize> = by_shard.keys().copied().collect();
        touched.sort_unstable();

        // Fast path: Lock-free parallel `pread` (NVMe QD=8) + CPU affine dequantization
        // directly into one contiguous output buffer (avoids 144 serial blocking madvise syscalls,
        // mmap vm_map contention, and up to 48 GPU dequantize + concat launches!).
        static PROF_PLE: OnceLock<bool> = OnceLock::new();
        let prof = *PROF_PLE.get_or_init(|| std::env::var("QWEN4_PROFILE").as_deref() == Ok("1"));
        let t_ple = if prof { Some(std::time::Instant::now()) } else { None };
        if let Some(ordered) = self.try_lookup_flat_cpu_affine(indices, &touched, &by_shard)? {
            if let Some(t0) = t_ple {
                static CNT: AtomicUsize = AtomicUsize::new(0);
                let n = CNT.fetch_add(1, Ordering::Relaxed);
                if n < 15 || n % 25 == 0 {
                    eprintln!(
                        "[qwen4-prof ple={n}] rows={} shards={} parallel_pread_dequant={:.2}ms",
                        indices.len(),
                        touched.len(),
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
            if let Ok(mut st) = self.stats.lock() {
                st.last_rows_read = indices.len();
                st.total_rows_read += indices.len();
                st.last_touched_shards = touched;
            }
            return apply_optional_weight_scale(ordered, self.weight_scale.as_ref());
        }

        // Fallback Phase 1: Issue MADV_WILLNEED across all touched shards before faulting any row.
        for &sid in &touched {
            let (_, local_rows) = &by_shard[&sid];
            let spec = &self.shard_specs[sid];
            self.mmaps[&spec.weight_file].advise_rows(&spec.weight_key, local_rows)?;
            if let Some(q) = &spec.quant {
                self.mmaps[&q.scales_file].advise_rows(&q.scales_key, local_rows)?;
                self.mmaps[&q.biases_file].advise_rows(&q.biases_key, local_rows)?;
            }
        }

        // Fallback Phase 2: Copy only needed rows per touched shard and dequantize via MLX.
        let mut parts = Vec::with_capacity(touched.len());
        let mut inverse_pos = vec![0i32; indices.len()];
        let mut running = 0i32;

        for &sid in &touched {
            let (positions, local_rows) = &by_shard[&sid];
            let spec = &self.shard_specs[sid];
            let (w_bytes, w_dtype, w_cols) =
                self.mmaps[&spec.weight_file].copy_rows(&spec.weight_key, local_rows)?;
            let w_arr = bytes_to_mlx_array(&w_bytes, w_dtype, local_rows.len(), w_cols)?;

            let part = if let Some(q) = &spec.quant {
                let (s_bytes, s_dtype, s_cols) =
                    self.mmaps[&q.scales_file].copy_rows(&q.scales_key, local_rows)?;
                let (b_bytes, b_dtype, b_cols) =
                    self.mmaps[&q.biases_file].copy_rows(&q.biases_key, local_rows)?;
                let s_arr = bytes_to_mlx_array(&s_bytes, s_dtype, local_rows.len(), s_cols)?;
                let b_arr = bytes_to_mlx_array(&b_bytes, b_dtype, local_rows.len(), b_cols)?;
                dequantize(
                    &w_arr,
                    &s_arr,
                    &b_arr,
                    q.spec.group_size,
                    q.spec.bits,
                    Some("affine"),
                )?
            } else {
                w_arr
            };

            for &orig_pos in positions {
                inverse_pos[orig_pos] = running;
                running += 1;
            }
            parts.push(part);
        }

        let merged = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };
        let inv_arr = Array::from_slice(&inverse_pos, &[inverse_pos.len() as i32]);
        let ordered = take_axis(&merged, &inv_arr, 0)?;

        if let Ok(mut st) = self.stats.lock() {
            st.last_rows_read = indices.len();
            st.total_rows_read += indices.len();
            st.last_touched_shards = touched;
        }

        apply_optional_weight_scale(ordered, self.weight_scale.as_ref())
    }

    /// Direct zero-allocation parallel `pread` (NVMe QD=8) + CPU affine dequantization
    /// (bits=4 or 8, scales/biases BF16/F16/F32) into one contiguous output array in final token order.
    fn try_lookup_flat_cpu_affine(
        &self,
        indices: &[i64],
        touched: &[usize],
        by_shard: &HashMap<usize, (Vec<usize>, Vec<usize>)>,
    ) -> Result<Option<Array>> {
        if touched.is_empty() {
            return Ok(None);
        }
        // Verify all touched shards are affine 4-bit or 8-bit with uniform scale/bias dtype.
        let mut uniform_s_dtype: Option<SsdDtype> = None;
        for &sid in touched {
            let spec = &self.shard_specs[sid];
            let Some(q) = &spec.quant else {
                return Ok(None);
            };
            if q.spec.bits != 4 && q.spec.bits != 8 {
                return Ok(None);
            }
            let gs = q.spec.group_size as usize;
            if gs == 0 || self.head_dim % gs != 0 {
                return Ok(None);
            }
            let s_entry = self.mmaps[&q.scales_file].entry(&q.scales_key)?;
            let b_entry = self.mmaps[&q.biases_file].entry(&q.biases_key)?;
            let s_dt = SsdDtype::parse(&s_entry.dtype)?;
            let b_dt = SsdDtype::parse(&b_entry.dtype)?;
            if s_dt != b_dt
                || !matches!(s_dt, SsdDtype::Bf16 | SsdDtype::F16 | SsdDtype::F32)
            {
                return Ok(None);
            }
            match uniform_s_dtype {
                None => uniform_s_dtype = Some(s_dt),
                Some(prev) if prev != s_dt => return Ok(None),
                _ => {}
            }
        }
        let s_dtype = uniform_s_dtype.unwrap();
        let n = indices.len();
        let hd = self.head_dim;

        #[cfg(unix)]
        {
            let mut jobs = Vec::with_capacity(n);
            for &sid in touched {
                let (positions, local_rows) = &by_shard[&sid];
                let spec = &self.shard_specs[sid];
                let q = spec.quant.as_ref().unwrap();
                let bits = q.spec.bits as usize;
                let gs = q.spec.group_size as usize;

                let w_mmap = &self.mmaps[&spec.weight_file];
                let s_mmap = &self.mmaps[&q.scales_file];
                let b_mmap = &self.mmaps[&q.biases_file];
                let w_entry = w_mmap.entry(&spec.weight_key)?;
                let s_entry = s_mmap.entry(&q.scales_key)?;
                let b_entry = b_mmap.entry(&q.biases_key)?;

                let w_row_bytes = w_entry.shape[1] * 4;
                let s_cols = s_entry.shape[1];
                let s_row_bytes = s_cols * s_dtype.item_size();
                if w_row_bytes > 512 || s_row_bytes > 128 {
                    return Ok(None);
                }
                let w_base = w_mmap.data_start + w_entry.data_offsets[0];
                let s_base = s_mmap.data_start + s_entry.data_offsets[0];
                let b_base = b_mmap.data_start + b_entry.data_offsets[0];

                for (&orig_pos, &local_row) in positions.iter().zip(local_rows.iter()) {
                    jobs.push(PreadAffineJob {
                        w_fd: w_mmap.raw_fd,
                        w_off: (w_base + local_row * w_row_bytes) as i64,
                        w_bytes: w_row_bytes,
                        s_fd: s_mmap.raw_fd,
                        s_off: (s_base + local_row * s_row_bytes) as i64,
                        b_fd: b_mmap.raw_fd,
                        b_off: (b_base + local_row * s_row_bytes) as i64,
                        sb_bytes: s_row_bytes,
                        s_cols,
                        bits,
                        gs,
                        orig_pos,
                    });
                }
            }

            let shape = [n as i32, hd as i32];
            let arr = match s_dtype {
                SsdDtype::Bf16 => {
                    let mut out = vec![bf16::ZERO; n * hd];
                    PlePreadPool::get().run(jobs, s_dtype, hd, out.as_mut_ptr() as usize);
                    Array::from_slice(&out, &shape)
                }
                SsdDtype::F16 => {
                    let mut out = vec![f16::ZERO; n * hd];
                    PlePreadPool::get().run(jobs, s_dtype, hd, out.as_mut_ptr() as usize);
                    Array::from_slice(&out, &shape)
                }
                SsdDtype::F32 => {
                    let mut out = vec![0.0f32; n * hd];
                    PlePreadPool::get().run(jobs, s_dtype, hd, out.as_mut_ptr() as usize);
                    Array::from_slice(&out, &shape)
                }
                _ => unreachable!(),
            };
            return Ok(Some(arr));
        }

        #[cfg(not(unix))]
        {
            let _ = (s_dtype, n, hd);
            Ok(None)
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct PreadAffineJob {
    w_fd: libc::c_int,
    w_off: i64,
    w_bytes: usize,
    s_fd: libc::c_int,
    s_off: i64,
    b_fd: libc::c_int,
    b_off: i64,
    sb_bytes: usize,
    s_cols: usize,
    bits: usize,
    gs: usize,
    orig_pos: usize,
}

#[cfg(unix)]
#[inline]
fn pread_exact(fd: libc::c_int, buf: &mut [u8], mut off: i64) -> bool {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().add(done) as *mut libc::c_void,
                buf.len() - done,
                off,
            )
        };
        if n <= 0 {
            return false;
        }
        done += n as usize;
        off += n as i64;
    }
    true
}

#[cfg(unix)]
#[inline]
fn read_scalar_f32_le(bytes: &[u8], idx: usize, dt: SsdDtype) -> f32 {
    match dt {
        SsdDtype::Bf16 => {
            let o = idx * 2;
            bf16::from_bits(u16::from_le_bytes([bytes[o], bytes[o + 1]])).to_f32()
        }
        SsdDtype::F16 => {
            let o = idx * 2;
            f16::from_bits(u16::from_le_bytes([bytes[o], bytes[o + 1]])).to_f32()
        }
        SsdDtype::F32 => {
            let o = idx * 4;
            f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        }
        _ => unreachable!(),
    }
}

#[cfg(unix)]
#[inline]
fn exec_pread_affine_job(job: &PreadAffineJob, s_dtype: SsdDtype, hd: usize, dst_addr: usize) {
    let mut w_buf = [0u8; 512];
    let mut s_buf = [0u8; 128];
    let mut b_buf = [0u8; 128];
    let wr = &mut w_buf[..job.w_bytes];
    let sr = &mut s_buf[..job.sb_bytes];
    let br = &mut b_buf[..job.sb_bytes];
    let _ = pread_exact(job.w_fd, wr, job.w_off);
    let _ = pread_exact(job.s_fd, sr, job.s_off);
    let _ = pread_exact(job.b_fd, br, job.b_off);

    let vals_per_u32 = 32 / job.bits;
    let mask = (1u32 << job.bits) - 1;
    let dst_off = job.orig_pos * hd;

    for g in 0..job.s_cols {
        let scale = read_scalar_f32_le(sr, g, s_dtype);
        let bias = read_scalar_f32_le(br, g, s_dtype);
        let col_start = g * job.gs;
        let u32_start = col_start / vals_per_u32;
        let u32_count = job.gs / vals_per_u32;
        for uw in 0..u32_count {
            let o = (u32_start + uw) * 4;
            let mut word = u32::from_le_bytes([wr[o], wr[o + 1], wr[o + 2], wr[o + 3]]);
            let base_col = col_start + uw * vals_per_u32;
            for lane in 0..vals_per_u32 {
                let qv = (word & mask) as f32;
                word >>= job.bits;
                let val = qv * scale + bias;
                let idx = dst_off + base_col + lane;
                unsafe {
                    match s_dtype {
                        SsdDtype::Bf16 => *(dst_addr as *mut bf16).add(idx) = bf16::from_f32(val),
                        SsdDtype::F16 => *(dst_addr as *mut f16).add(idx) = f16::from_f32(val),
                        SsdDtype::F32 => *(dst_addr as *mut f32).add(idx) = val,
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
struct PleBatch {
    jobs: Vec<PreadAffineJob>,
    s_dtype: SsdDtype,
    hd: usize,
    dst_addr: usize,
    next: AtomicUsize,
    remaining: AtomicUsize,
}

#[cfg(unix)]
struct PlePoolState {
    generation: u64,
    batch: Option<Arc<PleBatch>>,
}

#[cfg(unix)]
struct PlePreadPool {
    state: Arc<(Mutex<PlePoolState>, Condvar, Condvar)>,
}

#[cfg(unix)]
impl PlePreadPool {
    fn get() -> &'static Self {
        static POOL: OnceLock<PlePreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n_threads = std::env::var("QWEN4_PLE_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 32);
            let state = Arc::new((
                Mutex::new(PlePoolState {
                    generation: 0,
                    batch: None,
                }),
                Condvar::new(),
                Condvar::new(),
            ));
            for i in 0..n_threads {
                let st = Arc::clone(&state);
                let _ = std::thread::Builder::new()
                    .name(format!("ple-pread-{i}"))
                    .spawn(move || {
                        let mut seen_gen = 0u64;
                        loop {
                            let batch = {
                                let (lock, work_cv, _) = &*st;
                                let mut guard = lock.lock().unwrap();
                                while guard.generation == seen_gen {
                                    guard = work_cv.wait(guard).unwrap();
                                }
                                seen_gen = guard.generation;
                                guard.batch.clone()
                            };
                            if let Some(b) = batch {
                                let total = b.jobs.len();
                                loop {
                                    let idx = b.next.fetch_add(1, Ordering::Relaxed);
                                    if idx >= total {
                                        break;
                                    }
                                    exec_pread_affine_job(&b.jobs[idx], b.s_dtype, b.hd, b.dst_addr);
                                    if b.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        let (lock, _, done_cv) = &*st;
                                        let _g = lock.lock().unwrap();
                                        done_cv.notify_all();
                                    }
                                }
                            }
                        }
                    });
            }
            Self { state }
        })
    }

    fn run(&self, jobs: Vec<PreadAffineJob>, s_dtype: SsdDtype, hd: usize, dst_addr: usize) {
        let total = jobs.len();
        if total == 0 {
            return;
        }
        if total < 8 {
            for job in &jobs {
                exec_pread_affine_job(job, s_dtype, hd, dst_addr);
            }
            return;
        }
        let batch = Arc::new(PleBatch {
            jobs,
            s_dtype,
            hd,
            dst_addr,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(total),
        });
        let (lock, work_cv, done_cv) = &*self.state;
        {
            let mut guard = lock.lock().unwrap();
            guard.batch = Some(Arc::clone(&batch));
            guard.generation = guard.generation.wrapping_add(1);
            work_cv.notify_all();
        }
        // Main thread also participates in draining jobs (zero wasted wake-wait!).
        loop {
            let idx = batch.next.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                break;
            }
            exec_pread_affine_job(&batch.jobs[idx], batch.s_dtype, batch.hd, batch.dst_addr);
            if batch.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = lock.lock().unwrap();
                done_cv.notify_all();
            }
        }
        let mut guard = lock.lock().unwrap();
        while batch.remaining.load(Ordering::Acquire) > 0 {
            guard = done_cv.wait(guard).unwrap();
        }
        guard.batch = None;
    }
}

/// Storage backend for PLE n-gram tables: resident in RAM or on-demand from SSD.
#[derive(Debug)]
pub enum NgramEmbeddingBackend {
    InRam(InRamShardedEmbedding),
    Ssd(SsdShardedEmbedding),
}

impl NgramEmbeddingBackend {
    pub fn lookup_flat(&self, indices: &[i64]) -> Result<Array> {
        match self {
            Self::InRam(ram) => ram.lookup_flat(indices),
            Self::Ssd(ssd) => ssd.lookup_flat(indices),
        }
    }

    pub fn head_dim(&self) -> usize {
        match self {
            Self::InRam(ram) => ram.head_dim,
            Self::Ssd(ssd) => ssd.head_dim,
        }
    }

    pub fn total_rows(&self) -> usize {
        match self {
            Self::InRam(ram) => ram.total_rows(),
            Self::Ssd(ssd) => ssd.total_rows(),
        }
    }

    pub fn is_ssd(&self) -> bool {
        matches!(self, Self::Ssd(_))
    }
}

fn find_shard(offsets: &[usize], row: usize) -> usize {
    // offsets is monotonically increasing with offsets[0] == 0 and offsets.last() == total_rows.
    match offsets.binary_search(&row) {
        Ok(idx) => {
            // Exact boundary: choose the shard starting at `row` (skipping any 0-sized shards).
            let mut i = idx;
            while i + 1 < offsets.len() && offsets[i] == offsets[i + 1] {
                i += 1;
            }
            i
        }
        Err(next) => next - 1,
    }
}

fn apply_optional_weight_scale(values: Array, weight_scale: Option<&Array>) -> Result<Array> {
    if let Some(scale) = weight_scale {
        let casted = if values.dtype() == scale.dtype() {
            values
        } else {
            values.as_dtype(scale.dtype())?
        };
        Ok(casted.multiply(scale)?)
    } else {
        Ok(values)
    }
}

fn candidate_ple_prefixes(layer_idx: usize) -> Vec<String> {
    vec![
        format!("language_model.model.layers.{layer_idx}.ple"),
        format!("model.language_model.layers.{layer_idx}.ple"),
        format!("model.layers.{layer_idx}.ple"),
        format!("layers.{layer_idx}.ple"),
    ]
}

fn candidate_ngram_prefixes(layer_idx: usize) -> Vec<String> {
    candidate_ple_prefixes(layer_idx)
        .into_iter()
        .map(|p| format!("{p}.ple_embedding.ngram_embedding"))
        .collect()
}

fn resolve_shard_base<V>(
    map: &HashMap<String, V>,
    prefixes: &[String],
    shard_idx: usize,
) -> Option<String> {
    for prefix in prefixes {
        for base in [
            format!("{prefix}.shards.{shard_idx}"),
            format!("{prefix}.shard_{shard_idx}"),
            format!("{prefix}.{shard_idx}"),
        ] {
            if map.contains_key(&format!("{base}.weight")) {
                return Some(base);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Qwen4NGramEmbedding
// ---------------------------------------------------------------------------

/// Hashed multi-head n-gram embedding table (`ple_embedding`).
#[derive(Debug)]
pub struct Qwen4NGramEmbedding {
    pub config: PleConfig,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub backend: NgramEmbeddingBackend,
}

impl Qwen4NGramEmbedding {
    /// Construct from explicit buffers and a chosen backend (In-RAM or SSD).
    pub fn new(
        config: PleConfig,
        layer_multipliers: Vec<i64>,
        head_vocab_sizes: Vec<i64>,
        head_offsets: Vec<i64>,
        backend: NgramEmbeddingBackend,
    ) -> Result<Self> {
        config.validate()?;
        if layer_multipliers.len() != config.ngram_size {
            return Err(Error::Ple(format!(
                "layer_multipliers len ({}) != ngram_size ({})",
                layer_multipliers.len(),
                config.ngram_size
            )));
        }
        let heads = config.ngram_heads();
        if head_vocab_sizes.len() != heads || head_offsets.len() != heads {
            return Err(Error::Ple(format!(
                "head_vocab_sizes/head_offsets len must equal ngram_heads ({heads})"
            )));
        }
        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            backend,
        })
    }

    /// Construct with deterministic SplitMix64 multipliers and prime head table layout.
    pub fn with_default_layout(config: PleConfig, backend: NgramEmbeddingBackend) -> Result<Self> {
        config.validate()?;
        let (head_vocab_sizes, head_offsets, _, _, _) = config.table_layout()?;
        let layer_multipliers = build_layer_multipliers(
            config.unigram_vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );
        Self::new(
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            backend,
        )
    }

    /// Extract `[B, L]` integer token IDs from an MLX array onto the host without
    /// launching an unnecessary GPU cast kernel when `input_ids` is already u32/i32/i64.
    fn extract_token_ids(input_ids: &Array) -> Result<(usize, usize, Vec<i64>)> {
        if input_ids.ndim() != 2 {
            return Err(Error::Ple(format!(
                "PLE input_ids must be 2D [B, L], got shape {:?}",
                input_ids.shape()
            )));
        }
        let b = input_ids.shape()[0] as usize;
        let l = input_ids.shape()[1] as usize;
        let slice = match input_ids.dtype() {
            Dtype::Int64 => {
                eval([input_ids])?;
                input_ids.as_slice::<i64>().to_vec()
            }
            Dtype::Uint32 => {
                eval([input_ids])?;
                input_ids.as_slice::<u32>().iter().map(|&v| v as i64).collect()
            }
            Dtype::Int32 => {
                eval([input_ids])?;
                input_ids.as_slice::<i32>().iter().map(|&v| v as i64).collect()
            }
            _ => {
                let ids_i64 = input_ids.as_dtype(Dtype::Int64)?;
                eval([&ids_i64])?;
                ids_i64.as_slice::<i64>().to_vec()
            }
        };
        Ok((b, l, slice))
    }

    /// Build previous n-gram context `[B, context_len]` from cache or EOS fill.
    fn previous_context(&self, batch: usize, cache: Option<&PleCache>) -> Vec<i64> {
        let ctx_len = self.config.context_len();
        if let Some(c) = cache {
            if let Some(hist) = &c.token_history {
                if c.batch_size == batch && hist.len() == batch * ctx_len {
                    return hist.clone();
                }
            }
        }
        vec![self.config.eos_token_id; batch * ctx_len]
    }

    /// Forward pass: `input_ids` `[B, L]` -> `[B, L, ple_embed_dim]`.
    ///
    /// Returns `(embeddings, prev_context, input_ids_host)` so [`Qwen4PleLayer`] can
    /// record a speculative snapshot if `target_verify` is active.
    pub fn forward_with_context(
        &self,
        input_ids: &Array,
        cache: Option<&mut PleCache>,
    ) -> Result<(Array, Vec<i64>, Vec<i64>)> {
        let (batch, seq_len, host_ids) = Self::extract_token_ids(input_ids)?;
        let ctx_len = self.config.context_len();
        let prev_ctx = self.previous_context(batch, cache.as_deref());

        let hist_len = ctx_len + seq_len;
        let mut token_history = Vec::with_capacity(batch * hist_len);
        for b in 0..batch {
            token_history.extend_from_slice(&prev_ctx[b * ctx_len..(b + 1) * ctx_len]);
            token_history.extend_from_slice(&host_ids[b * seq_len..(b + 1) * seq_len]);
        }

        // Update cache with trailing `context_len` tokens.
        if let Some(c) = cache {
            let mut next_ctx = Vec::with_capacity(batch * ctx_len);
            for b in 0..batch {
                let row = &token_history[b * hist_len..(b + 1) * hist_len];
                next_ctx.extend_from_slice(&row[hist_len - ctx_len..]);
            }
            c.token_history = Some(next_ctx);
            c.batch_size = batch;
        }

        let ngram_indices = compute_ngram_indices(
            &token_history,
            batch,
            hist_len,
            seq_len,
            self.config.ngram_size,
            self.config.heads_per_ngram,
            self.config.eos_token_id,
            &self.layer_multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
        );

        let flat_embeds = self.backend.lookup_flat(&ngram_indices)?;
        let embeddings = flat_embeds.reshape(&[
            batch as i32,
            seq_len as i32,
            self.config.ple_embed_dim as i32,
        ])?;
        Ok((embeddings, prev_ctx, host_ids))
    }

    /// Convenience forward returning only `[B, L, ple_embed_dim]`.
    pub fn forward(&self, input_ids: &Array, cache: Option<&mut PleCache>) -> Result<Array> {
        Ok(self.forward_with_context(input_ids, cache)?.0)
    }
}

// ---------------------------------------------------------------------------
// Qwen4PleLayer
// ---------------------------------------------------------------------------

/// Full Per-Layer Embedding module matching `language_model.model.layers.1.ple.*`.
#[derive(Debug)]
pub struct Qwen4PleLayer {
    pub config: PleConfig,
    pub ple_embedding: Qwen4NGramEmbedding,
    pub key_proj: MaybeQuantized<nn::Linear>,
    pub value_proj: MaybeQuantized<nn::Linear>,
    pub norm_key: Qwen4RmsNorm,
    pub norm_query: Qwen4RmsNorm,
    pub norm_conv: Qwen4RmsNorm,
    /// Depthwise dilated causal conv1d weights normalized to shape `[hc_hidden_size, kernel_size]`.
    pub conv1d_weight: Array,
}

/// Loading mode for [`Qwen4PleLayer::load_from_dir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleLoadMode {
    /// Load all n-gram shards into RAM.
    InRam,
    /// Keep n-gram shards on SSD and read only indexed rows via `memmap2`.
    Ssd,
}

impl Qwen4PleLayer {
    /// Normalize conv1d weights from `[C, K, 1]` (MLX), `[C, 1, K]` (PyTorch), or `[C, K]`
    /// to `[C, K]`.
    pub fn normalize_conv1d_weight(
        weight: Array,
        channels: usize,
        kernel_size: usize,
    ) -> Result<Array> {
        let shape = weight.shape();
        let c = channels as i32;
        let k = kernel_size as i32;
        if shape == [c, k] {
            Ok(weight)
        } else if shape == [c, k, 1] || shape == [c, 1, k] {
            Ok(weight.reshape(&[c, k])?)
        } else {
            Err(Error::Ple(format!(
                "unexpected PLE conv1d.weight shape {shape:?}; expected [{c}, {k}], [{c}, {k}, 1], or [{c}, 1, {k}]"
            )))
        }
    }

    /// Build a `Qwen4PleLayer` from an in-memory weight map (all shards loaded in RAM).
    pub fn load_in_ram(
        config: PleConfig,
        weights: &HashMap<String, Array>,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        config.validate()?;
        let ple_prefix = resolve_ple_prefix(weights, config.layer_idx)?;
        let (_, _, _, _, shard_sizes) = config.table_layout()?;
        let ngram_prefixes = vec![format!("{ple_prefix}.ple_embedding.ngram_embedding")];

        let mut shards = Vec::with_capacity(shard_sizes.len());
        for (shard_idx, &expected_rows) in shard_sizes.iter().enumerate() {
            let base = resolve_shard_base(weights, &ngram_prefixes, shard_idx).ok_or_else(|| {
                Error::WeightNotFound(format!(
                    "in-RAM PLE shard {shard_idx} under {ple_prefix}"
                ))
            })?;
            let w_key = format!("{base}.weight");
            let s_key = format!("{base}.scales");
            let b_key = format!("{base}.biases");
            let weight = get_weight(weights, &w_key)?;
            if weight.shape().len() != 2 || weight.shape()[0] as usize != expected_rows {
                return Err(Error::Ple(format!(
                    "unexpected shard shape for {w_key}: expected [{expected_rows}, _], got {:?}",
                    weight.shape()
                )));
            }
            if let (Some(scales), Some(biases)) = (weights.get(&s_key), weights.get(&b_key)) {
                let spec = infer_affine_quant_spec(
                    weight.shape(),
                    scales.shape(),
                    config.head_dim(),
                )?;
                shards.push(InRamShard::AffineQuantized {
                    weight,
                    scales: scales.clone(),
                    biases: biases.clone(),
                    bits: spec.bits,
                    group_size: spec.group_size,
                });
            } else {
                shards.push(InRamShard::Dense { weight });
            }
        }

        let weight_scale = weights
            .get(&format!("{ple_prefix}.ple_embedding.ngram_embedding.weight_scale"))
            .cloned();
        let backend = NgramEmbeddingBackend::InRam(InRamShardedEmbedding::new(
            shards,
            config.head_dim(),
            weight_scale,
        )?);
        Self::build_with_backend(config, &ple_prefix, weights, quant, backend)
    }

    /// Build an SSD-offloaded `Qwen4PleLayer` using pre-loaded small non-shard PLE tensors
    /// (`key_proj`, `value_proj`, `norm_*`, `conv1d`, `layer_multipliers`, `ngram_heads_*`),
    /// avoiding reopening large shard files that contain both LM weights and PLE shards.
    pub fn load_ssd_from_weights(
        config: PleConfig,
        model_dir: &Path,
        small_weights: &HashMap<String, Array>,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        config.validate()?;
        let ple_prefix = resolve_ple_prefix(small_weights, config.layer_idx)?;
        let (_, _, _, _, shard_sizes) = config.table_layout()?;
        let ssd = SsdShardedEmbedding::open(
            model_dir,
            config.layer_idx,
            &shard_sizes,
            config.head_dim(),
        )?;
        Self::build_with_backend(
            config,
            &ple_prefix,
            small_weights,
            quant,
            NgramEmbeddingBackend::Ssd(ssd),
        )
    }

    /// Build a `Qwen4PleLayer` from a sharded checkpoint directory on disk using either
    /// [`PleLoadMode::InRam`] or [`PleLoadMode::Ssd`].
    ///
    /// In `PleLoadMode::Ssd`, only the small projection/norm/conv/buffer tensors are read into
    /// RAM; the 128 n-gram shards remain on SSD and are accessed via `memmap2`.
    pub fn load_from_dir(
        config: PleConfig,
        model_dir: &Path,
        quant: Option<&QuantConfig>,
        mode: PleLoadMode,
    ) -> Result<Self> {
        config.validate()?;
        let weight_map = load_weight_map(model_dir)?;
        let ple_prefix = resolve_ple_prefix(&weight_map, config.layer_idx)?;
        let (_, _, _, _, shard_sizes) = config.table_layout()?;

        // Collect only the small non-shard keys under `{ple_prefix}.*` so SSD mode never
        // pulls multi-GB n-gram shard tensors into RAM (covers `shards.N`, `shard_N`, and `N`).
        let ngram_prefix = format!("{ple_prefix}.ple_embedding.ngram_embedding.");
        let weight_scale_key = format!("{ngram_prefix}weight_scale");
        let small_keys: Vec<String> = weight_map
            .keys()
            .filter(|k| {
                k.starts_with(&format!("{ple_prefix}."))
                    && (!k.starts_with(&ngram_prefix) || *k == &weight_scale_key)
            })
            .cloned()
            .collect();
        let mut small_weights = crate::weights::load_selected_weights(model_dir, &small_keys)?;

        match mode {
            PleLoadMode::Ssd => {
                let ssd = SsdShardedEmbedding::open(
                    model_dir,
                    config.layer_idx,
                    &shard_sizes,
                    config.head_dim(),
                )?;
                Self::build_with_backend(
                    config,
                    &ple_prefix,
                    &small_weights,
                    quant,
                    NgramEmbeddingBackend::Ssd(ssd),
                )
            }
            PleLoadMode::InRam => {
                // Also load all shard keys into memory.
                let shard_keys: Vec<String> = weight_map
                    .keys()
                    .filter(|k| k.starts_with(&format!("{ple_prefix}.ple_embedding.ngram_embedding.")))
                    .cloned()
                    .collect();
                let shard_weights = crate::weights::load_selected_weights(model_dir, &shard_keys)?;
                small_weights.extend(shard_weights);
                Self::load_in_ram(config, &small_weights, quant)
            }
        }
    }

    fn build_with_backend(
        config: PleConfig,
        ple_prefix: &str,
        weights: &HashMap<String, Array>,
        quant: Option<&QuantConfig>,
        backend: NgramEmbeddingBackend,
    ) -> Result<Self> {
        let (default_sizes, default_offsets, _, _, _) = config.table_layout()?;
        let default_mults = build_layer_multipliers(
            config.unigram_vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );

        let load_i64_buf = |key: &str, fallback: Vec<i64>| -> Result<Vec<i64>> {
            if let Some(arr) = weights.get(key) {
                let a = arr.as_dtype(Dtype::Int64)?;
                eval([&a])?;
                Ok(a.as_slice::<i64>().to_vec())
            } else {
                Ok(fallback)
            }
        };

        let layer_multipliers = load_i64_buf(
            &format!("{ple_prefix}.ple_embedding.layer_multipliers"),
            default_mults,
        )?;
        let head_vocab_sizes = load_i64_buf(
            &format!("{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes"),
            default_sizes,
        )?;
        let head_offsets = load_i64_buf(
            &format!("{ple_prefix}.ple_embedding.ngram_heads_offsets"),
            default_offsets,
        )?;

        let ple_embedding = Qwen4NGramEmbedding::new(
            config.clone(),
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            backend,
        )?;

        let key_proj = load_maybe_quantized_linear(
            weights,
            &format!("{ple_prefix}.key_proj"),
            config.ple_embed_dim,
            quant,
        )?;
        let value_proj = load_maybe_quantized_linear(
            weights,
            &format!("{ple_prefix}.value_proj"),
            config.ple_embed_dim,
            quant,
        )?;

        let norm_key = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{ple_prefix}.norm_key.weight"))?,
            Some(config.hidden_size),
            config.rms_norm_eps,
        )?;
        let norm_query = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{ple_prefix}.norm_query.weight"))?,
            Some(config.hidden_size),
            config.rms_norm_eps,
        )?;
        let norm_conv = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{ple_prefix}.norm_conv.weight"))?,
            Some(config.hidden_size),
            config.rms_norm_eps,
        )?;
        let conv1d_weight = Self::normalize_conv1d_weight(
            get_weight(weights, &format!("{ple_prefix}.conv1d.weight"))?,
            config.hc_hidden_size(),
            config.conv_kernel_size,
        )?;

        Ok(Self {
            config,
            ple_embedding,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    /// Dilated causal depthwise conv1d (`kernel_size = 4`, `dilation = ngram_size = 3`) + SiLU.
    ///
    /// Returns `(silu(conv_out), prev_state)`.
    fn short_conv(&self, x: &Array, cache: Option<&mut PleCache>) -> Result<(Array, Array)> {
        let batch = x.shape()[0];
        let seq_len = x.shape()[1];
        let channels = x.shape()[2];
        let state_len = self.config.short_conv_state_len() as i32;
        let kernel_size = self.config.conv_kernel_size;
        let dilation = self.config.conv_dilation();

        let prev_state = match cache.as_deref().and_then(|c| c.conv_state.as_ref()) {
            Some(s) => s.clone(),
            None => mlx_rs::ops::zeros_dtype(&[batch, state_len, channels], x.dtype())?,
        };

        let conv_input = if state_len > 0 {
            concatenate_axis(&[&prev_state, x], 1)?
        } else {
            x.clone()
        };

        // Update cache conv state to trailing `state_len` frames.
        if let Some(c) = cache {
            if state_len > 0 {
                let total_t = conv_input.shape()[1];
                c.conv_state = Some(conv_input.index((.., (total_t - state_len).., ..)));
            }
        }

        // Compute dilated depthwise conv in input/weight precision:
        // y[b, t, c] = sum_{k=0..K} conv_input[b, t + k * dilation, c] * w[c, k]
        let orig_dtype = x.dtype();
        let conv_in_f32 = conv_input.as_dtype(Dtype::Float32)?;
        let w_f32 = self.conv1d_weight.as_dtype(Dtype::Float32)?;

        let mut acc: Option<Array> = None;
        for tap in 0..kernel_size {
            let start = (tap * dilation) as i32;
            let end = start + seq_len;
            let slice = conv_in_f32.index((.., start..end, ..)); // [B, L, C]
            let w_tap = w_f32.index((.., tap as i32)); // [C]
            let term = slice.multiply(&w_tap)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => prev.add(&term)?,
            });
        }
        let conv_out = nn::silu(acc.unwrap())?.as_dtype(orig_dtype)?;
        Ok((conv_out, prev_state))
    }

    /// Compute the PLE residual delta for `hidden_states` (`[B, L, hc_count * hidden_size]`).
    ///
    /// The caller adds the returned tensor to `hidden_states`:
    /// `hidden_states = hidden_states + ple.forward(&hidden_states, &input_ids, ...)?`.
    ///
    /// When `target_verify` is true and `L > 1`, captures a [`PleSpeculativeSnapshot`] on `cache`
    /// so partially accepted speculative verification windows can roll back via [`PleCache::rollback`].
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        input_ids: &Array,
        mut cache: Option<&mut PleCache>,
        conv_mask: Option<&Array>,
        target_verify: bool,
    ) -> Result<Array> {
        let shape = hidden_states.shape();
        if shape.len() != 3 || shape[2] as usize != self.config.hc_hidden_size() {
            return Err(Error::Ple(format!(
                "PLE expects hidden_states [B, L, {}], got {:?}",
                self.config.hc_hidden_size(),
                shape
            )));
        }
        let batch = shape[0];
        let seq_len = shape[1];
        let hc_count = self.config.hc_count as i32;
        let hidden_size = self.config.hidden_size as i32;
        let capture_spec = target_verify && seq_len > 1;

        if let Some(c) = cache.as_deref_mut() {
            c.speculative_snapshot = None;
        }

        // 1. N-gram lookup (In-RAM or SSD on-demand), cast to residual stream dtype.
        let (raw_embeddings, prev_ctx, host_ids) = self
            .ple_embedding
            .forward_with_context(input_ids, cache.as_deref_mut())?;
        let embeddings = if raw_embeddings.dtype() == hidden_states.dtype() {
            raw_embeddings
        } else {
            raw_embeddings.as_dtype(hidden_states.dtype())?
        };

        // 2. Key / value / query projections + grouped RMSNorms.
        let keys_flat = self.key_proj.forward(&embeddings)?;
        let keys = self
            .norm_key
            .forward(&keys_flat)?
            .reshape(&[batch, seq_len, hc_count, hidden_size])?;
        let values = self.value_proj.forward(&embeddings)?; // [B, L, H]
        let queries = self
            .norm_query
            .forward(hidden_states)?
            .reshape(&[batch, seq_len, hc_count, hidden_size])?;

        // 3. Per-stream signed-sqrt sigmoid gate:
        //    gate = sum(k * q, axis=-1, keepdims=true) / sqrt(H)
        //    gate = sign(gate) * sqrt(max(|gate|, 1e-6))
        //    gated_values = sigmoid(gate) * values[..., None, :]
        let inv_sqrt_h = Array::from_f32((self.config.hidden_size as f32).sqrt().recip());
        let gate_raw = keys
            .as_dtype(Dtype::Float32)?
            .multiply(&queries.as_dtype(Dtype::Float32)?)?
            .sum_axes(&[-1], true)?
            .multiply(&inv_sqrt_h)?;
        let gate_mag = sqrt(&maximum(&gate_raw.abs()?, Array::from_f32(1e-6))?)?;
        let gate = sign(&gate_raw)?.multiply(&gate_mag)?;
        let gate_sig = sigmoid(&gate)?.as_dtype(hidden_states.dtype())?;
        let values_exp = values.index((.., .., NewAxis, ..)); // [B, L, 1, H]
        let mut gated_values = gate_sig.multiply(&values_exp)?.reshape(shape)?;

        // 4. Normalize gated values, apply optional padding mask, then dilated causal conv1d + SiLU.
        let mut normed = self.norm_conv.forward(&gated_values)?;
        if let Some(mask) = conv_mask {
            let m = if mask.ndim() == 2 {
                mask.index((.., .., NewAxis))
            } else {
                mask.clone()
            };
            let m_cast = m.as_dtype(gated_values.dtype())?;
            gated_values = gated_values.multiply(&m_cast)?;
            normed = normed.multiply(&m_cast)?;
        }

        let (conv_out, prev_conv_state) = self.short_conv(&normed, cache.as_deref_mut())?;

        if capture_spec {
            if let Some(c) = cache {
                c.speculative_snapshot = Some(PleSpeculativeSnapshot {
                    history: prev_ctx,
                    input_ids: host_ids,
                    batch: batch as usize,
                    context_len: self.config.context_len(),
                    window: seq_len as usize,
                    conv_state: prev_conv_state,
                    conv_inputs: normed,
                });
            }
        }

        Ok(gated_values.add(&conv_out)?)
    }
}

/// Resolve the checkpoint prefix for `layers.{layer_idx}.ple` (supports both MLX
/// `language_model.model.layers.*` and HF `model.language_model.layers.*`).
fn resolve_ple_prefix<V>(map: &HashMap<String, V>, layer_idx: usize) -> Result<String> {
    for prefix in candidate_ple_prefixes(layer_idx) {
        if map.contains_key(&format!("{prefix}.key_proj.weight"))
            || map.contains_key(&format!("{prefix}.conv1d.weight"))
        {
            return Ok(prefix);
        }
    }
    Err(Error::WeightNotFound(format!(
        "PLE weights for layer {layer_idx} not found under any expected prefix"
    )))
}

/// Helper to construct a tiny synthetic `Qwen4PleLayer` with dense weights (useful for unit tests
/// and benchmarking without loading multi-GB checkpoints).
pub fn build_synthetic_ple_layer(
    config: PleConfig,
    shard_weights: Vec<Array>,
    key_weight: Array,
    value_weight: Array,
    conv1d_weight: Array,
) -> Result<Qwen4PleLayer> {
    config.validate()?;
    let shards = shard_weights
        .into_iter()
        .map(|weight| InRamShard::Dense { weight })
        .collect();
    let ram = InRamShardedEmbedding::new(shards, config.head_dim(), None)?;
    let ple_embedding =
        Qwen4NGramEmbedding::with_default_layout(config.clone(), NgramEmbeddingBackend::InRam(ram))?;
    let conv1d_weight = Qwen4PleLayer::normalize_conv1d_weight(
        conv1d_weight,
        config.hc_hidden_size(),
        config.conv_kernel_size,
    )?;
    let hc_dim = config.hc_hidden_size();
    Ok(Qwen4PleLayer {
        norm_key: Qwen4RmsNorm::zeros(hc_dim, Some(config.hidden_size), config.rms_norm_eps)?,
        norm_query: Qwen4RmsNorm::zeros(hc_dim, Some(config.hidden_size), config.rms_norm_eps)?,
        norm_conv: Qwen4RmsNorm::zeros(hc_dim, Some(config.hidden_size), config.rms_norm_eps)?,
        key_proj: MaybeQuantized::Original(nn::Linear {
            weight: Param::new(key_weight),
            bias: Param::new(None),
        }),
        value_proj: MaybeQuantized::Original(nn::Linear {
            weight: Param::new(value_weight),
            bias: Param::new(None),
        }),
        conv1d_weight,
        ple_embedding,
        config,
    })
}
