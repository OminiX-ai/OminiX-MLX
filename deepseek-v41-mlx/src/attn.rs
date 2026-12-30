//! Sliding-window attention of a DeepSeek-V4.1 trunk block: the layers whose compress ratio is 0
//! (layers 0 and 1 of the Flash model), which attend over the last `window` tokens only.
//! The layers with compressed keys (ratio 1 and 2) add an indexer and pooled keys on top; not ported yet.
//!
//! Reference: oMLX `patches/deepseek_v41/language.py` (`Attention.__call__`, `rope`) and
//! `packed_attention.py` (the attention kernel). Everything except the attention's weighted sum is the
//! reference's arithmetic op for op and reproduces it bit for bit. The weighted sum follows the
//! reference's scheme: keys in blocks of 32, probabilities taken against the running maximum of each
//! 64-key group, rounded to bf16 before they weight the values, partial sums merged with exact float32
//! corrections. Only the order of float32 additions inside a block differs from the reference kernel.

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, maximum, r#where, stack_axis},
    Array, Dtype,
};

use crate::{hc::rms_norm, moe::Packed, quant::quantize_activation};

thread_local! {
    /// mlx-serve's flavour for prompt-width calls (`set_server_flavour`): its projections without FP8 rounding, the
    /// picks on the GPU and the attention over spans in f16 (`core_wide`).
    static SERVER_FLAVOUR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The launches the wide path takes: the server's span softmax (`attn_softmax.metal`) and the top-k.
    static WIDE: std::cell::RefCell<Option<(crate::fastk::MetalKernel, crate::topk::TopK)>> = const { std::cell::RefCell::new(None) };
    /// The decode attention launches, for a prompt's rows in tiles (`core_wide`'s tile path).
    static WIDE_FA: std::cell::RefCell<Option<crate::attn_fused::FusedAttn>> = const { std::cell::RefCell::new(None) };
}

fn with_wide_fa<R>(f: impl FnOnce(&crate::attn_fused::FusedAttn) -> Result<R, Exception>) -> Result<R, Exception> {
    WIDE_FA.with(|w| {
        let mut w = w.borrow_mut();
        if w.is_none() {
            *w = Some(crate::attn_fused::FusedAttn::new()?);
        }
        f(w.as_ref().expect("fused attention"))
    })
}

thread_local! {
    static SPLIT_GROUP: std::cell::Cell<Option<*const crate::dist::Group>> = const { std::cell::Cell::new(None) };
}

/// The tensor group a prompt-width call's index rows are shared across (mlx-serve's `MLX_SERVE_DSV41_IDX_ROW_SPLIT`):
/// `model::extend` sets it for the call's duration on the calling thread (`SplitGuard` clears it).
pub struct SplitGuard;

impl SplitGuard {
    pub fn set(g: Option<&crate::dist::Group>) -> SplitGuard {
        let on = std::env::var("DSV41_IDX_ROW_SPLIT").map(|v| v != "0").unwrap_or(true);
        SPLIT_GROUP.with(|c| c.set(g.filter(|g| on && g.size() > 1).map(|g| g as *const crate::dist::Group)));
        SplitGuard
    }
}

impl Drop for SplitGuard {
    fn drop(&mut self) {
        SPLIT_GROUP.with(|c| c.set(None));
    }
}

fn split_group<'a>() -> Option<&'a crate::dist::Group> {
    // SAFETY: set from a `&Group` that outlives the call (`SplitGuard` lives inside it) and cleared when it ends
    SPLIT_GROUP.with(|c| c.get()).map(|p| unsafe { &*p })
}

/// Turns mlx-serve's flavour on for this thread's prompt-width calls (`RankModel` sets it with `DSV41_FUSED=1`).
pub fn set_server_flavour(on: bool) {
    SERVER_FLAVOUR.with(|f| f.set(on));
}

/// Whether mlx-serve's flavour is on for this thread (see `set_server_flavour`).
pub fn server_flavour() -> bool {
    SERVER_FLAVOUR.with(|f| f.get()) && std::env::var("DSV41_PROMPT_STOCK").is_err()
}

fn wide(t: i32) -> bool {
    t > 16 && SERVER_FLAVOUR.with(|f| f.get()) && std::env::var("DSV41_PROMPT_STOCK").is_err() && std::env::var("DSV41_PROMPT_ATTN_STOCK").is_err()
}

fn with_wide<R>(f: impl FnOnce(&crate::fastk::MetalKernel, &crate::topk::TopK) -> Result<R, Exception>) -> Result<R, Exception> {
    WIDE.with(|w| {
        let mut w = w.borrow_mut();
        if w.is_none() {
            let k = crate::fastk::MetalKernel::new("dsv41_attn_softmax", &["lw", "lc", "topk", "sink", "meta", "scal"], &["pw", "pc"], include_str!("kernels/attn_softmax.metal"), "")?;
            *w = Some((k, crate::topk::TopK::new()?));
        }
        let (k, t) = w.as_ref().expect("wide kernels");
        f(k, t)
    })
}

fn f32s(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

thread_local! {
    static UNROUNDED_P: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test switch: the op chain weights values with unrounded probabilities (NOT the reference's arithmetic).
pub fn set_unrounded_probabilities(on: bool) {
    UNROUNDED_P.with(|f| f.set(on));
}

/// Fuse partial RoPE + FP4/FP8 activation rounding into single Metal launches (`dsv41_rope_quant_fp4`,
/// `dsv41_rope_quant_fp8`), and use the single-launch `dsv41_rope` on prompt-width `server_flavour()` calls:
/// 0 off, 1 on (default), 2 not decided yet (`DSV41_ROPE_QUANT_FUSED=0` disables; server `rope_quant_fused` switch).
/// Preserves the exact intermediate BF16 rounding of `dsv41_rope` before quantization (0-bit-diff parity).
pub static ROPE_QUANT_FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn rope_quant_fused() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ROPE_QUANT_FUSED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_ROPE_QUANT_FUSED").map(|v| v != "0").unwrap_or(true);
            ROPE_QUANT_FUSED.store(on as u8, Relaxed);
            on
        }
    }
}

/// Rotary position embedding over the last `dim` values of each vector (reference `_rope_freqs`,
/// `_rope_table`, `_rope_apply`; the plain-theta variant the sliding-window layers use, no YaRN).
#[derive(Clone)]
pub struct Rope {
    pub dim: i32,
    freqs: Vec<f32>,
}

impl Rope {
    /// The rotation periods (1 / frequency) of the `dim / 2` pairs, float32 [dim / 2]: what mlx-serve's kernels read.
    pub fn periods(&self) -> Array {
        let p: Vec<f32> = self.freqs.iter().map(|f| 1.0f32 / f).collect();
        Array::from_slice(&p, &[p.len() as i32])
    }

    pub fn new(dim: i32, theta: f64) -> Self {
        let freqs = (0..dim / 2)
            .map(|i| {
                let exponent = (2 * i) as f32 / dim as f32; // float32, as the reference computes it
                1.0f32 / (theta.powf(exponent as f64) as f32)
            })
            .collect();
        Self { dim, freqs }
    }

    /// The variant the compressed keys use: the same frequencies blended towards `freq / factor` for the
    /// slow rotations (YaRN), so positions beyond `original_len` stay distinguishable. Reference
    /// `_rope_freqs_cached` with `original_seq_len > 0`; every step in float32 in the reference's order.
    pub fn new_yarn(dim: i32, theta: f64, original_len: f64, factor: f32, beta_fast: f64, beta_slow: f64) -> Self {
        let base = Self::new(dim, theta);
        let corrected = |rotations: f64| dim as f64 * (original_len / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
        let low = corrected(beta_fast).floor().max(0.0);
        let high = corrected(beta_slow).ceil().min(dim as f64 - 1.0);
        let span = (high - low).max(1e-3) as f32;
        let freqs = base
            .freqs
            .iter()
            .enumerate()
            .map(|(i, &freq)| {
                let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
                let smooth = 1.0f32 - ramp;
                (freq / factor) * (1.0f32 - smooth) + freq * smooth
            })
            .collect();
        Self { dim, freqs }
    }

    pub fn freqs(&self) -> &[f32] {
        &self.freqs
    }

    /// cos and sin of fl32(position * frequency), each [positions, dim / 2], rounded once from float64.
    pub fn table(&self, positions: impl Iterator<Item = i32>) -> (Array, Array) {
        let (mut cos, mut sin, mut count) = (Vec::new(), Vec::new(), 0);
        for position in positions {
            count += 1;
            for freq in &self.freqs {
                let angle = (position as f32 * freq) as f64;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let shape = [count, self.dim / 2];
        (Array::from_slice(&cos, &shape), Array::from_slice(&sin, &shape))
    }

    /// Rotate the last `dim` values of every vector of `x` ([tokens, vectors per token, width]): one Metal launch
    /// where the thread runs the fast forms (`quant::set_fast` or `server_flavour` with `rope_quant_fused`), else
    /// the stock-op chain it is checked against.
    pub fn apply(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array, Exception> {
        if (crate::quant::fast() || (server_flavour() && rope_quant_fused())) && x.shape()[2] <= 1024 {
            return self.apply_launch(x, cos, sin, inverse);
        }
        self.apply_ops(x, cos, sin, inverse)
    }

    /// Fused partial RoPE + 4-bit E2M1 activation rounding (`quantize_activation_fp4(rope.apply(x), gs, e4m3)`):
    /// single Metal launch (`kernels/rope_quant_fp4.metal`) with 0-bit-diff parity against the unfused path.
    pub fn apply_quant_fp4(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool, group_size: i32, e4m3_scale: bool) -> Result<Array, Exception> {
        let shape = x.shape();
        if (crate::quant::fast() || server_flavour())
            && rope_quant_fused()
            && shape.len() == 3
            && shape[0] > 0
            && shape[1] > 0
            && (group_size == 16 || group_size == 32)
            && shape[2] >= self.dim
            && shape[2] % group_size == 0
            && self.dim % group_size == 0
        {
            return self.apply_quant_fp4_launch(x, cos, sin, inverse, group_size, e4m3_scale);
        }
        let rotated = self.apply(x, cos, sin, inverse)?;
        crate::quant::quantize_activation_fp4(&rotated, group_size, e4m3_scale)
    }

    /// Single-launch fused `dsv41_rope_quant_fp4`: threadgroup = `[GS, 1, 1]`, grid = `[D, M, T]`.
    pub fn apply_quant_fp4_launch(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool, group_size: i32, e4m3_scale: bool) -> Result<Array, Exception> {
        thread_local! {
            static KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
        }
        let shape = x.shape().to_vec();
        let (t, m, d, r) = (shape[0], shape[1], shape[2], self.dim);
        assert!(group_size == 16 || group_size == 32, "rope_quant_fp4 requires group_size 16 or 32");
        assert!(d >= r && d % group_size == 0 && r % group_size == 0, "rope_quant_fp4 requires D, R divisible by group_size");
        KERNEL.with(|k| {
            let mut k = k.borrow_mut();
            if k.is_none() {
                *k = Some(crate::fastk::MetalKernel::new(
                    "dsv41_rope_quant_fp4",
                    &["x", "cs", "sn"],
                    &["out"],
                    include_str!("kernels/rope_quant_fp4.metal"),
                    include_str!("kernels/fp8_header.metal"),
                )?);
            }
            let y = k.as_ref().expect("kernel").apply(
                &[x, cos, sin],
                &crate::fastk::Launch {
                    outputs: &[(&shape, x.dtype())],
                    grid: [d, m, t],
                    threadgroup: [group_size, 1, 1],
                    ints: &[("M", m), ("D", d), ("R", r)],
                    dtypes: &[("T", x.dtype())],
                    bools: &[("INV", inverse), ("E4M3", e4m3_scale)],
                },
            )?;
            Ok(y[0].clone())
        })
    }

    /// Fused partial RoPE + FP8 E4M3 activation rounding (`quantize_activation(rope.apply(x))`):
    /// single Metal launch (`kernels/rope_quant_fp8.metal`) with 0-bit-diff parity against the unfused path.
    pub fn apply_quant_fp8(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array, Exception> {
        let shape = x.shape();
        if (crate::quant::fast() || server_flavour())
            && rope_quant_fused()
            && shape.len() == 3
            && shape[0] > 0
            && shape[1] > 0
            && shape[2] >= self.dim
            && shape[2] % 32 == 0
            && self.dim % 32 == 0
        {
            return self.apply_quant_fp8_launch(x, cos, sin, inverse);
        }
        let rotated = self.apply(x, cos, sin, inverse)?;
        quantize_activation(&rotated)
    }

    /// Single-launch fused `dsv41_rope_quant_fp8`: threadgroup = `[32, 1, 1]`, grid = `[D, M, T]`.
    pub fn apply_quant_fp8_launch(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array, Exception> {
        thread_local! {
            static KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
        }
        let shape = x.shape().to_vec();
        let (t, m, d, r) = (shape[0], shape[1], shape[2], self.dim);
        assert!(d >= r && d % 32 == 0 && r % 32 == 0, "rope_quant_fp8 requires D, R divisible by 32");
        KERNEL.with(|k| {
            let mut k = k.borrow_mut();
            if k.is_none() {
                *k = Some(crate::fastk::MetalKernel::new(
                    "dsv41_rope_quant_fp8",
                    &["x", "cs", "sn"],
                    &["out"],
                    include_str!("kernels/rope_quant_fp8.metal"),
                    include_str!("kernels/fp8_header.metal"),
                )?);
            }
            let y = k.as_ref().expect("kernel").apply(
                &[x, cos, sin],
                &crate::fastk::Launch {
                    outputs: &[(&shape, x.dtype())],
                    grid: [d, m, t],
                    threadgroup: [32, 1, 1],
                    ints: &[("M", m), ("D", d), ("R", r)],
                    dtypes: &[("T", x.dtype())],
                    bools: &[("INV", inverse)],
                },
            )?;
            Ok(y[0].clone())
        })
    }

    /// `apply` as one launch (`kernels/rope.metal`): a thread a value.
    pub fn apply_launch(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array, Exception> {
        thread_local! {
            static KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
        }
        let shape = x.shape().to_vec();
        let (t, m, d, r) = (shape[0], shape[1], shape[2], self.dim);
        KERNEL.with(|k| {
            let mut k = k.borrow_mut();
            if k.is_none() {
                *k = Some(crate::fastk::MetalKernel::new("dsv41_rope", &["x", "cs", "sn"], &["out"], include_str!("kernels/rope.metal"), "")?);
            }
            let y = k.as_ref().expect("kernel").apply(
                &[x, cos, sin],
                &crate::fastk::Launch {
                    outputs: &[(&shape, x.dtype())],
                    grid: [d, m, t],
                    threadgroup: [d, 1, 1],
                    ints: &[("M", m), ("D", d), ("R", r)],
                    dtypes: &[("T", x.dtype())],
                    bools: &[("INV", inverse)],
                },
            )?;
            Ok(y[0].clone())
        })
    }

    /// `apply` on MLX's stock ops (the reference's arithmetic, op for op).
    pub fn apply_ops(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let (t, m, d, r) = (shape[0], shape[1], shape[2], self.dim);
        let head = x.index((.., .., ..d - r));
        let tail = x.index((.., .., d - r..)).as_dtype(Dtype::Float32)?.reshape(&[t, m, r / 2, 2])?;
        let (a, b) = (tail.index((.., .., .., 0)), tail.index((.., .., .., 1)));
        let cos = cos.reshape(&[t, 1, r / 2])?;
        let sin = if inverse { sin.negative()? } else { sin.clone() }.reshape(&[t, 1, r / 2])?;
        let re = a.multiply(&cos)?.subtract(b.multiply(&sin)?)?;
        let im = a.multiply(&sin)?.add(b.multiply(&cos)?)?;
        let rotated = stack_axis(&[re, im], -1)?.reshape(&[t, m, r])?.as_dtype(x.dtype())?;
        concatenate_axis(&[head, rotated], -1)
    }
}

pub struct WindowAttention {
    pub wq_a: Packed,
    pub wq_b: Packed,
    pub wkv: Packed,
    pub wo_b: Packed,
    /// The output's low-rank factor per group, transposed to [groups, in, rank], float32.
    pub wo_a_t: Array,
    /// The same factor as stored: [groups * rank, in a group] bf16, for the fused path's grouped-dot launch.
    pub wo_a16: Array,
    /// `wo_a16`'s exact MXFP8 copy (words [groups, rank, in / 4], scales [groups, rank, in / 32]) for the fused
    /// output launch (`wo_a.rs`), where `with_wo_a8` found the conversion exact; None otherwise.
    pub wo_a8: Option<(Array, Array)>,
    /// The inverse rotary periods (the negated periods, [rd / 2] float32) the fused output launch reads, made with
    /// `wo_a8`.
    pub inv_periods: Option<Array>,
    pub q_norm: Array,
    pub kv_norm: Array,
    /// One logit per head that takes probability without contributing a value, [heads] float32.
    pub sink: Array,
    pub n_heads: i32,
    pub head_dim: i32,
    pub o_groups: i32,
    pub window: i32,
    pub norm_eps: f32,
    pub rope: Rope,
    /// How many ranks share the heads (`shard`): 1 holds them all; above 1 the sublayer's output is this rank's
    /// part, which the caller sums over the group.
    pub shards: i32,
}

/// Timing ablation of the fused decode attention (`DSV41_ABLATE_ATTN`; values are then wrong): "choose" takes the
/// newest rows without scoring them (no host wait), "heads" passes the queries through in place of the weighted
/// sum, "out" skips the output projections.
/// The prompt index scores on the matrix units instead of `idx_tile.metal`: 0 off, 1 `idx_nax.metal` (a simdgroup = a row
/// x 32 keys; THE DEFAULT since e17), 2 `idx_nax2.metal` (a simdgroup = a row x 128 keys, the row's query kept in
/// registers, 4 rows a threadgroup: measured SLOWER, 57K lab 3.85 s against 3.73); 255 not decided yet
/// (`DSV41_IDX_NAX=0|1|2` read on first use); the server's `idx_nax` switch. Live on e16 (2026-12-01, against 0): cold
/// reads -4.0% at ~72K tokens, -9.1% at ~177K, -10.1% at ~202K; 2.45K-token turns on a cached 175K conversation -17.5%.
pub static IDX_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

pub fn idx_nax() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match IDX_NAX.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_IDX_NAX").ok().and_then(|v| v.parse::<u8>().ok()).filter(|v| *v <= 2).unwrap_or(1);
            IDX_NAX.store(v, Relaxed);
            v
        }
    }
}

thread_local! {
    static IDX_NAX_K: std::cell::RefCell<[Option<crate::fastk::MetalKernel>; 2]> = const { std::cell::RefCell::new([None, None]) };
}

/// A prompt's attention rows on `attn_rows_wide.metal` (windows read straight from the prompt's key array, blocks of
/// 256 rows a launch) instead of 16-row ring copies in launches of 128 rows: 0 off, 1 on (THE DEFAULT since e18), 255
/// not decided yet (`DSV41_ATTN_WIDE=0` off, read on first use); the server's `attn_wide` switch. Bit-identical to the
/// ring path (`DSV41_ATTN_WIDE_CHECK=1`: 0 of 134M values differ), ~1.5% faster warm 57K lab reads.
pub static ATTN_WIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

pub fn attn_wide() -> bool {
    attn_wide_mode() > 0
}

/// `attn_wide`'s value: 0 the ring path, 1 the direct path (partials + merge; the default), 2 the one-pass path
/// (`attn_rows_flash.metal`: rounding-level differences, ~1 value in 10,000 one bf16 step; measured SLOWER, warm 57K lab
/// 3.69-3.72 s against 3.66-3.68: a threadgroup walking a row's 5 tiles in turn loses the splits' parallelism).
pub fn attn_wide_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match ATTN_WIDE.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_ATTN_WIDE").ok().and_then(|v| v.parse::<u8>().ok()).filter(|v| *v <= 2).unwrap_or(1);
            ATTN_WIDE.store(v, Relaxed);
            v
        }
    }
}

/// A prompt's attention rows split into the fewest key tiles that hold them (`wide_tiles`): 0 off (the decode launch's
/// ~32 keys a split), 1 on (THE DEFAULT since e19); 255 not decided yet (`DSV41_WIDE_FEWEST=0` off, read on first use);
/// the server's `attn_fewest`. 640 keys: 5 splits of 128 instead of 8 of 80 (fewer partials a row, full key tiles); a
/// window alone: 1 split instead of 4. Lab (ms002, 57K, 12 layers, one process): 3.71-3.77 -> 3.54-3.56 s; the final
/// logits move up to 0.59 of 14.25 (other split points, rounding-level), top token the same.
pub static ATTN_FEWEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

pub fn attn_fewest() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ATTN_FEWEST.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_WIDE_FEWEST").map(|v| v != "0").unwrap_or(true);
            ATTN_FEWEST.store(on as u8, Relaxed);
            on
        }
    }
}

fn ablate(what: &str) -> bool {
    static A: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    A.get_or_init(|| std::env::var("DSV41_ABLATE_ATTN").unwrap_or_default()).split(',').any(|a| a == what)
}

/// A layer's attention input as mlx-serve's fused launches leave it (`in_proj::InProj`, `wq_b::WqB`): the server's
/// bf16 flavour, where the projections read the normed activation without the reference's FP8 rounding.
pub struct Projected {
    /// The normed activation [t, dim].
    pub h: Array,
    /// Queries [t, heads, head_dim], roped; the new key/value rows [t, head_dim], normed, roped and rounded.
    pub q: Array,
    pub kv_new: Array,
    /// The indexer's query [t, index heads, index dim] float32 (roped, FP4-rounded) and its head weights before
    /// scaling [t, index heads]; the compressor's projection [t, head_dim] (ratio 1) or [t, 2 head_dim] float32.
    pub q_idx: Option<Array>,
    pub iw: Option<Array>,
    pub comp: Option<Array>,
}

/// What a sliding-window layer keeps between calls: the rounded key/value rows of its last `window`
/// positions, [rows, head_dim].
#[derive(Default, Clone)]
pub struct WindowState {
    pub kv: Option<Array>,
}

/// Intermediate values of one call, for checks against the reference.
pub struct Trace {
    pub q: Array,
    pub kv: Array,
    pub o: Array,
    pub low: Array,
}

/// Which stored rows each query may see, laid out as the reference lays them out: one row of slots per
/// query in ascending position, padded to whole blocks of 32. Depends only on positions, not on values.
pub struct Slots {
    /// Row of `kv_all` for each slot, [queries * padded] (0 where the slot is empty).
    pub index: Array,
    /// Whether the slot holds a row, [queries, 1, padded].
    pub valid: Array,
    pub blocks: i32,
}

pub const CHUNK: i32 = 32;

impl Slots {
    /// `tokens` queries at positions `start..`, with `old_len` earlier rows kept in front of the new ones.
    pub fn new(tokens: i32, start: i32, old_len: i32, window: i32) -> Self {
        Self::with_chosen(tokens, start, old_len, window, None)
    }

    /// As `new`, followed by each query's chosen compressed rows: `chosen` = (table [tokens * count] of
    /// compressed row numbers, -1 for an empty slot; count). Compressed row n is row `window rows + n` of
    /// the key matrix the layer gathers from (window rows first, compressed rows after).
    pub fn with_chosen(tokens: i32, start: i32, old_len: i32, window: i32, chosen: Option<(&[i32], i32)>) -> Self {
        let window_slots = if start == 0 { tokens.min(window) } else { window };
        let count = chosen.map_or(0, |(_, c)| c);
        let slots = window_slots + count;
        let blocks = (slots + CHUNK - 1) / CHUNK;
        let padded = blocks * CHUNK;
        let first_row = start - old_len; // position of kv_all's first row
        let window_rows = old_len + tokens;
        let (mut index, mut valid) = (vec![0i32; (tokens * padded) as usize], vec![false; (tokens * padded) as usize]);
        for query in 0..tokens {
            let position = start + query;
            for slot in 0..window_slots {
                let local = if start == 0 { (query - window + 1).max(0) + slot } else { position - window + 1 + slot };
                if local >= first_row.max(0) && local <= position {
                    index[(query * padded + slot) as usize] = local - first_row;
                    valid[(query * padded + slot) as usize] = true;
                }
            }
            if let Some((table, _)) = chosen {
                for slot in 0..count {
                    let row = table[(query * count + slot) as usize];
                    if row >= 0 {
                        index[(query * padded + window_slots + slot) as usize] = window_rows + row;
                        valid[(query * padded + window_slots + slot) as usize] = true;
                    }
                }
            }
        }
        Self {
            index: Array::from_slice(&index, &[tokens * padded]),
            valid: Array::from_slice(&valid, &[tokens, 1, padded]),
            blocks,
        }
    }
}

impl WindowAttention {
    /// Sets `wo_a8` from `wo_a16` when MXFP8 holds it exactly (mlx-serve's `exactMxfp8`: this checkpoint's `wo_a`
    /// converts exactly, half the bytes, the same values). Returns whether it did.
    pub fn with_wo_a8(&mut self) -> Result<bool, Exception> {
        let (q, sc) = crate::ffi::quantize_mxfp8(&self.wo_a16)?;
        let back = crate::ffi::dequantize_mxfp8(&q, &sc, self.wo_a16.dtype())?;
        let same = back.eq(&self.wo_a16)?.all(None)?.item::<bool>();
        if !same {
            self.wo_a8 = None;
            return Ok(false);
        }
        let (rows, words, groups) = (q.shape()[0], q.shape()[1], self.o_groups);
        let q = q.reshape(&[groups, rows / groups, words])?.contiguous()?;
        let sc = sc.reshape(&[groups, rows / groups, -1])?.contiguous()?;
        mlx_rs::transforms::eval([&q, &sc])?;
        self.wo_a8 = Some((q, sc));
        let inv = self.rope.periods().negative()?;
        inv.eval()?;
        self.inv_periods = Some(inv);
        Ok(true)
    }

    /// Rank `rank` of `size`'s share of the heads, as mlx-serve splits them: its heads' rows of `wq_b`, its output
    /// groups' rows of `wo_a` and columns of `wo_b` (the low-rank space is group-major), its heads' sinks. The query
    /// and key/value inputs (`wq_a`, `wkv`, the norms) stay whole: every rank makes the same key/value rows. The
    /// output is then a part of the sum over the ranks.
    pub fn shard(&self, rank: i32, size: i32) -> Result<WindowAttention, Exception> {
        let (h, d, g) = (self.n_heads, self.head_dim, self.o_groups);
        if size < 1 || h % size != 0 || g % size != 0 || (h / size) % 16 != 0 || self.shards != 1 {
            return Err(Exception::custom(format!("{h} heads in {g} output groups do not split over {size} ranks")));
        }
        let (hl, gl) = (h / size, g / size);
        let own = |a: Array| -> Result<Array, Exception> {
            let a = a.contiguous()?;
            a.eval()?;
            Ok(a)
        };
        let rows = rank * hl * d..(rank + 1) * hl * d;
        let wq_b = Packed { weight: own(self.wq_b.weight.index((rows.clone(), ..)))?, scales: own(self.wq_b.scales.index((rows, ..)))?, ..self.wq_b.clone() };
        let width = self.wo_a16.shape()[0] / g; // the low-rank width of an output group
        let (c0, c1) = (rank * gl * width, (rank + 1) * gl * width);
        let per_word = 32 / self.wo_b.bits;
        let gs = self.wo_b.group_size;
        let wo_b = Packed {
            weight: own(self.wo_b.weight.index((.., c0 / per_word..c1 / per_word)))?,
            scales: own(self.wo_b.scales.index((.., c0 / gs..c1 / gs)))?,
            ..self.wo_b.clone()
        };
        let wo_a16 = own(self.wo_a16.index((c0..c1, ..)))?;
        let wo_a_t = wo_a16.as_dtype(Dtype::Float32)?.reshape(&[gl, width, -1])?.swap_axes(1, 2)?;
        Ok(WindowAttention {
            wq_a: self.wq_a.clone(),
            wq_b,
            wkv: self.wkv.clone(),
            wo_b,
            wo_a_t,
            wo_a16,
            wo_a8: None,
            inv_periods: None,
            q_norm: self.q_norm.clone(),
            kv_norm: self.kv_norm.clone(),
            sink: own(self.sink.index(rank * hl..(rank + 1) * hl))?,
            n_heads: hl,
            head_dim: d,
            o_groups: gl,
            window: self.window,
            norm_eps: self.norm_eps,
            rope: self.rope.clone(),
            shards: size,
        })
    }

    /// `x`: [tokens, dim] (the block's normalised input) for positions `start..start + tokens`.
    /// Returns the attention output [tokens, dim] and advances `state`.
    pub fn forward(&self, x: &Array, start: i32, state: &mut WindowState) -> Result<Array, Exception> {
        Ok(self.forward_traced(x, start, state)?.0)
    }

    pub fn forward_traced(&self, x: &Array, start: i32, state: &mut WindowState) -> Result<(Array, Trace), Exception> {
        let t = x.shape()[0];
        let w = self.window;
        let (cos, sin) = self.rope.table(start..start + t);
        let old = match &state.kv {
            Some(old) => {
                let old_len = start.min(w).min(old.shape()[0]);
                let rows = old.shape()[0];
                (old_len > 0).then(|| old.index((rows - old_len.., ..)))
            }
            None => None,
        };
        let old_len = old.as_ref().map_or(0, |o| o.shape()[0]);
        let (y, kv_all, trace) = if wide(t) {
            self.core_wide(x, old.as_ref(), &cos, &sin, start, None)?
        } else {
            let slots = Slots::new(t, start, old_len, w);
            self.core(x, old.as_ref(), &cos, &sin, &slots)?
        };
        let rows = kv_all.shape()[0];
        state.kv = Some(kv_all.index(((rows - w).max(0).., ..)));
        Ok((y, trace))
    }

    /// The array arithmetic of one call: `old` are the kept earlier rows, `cos`/`sin` the rotation table of
    /// the new positions, `slots` the visibility layout. Returns the output, all rows (old ++ new) and a trace.
    /// A pure function of its array arguments and the weights, so it can be traced once and replayed.
    pub fn core(&self, x: &Array, old: Option<&Array>, cos: &Array, sin: &Array, slots: &Slots) -> Result<(Array, Array, Trace), Exception> {
        self.core_with(x, old, cos, sin, slots, None)
    }

    /// As `core`, with the compressed key/value rows (`pooled`, [rows, head_dim]) that `slots` may point into.
    pub fn core_with(&self, x: &Array, old: Option<&Array>, cos: &Array, sin: &Array, slots: &Slots, pooled: Option<&Array>) -> Result<(Array, Array, Trace), Exception> {
        let t = x.shape()[0];
        let (h, d) = (self.n_heads, self.head_dim);
        let (blocks, chunk) = (slots.blocks, CHUNK);
        let padded = blocks * chunk;

        // queries: low-rank projection, norm, expansion to heads, rotation
        let xq = quantize_activation(x)?;
        let qr = rms_norm(&self.wq_a.project(&xq)?, &self.q_norm, self.norm_eps)?;
        let q = self.wq_b.project(&quantize_activation(&qr)?)?.reshape(&[t, h, d])?;
        let q = self.rope.apply(&q, cos, sin, false)?;

        // one key/value vector per token, shared by all heads, stored rounded (FP8 values, one scale per 32)
        let kv_new = rms_norm(&self.wkv.project(&xq)?, &self.kv_norm, self.norm_eps)?.reshape(&[t, 1, d])?;
        let kv_new = self.rope.apply_quant_fp8(&kv_new, cos, sin, false)?.reshape(&[t, d])?;
        let kv_all = match old {
            Some(old) => concatenate_axis(&[old.clone(), kv_new.clone()], 0)?,
            None => kv_new.clone(),
        };
        let source = match pooled {
            Some(rows) => concatenate_axis(&[kv_all.clone(), rows.as_dtype(kv_all.dtype())?], 0)?,
            None => kv_all.clone(),
        };
        let keys = source.take_axis(&slots.index, 0)?.as_dtype(Dtype::Float32)?.reshape(&[t, padded, d])?;

        // scores, then the reference's blockwise softmax
        let scale = f32s((d as f64).powf(-0.5) as f32);
        let scores = q.as_dtype(Dtype::Float32)?.matmul(keys.swap_axes(1, 2)?)?.multiply(&scale)?;
        let scores = r#where(&slots.valid, &scores, f32s(f32::NEG_INFINITY))?.reshape(&[t, h, blocks, chunk])?;
        let block_max = maximum(scores.max_axis(-1, false)?, f32s(-1e30))?;
        // a block is normalised against the maximum of everything up to the end of its 64-key group
        let group_end: Vec<i32> = (0..blocks).map(|b| (b | (64 / chunk - 1)).min(blocks - 1)).collect();
        let running = block_max.cummax(-1, None, None)?.take_axis(Array::from_slice(&group_end, &[blocks]), -1)?;
        let p = scores.subtract(running.expand_dims(-1)?)?.exp()?;
        let denominators = p.sum_axis(-1, false)?; // [t, h, blocks], from the unrounded probabilities
        // The reference rounds every probability to bf16 before it weights a value; `set_unrounded_probabilities`
        // skips that (a test switch: it shows how much of the fused launch's distance from the reference this is).
        let p16 = if UNROUNDED_P.with(|f| f.get()) { p.clone() } else { p.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)? };
        let partial = p16.transpose_axes(&[0, 2, 1, 3])?.matmul(keys.reshape(&[t, blocks, chunk, d])?)?; // [t, blocks, h, d]
        // merge the blocks; the sink takes its share of probability and adds no value
        let sink = self.sink.reshape(&[1, h])?;
        let top = maximum(running.max_axis(-1, false)?, &sink)?; // [t, h]
        let correction = running.subtract(top.expand_dims(-1)?)?.exp()?; // [t, h, blocks]
        let denominator = sink.subtract(&top)?.exp()?.add(denominators.multiply(&correction)?.sum_axis(-1, false)?)?;
        let numerator = partial.multiply(correction.transpose_axes(&[0, 2, 1])?.expand_dims(-1)?)?.sum_axis(1, false)?;
        let o = numerator.divide(denominator.expand_dims(-1)?)?.as_dtype(x.dtype())?; // [t, h, d]

        // output: rotate back, round, grouped low-rank projection
        let grouped = self.rope.apply_quant_fp8(&o, cos, sin, true)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[t, self.o_groups, 1, h * d / self.o_groups])?;
        let low = grouped.matmul(&self.wo_a_t)?.as_dtype(x.dtype())?.reshape(&[t, -1])?;
        let y = self.wo_b.project(&quantize_activation(&low)?)?;
        Ok((y, kv_all, Trace { q, kv: kv_new, o, low }))
    }
}

impl WindowAttention {
    /// `forward` for decode-width calls (1 to 16 rows) with the scores, the softmax and the weighted sum of each row on
    /// one fused launch pair (`attn_fused::FusedAttn`) in place of the reference's blockwise softmax.
    pub fn forward_fused(&self, fused: &crate::attn_fused::FusedAttn, x: &Array, start: i32, state: &mut WindowState) -> Result<Array, Exception> {
        self.forward_fused_from(fused, x, start, state, None)
    }

    /// `forward_fused` with the queries and the new key/value rows already made (`proj`; `x` is then its `h`).
    pub fn forward_fused_from(&self, fused: &crate::attn_fused::FusedAttn, x: &Array, start: i32, state: &mut WindowState, proj: Option<&Projected>) -> Result<Array, Exception> {
        let t = x.shape()[0];
        let w = self.window;
        let (cos, sin) = self.rope.table(start..start + t);
        let old = match &state.kv {
            Some(old) => {
                let old_len = start.min(w).min(old.shape()[0]);
                let rows = old.shape()[0];
                (old_len > 0).then(|| old.index((rows - old_len.., ..)))
            }
            None => None,
        };
        let (y, kv_all, _) = self.core_fused_with(fused, x, old.as_ref(), &cos, &sin, start, None, proj)?;
        let rows = kv_all.shape()[0];
        state.kv = Some(kv_all.index(((rows - w).max(0).., ..)));
        Ok(y)
    }

    /// As `core`, the attention itself on the fused launches: a row at position p sees positions
    /// max(0, p - window + 1) ..= p, read from a ring that holds position q's key/value row at slot q mod its size.
    /// The projections, the rotations and the roundings are `core`'s, op for op. The heads differ from `core`'s within
    /// a fraction of a bf16 step: the launch adds in another order and weights the values with unrounded
    /// probabilities, where the reference rounds them to bf16 first.
    pub fn core_fused(&self, fused: &crate::attn_fused::FusedAttn, x: &Array, old: Option<&Array>, cos: &Array, sin: &Array, start: i32) -> Result<(Array, Array, Trace), Exception> {
        self.core_fused_with(fused, x, old, cos, sin, start, None, None)
    }

    /// As `core_fused`, each row also seeing its picked compressed rows: `picks` is the compressed rows so far
    /// ([rows, head_dim]), the pick table (`count` a query, -1 = none) and `count`, as `SparseAttention` shares them.
    #[allow(clippy::too_many_arguments)]
    /// Prompt-width attention in mlx-serve's flavour (its `attnWide`): the projections without FP8 rounding (the key
    /// row rounded as the server's `kvRow` does), then spans of 256 rows: each span's queries in f16 against its keys
    /// (the window before it and its own rows) and its picked compressed rows, the band mask, the sink and the softmax
    /// in one launch, the weighted rows as two products; then the inverse rope, the grouped `wo_a` on the stored bf16
    /// factor and `wo_b`. `picks`: the compressed rows so far, the pick table [t, count] int32 (-1 = none) and count.
    pub fn core_wide(&self, x: &Array, old: Option<&Array>, cos: &Array, sin: &Array, start: i32, picks: Option<(&Array, &Array, i32)>) -> Result<(Array, Array, Trace), Exception> {
        let t = x.shape()[0];
        let mut prof = if WIDE_PROF.with(|c| c.replace(false)) { Some(std::time::Instant::now()) } else { None };
        if std::env::var("DSV41_WIDE_DEBUG").is_ok() {
            eprintln!("[wide] {t} rows at {start}, picks {}", picks.map_or(0, |p| p.2));
        }
        let (h, d) = (self.n_heads, self.head_dim);
        let qr = rms_norm(&self.wq_a.project(x)?, &self.q_norm, self.norm_eps)?;
        let q = self.rope.apply(&self.wq_b.project(&qr)?.reshape(&[t, h, d])?, cos, sin, false)?;
        let kv_new = rms_norm(&self.wkv.project(x)?, &self.kv_norm, self.norm_eps)?.reshape(&[t, 1, d])?;
        let kv_new = self.rope.apply_quant_fp8(&kv_new, cos, sin, false)?.reshape(&[t, d])?;
        let kv_all = match old {
            Some(old) => concatenate_axis(&[old.clone(), kv_new.clone()], 0)?,
            None => kv_new.clone(),
        };
        let first = start + t - kv_all.shape()[0]; // the position of kv_all's first row
        let scale = (d as f64).powf(-0.5) as f32;
        // q carries the power of two under the scale (exact), so f16 scores stay within 2x of the logits
        let pow2 = 2f32.powi(scale.log2().floor() as i32);
        let qh = q.multiply(Array::from_slice(&[pow2], &[1]).as_dtype(q.dtype())?)?.as_dtype(Dtype::Float16)?;
        let kv16 = kv_all.as_dtype(Dtype::Float16)?;
        let (comp16, table, count) = match picks {
            Some((pooled, table, count)) if count > 0 && pooled.shape()[0] > 0 => (Some(pooled.as_dtype(Dtype::Float16)?), Some(table.as_dtype(Dtype::Int32)?), count),
            _ => (None, None, 0),
        };
        // The tile path: the decode attention launch (the server's, ported) over the prompt's rows, 16 rows a slot and
        // 8 slots a launch, each slot's window in a ring of window + 16 rows: each row reads its window and its picks
        // inside the launch, where the span path below writes and reads a gathered copy of every span's picks (about
        // 4 GB a layer at 8K rows). It needs every window row it reaches to be held (true unless the call's window
        // starts at a floor, as the CED tail's does), and its merge turns the heads back. `DSV41_WIDE_SPANS=1` keeps
        // the span path.
        let floor_free = first <= (start - (self.window - 1)).max(0);
        let check = std::env::var("DSV41_WIDE_CHECK").is_ok();
        // `attn_rows_wide` / `attn_rows_flash` clamp `lo = max(first, pos - window + 1)`, so large partial-prefix
        // SWA replay chunks (`t > window`, `old == None`, `start > 0`) stay on the fast tiled kernel while keeping
        // CED tails (`t == window`) on the existing span path unchanged.
        let can_wide = floor_free || (t > self.window && attn_wide_mode() > 0 && !check);
        let mut tiled = None;
        attn_prof(2, &[&q, &kv_new], &mut prof)?;
        if can_wide && std::env::var("DSV41_WIDE_SPANS").is_err() {
            // `DSV41_ABLATE_ATTN=core` (timing only, values wrong): zero heads in place of the tile path's attention
            // `coreq`: the query itself in place of the heads, so the query chain (wq_a, norm, wq_b, rope) still runs and
            // only the attention launches drop out (with `core`'s zeros MLX never computes the query at all)
            let tiles = if ablate("core") {
                Some(Array::zeros::<f32>(&[t, h, d])?.as_dtype(x.dtype())?)
            } else if ablate("coreq") {
                Some(q.as_dtype(x.dtype())?)
            } else {
                self.wide_tiles(&q, &kv_all, first, start, picks)?
            };
            if let Some(o) = tiles {
                if !check {
                    attn_prof(3, &[&o], &mut prof)?;
                    let out = self.wide_out(x, &o, cos, sin, false)?;
                    attn_prof(4, &[&out.0], &mut prof)?;
                    return Ok((out.0, kv_all, Trace { q, kv: kv_new, o, low: out.1 }));
                }
                tiled = Some(o);
            }
        }
        let sink = self.sink.reshape(&[1, h, 1])?;
        let scal = Array::from_slice(&[scale / pow2], &[1]);
        let span = 256;
        let mut outs = Vec::with_capacity(((t + span - 1) / span) as usize);
        let mut lo = 0;
        while lo < t {
            let hi = (lo + span).min(t);
            let n = hi - lo;
            let k_lo = (start + lo - (self.window - 1) - first).max(0);
            let k_hi = start + hi - first;
            let wk = k_hi - k_lo;
            let wp = (start + lo - first) - k_lo;
            let kw = kv16.index((k_lo..k_hi, ..));
            let qs = qh.index((lo..hi, .., ..));
            let lw = qs.reshape(&[n * h, d])?.matmul(kw.t())?; // [n h, wk]
            let meta = Array::from_slice(&[wp, self.window, wk, count], &[4]);
            let (lc, g, pk) = match (&comp16, &table) {
                (Some(c), Some(tb)) => {
                    let pk = tb.index((lo..hi, ..));
                    let safe = maximum(&pk, Array::from_slice(&[0i32], &[1]))?.reshape(&[-1])?;
                    let g = c.take_axis(&safe, 0)?.reshape(&[n, count, d])?; // [n, K, d]
                    (qs.matmul(g.swap_axes(1, 2)?)?, Some(g), pk) // [n, h, K]
                }
                _ => (lw.clone(), None, meta.clone()),
            };
            let nj = (wk + count + 127) / 128 * 4;
            let (pw, pc) = with_wide(|k, _| {
                let mut o = k.apply(
                    &[&lw, &lc, &pk, &sink, &meta, &scal],
                    &crate::fastk::Launch {
                        outputs: &[(&[n * h, wk], Dtype::Float16), (&[if count > 0 { n } else { 1 }, if count > 0 { h } else { 1 }, count.max(1)], Dtype::Float16)],
                        grid: [h * 32, n, 1],
                        threadgroup: [(h * 32).min(128), 1, 1],
                        ints: &[("NJ", nj)],
                        dtypes: &[("OT", Dtype::Float16)],
                        bools: &[],
                    },
                )?;
                let pc = o.pop().expect("pc");
                let pw = o.pop().expect("pw");
                Ok((pw, pc))
            })?;
            let mut o = pw.matmul(&kw)?.reshape(&[n, h, d])?;
            if let Some(g) = &g {
                o = o.add(pc.matmul(g)?)?;
            }
            outs.push(o);
            lo = hi;
        }
        let o = if outs.len() == 1 { outs.pop().expect("a span") } else { concatenate_axis(&outs, 0)? }.as_dtype(x.dtype())?; // [t, h, d]
        if let Some(ot) = &tiled {
            // DSV41_WIDE_CHECK: the tile path's heads against the span path's, both turned back
            let un = self.rope.apply(&o, cos, sin, true)?.as_dtype(Dtype::Float32)?;
            let dd = ot.as_dtype(Dtype::Float32)?.subtract(&un)?.abs()?;
            let (mx, mean, mag) = (dd.max(None)?, dd.mean(None)?, un.abs()?.mean(None)?);
            mlx_rs::transforms::eval([&mx, &mean, &mag])?;
            eprintln!("[wide-check] {t} rows at {start}: tile vs span heads: largest difference {:.3e}, mean {:.3e} (mean |head| {:.3e})", mx.item::<f32>(), mean.item::<f32>(), mag.item::<f32>());
        }
        let (y, low) = self.wide_out(x, &o, cos, sin, true)?;
        Ok((y, kv_all, Trace { q, kv: kv_new, o, low }))
    }

    /// `core_wide`'s output: the heads `o` [t, h, d] (turned back already unless `unrope`), the grouped low-rank
    /// projection on the stored factor and wo_b, no FP8 roundings (the server's flavour). Returns (y, low).
    fn wide_out(&self, x: &Array, o: &Array, cos: &Array, sin: &Array, unrope: bool) -> Result<(Array, Array), Exception> {
        let t = x.shape()[0];
        let (h, d) = (self.n_heads, self.head_dim);
        let un = if unrope { self.rope.apply(o, cos, sin, true)? } else { o.clone() };
        let g = self.o_groups;
        let in_g = h * d / g;
        let rank = self.wo_a16.shape()[0] / g;
        let xg = un.reshape(&[t, g, in_g])?.transpose_axes(&[1, 0, 2])?; // [g, t, in]
        let wg = self.wo_a16.reshape(&[g, rank, in_g])?;
        let low = xg.matmul(wg.swap_axes(1, 2)?)?.transpose_axes(&[1, 0, 2])?.reshape(&[t, g * rank])?.as_dtype(x.dtype())?;
        Ok((self.wo_b.project(&low)?, low))
    }

    /// The heads [t, h, d] of a prompt's rows on the decode attention launches (see `core_wide`'s tile path), turned
    /// back by the merge; None where the launch does not take the shapes.
    fn wide_tiles(&self, q: &Array, kv_all: &Array, first: i32, start: i32, picks: Option<(&Array, &Array, i32)>) -> Result<Option<Array>, Exception> {
        use crate::attn_fused::{fewest_splits, splits_for, AttnRow, Slot, SLOTS};
        let t = q.shape()[0];
        let (h, d) = (self.n_heads, self.head_dim);
        if d != crate::attn_fused::D || h % 16 != 0 {
            return Ok(None);
        }
        let (comp, table, k) = match picks {
            Some((pooled, table, count)) if count > 0 && pooled.shape()[0] > 0 => (Some(pooled.as_dtype(Dtype::Bfloat16)?), Some(table.as_dtype(Dtype::Int32)?), count),
            _ => (None, None, 0),
        };
        // `attn_fewest`: the fewest splits that hold the keys (5 of 128 for 640 keys, 1 for a window alone) instead of the
        // decode launch's ~32 keys a split (8 of 80 for 640 keys): fewer partials a row, full key tiles
        let Some(splits) = (if attn_fewest() { fewest_splits(self.window + k) } else { splits_for(self.window + k) }) else { return Ok(None) };
        let nc = comp.as_ref().map_or(0, |c| c.shape()[0]);
        if std::env::var("DSV41_WIDE_DEBUG").is_ok() {
            eprintln!("[wide-tiles] {t} rows at {start}: q {:?}, kv_all {:?} {:?}, picks {:?}, splits {splits}", q.dtype(), kv_all.dtype(), kv_all.shape(), picks.map(|p| (p.0.dtype(), p.1.dtype(), p.2)));
        }
        if let (Some(tb), true) = (&table, std::env::var("DSV41_PICK_OVERLAP").is_ok()) {
            // lab measurement: how many distinct picks a group of R consecutive rows has (a tiled kernel that shares a
            // group's keys reads the union once), against R x the picks a row
            let tb = tb.as_dtype(Dtype::Int32)?.contiguous()?;
            tb.eval()?;
            let v = tb.as_slice::<i32>();
            let rows = t as usize;
            let kk = k as usize;
            let mut line = format!("[pick-overlap] {t} rows at {start}, {k} picks a row, {nc} compressed rows:");
            for r in [1usize, 2, 4, 8, 16, 32] {
                let (mut sum, mut groups) = (0usize, 0usize);
                let mut seen = std::collections::HashSet::new();
                let mut g0 = 0;
                while g0 + r <= rows {
                    seen.clear();
                    for i in g0..g0 + r {
                        for &c in &v[i * kk..(i + 1) * kk] {
                            if c >= 0 {
                                seen.insert(c);
                            }
                        }
                    }
                    sum += seen.len();
                    groups += 1;
                    g0 += r * 7; // a sample of groups
                }
                if groups > 0 {
                    line.push_str(&format!(" | {r} rows: union {:.0} ({:.2} of {r} x {k})", sum as f64 / groups as f64, sum as f64 / groups as f64 / (r * kk) as f64));
                }
            }
            eprintln!("{line}");
        }
        let cap = self.window + 16;
        let scale = (d as f64).powf(-0.5) as f32;
        let q16 = q.as_dtype(Dtype::Bfloat16)?;
        let kv16 = kv_all.as_dtype(Dtype::Bfloat16)?;
        let sink = self.sink.reshape(&[h])?;
        let inv = match &self.inv_periods {
            Some(i) => i.clone(),
            None => self.rope.periods().negative()?,
        };
        // the direct path (`attn_wide`): blocks of rows a launch, each row's window read from kv16 itself
        let wide = |lo0: i32, hi0: i32| -> Result<Array, Exception> {
            // rows a launch (`DSV41_ATTN_WIDE_BLOCK`, default 512 since e19 with the fewest splits: 3.54 s against 3.55 at
            // 256 and 3.58-3.60 at 1,024; 256 was best with 8 splits): the partials of a block go to memory and back through
            // the merge, so a block's partials should stay cached. Warm 57K lab reads (ring path 3.72-3.74 s): blocks of
            // 64 rows 3.71-3.73, 128 3.68-3.69, 256 3.65-3.71, 512 3.71-3.72, 1,024 (168 MB of partials) 3.81.
            static BLOCK: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let block = *BLOCK.get_or_init(|| std::env::var("DSV41_ATTN_WIDE_BLOCK").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= 16).unwrap_or(512));
            let mut outs = Vec::new();
            let mut lo = lo0;
            while lo < hi0 {
                let hi = (lo + block).min(hi0);
                let pos: Vec<i32> = (lo..hi).map(|i| start + i).collect();
                let rows: Vec<AttnRow> = (lo..hi).map(|i| AttnRow { kpos: start + i, rpos: start + i, slot: 0, nc, trow: i - lo }).collect();
                let tb = table.as_ref().map(|tb| tb.index((lo..hi, ..)));
                let o = with_wide_fa(|fa| {
                    let p = fa.partials_wide(&q16.index((lo..hi, .., ..)), &pos, &kv16, first, comp.as_ref(), tb.as_ref(), nc, k, self.window, scale, splits)?;
                    if ablate("nomerge") {
                        // timing only: the first split's partial sums as the heads (the partials still computed)
                        return p.acc.index((.., .., 0, ..)).as_dtype(Dtype::Bfloat16);
                    }
                    fa.merge(&p, &rows, &sink, Some((&inv, self.rope.dim)), Dtype::Bfloat16)
                })?;
                outs.push(o);
                lo = hi;
            }
            Ok(if outs.len() == 1 { outs.pop().expect("one block") } else { concatenate_axis(&outs, 0)? })
        };
        // the one-pass path (`attn_wide` 2): blocks of 1,024 rows a launch (no partials to keep cached)
        let flash = |lo0: i32, hi0: i32| -> Result<Array, Exception> {
            let block = 1024;
            let mut outs = Vec::new();
            let mut lo = lo0;
            while lo < hi0 {
                let hi = (lo + block).min(hi0);
                let pos: Vec<i32> = (lo..hi).map(|i| start + i).collect();
                let tb = table.as_ref().map(|tb| tb.index((lo..hi, ..)));
                let o = with_wide_fa(|fa| fa.rows_flash(&q16.index((lo..hi, .., ..)), &pos, &kv16, first, comp.as_ref(), tb.as_ref(), nc, k, self.window, scale, splits, &sink, Some((&inv, self.rope.dim)), Dtype::Bfloat16))?;
                outs.push(o);
                lo = hi;
            }
            Ok(if outs.len() == 1 { outs.pop().expect("one block") } else { concatenate_axis(&outs, 0)? })
        };
        let check = std::env::var("DSV41_ATTN_WIDE_CHECK").is_ok();
        let mode = attn_wide_mode();
        if mode > 0 && !check {
            return Ok(Some(if mode == 2 { flash(0, t)? } else { wide(0, t)? }));
        }
        let (tile, per_launch) = (16, 16 * SLOTS as i32);
        let mut outs = Vec::with_capacity(((t + per_launch - 1) / per_launch) as usize);
        let mut lo = 0;
        while lo < t {
            let hi = (lo + per_launch).min(t);
            let (mut rings, mut tables, mut rows) = (Vec::new(), Vec::new(), Vec::new());
            let mut tlo = lo;
            while tlo < hi {
                let thi = (tlo + tile).min(hi);
                let p_end = start + thi - 1;
                let base = p_end + 1 - cap;
                // slot s holds the position of the ring's span that is s modulo its size (a position before kv_all's
                // first row repeats row 0: no row's window reaches it here)
                let perm: Vec<i32> = (0..cap).map(|slot| {
                    let p = base + (slot - base).rem_euclid(cap);
                    if p < first { 0 } else { p - first }
                }).collect();
                rings.push(kv16.take_axis(Array::from_slice(&perm, &[cap]), 0)?);
                if let Some(tb) = &table {
                    tables.push(tb.index((tlo..thi, ..)));
                }
                let si = rings.len() as i32 - 1;
                for i in 0..thi - tlo {
                    rows.push(AttnRow { kpos: start + tlo + i, rpos: start + tlo + i, slot: si, nc, trow: i });
                }
                tlo = thi;
            }
            let slots: Vec<Slot> = (0..rings.len()).map(|i| Slot { ring: &rings[i], comp: comp.as_ref(), topk: tables.get(i) }).collect();
            let o = with_wide_fa(|fa| {
                let p = fa.partials(&q16.index((lo..hi, .., ..)), &rows, &slots, k, self.window, cap, scale, splits)?;
                fa.merge(&p, &rows, &sink, Some((&inv, self.rope.dim)), Dtype::Bfloat16)
            })?;
            outs.push(o);
            lo = hi;
        }
        let ring_path = if outs.len() == 1 { outs.pop().expect("one launch") } else { concatenate_axis(&outs, 0)? };
        if check {
            // DSV41_ATTN_WIDE_CHECK: the direct path (or with `attn_wide` 2 the one-pass path) against the ring path
            let direct = if mode == 2 { flash(0, t)? } else { wide(0, t)? };
            let diff = direct.ne(&ring_path)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let big = direct.as_dtype(Dtype::Float32)?.subtract(ring_path.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
            mlx_rs::transforms::eval([&diff, &big])?;
            let mag = ring_path.as_dtype(Dtype::Float32)?.abs()?.max(None)?;
            mag.eval()?;
            eprintln!("[attn-wide-check] mode {mode}, {t} rows at {start}: {} of {} values differ from the ring path, largest {:.3e} (largest |value| {:.3e})", diff.item::<i32>(), ring_path.size(), big.item::<f32>(), mag.item::<f32>());
        }
        Ok(Some(ring_path))
    }

    pub fn core_fused_with(&self, fused: &crate::attn_fused::FusedAttn, x: &Array, old: Option<&Array>, cos: &Array, sin: &Array, start: i32, picks: Option<(&Array, &Array, i32)>, proj: Option<&Projected>) -> Result<(Array, Array, Trace), Exception> {
        use crate::attn_fused::{splits_for, AttnRow, Slot};
        let t = x.shape()[0];
        let (h, d) = (self.n_heads, self.head_dim);
        assert!((1..=16).contains(&t) && h % 16 == 0 && d == crate::attn_fused::D, "fused attention serves 1 to 16 rows of 512-wide heads");

        // queries and the new key/value rows, as `core_with`
        let (q, kv_new) = match proj {
            Some(p) => (p.q.clone(), p.kv_new.clone()),
            None => {
                let xq = quantize_activation(x)?;
                let qr = rms_norm(&self.wq_a.project(&xq)?, &self.q_norm, self.norm_eps)?;
                let q = self.wq_b.project(&quantize_activation(&qr)?)?.reshape(&[t, h, d])?;
                let kv_new = rms_norm(&self.wkv.project(&xq)?, &self.kv_norm, self.norm_eps)?.reshape(&[t, 1, d])?;
                (self.rope.apply(&q, cos, sin, false)?, self.rope.apply_quant_fp8(&kv_new, cos, sin, false)?.reshape(&[t, d])?)
            }
        };
        let kv_all = match old {
            Some(old) => concatenate_axis(&[old.clone(), kv_new.clone()], 0)?,
            None => kv_new.clone(),
        };

        // the ring: `kv_all` holds positions first .. start + t; slot s takes the one position among them that is s
        // modulo the ring's size (an unused slot repeats row 0, which no row's window reaches)
        let held = kv_all.shape()[0];
        let first = start + t - held;
        let cap = self.window + 16;
        let perm: Vec<i32> = (0..cap)
            .map(|slot| {
                let p = first + (slot - first).rem_euclid(cap);
                if p < start + t { p - first } else { 0 }
            })
            .collect();
        let ring = kv_all.take_axis(Array::from_slice(&perm, &[cap]), 0)?.as_dtype(Dtype::Bfloat16)?;
        let scale = (d as f64).powf(-0.5) as f32;
        let picks = picks.filter(|p| p.2 > 0 && p.0.shape()[0] > 0);
        let (comp, topk, k, nc) = match picks {
            Some((pooled, table, count)) => (Some(pooled.as_dtype(Dtype::Bfloat16)?), Some(table.clone()), count, pooled.shape()[0]),
            None => (None, None, 0, 0),
        };
        let rows: Vec<AttnRow> = (0..t).map(|i| AttnRow { kpos: start + i, rpos: start + i, slot: 0, nc, trow: i }).collect();
        let splits = splits_for(self.window + k).expect("window and picks within eight splits of 128 keys");
        // The server's flavour (`proj`: mlx-serve's input launches made the queries) takes its fused output launch
        // too: merge, inverse rope and the grouped MXFP8 wo_a in one dispatch, then wo_b on the unrounded `oa`, as
        // the server's chain does (`DSV41_WO_A_K6=0` keeps the steps below).
        if let (Some(_), Some((w8, s8)), false, true) = (proj, &self.wo_a8, ablate("heads") || ablate("out"), std::env::var("DSV41_WO_A_K6").map(|v| v != "0").unwrap_or(true)) {
            let p = fused.partials(&q.as_dtype(Dtype::Bfloat16)?, &rows, &[Slot { ring: &ring, comp: comp.as_ref(), topk: topk.as_ref() }], k, self.window, cap, scale, splits)?;
            let inv = match &self.inv_periods {
                Some(i) => i.clone(),
                None => self.rope.periods().negative()?,
            };
            let sink = self.sink.reshape(&[h])?;
            // the launch takes up to six rows: wider calls run it over tiles as even as they come, as the input
            // launches do, so a row's value does not depend on the call's width
            let tiles = (t + crate::wo_a::max_rows() - 1) / crate::wo_a::max_rows();
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut lo = 0;
            for i in 0..tiles {
                let n = t / tiles + i32::from(i < t % tiles);
                let pt = if tiles == 1 {
                    crate::attn_fused::Partials { acc: p.acc.clone(), m: p.m.clone(), l: p.l.clone(), splits: p.splits }
                } else {
                    crate::attn_fused::Partials { acc: p.acc.index((lo..lo + n, .., .., ..)), m: p.m.index((lo..lo + n, .., ..)), l: p.l.index((lo..lo + n, .., ..)), splits: p.splits }
                };
                match fused.wo_a_k6.run(&pt, &sink, start + lo, &inv, self.rope.dim, w8, s8, x.dtype())? {
                    Some(part) => parts.push(part),
                    None => break,
                }
                lo += n;
            }
            if parts.len() as i32 == tiles {
                let low = if parts.len() == 1 { parts.pop().expect("one tile") } else { concatenate_axis(&parts, 0)? };
                let y = self.wo_b.project(&low)?;
                return Ok((y, kv_all, Trace { q, kv: kv_new, o: low.clone(), low }));
            }
        }
        let o = if ablate("heads") {
            q.as_dtype(Dtype::Bfloat16)?
        } else {
            fused.heads(&q.as_dtype(Dtype::Bfloat16)?, &rows, &[Slot { ring: &ring, comp: comp.as_ref(), topk: topk.as_ref() }], k, self.window, cap, scale, splits, &self.sink.reshape(&[h])?, None)?
        };
        let o = o.as_dtype(x.dtype())?; // [t, h, d]
        if ablate("out") {
            let y = x.add(o.index((.., 0, 0..1)))?;
            return Ok((y, kv_all, Trace { q, kv: kv_new, o: o.clone(), low: o }));
        }

        // output: rotate back, round, grouped low-rank projection (as `core_with`). The products are `core_with`'s; the
        // launch reads the factor as stored (bf16) and sums in float32 in its own order, where the op chain multiplies a
        // transposed float32 view of it (134 MB a token a layer; `DSV41_WO_A_OPS=1` keeps that chain).
        let rounded = if ablate("unrope") { o.clone() } else { self.rope.apply_quant_fp8(&o, cos, sin, true)? };
        let low = if rounded.dtype() == Dtype::Bfloat16 && std::env::var("DSV41_WO_A_OPS").is_err() {
            let (e, sgs) = (self.wo_a16.shape()[0], 8);
            let xg = rounded.reshape(&[t, self.o_groups, h * d / self.o_groups])?;
            let out = fused.wo_a.apply(
                &[&xg, &self.wo_a16],
                &crate::fastk::Launch { outputs: &[(&[t, e], Dtype::Float32)], grid: [(e + sgs - 1) / sgs * 32, sgs * t, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("G", self.o_groups)], dtypes: &[], bools: &[] },
            )?;
            out[0].as_dtype(x.dtype())?
        } else {
            let grouped = rounded.as_dtype(Dtype::Float32)?.reshape(&[t, self.o_groups, 1, h * d / self.o_groups])?;
            grouped.matmul(&self.wo_a_t)?.as_dtype(x.dtype())?.reshape(&[t, -1])?
        };
        if ablate("wo_b") {
            // the low-rank rows tiled out to the stream's width (a share of the heads has fewer of them)
            let reps = (x.shape()[1] + low.shape()[1] - 1) / low.shape()[1];
            let y = mlx_rs::ops::tile(&low, &[1, reps])?.index((.., ..x.shape()[1]));
            return Ok((y, kv_all, Trace { q, kv: kv_new, o, low }));
        }
        let y = self.wo_b.project(&quantize_activation(&low)?)?;
        Ok((y, kv_all, Trace { q, kv: kv_new, o, low }))
    }
}

/// Turns the tokens of a key-source layer into "latent" key/value rows, one per `ratio` tokens
/// (reference `Compressor`). Ratio 1 is a projection and a norm. Ratio 2 pools each pair of tokens with a
/// per-channel softmax gate, in float32; an odd token left over at the end of a call waits in `Carry`.
pub struct Compressor {
    /// [dim, head_dim], as stored (bf16)
    pub wkv_t: Array,
    /// [dim, head_dim], as stored; only for ratio > 1
    pub wgate_t: Option<Array>,
    pub norm_weight: Array,
    pub ratio: i32,
    pub norm_eps: f32,
}

/// Projected rows of the tokens that did not fill a pooling group yet: (kv, gate), each [rest, head_dim] float32.
#[derive(Default, Clone)]
pub struct Carry(pub Option<(Array, Array)>);

impl Compressor {
    /// `x`: [tokens, dim] for positions `start..`. Returns the latent rows this call completes, if any:
    /// [completed, head_dim] in the dtype of `x`, for positions (start / ratio) * ratio, + ratio, ...
    pub fn forward(&self, x: &Array, start: i32, carry: &mut Carry) -> Result<Option<Array>, Exception> {
        if self.ratio == 1 {
            return self.pool(&x.matmul(&self.wkv_t)?, None, start, carry, x.dtype());
        }
        let x32 = x.as_dtype(Dtype::Float32)?;
        let kv = x32.matmul(&self.wkv_t)?;
        let gate = x32.matmul(self.wgate_t.as_ref().expect("a pooling compressor has a gate"))?;
        self.pool(&kv, Some(&gate), start, carry, x.dtype())
    }

    /// `forward` from the projection a fused launch made: [tokens, head_dim] (ratio 1), or the key/value columns then
    /// the gate's, [tokens, 2 head_dim] float32.
    pub fn forward_projected(&self, proj: &Array, start: i32, carry: &mut Carry, dtype: Dtype) -> Result<Option<Array>, Exception> {
        if self.ratio == 1 {
            return self.pool(proj, None, start, carry, dtype);
        }
        let d = proj.shape()[1] / 2;
        self.pool(&proj.index((.., ..d)), Some(&proj.index((.., d..))), start, carry, dtype)
    }

    /// Ratio 1: the latent rows of a decode batch's projections [n, head_dim] (`pool` without a gate).
    pub fn pool_rows(&self, kv: &Array) -> Result<Array, Exception> {
        rms_norm(kv, &self.norm_weight, self.norm_eps)
    }

    /// The latent rows of complete pooling groups [m, ratio, 2 head_dim] (key/value columns then the gate's) as `pool`
    /// makes them: the gate's softmax over a group weighs its rows.
    pub fn pool_groups(&self, groups: &Array, dtype: Dtype) -> Result<Array, Exception> {
        let d = groups.shape()[2] / 2;
        let kv = groups.index((.., .., ..d));
        let gate = groups.index((.., .., d..));
        let weights = mlx_rs::ops::softmax_axis(&gate, 1, None)?;
        let pooled = kv.multiply(weights)?.sum_axis(1, false)?.as_dtype(dtype)?;
        rms_norm(&pooled, &self.norm_weight, self.norm_eps)
    }

    fn pool(&self, kv: &Array, gate: Option<&Array>, start: i32, carry: &mut Carry, dtype: Dtype) -> Result<Option<Array>, Exception> {
        let r = self.ratio;
        let Some(gate) = gate else {
            return Ok(Some(rms_norm(kv, &self.norm_weight, self.norm_eps)?));
        };
        let (mut kv, mut gate) = (kv.clone(), gate.clone());
        let rem = start % r;
        if rem > 0 {
            let (old_kv, old_gate) = carry.0.as_ref().expect("an odd start needs the carried rows");
            kv = concatenate_axis(&[old_kv.index((..rem, ..)), kv], 0)?;
            gate = concatenate_axis(&[old_gate.index((..rem, ..)), gate], 0)?;
        }
        let rows = kv.shape()[0];
        let cutoff = rows / r * r;
        carry.0 = Some((kv.index((cutoff.., ..)), gate.index((cutoff.., ..))));
        if cutoff == 0 {
            return Ok(None);
        }
        let d = kv.shape()[1];
        let grouped = kv.index((..cutoff, ..)).reshape(&[cutoff / r, r, d])?;
        let weights = mlx_rs::ops::softmax_axis(&gate.index((..cutoff, ..)).reshape(&[cutoff / r, r, d])?, 1, None)?;
        let pooled = grouped.multiply(weights)?.sum_axis(1, false)?.as_dtype(dtype)?;
        Ok(Some(rms_norm(&pooled, &self.norm_weight, self.norm_eps)?))
    }
}

/// What the compressed-key layers hand to each other during one pass over the layers (the reference's
/// `shared` dict): the compressed rows of the last key-source layer and the row choice of the last index source.
#[derive(Default)]
pub struct Shared {
    /// [rows, head_dim], the rounded compressed key/value rows up to the current position
    pub kv: Option<Array>,
    /// ADR 0007: when the KV-source layer holds Tier A (NVFP4 RAM) or Tier B (Paged NVMe) rows,
    /// hands down the active tiered backing instead of materializing the full BF16 history.
    pub tiered_kv: Option<ominix_ops::active_kv::ActiveTieredRows>,
    /// ADR 0007: cached `(gathered_bf16_scratch, remapped_picks)` produced on each index-source
    /// layer so downstream non-indexer layers reuse it with zero extra gather launches.
    pub gathered: Option<(Array, Array)>,
    /// [rows, index_dim], the rounded index keys of the same rows (what index-source layers score against)
    pub index_keys: Option<Array>,
    /// (table [queries * count] of chosen compressed rows per query, -1 for empty, empties first; count)
    pub chosen: Option<(Vec<i32>, i32)>,
    /// The same choice as an array [queries, count] int32 (-1 for empty, in any place), for the fused launches. When
    /// the pick itself ran on the GPU (`TopK`), `chosen` is `None`: nothing waited for the scores.
    pub picks: Option<(Array, i32)>,
    /// The candidate source's choice of blocks for this call's queries, [queries, blocks] bool (None: every block).
    pub cand: Option<Array>,
    /// With the k4 pick (`SparseAttention::pick_k4`): the candidate source's blocks [queries, kb] int32, ascending,
    /// -1 padded, which the later index layers' scores are gathered to (None: every block, or the chain's `cand`).
    pub cand_ids: Option<Array>,
    /// In a stacked batch: `kv` in bf16.
    pub kv16: Option<Array>,
}

impl Shared {
    #[inline]
    pub fn kv_nrows(&self) -> i32 {
        if let Some(ref t) = self.tiered_kv {
            t.used
        } else {
            self.kv.as_ref().map_or(0, |a| a.shape()[0])
        }
    }
}

/// Append-only rows on the GPU (mlx-serve's `Rows`, `deepseek_v41.zig`): a buffer growing by a quarter. `put` writes
/// rows with a slice update at a row (in place once nothing else holds the buffer: MLX donates it); the rows in use go
/// out as fresh views, and a state never keeps one, so the next update can be in place. A rollback only moves the end.
///
/// ADR 0007 extension: when `tiered` is active (KV-source layers under `OMINIX_ACTIVE_FP4_KV=1` /
/// `DSV41_ACTIVE_FP4_KV=1` or `*_ACTIVE_NVME_KV_DIR`), completed blocks spill losslessly (0-bit-diff NVFP4 `gs=16`,
/// `3.56×` smaller) to Tier A RAM and optionally Tier B Paged NVMe while Pure-L1 sessions incur zero overhead.
#[derive(Clone, Default)]
pub struct Rows {
    buf: Option<Array>,
    used: i32,
    pub tiered: Option<ominix_ops::active_kv::ActiveTieredRows>,
}

impl Rows {
    /// Rows holding exactly `a` (all its rows in use; the first `put` past them grows the buffer).
    pub fn of(a: Option<Array>) -> Self {
        let used = a.as_ref().map_or(0, |a| a.shape()[0]);
        Self { buf: a, used, tiered: None }
    }

    #[inline]
    pub fn is_pure_l1(&self) -> bool {
        self.tiered.as_ref().is_none_or(|t| t.is_pure_l1())
    }

    pub fn used(&self) -> i32 {
        self.used
    }

    /// Resident RAM bytes (counts Tier A packed NVFP4 + hot L1 tail; Tier B NVMe counts 0 RAM).
    pub fn ram_bytes(&self) -> usize {
        if let Some(ref t) = self.tiered {
            t.ram_bytes()
        } else {
            self.buf.as_ref().map_or(0, |a| a.nbytes())
        }
    }

    /// The rows in use, [used, width] (a view of the buffer); None before the first rows.
    /// Transparently reconstructs full BF16 from Tier A/B when needed (cold snapshots, LMKDN, short-ctx).
    pub fn view(&self) -> Option<Array> {
        self.head(self.used)
    }

    /// The first `n` rows in use (possibly none: [0, width]); None before the first rows.
    pub fn head(&self, n: i32) -> Option<Array> {
        if let Some(ref t) = self.tiered {
            let n = n.clamp(0, self.used);
            let full = t.materialize_bf16().ok()??;
            return Some(if n == full.shape()[0] { full } else { full.index((..n, ..)) });
        }
        let b = self.buf.as_ref()?;
        let n = n.clamp(0, self.used);
        Some(if n == b.shape()[0] { b.clone() } else { b.index((..n, ..)) })
    }

    /// The buffer itself (what a step leaves to evaluate) for pure-L1 rows.
    pub fn buffer(&self) -> Option<&Array> {
        self.buf.as_ref()
    }

    /// All GPU-resident buffers to evaluate (Pure-L1 buffer, or Tier A packed + L1 hot tail).
    pub fn buffers(&self) -> Vec<&Array> {
        if let Some(ref t) = self.tiered {
            let mut v = Vec::with_capacity(2);
            if let Some(ref p) = t.tier_a_packed {
                v.push(p);
            }
            if let Some(ref h) = t.hot_tail {
                v.push(h);
            }
            v
        } else {
            self.buf.iter().collect()
        }
    }

    /// Keeps the first `n` rows: nothing moves but the end.
    pub fn cut(&mut self, n: i32) {
        let clamped = self.used.min(n.max(0));
        if let Some(ref mut t) = self.tiered {
            t.cut(clamped);
            self.used = t.used;
        } else {
            self.used = clamped;
        }
    }

    /// Keeps rows [0, at) and writes `x` [m, width] from row `at` on (Pure-L1 path).
    pub fn put(&mut self, at: i32, x: &Array) -> Result<(), Exception> {
        if self.tiered.is_some() {
            return self.put_active(at, x);
        }
        let at = at.clamp(0, self.used);
        let (m, width) = (x.shape()[0], x.shape()[1]);
        if m == 0 {
            self.used = at;
            return Ok(());
        }
        let end = at + m;
        let fits = self.buf.as_ref().is_some_and(|b| b.shape()[0] >= end && b.shape()[1] == width && b.dtype() == x.dtype());
        if !fits {
            let cap = self.buf.as_ref().map_or(0, |b| b.shape()[0]);
            let cap = ((cap + cap / 4).max(end).max(256) + 255) / 256 * 256;
            let mut z = mlx_rs::ops::zeros_dtype(&[cap, width], x.dtype())?;
            if at > 0 {
                let old = self.head(at).ok_or_else(|| Exception::custom("rows to keep without a buffer"))?;
                let old = if old.dtype() == x.dtype() { old } else { old.as_dtype(x.dtype())? };
                z = slice_rows(&z, &old, 0)?;
            }
            self.buf = Some(z);
        }
        let b = self.buf.take().ok_or_else(|| Exception::custom("no row buffer"))?;
        // the update holds the old buffer alone once `b` goes: MLX can then write it in place
        let up = slice_rows(&b, x, at)?;
        drop(b);
        self.buf = Some(up);
        self.used = end;
        Ok(())
    }

    /// ADR 0007 KV-source write path: stays 100% Pure-L1 until `active_fp4_enabled()` triggers
    /// spill beyond `hot_tail + block_rows`, then losslessly packs completed blocks into Tier A
    /// NVFP4 RAM (`288 B/row`, 0-bit-diff) and optionally spills oldest pages to Tier B NVMe.
    pub fn put_active(&mut self, at: i32, x: &Array) -> Result<(), Exception> {
        use ominix_ops::active_kv::{
            active_fp4_enabled, active_hot_tail_rows, active_spill_block_rows,
            force_active_sparse_kv, global_active_nvme_store, ActiveTieredRows,
        };
        let active_on = active_fp4_enabled() || self.tiered.is_some();
        if !active_on {
            return self.put(at, x);
        }
        let width = x.shape()[1];
        if width % 16 != 0 {
            return self.put(at, x);
        }
        let hot_tail = active_hot_tail_rows();
        let block_rows = active_spill_block_rows();
        let end_est = at.clamp(0, self.used) + x.shape()[0];
        if self.tiered.is_none() && end_est < hot_tail + block_rows {
            return self.put(at, x);
        }

        // Promote existing Pure-L1 buffer into ActiveTieredRows on first crossing
        if self.tiered.is_none() {
            let store = global_active_nvme_store();
            let mut tr = ActiveTieredRows::new(width, 0, 0, store);
            if let Some(old_view) = self.head(at.clamp(0, self.used)) {
                if old_view.shape()[0] > 0 {
                    tr.append(&old_view, None)?;
                }
            }
            self.buf = None;
            self.tiered = Some(tr);
        }

        let tr = self.tiered.as_mut().expect("tiered initialized");
        let clamped_at = at.clamp(0, tr.used);
        if clamped_at < tr.used {
            tr.cut(clamped_at);
        }
        tr.append(x, None)?;
        tr.maybe_spill_to_tier_a(hot_tail, block_rows)?;
        if tr.nvme_store.is_some() {
            let max_tier_a_rows = if force_active_sparse_kv() {
                block_rows
            } else {
                std::env::var("DSV41_ACTIVE_TIER_A_MAX_ROWS")
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .unwrap_or(16_384)
            };
            let _ = tr.spill_tier_a_to_nvme(max_tier_a_rows)?;
        }
        self.used = tr.used;
        Ok(())
    }

    /// Compacts a newly loaded Pure-L1 buffer into Tier A NVFP4 RAM (and optionally Tier B NVMe)
    /// when `active_fp4_enabled()` is on and row count exceeds `hot_tail + block_rows`.
    pub fn maybe_compact_active(&mut self) -> Result<(), Exception> {
        use ominix_ops::active_kv::{
            active_fp4_enabled, active_hot_tail_rows, active_spill_block_rows,
            force_active_sparse_kv, global_active_nvme_store, ActiveTieredRows,
        };
        if !active_fp4_enabled() || self.tiered.is_some() {
            return Ok(());
        }
        let Some(view) = self.view() else {
            return Ok(());
        };
        let nrows = view.shape()[0];
        let width = view.shape()[1];
        if width % 16 != 0 {
            return Ok(());
        }
        let hot_tail = active_hot_tail_rows();
        let block_rows = active_spill_block_rows();
        if nrows < hot_tail + block_rows {
            return Ok(());
        }
        let store = global_active_nvme_store();
        let mut tr = ActiveTieredRows::new(width, 0, 0, store);
        tr.append(&view, None)?;
        tr.maybe_spill_to_tier_a(hot_tail, block_rows)?;
        if tr.nvme_store.is_some() {
            let max_tier_a_rows = if force_active_sparse_kv() {
                block_rows
            } else {
                std::env::var("DSV41_ACTIVE_TIER_A_MAX_ROWS")
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .unwrap_or(16_384)
            };
            let _ = tr.spill_tier_a_to_nvme(max_tier_a_rows)?;
        }
        self.buf = None;
        self.used = tr.used;
        self.tiered = Some(tr);
        Ok(())
    }
}

/// `buf` with rows [at, at + m) replaced by `x` [m, width] (`mlx_slice_update`).
fn slice_rows(buf: &Array, x: &Array, at: i32) -> Result<Array, Exception> {
    let (m, w) = (x.shape()[0], x.shape()[1]);
    let (start, stop, strides) = ([at, 0], [at + m, w], [1i32, 1]);
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        if mlx_sys::mlx_slice_update(&mut res, buf.as_ptr(), x.as_ptr(), start.as_ptr(), 2, stop.as_ptr(), 2, strides.as_ptr(), 2, stream.as_ptr()) != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("slice_update of a row buffer failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// What a compressed-key layer keeps between calls.
#[derive(Default, Clone)]
pub struct SparseState {
    pub window: WindowState,
    /// Key-source layers: tokens waiting for their pooling group, the compressed rows and index keys so far.
    pub carry: Carry,
    pub kv: Rows,
    pub index_keys: Rows,
    /// In a stacked batch: `kv` in bf16 (what the attention launch reads), grown with it.
    pub kv16: Rows,
}

/// The small extra attention an index-source layer uses to choose compressed rows (reference `Indexer`):
/// 32 heads of 128 score every visible compressed row, and each query keeps its best `index_topk`.
pub struct Indexer {
    pub wq_b: Packed,
    /// [dim, heads], as stored (bf16)
    pub weights_proj_t: Array,
    /// Key-source layers only: [head_dim, index_dim] as stored, and the key norm's gain.
    pub wk_t: Option<Array>,
    pub k_norm: Option<Array>,
    pub heads: i32,
    pub dim: i32,
}

impl Indexer {
    /// Index keys of new compressed rows (`latent`, [rows, head_dim]) at positions `first, first + ratio, ...`.
    /// `keys` for rows at their own positions (a batch's newly completed groups).
    pub fn keys_at(&self, latent: &Array, firsts: &[i32], rope: &Rope, norm_eps: f32) -> Result<Array, Exception> {
        let n = latent.shape()[0];
        let k = rms_norm(&latent.matmul(self.wk_t.as_ref().expect("key-source indexer"))?, self.k_norm.as_ref().expect("key norm"), norm_eps)?;
        let (cos, sin) = rope.table(firsts.iter().copied());
        rope.apply_quant_fp4(&k.reshape(&[n, 1, self.dim])?, &cos, &sin, false, 32, false)?.reshape(&[n, self.dim])
    }

    pub fn keys(&self, latent: &Array, first: i32, ratio: i32, rope: &Rope, norm_eps: f32) -> Result<Array, Exception> {
        let n = latent.shape()[0];
        let k = rms_norm(&latent.matmul(self.wk_t.as_ref().expect("key-source indexer"))?, self.k_norm.as_ref().expect("key norm"), norm_eps)?;
        let (cos, sin) = rope.table((0..n).map(|i| first + i * ratio));
        rope.apply_quant_fp4(&k.reshape(&[n, 1, self.dim])?, &cos, &sin, false, 32, false)?.reshape(&[n, self.dim])
    }

    /// Scores of every compressed row for every query, [queries, rows] float32 (values on the bf16 grid),
    /// with -inf where the row is not complete yet at the query's position. Reference arithmetic:
    /// bf16(sum over heads of bf16(relu(bf16(q . k)) * w)).
    pub fn scores(&self, x: &Array, qr: &Array, keys: &Array, start: i32, ratio: i32, rope: &Rope) -> Result<Array, Exception> {
        let t = x.shape()[0];
        let (cos, sin) = rope.table(start..start + t);
        let q = self.wq_b.project(&quantize_activation(qr)?)?.reshape(&[t, self.heads, self.dim])?;
        let q = rope.apply_quant_fp4(&q, &cos, &sin, false, 32, false)?.as_dtype(Dtype::Float32)?;
        self.scores_from(&x.matmul(&self.weights_proj_t)?, &q, keys, start, ratio)
    }

    /// `scores` from the head weights before scaling (`x weights_proj`, [t, heads]) and the indexer's query
    /// ([t, heads, dim] float32, roped and FP4-rounded): what the fused launches leave.
    pub fn scores_from(&self, iw: &Array, q: &Array, keys: &Array, start: i32, ratio: i32) -> Result<Array, Exception> {
        let t = q.shape()[0];
        let rows = keys.shape()[0];
        let round = |a: Array| -> Result<Array, Exception> { a.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32) };
        let scale = f32s(((self.dim as f64).powf(-0.5) * (self.heads as f64).powf(-0.5)) as f32);
        let weights = round(iw.as_dtype(Dtype::Float32)?.multiply(scale)?)?; // [t, heads]
        let dots = round(q.matmul(keys.as_dtype(Dtype::Float32)?.t())?)?; // [t, heads, rows]
        let terms = round(maximum(&dots, f32s(0.0))?.multiply(weights.expand_dims(-1)?)?)?;
        let scores = round(terms.sum_axis(1, false)?)?;
        let visible: Vec<bool> = (0..t).flat_map(|query| (0..rows).map(move |row| row < (start + query + 1) / ratio)).collect();
        r#where(Array::from_slice(&visible, &[t, rows]), &scores, f32s(f32::NEG_INFINITY))
    }

    /// `scores_f32` as mlx-serve computes a wide block's (`indexScoresTiled`, `idx_tile.metal` copied unchanged): one
    /// launch, a threadgroup a query row and 32 keys, every head's dots on the simdgroup matrix units in float32, then
    /// relu, weight and the sum over heads in registers, invisible rows -inf; no [rows, heads, keys] dots in memory.
    /// None where the kernel does not take the shapes (mlx-serve's test), or with `DSV41_IDX_TILE=0`.
    pub fn scores_tiled(&self, iw: &Array, q: &Array, keys: &Array, start: i32, ratio: i32) -> Result<Option<Array>, Exception> {
        let (t, ih, ihd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let nb = keys.shape()[0];
        if t <= 16 || nb == 0 || ih % 8 != 0 || ih > 128 || ihd % 8 != 0 || std::env::var("DSV41_IDX_TILE").map(|v| v == "0").unwrap_or(false) {
            return Ok(None);
        }
        if ablate("idx") {
            // timing only (`DSV41_ABLATE_ATTN=idx`, values wrong): no index scores (zeros), so a read's time without the
            // tile kernel is the ceiling of a faster one
            return Ok(Some(Array::zeros::<f32>(&[t, nb])?));
        }
        let wscale = ((self.dim as f64).powf(-0.5) * (self.heads as f64).powf(-0.5)) as f32;
        let nax = idx_nax();
        if nax > 0 && ih == 32 && ihd == 128 {
            // the matrix-unit kernels (`idx_nax.metal`, `idx_nax2.metal`): bf16 operands (exact: both are FP4-rounded),
            // float32 sums
            let v2 = nax == 2;
            return IDX_NAX_K.with(|k| -> Result<Option<Array>, Exception> {
                let mut k = k.borrow_mut();
                let slot = &mut k[v2 as usize];
                if slot.is_none() {
                    *slot = Some(if v2 {
                        crate::fastk::MetalKernel::new("dsv41_index_nax2", &["q", "keys", "w", "meta", "wsc"], &["scores"], include_str!("kernels/idx_nax2.metal"), include_str!("kernels/gather_qmm_nax_header.metal"))?
                    } else {
                        crate::fastk::MetalKernel::new("dsv41_index_nax", &["q", "keys", "w", "meta", "wsc"], &["scores"], include_str!("kernels/idx_nax.metal"), include_str!("kernels/gather_qmm_nax_header.metal"))?
                    });
                }
                let grid = if v2 { [(nb + 127) / 128 * 128, (t + 3) / 4, 1] } else { [(nb + 127) / 128 * 128, t, 1] };
                let out = slot.as_ref().expect("idx_nax").apply(
                    &[&q.as_dtype(Dtype::Bfloat16)?, &keys.as_dtype(Dtype::Bfloat16)?, iw, &Array::from_slice(&[start, ratio], &[2]), &Array::from_slice(&[wscale], &[1])],
                    &crate::fastk::Launch {
                        outputs: &[(&[t, nb], Dtype::Float32)],
                        grid,
                        threadgroup: [128, 1, 1],
                        ints: &[],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[],
                    },
                )?;
                Ok(out.into_iter().next())
            });
        }
        let kt = 32; // float32 keys: the staged tile stays at 16 KB
        IDX_TILE.with(|k| -> Result<Option<Array>, Exception> {
            let mut k = k.borrow_mut();
            if k.is_none() {
                *k = Some(crate::fastk::MetalKernel::new("dsv41_index_tile", &["q", "keys", "w", "meta", "wsc"], &["scores"], include_str!("kernels/idx_tile.metal"), "")?);
            }
            let out = k.as_ref().expect("idx_tile").apply(
                &[&q.as_dtype(Dtype::Float32)?, &keys.as_dtype(Dtype::Float32)?, iw, &Array::from_slice(&[start, ratio], &[2]), &Array::from_slice(&[wscale], &[1])],
                &crate::fastk::Launch {
                    outputs: &[(&[t, nb], Dtype::Float32)],
                    grid: [(nb + kt - 1) / kt * 128, t, 1],
                    threadgroup: [128, 1, 1],
                    ints: &[("IH", ih), ("IHD", ihd), ("KT", kt)],
                    dtypes: &[("T", Dtype::Float32)],
                    bools: &[],
                },
            )?;
            Ok(out.into_iter().next())
        })
    }

    /// `scores_from` in float32 throughout (the server's wide scores: no bf16 rounding of the weights, dots, terms or
    /// sum).
    pub fn scores_f32(&self, iw: &Array, q: &Array, keys: &Array, start: i32, ratio: i32) -> Result<Array, Exception> {
        let t = q.shape()[0];
        let rows = keys.shape()[0];
        let scale = f32s(((self.dim as f64).powf(-0.5) * (self.heads as f64).powf(-0.5)) as f32);
        let weights = iw.as_dtype(Dtype::Float32)?.multiply(scale)?; // [t, heads]
        let dots = q.matmul(keys.as_dtype(Dtype::Float32)?.t())?; // [t, heads, rows]
        let scores = maximum(&dots, f32s(0.0))?.multiply(weights.expand_dims(-1)?)?.sum_axis(1, false)?;
        let visible: Vec<bool> = (0..t).flat_map(|query| (0..rows).map(move |row| row < (start + query + 1) / ratio)).collect();
        r#where(Array::from_slice(&visible, &[t, rows]), &scores, f32s(f32::NEG_INFINITY))
    }

    /// The best `count` rows per query by score, ties to the lower row, as a table sorted ascending with
    /// the empty slots (-1) first. `scores`: [queries, rows] with -inf for rows that cannot be chosen.
    pub fn choose(scores: &Array, count: i32) -> Result<Vec<i32>, Exception> {
        scores.eval()?;
        let (t, rows) = (scores.shape()[0] as usize, scores.shape()[1] as usize);
        let count = count as usize;
        let values: &[f32] = scores.as_slice();
        let mut table = vec![-1i32; t * count];
        let mut order: Vec<usize> = Vec::with_capacity(rows);
        for query in 0..t {
            let row_scores = &values[query * rows..(query + 1) * rows];
            order.clear();
            order.extend((0..rows).filter(|&r| row_scores[r] > f32::NEG_INFINITY));
            order.sort_by(|&a, &b| row_scores[b].partial_cmp(&row_scores[a]).unwrap().then(a.cmp(&b)));
            order.truncate(count);
            order.sort_unstable();
            let empty = count - order.len();
            for (slot, &row) in order.iter().enumerate() {
                table[query * count + empty + slot] = row as i32;
            }
        }
        Ok(table)
    }
}

/// Attention of the layers with compressed keys (compress ratio 1 or 2): the sliding window plus, per
/// query, up to `index_topk` compressed rows. Key-source layers produce the compressed rows; index-source
/// layers choose rows; the other layers reuse both from `Shared`.
///
/// Limits of this port: layer 20's candidate blocks (which narrow what the later index layers score once
/// there are more than 2048 * 8 compressed rows, i.e. beyond 16,384 tokens) are not ported, and scoring is
/// done for all queries of a call at once (memory grows with queries x rows).
pub struct SparseAttention {
    pub base: WindowAttention,
    pub compressor: Option<Compressor>,
    pub indexer: Option<Indexer>,
    pub ratio: i32,
    pub index_topk: i32,
    /// The model's candidate blocks past `block x topk_blocks` compressed rows (`candidate_source_layer_id` and the
    /// index sources after it): None for the other layers.
    pub candidate: Option<Candidate>,
}

/// Candidate blocks (mlx-serve's `dsv41_candidate_*`): the candidate source groups the index scores in blocks of
/// `block` rows and keeps each query's `topk_blocks` best blocks (the block of its newest row pinned); the index sources
/// after it score only inside them. Below `block x topk_blocks` rows every block is kept.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub block: i32,
    pub topk_blocks: i32,
    /// This layer chooses the blocks; else it reads the choice.
    pub source: bool,
}

/// Host time of the batched layer's parts, in ns, summed (`--sessions` prints it a step): projections, compressor,
/// pick, ring, launches (attention and output), expert half; then (every layer) MLX's encoding in `async_eval` and
/// the waits for the Engram reads.
pub static BATCH_HOST_NS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

pub fn host_add(part: usize, since: std::time::Instant) {
    BATCH_HOST_NS[part].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `DSV41_PROMPT_PROFILE=1`: a wide (prompt) attention call's stages evaluated alone and timed, ns summed:
/// compressor (pooled rows, index keys), index pick, projections, the weighted sums (tiles), the output projections.
pub static ATTN_STAGE_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

thread_local! {
    /// Set by a profiled sparse call for the `core_wide` it makes next.
    static WIDE_PROF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `Indexer::scores_tiled`'s launch.
    static IDX_TILE: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
}

fn attn_prof(stage: usize, arrays: &[&Array], t: &mut Option<std::time::Instant>) -> Result<(), Exception> {
    if let Some(t0) = t {
        mlx_rs::transforms::eval(arrays.iter().copied())?;
        ATTN_STAGE_NS[stage].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        *t = Some(std::time::Instant::now());
    }
    Ok(())
}

fn attn_prof_start(t: i32, arrays: &[&Array]) -> Result<Option<std::time::Instant>, Exception> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if t > 16 && *ON.get_or_init(|| std::env::var("DSV41_PROMPT_PROFILE").is_ok()) {
        mlx_rs::transforms::eval(arrays.iter().copied())?;
        return Ok(Some(std::time::Instant::now()));
    }
    Ok(None)
}

/// One session's window ring for a decode row at `pos`: its kept rows `old` and the new row (as `core_fused_with`
/// builds it), the rows it keeps for the next step.
fn ring_one(window: i32, old: Option<&Array>, kv_new: &Array, pos: i32) -> Result<(Array, Array), Exception> {
    let kv_all = match old {
        Some(old) => concatenate_axis(&[old.clone(), kv_new.clone()], 0)?,
        None => kv_new.clone(),
    };
    let held = kv_all.shape()[0];
    let first = pos + 1 - held;
    let cap = window + 16;
    let perm: Vec<i32> = (0..cap).map(|slot| {
        let p = first + (slot - first).rem_euclid(cap);
        if p <= pos { p - first } else { 0 }
    }).collect();
    let ring = kv_all.take_axis(Array::from_slice(&perm, &[cap]), 0)?.as_dtype(Dtype::Bfloat16)?;
    let keep = kv_all.index(((held - window).max(0).., ..));
    Ok((ring, keep))
}

/// The weighted sums of a batch's rows, one session a slot and eight a launch, turned back by the merge, then the
/// grouped low-rank projection on the stored factor and wo_b (no FP8 roundings): [n, dim]. `slots[s]` = (ring,
/// compressed rows, pick table [1, k]) of row s; `k` the same for every row.
/// Tile `attend_blocks` (DSpark draft stages) across slots up to `wo_a::max_rows()` instead of one small non-NAX
/// launch per slot (`draft_wo_a_tile` switch, `DSV41_DRAFT_WO_A_TILE=1`, default off).
pub static DRAFT_WO_A_TILE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn draft_wo_a_tile() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DRAFT_WO_A_TILE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DRAFT_WO_A_TILE").map(|v| v != "0").unwrap_or(false);
            DRAFT_WO_A_TILE.store(on as u8, Relaxed);
            on
        }
    }
}

/// Use `fewest_splits` (5 sparse / 1 window instead of 8 / 4) for multi-row decode (`rows >= 4`), cutting float32
/// partial traffic (`dec_few_splits` switch, `DSV41_DEC_FEW_SPLITS=1`, default off).
pub static DEC_FEW_SPLITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn dec_few_splits() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DEC_FEW_SPLITS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DEC_FEW_SPLITS").map(|v| v != "0").unwrap_or(false);
            DEC_FEW_SPLITS.store(on as u8, Relaxed);
            on
        }
    }
}

/// Eliminate redundant `st.kv16` duplicate compressed-KV buffer when `st.kv` is already `Bfloat16` (`no_kv16` switch,
/// `DSV41_NO_KV16=1`, default off). Saves 256-650 MB copy per admit, 8-24 lazy SliceUpdates per round, and ~1.8 GB RAM.
pub static NO_KV16: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn no_kv16() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match NO_KV16.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            // e21 default on: 4-Mac ABBA +4.18% wall / +3.82% own at 5x73K, 100% bit-exact, saves ~1.8 GB/rank.
            let on = std::env::var("DSV41_NO_KV16").map(|v| v != "0").unwrap_or(true);
            NO_KV16.store(on as u8, Relaxed);
            on
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_rows(base: &WindowAttention, f: &crate::attn_fused::FusedAttn, q: &Array, pos: &[i32], rings: &[Array], stacked: Option<(&Array, &[i32])>, comps: &[Option<Array>], tables: &[Option<Array>], k: i32, x_dtype: Dtype) -> Result<Array, Exception> {
    use crate::attn_fused::{fewest_splits, splits_for, AttnRow, Slot, SLOTS};
    let n = pos.len();
    let (h, d) = (base.n_heads, base.head_dim);
    let cap = base.window + 16;
    let scale = (d as f64).powf(-0.5) as f32;
    let splits = if dec_few_splits() && n >= 4 {
        fewest_splits(base.window + k)
    } else {
        splits_for(base.window + k)
    }
    .ok_or_else(|| Exception::custom("window and picks past eight splits"))?;
    let inv = match &base.inv_periods {
        Some(i) => i.clone(),
        None => base.rope.periods().negative()?,
    };
    let sink = base.sink.reshape(&[h])?;
    let q16 = q.as_dtype(Dtype::Bfloat16)?;
    let (mut outs, mut lows) = (Vec::new(), Vec::new());
    let mut lo = 0;
    while lo < n {
        let hi = (lo + SLOTS).min(n);
        let rows: Vec<AttnRow> = (lo..hi).map(|s| AttnRow { kpos: pos[s], rpos: pos[s], slot: (s - lo) as i32, nc: comps[s].as_ref().map_or(0, |c| c.shape()[0]), trow: 0 }).collect();
        let slots: Vec<Slot> = (lo..hi).map(|s| Slot { ring: stacked.map_or_else(|| &rings[s], |(r, _)| r), comp: comps[s].as_ref(), topk: tables[s].as_ref() }).collect();
        let qs = if lo == 0 && hi == n { q16.clone() } else { q16.index((lo as i32..hi as i32, .., ..)) };
        let p = match stacked {
            Some((ring, off)) => f.partials_stacked(&qs, &rows, ring, &off[lo..hi], &slots, k, base.window, cap, scale, splits)?,
            None => f.partials(&qs, &rows, &slots, k, base.window, cap, scale, splits)?,
        };
        if lo == 0 {
            crate::model::RankModel::trace_sub(&p.acc)?;
            crate::model::RankModel::trace_sub(&p.m)?;
            crate::model::RankModel::trace_sub(&p.l)?;
        }
        // the fused output launch over tiles of up to six rows, each row at its own position (the same arithmetic as
        // a session decoding alone); the merge and the grouped product where wo_a has no exact MXFP8 copy
        if let Some((w8, s8)) = &base.wo_a8 {
            let m = (hi - lo) as i32;
            let tiles = (m + crate::wo_a::max_rows() - 1) / crate::wo_a::max_rows();
            let mut t0 = 0;
            for t in 0..tiles {
                let tn = m / tiles + i32::from(t < m % tiles);
                let pt = crate::attn_fused::Partials { acc: p.acc.index((t0..t0 + tn, .., .., ..)), m: p.m.index((t0..t0 + tn, .., ..)), l: p.l.index((t0..t0 + tn, .., ..)), splits: p.splits };
                let at: Vec<i32> = pos[lo + t0 as usize..lo + (t0 + tn) as usize].to_vec();
                let low = f.wo_a_k6.run_rows(&pt, &sink, &at, &inv, base.rope.dim, w8, s8, x_dtype)?.ok_or_else(|| Exception::custom("the fused output launch declined a batch tile"))?;
                if lo == 0 && t == 0 {
                    crate::model::RankModel::trace_sub(&low)?;
                }
                lows.push(low);
                t0 += tn;
            }
        } else {
            outs.push(f.merge(&p, &rows, &sink, Some((&inv, base.rope.dim)), Dtype::Bfloat16)?);
        }
        lo = hi;
    }
    if !lows.is_empty() {
        let low = if lows.len() == 1 { lows.pop().expect("one tile") } else { concatenate_axis(&lows, 0)? };
        if ablate("wo_b") {
            // timing only (`DSV41_ABLATE_ATTN=wo_b`, values wrong): the low-rank rows tiled out to the stream's width
            // stand in for `wo_b`, so the step's time without it is the ceiling of a faster `wo_b`
            let dim = base.wo_b.weight.shape()[0];
            let reps = (dim + low.shape()[1] - 1) / low.shape()[1];
            return mlx_rs::ops::tile(&low, &[1, reps])?.index((.., ..dim)).as_dtype(x_dtype);
        }
        return base.wo_b.project_dec(&low);
    }
    let o = if outs.len() == 1 { outs.pop().expect("one launch") } else { concatenate_axis(&outs, 0)? }; // [n, h, d]
    let g = base.o_groups;
    let (e, sgs) = (base.wo_a16.shape()[0], 8);
    let xg = o.reshape(&[n as i32, g, h * d / g])?;
    let low = f.wo_a.apply(
        &[&xg, &base.wo_a16],
        &crate::fastk::Launch { outputs: &[(&[n as i32, e], Dtype::Float32)], grid: [(e + sgs - 1) / sgs * 32, sgs * n as i32, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("G", g)], dtypes: &[], bools: &[] },
    )?;
    base.wo_b.project_dec(&low[0].as_dtype(x_dtype)?)
}

impl WindowAttention {
    /// A batch of decode rows, one a session (`states[s]`, position `pos[s]`), from the fused input launches' `p`.
    pub fn attend_batch(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, pos: &[i32], states: &mut [&mut WindowState]) -> Result<Array, Exception> {
        let n = pos.len();
        let mut rings = Vec::with_capacity(n);
        for s in 0..n {
            let old = states[s].kv.as_ref().map(|o| {
                let keep = pos[s].min(self.window).min(o.shape()[0]);
                o.index((o.shape()[0] - keep.., ..))
            });
            let (ring, keep) = ring_one(self.window, old.as_ref(), &p.kv_new.index((s as i32..s as i32 + 1, ..)), pos[s])?;
            states[s].kv = Some(keep);
            rings.push(ring);
        }
        attend_rows(self, f, &p.q, pos, &rings, None, &vec![None; n], &vec![None; n], 0, p.h.dtype())
    }

    /// The key/value rows of `x` [n, dim] at `positions` as a DSpark stage's ring holds them (mlx-serve's `kvRow`):
    /// the projection, its norm, the rotation at each position, the FP8 rounding of the row.
    pub fn kv_rows(&self, x: &Array, positions: &[i32]) -> Result<Array, Exception> {
        let (n, d) = (x.shape()[0], self.head_dim);
        let (cos, sin) = self.rope.table(positions.iter().copied());
        let kv_p = if crate::model::main_proj_nax() { self.wkv.project_dec(x)? } else { self.wkv.project(x)? };
        let kv = rms_norm(&kv_p, &self.kv_norm, self.norm_eps)?.reshape(&[n, 1, d])?;
        self.rope.apply_quant_fp8(&kv, &cos, &sin, false)?.reshape(&[n, d])
    }

    /// A DSpark stage's attention over a draft block of b rows at `pos..pos + b` (`p`: the stage's fused input
    /// launches over the block): the block's key/value rows written into a copy of the stage's ring (slot `slot`, `cap`
    /// rows a slot) behind the committed main rows, every row at the block's last position over a window b rows longer,
    /// so each sees the stage's window of main rows and the whole block (mlx-serve's `stageBlockFused`), then the fused
    /// output launch turning each row back at its own position, and wo_b.
    pub fn attend_block(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, ring: &Array, slot: i32, cap: i32, pos: i32) -> Result<Array, Exception> {
        use crate::attn_fused::{splits_for, AttnRow, Slot};
        let b = p.q.shape()[0];
        let at: Vec<i32> = (0..b).map(|j| slot * cap + (pos + j) % cap).collect();
        let ring = crate::ffi::scatter_rows(ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        let window = self.window + b;
        let (h, d) = (self.n_heads, self.head_dim);
        let scale = (d as f64).powf(-0.5) as f32;
        let splits = splits_for(window).ok_or_else(|| Exception::custom("a draft window past eight splits"))?;
        let rows: Vec<AttnRow> = (0..b).map(|j| AttnRow { kpos: pos + b - 1, rpos: pos + j, slot: 0, nc: 0, trow: 0 }).collect();
        let off = vec![slot * cap; b as usize];
        let slots = [Slot { ring: &ring, comp: None, topk: None }];
        let pt = f.partials_stacked(&p.q.as_dtype(Dtype::Bfloat16)?, &rows, &ring, &off, &slots, 0, window, cap, scale, splits)?;
        let inv = match &self.inv_periods {
            Some(i) => i.clone(),
            None => self.rope.periods().negative()?,
        };
        let sink = self.sink.reshape(&[h])?;
        let (w8, s8) = self.wo_a8.as_ref().ok_or_else(|| Exception::custom("a stage needs wo_a's exact MXFP8 copy"))?;
        let rpos: Vec<i32> = (0..b).map(|j| pos + j).collect();
        let low = f.wo_a_k6.run_rows(&pt, &sink, &rpos, &inv, self.rope.dim, w8, s8, p.h.dtype())?.ok_or_else(|| Exception::custom("the fused output launch declined a draft block"))?;
        self.wo_b.project_dec(&low)
    }

    /// `attend_block` for several slots' blocks in one launch pair (mlx-serve's group drafts): `p` holds b rows a slot,
    /// slot after slot; each slot's rows go into the ring copy at its slot and positions, and each row sees its slot's
    /// window of main rows and its own block, as `attend_block` gives a slot alone.
    pub fn attend_blocks(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, ring: &Array, slots: &[i32], cap: i32, pos: &[i32]) -> Result<Array, Exception> {
        use crate::attn_fused::{fewest_splits, splits_for, AttnRow, Slot};
        let n = slots.len() as i32;
        let total = p.q.shape()[0];
        if n == 0 || pos.len() as i32 != n || total % n != 0 {
            return Err(Exception::custom("attend_blocks: a block of equal rows for each slot"));
        }
        let b = total / n;
        let at: Vec<i32> = (0..n as usize).flat_map(|k| (0..b).map(move |j| slots[k] * cap + (pos[k] + j) % cap)).collect();
        let ring = crate::ffi::scatter_rows(ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        let window = self.window + b;
        let (h, d) = (self.n_heads, self.head_dim);
        let scale = (d as f64).powf(-0.5) as f32;
        let splits = if dec_few_splits() && total >= 4 {
            fewest_splits(window)
        } else {
            splits_for(window)
        }
        .ok_or_else(|| Exception::custom("a draft window past eight splits"))?;
        let rows: Vec<AttnRow> = (0..n as usize).flat_map(|k| (0..b).map(move |j| AttnRow { kpos: pos[k] + b - 1, rpos: pos[k] + j, slot: 0, nc: 0, trow: 0 })).collect();
        let off: Vec<i32> = (0..n as usize).flat_map(|k| std::iter::repeat(slots[k] * cap).take(b as usize)).collect();
        let one = [Slot { ring: &ring, comp: None, topk: None }];
        let pt = f.partials_stacked(&p.q.as_dtype(Dtype::Bfloat16)?, &rows, &ring, &off, &one, 0, window, cap, scale, splits)?;
        let inv = match &self.inv_periods {
            Some(i) => i.clone(),
            None => self.rope.periods().negative()?,
        };
        let sink = self.sink.reshape(&[h])?;
        let (w8, s8) = self.wo_a8.as_ref().ok_or_else(|| Exception::custom("a stage needs wo_a's exact MXFP8 copy"))?;
        let mut lows = Vec::with_capacity(n as usize);
        if draft_wo_a_tile() {
            // Tile across slots up to `wo_a::max_rows()` (6 or 16) so draft stages use NAX instead of small vector launches
            let all_rpos: Vec<i32> = (0..n as usize).flat_map(|k| (0..b).map(move |j| pos[k] + j)).collect();
            let max_r = crate::wo_a::max_rows();
            let tiles = (total + max_r - 1) / max_r;
            let mut t0 = 0;
            for t in 0..tiles {
                let tn = total / tiles + i32::from(t < total % tiles);
                let part = if tiles == 1 {
                    crate::attn_fused::Partials { acc: pt.acc.clone(), m: pt.m.clone(), l: pt.l.clone(), splits: pt.splits }
                } else {
                    crate::attn_fused::Partials { acc: pt.acc.index((t0..t0 + tn, .., .., ..)), m: pt.m.index((t0..t0 + tn, .., ..)), l: pt.l.index((t0..t0 + tn, .., ..)), splits: pt.splits }
                };
                let rpos = &all_rpos[t0 as usize..(t0 + tn) as usize];
                lows.push(f.wo_a_k6.run_rows(&part, &sink, rpos, &inv, self.rope.dim, w8, s8, p.h.dtype())?.ok_or_else(|| Exception::custom("the fused output launch declined a draft tile"))?);
                t0 += tn;
            }
        } else {
            // the output launch takes at most six rows: one launch a slot's block (the attention above was one for all)
            for k in 0..n {
                let (lo, hi) = (k * b, (k + 1) * b);
                let part = crate::attn_fused::Partials { acc: pt.acc.index((lo..hi, .., .., ..)), m: pt.m.index((lo..hi, .., ..)), l: pt.l.index((lo..hi, .., ..)), splits: pt.splits };
                let rpos: Vec<i32> = (0..b).map(|j| pos[k as usize] + j).collect();
                lows.push(f.wo_a_k6.run_rows(&part, &sink, &rpos, &inv, self.rope.dim, w8, s8, p.h.dtype())?.ok_or_else(|| Exception::custom("the fused output launch declined a draft block"))?);
            }
        }
        let low = if lows.len() == 1 { lows.pop().expect("one") } else { concatenate_axis(&lows, 0)? };
        self.wo_b.project_dec(&low)
    }

    /// `attend_stacked` for sessions of several consecutive rows (`SessionRows`): every row into the ring at its position,
    /// each row's window up to its own position.
    pub fn attend_stacked_rows(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, sess: &[SessionRows], stack: &mut LayerStack) -> Result<Array, Exception> {
        if sess.iter().all(|s| s.n == 1) && std::env::var("DSV41_ROWS_GENERIC").is_err() {
            // one row a session: the decode path's own launches
            let pos: Vec<i32> = sess.iter().map(|s| s.pos).collect();
            let slot: Vec<i32> = sess.iter().map(|s| s.slot).collect();
            return self.attend_stacked(f, p, &pos, &slot, stack);
        }
        let cap = stack.cap;
        let at: Vec<i32> = sess.iter().flat_map(|s| (0..s.n as i32).map(move |i| s.slot * cap + (s.pos + i) % cap)).collect();
        stack.ring = crate::ffi::scatter_rows(&stack.ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        let none = vec![None; sess.len()];
        attend_rows_multi(self, f, &p.q, sess, &[], Some(&stack.ring), &none, &none, 0, p.h.dtype())
    }

    /// `attend_batch` on the batch's stacked rings (`stack`, session s in slot `slot[s]`): one scatter writes every
    /// session's new window row.
    pub fn attend_stacked(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, pos: &[i32], slot: &[i32], stack: &mut LayerStack) -> Result<Array, Exception> {
        let n = pos.len();
        let cap = stack.cap;
        let at: Vec<i32> = (0..n).map(|s| slot[s] * cap + pos[s] % cap).collect();
        stack.ring = crate::ffi::scatter_rows(&stack.ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        let off: Vec<i32> = slot.iter().map(|&s| s * cap).collect();
        attend_rows(self, f, &p.q, pos, &[], Some((&stack.ring, &off)), &vec![None; n], &vec![None; n], 0, p.h.dtype())
    }
}

/// One session's consecutive rows in a stacked batch step (a decode row, or a verify block of a draft): its slot, where
/// its rows start among the step's rows, how many, and the first row's position.
#[derive(Clone, Copy, Debug)]
pub struct SessionRows {
    pub slot: i32,
    pub r0: usize,
    pub n: usize,
    pub pos: i32,
}

/// `attend_rows` for sessions of several consecutive rows: row i of a session sits at `pos + i`, sees its window up to
/// its own position (the rows after it, written into the ring by the same step, lie past it) and reads row i of the
/// session's pick table. Rings: one a session, or the batch's stacked array (`stacked`, slot s at row s x cap).
#[allow(clippy::too_many_arguments)]
fn attend_rows_multi(base: &WindowAttention, f: &crate::attn_fused::FusedAttn, q: &Array, sess: &[SessionRows], rings: &[Array], stacked: Option<&Array>, comps: &[Option<Array>], tables: &[Option<Array>], k: i32, x_dtype: Dtype) -> Result<Array, Exception> {
    use crate::attn_fused::{fewest_splits, splits_for, AttnRow, Slot, SLOTS};
    let (h, d) = (base.n_heads, base.head_dim);
    let cap = base.window + 16;
    let scale = (d as f64).powf(-0.5) as f32;
    let total: usize = sess.iter().map(|s| s.n).sum();
    let splits = if dec_few_splits() && total >= 4 {
        fewest_splits(base.window + k)
    } else {
        splits_for(base.window + k)
    }
    .ok_or_else(|| Exception::custom("window and picks past eight splits"))?;
    let inv = match &base.inv_periods {
        Some(i) => i.clone(),
        None => base.rope.periods().negative()?,
    };
    let sink = base.sink.reshape(&[h])?;
    let q16 = q.as_dtype(Dtype::Bfloat16)?;
    let (mut outs, mut lows) = (Vec::new(), Vec::new());
    let mut lo = 0;
    while lo < sess.len() {
        let hi = (lo + SLOTS).min(sess.len());
        let (r_lo, r_hi) = (sess[lo].r0, sess[hi - 1].r0 + sess[hi - 1].n);
        let mut rows = Vec::with_capacity(r_hi - r_lo);
        let mut off = Vec::with_capacity(r_hi - r_lo);
        let mut pos = Vec::with_capacity(r_hi - r_lo);
        for (si, s) in sess[lo..hi].iter().enumerate() {
            let nc = comps[lo + si].as_ref().map_or(0, |c| c.shape()[0]);
            for i in 0..s.n as i32 {
                rows.push(AttnRow { kpos: s.pos + i, rpos: s.pos + i, slot: si as i32, nc, trow: i });
                off.push(s.slot * cap);
                pos.push(s.pos + i);
            }
        }
        let slots: Vec<Slot> = (lo..hi).map(|s| Slot { ring: stacked.unwrap_or_else(|| &rings[s]), comp: comps[s].as_ref(), topk: tables[s].as_ref() }).collect();
        let qs = if r_lo == 0 && r_hi == total { q16.clone() } else { q16.index((r_lo as i32..r_hi as i32, .., ..)) };
        let p = match stacked {
            Some(ring) => f.partials_stacked(&qs, &rows, ring, &off, &slots, k, base.window, cap, scale, splits)?,
            None => f.partials(&qs, &rows, &slots, k, base.window, cap, scale, splits)?,
        };
        if let Some((w8, s8)) = &base.wo_a8 {
            let m = (r_hi - r_lo) as i32;
            let tiles = (m + crate::wo_a::max_rows() - 1) / crate::wo_a::max_rows();
            let mut t0 = 0;
            for t in 0..tiles {
                let tn = m / tiles + i32::from(t < m % tiles);
                let pt = crate::attn_fused::Partials { acc: p.acc.index((t0..t0 + tn, .., .., ..)), m: p.m.index((t0..t0 + tn, .., ..)), l: p.l.index((t0..t0 + tn, .., ..)), splits: p.splits };
                let at: Vec<i32> = pos[t0 as usize..(t0 + tn) as usize].to_vec();
                let low = f.wo_a_k6.run_rows(&pt, &sink, &at, &inv, base.rope.dim, w8, s8, x_dtype)?.ok_or_else(|| Exception::custom("the fused output launch declined a batch tile"))?;
                lows.push(low);
                t0 += tn;
            }
        } else {
            outs.push(f.merge(&p, &rows, &sink, Some((&inv, base.rope.dim)), Dtype::Bfloat16)?);
        }
        lo = hi;
    }
    if !lows.is_empty() {
        let low = if lows.len() == 1 { lows.pop().expect("one tile") } else { concatenate_axis(&lows, 0)? };
        if ablate("wo_b") {
            // timing only (`DSV41_ABLATE_ATTN=wo_b`, values wrong): the low-rank rows tiled out to the stream's width
            // stand in for `wo_b`, so the step's time without it is the ceiling of a faster `wo_b`
            let dim = base.wo_b.weight.shape()[0];
            let reps = (dim + low.shape()[1] - 1) / low.shape()[1];
            return mlx_rs::ops::tile(&low, &[1, reps])?.index((.., ..dim)).as_dtype(x_dtype);
        }
        return base.wo_b.project_dec(&low);
    }
    let o = if outs.len() == 1 { outs.pop().expect("one launch") } else { concatenate_axis(&outs, 0)? };
    let g = base.o_groups;
    let (e, sgs) = (base.wo_a16.shape()[0], 8);
    let n = total as i32;
    let xg = o.reshape(&[n, g, h * d / g])?;
    let low = f.wo_a.apply(
        &[&xg, &base.wo_a16],
        &crate::fastk::Launch { outputs: &[(&[n, e], Dtype::Float32)], grid: [(e + sgs - 1) / sgs * 32, sgs * n, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("G", g)], dtypes: &[], bools: &[] },
    )?;
    base.wo_b.project_dec(&low[0].as_dtype(x_dtype)?)
}

/// One layer's share of a batch's stacked state (`model::Batch`): every session's window ring in one array, `cap`
/// rows a slot (position p at row p mod cap), and in pooling layers the compressor rows waiting for their group,
/// `ratio` rows a slot (position p at row p mod ratio), [slots * ratio, 2 head_dim] float32.
pub struct LayerStack {
    pub cap: i32,
    pub ring: Array,
    pub carry: Option<Array>,
    /// The compressor projections of the last multi-row step's rows ([rows, 2 head_dim]) and its sessions' rows: what a
    /// verify's rollback re-cuts a session's open pooling group from.
    pub last_comp: Option<(Array, Vec<SessionRows>)>,
}

impl SparseAttention {
    /// A batch of decode rows, one a session: each session's compressor step, index pick (the fused scores, the
    /// candidate blocks, the top-k) and window ring, then `attend_rows`. `shared[s]` is session s's hand-down.
    pub fn attend_batch(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, pos: &[i32], states: &mut [&mut SparseState], shared: &mut [Shared], group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        let n = pos.len();
        let (r, d) = (self.ratio, self.base.head_dim);
        let dt = p.h.dtype();
        let (mut rings, mut comps, mut tables) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for s in 0..n {
            let (st, sh, at) = (&mut *states[s], &mut shared[s], pos[s]);
            let row = |a: &Array| a.index((s as i32..s as i32 + 1, ..));
            let t_c = std::time::Instant::now();
            if let Some(compressor) = &self.compressor {
                let kept = at / r;
                let comp = p.comp.as_ref().ok_or_else(|| Exception::custom("a key source's batch needs the compressor projection"))?;
                let latent = compressor.forward_projected(&row(comp), at, &mut st.carry, dt)?;
                if let (Some(indexer), Some(latent)) = (&self.indexer, &latent) {
                    let new_keys = indexer.keys(latent, kept * r, r, &self.base.rope, self.base.norm_eps)?;
                    st.index_keys.put(kept, &new_keys)?;
                    sh.index_keys = st.index_keys.view();
                } else if self.indexer.is_some() {
                    sh.index_keys = st.index_keys.head(kept);
                }
                match latent {
                    Some(latent) => {
                        let m = latent.shape()[0];
                        let (cos, sin) = self.base.rope.table((0..m).map(|i| kept * r + i * r));
                        let packed = self.base.rope.apply_quant_fp4(&latent.reshape(&[m, 1, d])?, &cos, &sin, false, 16, true)?.reshape(&[m, d])?;
                        st.kv.put_active(kept, &packed)?;
                    }
                    None => {
                        st.kv.cut(kept);
                    }
                }
                if !st.kv.is_pure_l1() {
                    sh.tiered_kv = st.kv.tiered.clone();
                    sh.kv = None;
                    sh.gathered = None;
                } else {
                    sh.tiered_kv = None;
                    sh.gathered = None;
                    sh.kv = Some(match st.kv.view() {
                        Some(v) => v,
                        None => Array::zeros::<f32>(&[0, d])?.as_dtype(dt)?,
                    });
                }
            }
            host_add(1, t_c);
            let t_p = std::time::Instant::now();
            let nrows = sh.kv_nrows();
            if self.indexer.is_some() {
                self.pick_row(f, p, s, at, nrows, sh, group)?;
                sh.gathered = None;
                if let Some(ref tr) = sh.tiered_kv {
                    if nrows > 0 {
                        let (tbl, _) = sh.picks.as_ref().expect("picks after pick_row");
                        let (g_kv, _, rem) = tr.gather_sparse(tbl, None)?;
                        sh.gathered = Some((g_kv, rem));
                    }
                }
            }
            let (comp, table) = if let Some((ref g_kv, ref rem)) = sh.gathered {
                (g_kv.clone(), rem.clone())
            } else {
                let (table, _) = sh.picks.clone().ok_or_else(|| Exception::custom("an index-source layer runs before this one"))?;
                let pooled = sh.kv.clone().ok_or_else(|| Exception::custom("a key-source layer runs before this one"))?;
                // a session with no compressed row yet: one zero row the empty picks never read
                let comp = if nrows > 0 { pooled.as_dtype(Dtype::Bfloat16)? } else { Array::zeros::<f32>(&[1, d])?.as_dtype(Dtype::Bfloat16)? };
                (comp, table)
            };
            host_add(2, t_p);
            let t_r = std::time::Instant::now();
            let old = st.window.kv.as_ref().map(|o| {
                let keep = at.min(self.base.window).min(o.shape()[0]);
                o.index((o.shape()[0] - keep.., ..))
            });
            let (ring, keep) = ring_one(self.base.window, old.as_ref(), &p.kv_new.index((s as i32..s as i32 + 1, ..)), at)?;
            st.window.kv = Some(keep);
            rings.push(ring);
            comps.push(Some(comp));
            tables.push(Some(table));
            host_add(3, t_r);
        }
        let t_l = std::time::Instant::now();
        let y = attend_rows(&self.base, f, &p.q, pos, &rings, None, &comps, &tables, self.index_topk, dt);
        host_add(4, t_l);
        y
    }

    /// Session `s`'s pick for its decode row at `at` against its `nrows` compressed rows (the fused index scores, the
    /// candidate blocks, the top-k; every row while they fit), into `sh.picks` as a [1, index_topk] table.
    #[allow(clippy::too_many_arguments)]
    fn pick_row(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, s: usize, at: i32, nrows: i32, sh: &mut Shared, group: Option<&crate::dist::Group>) -> Result<(), Exception> {
        let indexer = self.indexer.as_ref().expect("an index-source layer");
        let r = self.ratio;
        let row = |a: &Array| a.index((s as i32..s as i32 + 1, ..));
        {
                let count = nrows.min(self.index_topk);
                let width = self.index_topk;
                let table = if nrows > self.index_topk {
                    let keys = sh.index_keys.as_ref().ok_or_else(|| Exception::custom("a key-source layer shares its index keys"))?;
                    let (iw, q) = (p.iw.as_ref().expect("weights_proj rows"), p.q_idx.as_ref().expect("index queries"));
                    let (iw, q) = (row(iw), q.index((s as i32..s as i32 + 1, .., ..)));
                    let keys = keys.clone();
                    if let Some(picked) = self.pick_k4(f, &q, &iw, &keys, at, nrows, sh, group)? {
                        sh.picks = Some((picked, width));
                        return Ok(());
                    }
                    let keys = &keys;
                    let scores = match f.idx_score.scores(&q, &iw, keys, at, r)? {
                        Some(sc) => sc,
                        None => indexer.scores_from(&iw, &q, keys, at, r)?,
                    };
                    let mut cand = Vec::new();
                    let chosen = sh.cand.clone();
                    let scores = self.candidates(scores, nrows, at, &f.topk, &mut cand, chosen.as_ref())?;
                    if self.candidate.is_some_and(|c| c.source) {
                        sh.cand = cand.pop();
                    }
                    let idx = f.topk.rows(&scores, count)?;
                    let seen = ((at + 1) / r).min(nrows);
                    r#where(idx.lt(Array::from_slice(&[seen], &[1, 1]))?, &idx, Array::from_slice(&[-1i32], &[1, 1]))?
                } else {
                    // every completed row, the empties first, in the pick limit's width
                    let seen = ((at + 1) / r).min(nrows);
                    let mut v = vec![-1i32; width as usize];
                    for j in 0..seen {
                        v[(width - seen + j) as usize] = j;
                    }
                    Array::from_slice(&v, &[1, width])
                };
                sh.picks = Some((table, width));
                let _ = count;
            }
        Ok(())
    }

    /// `pick_row` for a session's consecutive rows `r0..r0 + n` from position `start`: a [n, index_topk] table, row i the
    /// pick of the row at `start + i`.
    #[allow(clippy::too_many_arguments)]
    fn pick_rows(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, r0: usize, n: usize, start: i32, nrows: i32, sh: &mut Shared, group: Option<&crate::dist::Group>) -> Result<(), Exception> {
        let indexer = self.indexer.as_ref().expect("an index-source layer");
        let r = self.ratio;
        let width = self.index_topk;
        let count = nrows.min(width);
        let (a, b) = (r0 as i32, (r0 + n) as i32);
        let table = if nrows > width {
            let keys = sh.index_keys.as_ref().ok_or_else(|| Exception::custom("a key-source layer shares its index keys"))?;
            let (iw, q) = (p.iw.as_ref().expect("weights_proj rows"), p.q_idx.as_ref().expect("index queries"));
            let (iw, q) = (iw.index((a..b, ..)), q.index((a..b, .., ..)));
            let keys = keys.clone();
            if let Some(picked) = self.pick_k4(f, &q, &iw, &keys, start, nrows, sh, group)? {
                sh.picks = Some((picked, width));
                return Ok(());
            }
            let keys = &keys;
            let scores = match f.idx_score.scores(&q, &iw, keys, start, r)? {
                Some(sc) => sc,
                None => indexer.scores_from(&iw, &q, keys, start, r)?,
            };
            let mut cand = Vec::new();
            let chosen = sh.cand.clone();
            let scores = self.candidates(scores, nrows, start, &f.topk, &mut cand, chosen.as_ref())?;
            if self.candidate.is_some_and(|c| c.source) {
                sh.cand = cand.pop();
            }
            let idx = f.topk.rows(&scores, count)?;
            let lens: Vec<i32> = (0..n as i32).map(|i| ((start + i + 1) / r).min(nrows)).collect();
            r#where(idx.lt(Array::from_slice(&lens, &[n as i32, 1]))?, &idx, Array::from_slice(&[-1i32], &[1, 1]))?
        } else {
            let mut v = vec![-1i32; n * width as usize];
            for i in 0..n {
                let seen = ((start + i as i32 + 1) / r).min(nrows);
                for j in 0..seen {
                    v[i * width as usize + (width - seen + j) as usize] = j;
                }
            }
            Array::from_slice(&v, &[n as i32, width])
        };
        sh.picks = Some((table, width));
        Ok(())
    }

    /// `attend_stacked` for sessions of several consecutive rows (`SessionRows`, a verify block among them): every row
    /// into the ring; a pooling layer cuts each session's carried rows and new rows into the groups they complete
    /// (pooled together across sessions) and keeps the open group's rows in the session's carry slots; picks a row each.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_stacked_rows(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, sess: &[SessionRows], stack: &mut LayerStack, states: &mut [&mut SparseState], shared: &mut [Shared], group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        if sess.iter().all(|s| s.n == 1) && std::env::var("DSV41_ROWS_GENERIC").is_err() {
            // one row a session (a plain step, or a verify of no drafts): the decode path's own launches; nothing of
            // it rolls back
            let pos: Vec<i32> = sess.iter().map(|s| s.pos).collect();
            let slot: Vec<i32> = sess.iter().map(|s| s.slot).collect();
            return self.attend_stacked(f, p, &pos, &slot, stack, states, shared, group);
        }
        let (r, d) = (self.ratio, self.base.head_dim);
        let dt = p.h.dtype();
        let cap = stack.cap;
        let at: Vec<i32> = sess.iter().flat_map(|s| (0..s.n as i32).map(move |i| s.slot * cap + (s.pos + i) % cap)).collect();
        stack.ring = crate::ffi::scatter_rows(&stack.ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        if let Some(compressor) = &self.compressor {
            let comp = p.comp.as_ref().ok_or_else(|| Exception::custom("a key source's batch needs the compressor projection"))?;
            stack.last_comp = Some((comp.clone(), sess.to_vec()));
            // (session, first position) of each group completed this step, in session order and position order
            let mut emitted: Vec<(usize, i32)> = Vec::new();
            let latent = if r == 1 {
                for (k, s) in sess.iter().enumerate() {
                    for i in 0..s.n as i32 {
                        emitted.push((k, s.pos + i));
                    }
                }
                Some(compressor.pool_rows(comp)?)
            } else {
                let carry = stack.carry.as_mut().ok_or_else(|| Exception::custom("a pooling layer's stack has no carry"))?;
                let mut groups = Vec::new();
                for (k, s) in sess.iter().enumerate() {
                    let rem = s.pos % r;
                    let mine = comp.index((s.r0 as i32..(s.r0 + s.n) as i32, ..));
                    let all = if rem > 0 {
                        let held: Vec<i32> = (0..rem).map(|j| s.slot * r + j).collect();
                        concatenate_axis(&[carry.take_axis(Array::from_slice(&held, &[rem]), 0)?, mine], 0)?
                    } else {
                        mine
                    };
                    let len = rem + s.n as i32;
                    let full = len / r;
                    for g in 0..full {
                        emitted.push((k, s.pos - rem + g * r));
                    }
                    if full > 0 {
                        groups.push(all.index((..full * r, ..)).reshape(&[full, r, 2 * d])?);
                    }
                    let left = len - full * r;
                    if left > 0 {
                        let idx: Vec<i32> = (0..left).map(|j| s.slot * r + j).collect();
                        *carry = crate::ffi::scatter_rows(carry, &idx, &all.index((full * r.., ..)))?;
                    }
                }
                if groups.is_empty() {
                    None
                } else {
                    let g = if groups.len() == 1 { groups.pop().expect("one") } else { concatenate_axis(&groups, 0)? };
                    Some(compressor.pool_groups(&g, dt)?)
                }
            };
            if let Some(latent) = latent {
                let m = emitted.len() as i32;
                let firsts: Vec<i32> = emitted.iter().map(|e| e.1 / r * r).collect();
                let keys = match &self.indexer {
                    Some(ix) => Some(ix.keys_at(&latent, &firsts, &self.base.rope, self.base.norm_eps)?),
                    None => None,
                };
                let (cos, sin) = self.base.rope.table(firsts.iter().copied());
                let packed = self.base.rope.apply_quant_fp4(&latent.reshape(&[m, 1, d])?, &cos, &sin, false, 16, true)?.reshape(&[m, d])?;
                let skip_kv16 = no_kv16() && packed.dtype() == Dtype::Bfloat16;
                let packed16 = if skip_kv16 { None } else { Some(packed.as_dtype(Dtype::Bfloat16)?) };
                // each session's new rows, in position order, appended in one concatenation
                let mut j = 0;
                while j < emitted.len() {
                    let k = emitted[j].0;
                    let mut e = j;
                    while e < emitted.len() && emitted[e].0 == k {
                        e += 1;
                    }
                    let rows = |all: &Array| if m == 1 { all.clone() } else { all.index((j as i32..e as i32, ..)) };
                    let st = &mut *states[k];
                    let prev_used = st.kv.used();
                    st.kv.put_active(prev_used, &rows(&packed))?;
                    if let Some(p16) = &packed16 {
                        if st.kv.is_pure_l1() && st.kv16.used() == prev_used {
                            st.kv16.put(st.kv16.used(), &rows(p16))?;
                        }
                    }
                    if let Some(kk) = &keys {
                        st.index_keys.put(st.index_keys.used(), &rows(kk))?;
                    }
                    j = e;
                }
            }
            for (k, _) in sess.iter().enumerate() {
                let st = &*states[k];
                if !st.kv.is_pure_l1() {
                    shared[k].tiered_kv = st.kv.tiered.clone();
                    shared[k].kv = None;
                    shared[k].kv16 = None;
                    shared[k].gathered = None;
                } else {
                    shared[k].tiered_kv = None;
                    shared[k].gathered = None;
                    shared[k].kv = Some(match st.kv.view() {
                        Some(kv) => kv,
                        None => Array::zeros::<f32>(&[0, d])?.as_dtype(dt)?,
                    });
                    shared[k].kv16 = if no_kv16() || st.kv16.used() != st.kv.used() { None } else { st.kv16.view() };
                }
                if self.indexer.is_some() {
                    shared[k].index_keys = st.index_keys.view();
                }
            }
        }
        let mut comps: Vec<Option<Array>> = Vec::with_capacity(sess.len());
        let mut tables: Vec<Option<Array>> = Vec::with_capacity(sess.len());
        for (k, s) in sess.iter().enumerate() {
            let sh = &mut shared[k];
            let nrows = sh.kv_nrows();
            if self.indexer.is_some() {
                self.pick_rows(f, p, s.r0, s.n, s.pos, nrows, sh, group)?;
                sh.gathered = None;
                if let Some(ref tr) = sh.tiered_kv {
                    if nrows > 0 {
                        let (tbl, _) = sh.picks.as_ref().expect("picks after pick_rows");
                        let (g_kv, _, rem) = tr.gather_sparse(tbl, None)?;
                        sh.gathered = Some((g_kv, rem));
                    }
                }
            }
            let (comp, table) = if let Some((ref g_kv, ref rem)) = sh.gathered {
                (g_kv.clone(), rem.clone())
            } else {
                let (table, _) = sh.picks.clone().ok_or_else(|| Exception::custom("an index-source layer runs before this one"))?;
                let comp = match (&sh.kv16, nrows > 0) {
                    (Some(k16), true) => k16.clone(),
                    (None, true) => {
                        let kv = sh.kv.as_ref().expect("compressed rows");
                        if kv.dtype() == Dtype::Bfloat16 { kv.clone() } else { kv.as_dtype(Dtype::Bfloat16)? }
                    }
                    _ => Array::zeros::<f32>(&[1, d])?.as_dtype(Dtype::Bfloat16)?,
                };
                (comp, table)
            };
            comps.push(Some(comp));
            tables.push(Some(table));
        }
        attend_rows_multi(&self.base, f, &p.q, sess, &[], Some(&stack.ring), &comps, &tables, self.index_topk, dt)
    }

    /// `attend_batch` on the batch's stacked state (`stack`: this layer's rings and compressor carry; session s in slot
    /// `slot[s]`): one scatter writes every session's new window row and one its compressor row, and the groups that
    /// complete this step are pooled together (their index keys and rotated rows too).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_stacked(&self, f: &crate::attn_fused::FusedAttn, p: &Projected, pos: &[i32], slot: &[i32], stack: &mut LayerStack, states: &mut [&mut SparseState], shared: &mut [Shared], group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        let n = pos.len();
        let (r, d) = (self.ratio, self.base.head_dim);
        let dt = p.h.dtype();
        let cap = stack.cap;
        let at: Vec<i32> = (0..n).map(|s| slot[s] * cap + pos[s] % cap).collect();
        stack.ring = crate::ffi::scatter_rows(&stack.ring, &at, &p.kv_new.as_dtype(Dtype::Bfloat16)?)?;
        if let Some(compressor) = &self.compressor {
            let comp = p.comp.as_ref().ok_or_else(|| Exception::custom("a key source's batch needs the compressor projection"))?;
            let (emit, latent): (Vec<usize>, Option<Array>) = if r == 1 {
                ((0..n).collect(), Some(compressor.pool_rows(comp)?))
            } else {
                let carry = stack.carry.as_mut().ok_or_else(|| Exception::custom("a pooling layer's stack has no carry"))?;
                let at: Vec<i32> = (0..n).map(|s| slot[s] * r + pos[s] % r).collect();
                *carry = crate::ffi::scatter_rows(carry, &at, comp)?;
                let emit: Vec<usize> = (0..n).filter(|&s| pos[s] % r == r - 1).collect();
                if emit.is_empty() {
                    (emit, None)
                } else {
                    let m = emit.len() as i32;
                    let rows: Vec<i32> = emit.iter().flat_map(|&s| (0..r).map(move |j| slot[s] * r + j)).collect();
                    let groups = carry.take_axis(Array::from_slice(&rows, &[m * r]), 0)?.reshape(&[m, r, 2 * d])?;
                    let latent = compressor.pool_groups(&groups, dt)?;
                    (emit, Some(latent))
                }
            };
            if let Some(latent) = latent {
                let m = emit.len() as i32;
                // the new row's position: its group's first
                let firsts: Vec<i32> = emit.iter().map(|&s| pos[s] / r * r).collect();
                let keys = match &self.indexer {
                    Some(ix) => Some(ix.keys_at(&latent, &firsts, &self.base.rope, self.base.norm_eps)?),
                    None => None,
                };
                let (cos, sin) = self.base.rope.table(firsts.iter().copied());
                let packed = self.base.rope.apply_quant_fp4(&latent.reshape(&[m, 1, d])?, &cos, &sin, false, 16, true)?.reshape(&[m, d])?;
                let skip_kv16 = no_kv16() && packed.dtype() == Dtype::Bfloat16;
                let packed16 = if skip_kv16 { None } else { Some(packed.as_dtype(Dtype::Bfloat16)?) };
                let row = |all: &Array, j: i32| if m == 1 { all.clone() } else { all.index((j..j + 1, ..)) };
                for (j, &s) in emit.iter().enumerate() {
                    let st = &mut *states[s];
                    let prev_used = st.kv.used();
                    st.kv.put_active(prev_used, &row(&packed, j as i32))?;
                    if let Some(p16) = &packed16 {
                        if st.kv.is_pure_l1() && st.kv16.used() == prev_used {
                            st.kv16.put(st.kv16.used(), &row(p16, j as i32))?;
                        }
                    }
                    if let Some(k) = &keys {
                        st.index_keys.put(st.index_keys.used(), &row(k, j as i32))?;
                    }
                }
            }
            for s in 0..n {
                let st = &*states[s];
                if !st.kv.is_pure_l1() {
                    shared[s].tiered_kv = st.kv.tiered.clone();
                    shared[s].kv = None;
                    shared[s].kv16 = None;
                    shared[s].gathered = None;
                } else {
                    shared[s].tiered_kv = None;
                    shared[s].gathered = None;
                    shared[s].kv = Some(match st.kv.view() {
                        Some(kv) => kv,
                        None => Array::zeros::<f32>(&[0, d])?.as_dtype(dt)?,
                    });
                    shared[s].kv16 = if no_kv16() || st.kv16.used() != st.kv.used() { None } else { st.kv16.view() };
                }
                if self.indexer.is_some() {
                    shared[s].index_keys = st.index_keys.view();
                }
            }
        }
        let mut comps: Vec<Option<Array>> = Vec::with_capacity(n);
        let mut tables: Vec<Option<Array>> = Vec::with_capacity(n);
        for s in 0..n {
            let sh = &mut shared[s];
            let nrows = sh.kv_nrows();
            if self.indexer.is_some() {
                self.pick_row(f, p, s, pos[s], nrows, sh, group)?;
                sh.gathered = None;
                if let Some(ref tr) = sh.tiered_kv {
                    if nrows > 0 {
                        let (tbl, _) = sh.picks.as_ref().expect("picks after pick_row");
                        let (g_kv, _, rem) = tr.gather_sparse(tbl, None)?;
                        sh.gathered = Some((g_kv, rem));
                    }
                }
            }
            let (comp, table) = if let Some((ref g_kv, ref rem)) = sh.gathered {
                (g_kv.clone(), rem.clone())
            } else {
                let (table, _) = sh.picks.clone().ok_or_else(|| Exception::custom("an index-source layer runs before this one"))?;
                // a session with no compressed row yet: one zero row the empty picks never read
                let comp = match (&sh.kv16, nrows > 0) {
                    (Some(k16), true) => k16.clone(),
                    (None, true) => {
                        let kv = sh.kv.as_ref().expect("compressed rows");
                        if kv.dtype() == Dtype::Bfloat16 { kv.clone() } else { kv.as_dtype(Dtype::Bfloat16)? }
                    }
                    _ => Array::zeros::<f32>(&[1, d])?.as_dtype(Dtype::Bfloat16)?,
                };
                (comp, table)
            };
            comps.push(Some(comp));
            tables.push(Some(table));
        }
        let off: Vec<i32> = slot.iter().map(|&s| s * cap).collect();
        attend_rows(&self.base, f, &p.q, pos, &[], Some((&stack.ring, &off)), &comps, &tables, self.index_topk, dt)
    }

    /// The candidate blocks on the scores [n, rows] of queries at positions `q0..q0 + n`: the source keeps each
    /// query's best blocks in `cand` (and picks from all its scores); a later index source masks its scores to them.
    /// The decode pick of the rows `q` [n, 32, 128] (weights `iw` [n, 32]) at positions `p0..` over `nrows` compressed
    /// rows, on mlx-serve's k4 (`DecTopK`): the index layers up to the candidate source score every key, the source
    /// hands its blocks on as ids (`Shared::cand_ids`), and the later index layers score only those blocks' keys
    /// (`IdxScore::scores_gather`). Picks [n, index_topk] int32 as the chain makes them (ids ascending, -1 past a row's
    /// reach). None: declined, and the chain runs (`DSV41_K4=0`: always; `=2`: the chain's picks too, compared).
    #[allow(clippy::too_many_arguments)]
    fn pick_k4(&self, f: &crate::attn_fused::FusedAttn, q: &Array, iw: &Array, keys: &Array, p0: i32, nrows: i32, sh: &mut Shared, group: Option<&crate::dist::Group>) -> Result<Option<Array>, Exception> {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| std::env::var("DSV41_K4").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        let rows = q.shape().first().copied().unwrap_or(0);
        if mode == 0 || nrows <= self.index_topk || !(1..=crate::idx_score::max_rows()).contains(&rows) {
            return Ok(None);
        }
        let (bs, kb) = self.candidate.map_or((8, 2048), |c| (c.block, c.topk_blocks));
        let g = crate::dec_topk::Geom { k: self.index_topk, bs, kb };
        let made = self.candidate.is_some_and(|c| c.source);
        let after = self.candidate.is_some_and(|c| !c.source);
        if after && sh.cand.is_some() {
            // the chain made the source's blocks (as a mask): the later layers keep to it
            return Ok(None);
        }
        let cand = if after { sh.cand_ids.clone() } else { None };
        // MCF Query-Centric 4-Mac Sharded Sparse Indexer: on full-context layers (cand == None, L2/8/14/20) with
        // TP>1 and nrows >= mcf_min_rows, each rank scores only its stationary 1/world block-aligned key shard,
        // runs local top-k, packs (dec_key, global_id), executes one tiny TB5 RDMA all_gather, and merges
        // 100% bit-exact global picks (and Layer-20 candidate block IDs).
        let mut mcf_picked: Option<(Array, Option<Array>)> = None;
        if cand.is_none() && crate::dec_topk::mcf_indexer() && nrows >= crate::dec_topk::mcf_min_rows() {
            if let Some(grp) = group.filter(|grp| grp.size() > 1) {
                let world = grp.size();
                let (row_start, row_end, blk_start, blk_end) =
                    crate::dec_topk::mcf_shard_range(nrows, bs, grp.rank(), world);
                let shard_len = row_end - row_start;
                let local_nblk = blk_end - blk_start;
                if shard_len > 0 && local_nblk > 0 {
                    let p0_local = p0 - row_start * self.ratio;
                    let local_keys = keys.index((row_start..row_end, ..));
                    let pack_cand = made && (nrows + bs - 1) / bs > kb;
                    if let Some(local_scores) = f.idx_score.scores(q, iw, &local_keys, p0_local, self.ratio)? {
                        if let Some((local_picks, local_cand)) =
                            f.dec_topk.select(g, &local_scores, None, p0_local, self.ratio, pack_cand)?
                        {
                            let packed = f.dec_topk.mcf_pack_local(
                                g,
                                &local_scores,
                                &local_picks,
                                local_cand.as_ref(),
                                p0_local,
                                self.ratio,
                                row_start,
                                blk_start,
                                local_nblk,
                                pack_cand,
                            )?;
                            let gathered = grp.all_gather(&packed)?;
                            mcf_picked = f.dec_topk.mcf_merge_global(g, &gathered, world, pack_cand)?;
                        }
                    }
                }
            }
        }
        let picked = match mcf_picked {
            Some(pair) => Some(pair),
            None => {
                let scores = match &cand {
                    Some(c) => f.idx_score.scores_gather(q, iw, keys, p0, self.ratio, c)?,
                    None => f.idx_score.scores(q, iw, keys, p0, self.ratio)?,
                };
                match scores {
                    Some(sc) => f.dec_topk.select(g, &sc, cand.as_ref(), p0, self.ratio, made)?,
                    None => None,
                }
            }
        };
        let Some((picks, blocks)) = picked else {
            if cand.is_some() {
                // the chain cannot read the source's blocks as ids: no silent pick over every key
                return Err(Exception::custom("k4: a gathered pick declined after the candidate source made its blocks"));
            }
            return Ok(None);
        };
        if mode == 2 {
            // the chain's picks over every key (masked to the source's blocks after it), compared slot by slot
            let full = match f.idx_score.scores(q, iw, keys, p0, self.ratio)? {
                Some(sc) => sc,
                None => self.indexer.as_ref().expect("an index-source layer").scores_from(iw, q, keys, p0, self.ratio)?,
            };
            let full = match &cand {
                Some(c) => {
                    let nblk = (nrows + bs - 1) / bs;
                    let reach = c.ge(Array::from_slice(&[0i32], &[1]))?;
                    let mask = Array::zeros::<bool>(&[rows, nblk])?.put_along_axis(&maximum(c, Array::from_slice(&[0i32], &[1]))?, &reach, -1)?;
                    let rep = mlx_rs::ops::repeat_axis::<bool>(mask, bs, -1)?.index((.., ..nrows));
                    r#where(&rep, &full, f32s(f32::NEG_INFINITY))?
                }
                None => full,
            };
            let want = f.topk.rows(&full, nrows.min(self.index_topk))?;
            let lens: Vec<i32> = (0..rows).map(|i| ((p0 + i + 1) / self.ratio).min(nrows)).collect();
            let want = r#where(want.lt(Array::from_slice(&lens, &[rows, 1]))?, &want, Array::from_slice(&[-1i32], &[1, 1]))?;
            let (a, b) = (mlx_rs::ops::sort_axis(&want, -1)?, mlx_rs::ops::sort_axis(&picks, -1)?);
            let differ = a.ne(&b)?.as_dtype(Dtype::Float32)?.sum(None)?;
            differ.eval()?;
            eprintln!("[k4-check] {rows} row(s) at {p0}, {nrows} compressed rows{}: {} of {} pick slots differ from the chain's",
                if made { ", candidate source" } else if cand.is_some() { ", gathered" } else { "" }, differ.item::<f32>(), rows * self.index_topk);
            if let (true, Some(b)) = (made, &blocks) {
                // the source's blocks against the chain's choice (`candidates`): block maxima, the newest pinned, top kb
                let nblk = (nrows + bs - 1) / bs;
                let full = match f.idx_score.scores(q, iw, keys, p0, self.ratio)? {
                    Some(sc) => sc,
                    None => self.indexer.as_ref().expect("an index-source layer").scores_from(iw, q, keys, p0, self.ratio)?,
                };
                let padded = if nblk * bs > nrows { concatenate_axis(&[full, mlx_rs::ops::full::<f32>(&[rows, nblk * bs - nrows], f32s(f32::NEG_INFINITY))?], 1)? } else { full };
                let bmax = padded.reshape(&[rows, nblk, bs])?.max_axis(-1, false)?;
                let last: Vec<i32> = (0..rows).map(|i| (((p0 + i + 1) / self.ratio).min(nrows) - 1).max(0) / bs).collect();
                let bidx = Array::from_slice(&(0..nblk).collect::<Vec<i32>>(), &[1, nblk]);
                let bmax = r#where(bidx.eq(Array::from_slice(&last, &[rows, 1]))?, f32s(f32::INFINITY), &bmax)?;
                let want = mlx_rs::ops::sort_axis(&f.topk.rows(&bmax, kb)?, -1)?;
                let got = mlx_rs::ops::sort_axis(b, -1)?;
                let bdiff = want.ne(&got)?.as_dtype(Dtype::Float32)?.sum(None)?;
                bdiff.eval()?;
                eprintln!("[k4-check] {rows} row(s) at {p0}, candidate source blocks: {} of {} block slots differ from the chain's", bdiff.item::<f32>(), rows * kb);
            }
        }
        if made {
            sh.cand_ids = blocks;
            sh.cand = None;
        }
        Ok(Some(picks))
    }

    fn candidate_source_ids(&self, scores: &Array, rows: i32, q0: i32, topk: &crate::topk::TopK) -> Result<Option<Array>, Exception> {
        let Some(c) = self.candidate.filter(|c| c.source) else { return Ok(None) };
        let (bs, n) = (c.block, scores.shape()[0]);
        let nblk = (rows + bs - 1) / bs;
        if nblk <= c.topk_blocks {
            return Ok(None);
        }
        let padded = if nblk * bs > rows {
            concatenate_axis(&[scores.clone(), mlx_rs::ops::full::<f32>(&[n, nblk * bs - rows], f32s(f32::NEG_INFINITY))?], 1)?
        } else {
            scores.clone()
        };
        let blocks = padded.reshape(&[n, nblk, bs])?.max_axis(-1, false)?; // [n, nblk]
        let last: Vec<i32> = (0..n).map(|q| (((q0 + q + 1) / self.ratio).min(rows) - 1).max(0) / bs).collect();
        let bidx = Array::from_slice(&(0..nblk).collect::<Vec<i32>>(), &[1, nblk]);
        let blocks = r#where(bidx.eq(Array::from_slice(&last, &[n, 1]))?, f32s(f32::INFINITY), &blocks)?;
        let picked = topk.rows(&blocks, c.topk_blocks)?; // [n, kb]
        let reach = blocks.take_along_axis(&picked, -1)?.gt(f32s(f32::NEG_INFINITY))?;
        Ok(Some(r#where(&reach, &picked, Array::from_slice(&[-1i32], &[1, 1]))?))
    }

    /// Reconstructs `[t, nblk]` boolean candidate mask from gathered `[t, kb]` block IDs (`-1` padded), using
    /// a dummy `nblk` column so `-1` entries can never clobber block 0.
    fn cand_mask_from_ids(all_cids: &Array, nblk: i32) -> Result<Array, Exception> {
        let t = all_cids.shape()[0];
        let valid = all_cids.ge(Array::from_slice(&[0i32], &[1]))?;
        let safe = r#where(&valid, all_cids, Array::from_slice(&[nblk], &[1]))?;
        Array::zeros::<bool>(&[t, nblk + 1])?.put_along_axis(&safe, &valid, -1)?.index((.., ..nblk)).contiguous()
    }

    fn candidates(&self, scores: Array, rows: i32, q0: i32, topk: &crate::topk::TopK, cand: &mut Vec<Array>, chosen: Option<&Array>) -> Result<Array, Exception> {
        let Some(c) = self.candidate else { return Ok(scores) };
        let (bs, n) = (c.block, scores.shape()[0]);
        let nblk = (rows + bs - 1) / bs;
        if nblk <= c.topk_blocks {
            return Ok(scores);
        }
        if c.source {
            let padded = if nblk * bs > rows {
                concatenate_axis(&[scores.clone(), mlx_rs::ops::full::<f32>(&[n, nblk * bs - rows], f32s(f32::NEG_INFINITY))?], 1)?
            } else {
                scores.clone()
            };
            let blocks = padded.reshape(&[n, nblk, bs])?.max_axis(-1, false)?; // [n, nblk]
            // the block holding the query's newest row is only partly seen: pinned
            let last: Vec<i32> = (0..n).map(|q| (((q0 + q + 1) / self.ratio).min(rows) - 1).max(0) / bs).collect();
            let bidx = Array::from_slice(&(0..nblk).collect::<Vec<i32>>(), &[1, nblk]);
            let blocks = r#where(bidx.eq(Array::from_slice(&last, &[n, 1]))?, f32s(f32::INFINITY), &blocks)?;
            let picked = topk.rows(&blocks, c.topk_blocks)?; // [n, kb]
            let reach = blocks.take_along_axis(&picked, -1)?.gt(f32s(f32::NEG_INFINITY))?;
            let mask = Array::zeros::<bool>(&[n, nblk])?.put_along_axis(&picked, &reach, -1)?;
            cand.push(mask);
            return Ok(scores);
        }
        match chosen {
            Some(m) => {
                let rep = mlx_rs::ops::repeat_axis::<bool>(m.clone(), bs, -1)?.index((.., ..rows));
                r#where(&rep, &scores, f32s(f32::NEG_INFINITY))
            }
            None => Ok(scores),
        }
    }

    pub fn forward(&self, x: &Array, start: i32, state: &mut SparseState, shared: &mut Shared) -> Result<Array, Exception> {
        self.forward_with(None, x, start, state, shared, None, None)
    }

    /// `forward` for decode-width calls (1 to 16 rows) with the weighted sum over the window and the picked rows on
    /// the fused launch pair; the compressor, the index keys and the choice of rows are `forward`'s.
    pub fn forward_fused(&self, fused: &crate::attn_fused::FusedAttn, x: &Array, start: i32, state: &mut SparseState, shared: &mut Shared) -> Result<Array, Exception> {
        self.forward_with(Some(fused), x, start, state, shared, None, None)
    }

    /// The compressed rows (and index keys) of positions `start..start + rows` from the attention input `x`, with no
    /// attention: mlx-serve's `cedCompress`, for the rows before a prompt's replay tail at the decoder's first layer
    /// (the only key source from there on). The state then holds them, as a full forward over those rows would leave it.
    pub fn compress_rows(&self, x: &Array, start: i32, state: &mut SparseState) -> Result<(), Exception> {
        let (r, d) = (self.ratio, self.base.head_dim);
        let Some(compressor) = &self.compressor else { return Ok(()) };
        let kept = start / r;
        let latent = compressor.forward(x, start, &mut state.carry)?;
        if let (Some(indexer), Some(latent)) = (&self.indexer, &latent) {
            let new_keys = indexer.keys(latent, kept * r, r, &self.base.rope, self.base.norm_eps)?;
            state.index_keys.put(kept, &new_keys)?;
        }
        if let Some(latent) = latent {
            let n = latent.shape()[0];
            let (cos, sin) = self.base.rope.table((0..n).map(|i| kept * r + i * r));
            let packed = self.base.rope.apply_quant_fp4(&latent.reshape(&[n, 1, d])?, &cos, &sin, false, 16, true)?.reshape(&[n, d])?;
            state.kv.put_active(kept, &packed)?;
        }
        Ok(())
    }

    /// `forward_fused` from the projections the fused input launches made (`proj`), in the server's bf16 flavour.
    pub fn forward_fused_from(&self, fused: &crate::attn_fused::FusedAttn, proj: &Projected, start: i32, state: &mut SparseState, shared: &mut Shared, group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        self.forward_with(Some(fused), &proj.h, start, state, shared, Some(proj), group)
    }

    fn forward_with(&self, fused: Option<&crate::attn_fused::FusedAttn>, x: &Array, start: i32, state: &mut SparseState, shared: &mut Shared, proj: Option<&Projected>, group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        let t = x.shape()[0];
        let mut prof = if fused.is_none() { attn_prof_start(t, &[x])? } else { None };
        let (w, r, d) = (self.base.window, self.ratio, self.base.head_dim);
        if let Some(compressor) = &self.compressor {
            let kept = start / r; // compressed rows completed before this call
            let latent = match proj.and_then(|p| p.comp.as_ref()) {
                Some(c) => compressor.forward_projected(c, start, &mut state.carry, x.dtype())?,
                None => compressor.forward(x, start, &mut state.carry)?,
            };
            if let (Some(indexer), Some(latent)) = (&self.indexer, &latent) {
                let new_keys = indexer.keys(latent, kept * r, r, &self.base.rope, self.base.norm_eps)?;
                state.index_keys.put(kept, &new_keys)?;
                shared.index_keys = state.index_keys.view();
            } else if self.indexer.is_some() {
                // a call that completes no pooling group (one token at an even position, ratio 2) still shares the
                // keys made so far: without this the index sources of that step had none to score against
                shared.index_keys = state.index_keys.head(kept);
            }
            match latent {
                Some(latent) => {
                    let n = latent.shape()[0];
                    let (cos, sin) = self.base.rope.table((0..n).map(|i| kept * r + i * r));
                    let packed = self.base.rope.apply_quant_fp4(&latent.reshape(&[n, 1, d])?, &cos, &sin, false, 16, true)?.reshape(&[n, d])?;
                    state.kv.put_active(kept, &packed)?;
                }
                None => {
                    state.kv.cut(kept);
                }
            }
            shared.gathered = None;
            if !state.kv.is_pure_l1() {
                shared.tiered_kv = state.kv.tiered.clone();
                shared.kv = None;
                if let Some(k) = shared.index_keys.clone() {
                    attn_prof(0, &[&k], &mut prof)?;
                }
            } else {
                shared.tiered_kv = None;
                let rows = match state.kv.view() {
                    Some(v) => v,
                    None => Array::zeros::<f32>(&[0, d])?.as_dtype(x.dtype())?,
                };
                shared.kv = Some(rows);
                if let Some(k) = shared.index_keys.clone() {
                    attn_prof(0, &[shared.kv.as_ref().expect("rows"), &k], &mut prof)?;
                } else {
                    attn_prof(0, &[shared.kv.as_ref().expect("rows")], &mut prof)?;
                }
            }
        }
        let rows = shared.kv_nrows();
        if self.indexer.is_some() {
            shared.gathered = None;
        }
        if let Some(indexer) = &self.indexer {
            if rows > 2048 * 8 && fused.is_none() && !wide(t) {
                return Err(Exception::custom(format!("{rows} compressed rows: candidate blocks are ported for the fused and the wide paths only")));
            }
            let count = rows.min(self.index_topk);
            let gpu_pick = fused.filter(|_| rows > self.index_topk && !ablate("choose") && std::env::var("DSV41_HOST_PICK").is_err());
            if fused.is_none() && wide(t) && rows > self.index_topk {
                // the server's flavour for a prompt: its index query (no FP8 rounding of the latent, the FP4 round trip
                // of the roped query), float32 scores, the top-k on the GPU
                let keys = shared.index_keys.as_ref().expect("a key-source layer shares its index keys");
                let qr = rms_norm(&self.base.wq_a.project(x)?, &self.base.q_norm, self.base.norm_eps)?;
                let (cos, sin) = self.base.rope.table(start..start + t);
                let qi = indexer.wq_b.project(&qr)?.reshape(&[t, indexer.heads, indexer.dim])?;
                let qi = self.base.rope.apply_quant_fp4(&qi, &cos, &sin, false, 32, false)?.as_dtype(Dtype::Float32)?;
                let iw = x.matmul(&indexer.weights_proj_t)?;
                // chunks of rows, so the scores of a long prompt stay [1024, rows] at a time
                let chunk = 1024;
                let mut cand: Vec<Array> = Vec::new();
                // The row split (`DSV41_IDX_ROW_SPLIT`, extended to all 8 index layers + short long-context turns
                // under `mcf_indexer=1`): each rank scores and picks its `r_lo..r_hi` rows and gathers via TB5 RDMA.
                // On Layer 20 (`candidate.source == true`), compact `[per, kb]` block IDs are packed alongside
                // `[per, count]` picks in ONE `all_gather` and expanded back into the exact `[t, nblk]` bool mask.
                let min_split_t = if crate::dec_topk::mcf_indexer() && rows >= crate::dec_topk::mcf_min_rows() { 64 } else { 256 };
                let split_cand_all = crate::dec_topk::mcf_indexer() && t >= min_split_t;
                let split = split_group().filter(|_| (self.candidate.is_none() && shared.cand.is_none() && t >= 256) || split_cand_all);
                let split_cand_src = split.is_some()
                    && self.candidate.is_some_and(|c| c.source && (rows + c.block - 1) / c.block > c.topk_blocks);
                let (r_lo, r_hi, per) = match split {
                    Some(g) => {
                        let n = g.size();
                        let per = (t + n - 1) / n;
                        ((g.rank() * per).min(t), ((g.rank() + 1) * per).min(t), per)
                    }
                    None => (0, t, t),
                };
                // the index picks of rows [lo0, hi0), a chunk of rows at a time
                let run = |lo0: i32, hi0: i32, cand: &mut Vec<Array>, cand_ids: &mut Vec<Array>| -> Result<Vec<Array>, Exception> {
                    let mut out = Vec::new();
                    let mut lo = lo0;
                    while lo < hi0 {
                        let hi = (lo + chunk).min(hi0);
                        let (iwc, qic) = (iw.index((lo..hi, ..)), qi.index((lo..hi, .., ..)));
                        let scores = match indexer.scores_tiled(&iwc, &qic, keys, start + lo, r)? {
                            Some(sc) => {
                                if std::env::var("DSV41_IDX_TILE_CHECK").is_ok() {
                                    let want = indexer.scores_f32(&iwc, &qic, keys, start + lo, r)?;
                                    let fin = want.gt(Array::from_slice(&[f32::NEG_INFINITY], &[1]))?;
                                    let zero = Array::from_slice(&[0.0f32], &[1]);
                                    let dmax = r#where(&fin, &sc.subtract(&want)?.abs()?, &zero)?.max(None)?;
                                    let smax = r#where(&fin, &want.abs()?, &zero)?.max(None)?;
                                    let inf_same = sc.gt(Array::from_slice(&[f32::NEG_INFINITY], &[1]))?.eq(&fin)?.all(None)?;
                                    let a = mlx_rs::ops::sort_axis(&with_wide(|_, tk| tk.rows(&sc, count))?, -1)?;
                                    let b = mlx_rs::ops::sort_axis(&with_wide(|_, tk| tk.rows(&want, count))?, -1)?;
                                    let same = a.eq(&b)?.as_dtype(Dtype::Float32)?.mean(None)?;
                                    mlx_rs::transforms::eval([&dmax, &smax, &inf_same, &same])?;
                                    eprintln!("[idx-tile-check] rows {lo}..{hi} of {t}, {rows} keys: largest score difference {:.2e} of {:.2e}; masks equal {}; {:.2}% of pick slots equal", dmax.item::<f32>(), smax.item::<f32>(), inf_same.item::<bool>(), 100.0 * same.item::<f32>());
                                }
                                sc
                            }
                            None => indexer.scores_f32(&iwc, &qic, keys, start + lo, r)?,
                        };
                        let scores = if split_cand_src {
                            if let Some(cids) = with_wide(|_, tk| self.candidate_source_ids(&scores, rows, start + lo, tk))? {
                                cand_ids.push(cids);
                            }
                            scores
                        } else {
                            let chosen = shared.cand.as_ref().map(|c| c.index((lo..hi, ..)));
                            with_wide(|_, tk| self.candidates(scores, rows, start + lo, tk, &mut *cand, chosen.as_ref()))?
                        };
                        let idx = with_wide(|_, tk| tk.rows(&scores, count))?;
                        let lens: Vec<i32> = (lo..hi).map(|query| ((start + query + 1) / r).min(rows)).collect();
                        out.push(r#where(idx.lt(Array::from_slice(&lens, &[hi - lo, 1]))?, &idx, Array::from_slice(&[-1i32], &[1, 1]))?);
                        lo = hi;
                    }
                    Ok(out)
                };
                let mut cand_ids: Vec<Array> = Vec::new();
                let mut parts = run(r_lo, r_hi, &mut cand, &mut cand_ids)?;
                // `DSV41_IDX_ROW_SPLIT=2`: the unsplit picks too, compared with the gathered ones
                let check = if split.is_some() && std::env::var("DSV41_IDX_ROW_SPLIT").map(|v| v == "2").unwrap_or(false) {
                    let whole = run(0, t, &mut Vec::new(), &mut Vec::new())?;
                    Some(if whole.len() == 1 { whole.into_iter().next().expect("one") } else { concatenate_axis(&whole, 0)? })
                } else {
                    None
                };
                if !split_cand_src && self.candidate.is_some_and(|c| c.source) {
                    shared.cand = if cand.is_empty() { None } else { Some(if cand.len() == 1 { cand.pop().expect("one") } else { concatenate_axis(&cand, 0)? }) };
                }
                let picked = match parts.len() {
                    0 => Array::from_slice(&vec![-1i32; 0], &[0, count]),
                    1 => parts.pop().expect("one chunk"),
                    _ => concatenate_axis(&parts, 0)?,
                };
                let picked = match split {
                    Some(g) if split_cand_src => {
                        let c = self.candidate.expect("candidate source");
                        let kb = c.topk_blocks;
                        let nblk = (rows + c.block - 1) / c.block;
                        let local_cids = match cand_ids.len() {
                            0 => Array::from_slice(&vec![-1i32; 0], &[0, kb]),
                            1 => cand_ids.pop().expect("one cand_ids chunk"),
                            _ => concatenate_axis(&cand_ids, 0)?,
                        };
                        let joined = concatenate_axis(&[picked, local_cids], 1)?;
                        let short = per - (r_hi - r_lo);
                        let mine = if short > 0 {
                            concatenate_axis(&[joined, Array::from_slice(&vec![-1i32; (short * (count + kb)) as usize], &[short, count + kb])], 0)?
                        } else {
                            joined
                        };
                        let got = g.all_gather(&mine)?.index((0..t, ..));
                        let got_picks = got.index((.., ..count));
                        let got_cids = got.index((.., count..));
                        shared.cand = Some(Self::cand_mask_from_ids(&got_cids, nblk)?);
                        if let Some(w) = &check {
                            let same = got_picks.eq(w)?.as_dtype(Dtype::Float32)?.mean(None)?;
                            same.eval()?;
                            eprintln!("[idx-split-l20] {t} rows at {start} on rank {} of {}, {rows} keys: {:.4}% of pick slots equal the unsplit picks", g.rank(), g.size(), same.item::<f32>() * 100.0);
                        }
                        got_picks
                    }
                    Some(g) => {
                        // every rank's share padded to `per` rows (-1: no pick), gathered in rank order, cut to the span
                        let short = per - (r_hi - r_lo);
                        let mine = if short > 0 { concatenate_axis(&[picked, Array::from_slice(&vec![-1i32; (short * count) as usize], &[short, count])], 0)? } else { picked };
                        let got = g.all_gather(&mine)?.index((0..t, ..));
                        if let Some(w) = &check {
                            let same = got.eq(w)?.as_dtype(Dtype::Float32)?.mean(None)?;
                            same.eval()?;
                            eprintln!("[idx-split] {t} rows at {start} on rank {} of {}, {rows} keys: {:.4}% of pick slots equal the unsplit picks", g.rank(), g.size(), same.item::<f32>() * 100.0);
                        }
                        got
                    }
                    None => picked,
                };
                shared.chosen = None;
                shared.picks = Some((picked, count));
            } else if let Some(picked) = match (gpu_pick, proj.and_then(|p| p.iw.as_ref().zip(p.q_idx.as_ref()))) {
                // k4 first (`pick_k4`); the chain below where it declines
                (Some(f), Some((iw, q))) if std::env::var("DSV41_IDX_SCORE_OPS").is_err() => {
                    let keys = shared.index_keys.clone().expect("a key-source layer shares its index keys");
                    self.pick_k4(f, q, iw, &keys, start, rows, shared, group)?
                }
                _ => None,
            } {
                shared.chosen = None;
                shared.picks = Some((picked, count));
            } else if let Some(f) = gpu_pick {
                // the pick on the GPU: no host wait. A pick the query does not see yet (its score is -inf) becomes -1.
                let keys = shared.index_keys.as_ref().expect("a key-source layer shares its index keys");
                // The server's flavour takes its fused scores launch (`DSV41_IDX_SCORE_OPS=1` keeps the op chain).
                let fused_scores = match proj.and_then(|p| p.iw.as_ref().zip(p.q_idx.as_ref())) {
                    Some((iw, q)) if std::env::var("DSV41_IDX_SCORE_OPS").is_err() => f.idx_score.scores(q, iw, keys, start, r)?,
                    _ => None,
                };
                let scores = match (fused_scores, proj.and_then(|p| p.iw.as_ref().zip(p.q_idx.as_ref()))) {
                    (Some(s), _) => s,
                    (None, Some((iw, q))) => indexer.scores_from(iw, q, keys, start, r)?,
                    (None, None) => {
                        let qr = rms_norm(&self.base.wq_a.project(&quantize_activation(x)?)?, &self.base.q_norm, self.base.norm_eps)?;
                        indexer.scores(x, &qr, keys, start, r, &self.base.rope)?
                    }
                };
                if std::env::var("DSV41_IDX_SCORE_CHECK").is_ok() {
                    // the fused scores against the op chain's (the reference's roundings), and the picks each gives
                    if let Some((iw, q)) = proj.and_then(|p| p.iw.as_ref().zip(p.q_idx.as_ref())) {
                        let want = indexer.scores_from(iw, q, keys, start, r)?;
                        let finite = want.gt(Array::from_slice(&[f32::NEG_INFINITY], &[1]))?;
                        let d = r#where(&finite, &scores.subtract(&want)?.abs()?, Array::from_slice(&[0.0f32], &[1]))?.max(None)?;
                        let mean = r#where(&finite, &want.abs()?, Array::from_slice(&[0.0f32], &[1]))?.mean(None)?;
                        let a = mlx_rs::ops::sort_axis(&f.topk.rows(&scores, count)?, -1)?;
                        let b = mlx_rs::ops::sort_axis(&f.topk.rows(&want, count)?, -1)?;
                        mlx_rs::transforms::eval([&d, &mean, &a, &b])?;
                        let (av, bv) = (a.as_slice::<i32>().to_vec(), b.as_slice::<i32>().to_vec());
                        let same = av.iter().filter(|x| bv.binary_search(x).is_ok()).count();
                        eprintln!("[idx-score-check] start {start}, {rows} keys: largest score difference {:.3e} (mean |score| {:.3e}); {same} of {} picks shared", d.item::<f32>(), mean.item::<f32>(), av.len());
                    }
                }
                let mut cand = Vec::new();
                let chosen = shared.cand.clone();
                let scores = self.candidates(scores, rows, start, &f.topk, &mut cand, chosen.as_ref())?;
                if self.candidate.is_some_and(|c| c.source) {
                    shared.cand = cand.pop();
                }
                let idx = f.topk.rows(&scores, count)?;
                let lens: Vec<i32> = (0..t).map(|query| ((start + query + 1) / r).min(rows)).collect();
                let picked = r#where(idx.lt(Array::from_slice(&lens, &[t, 1]))?, &idx, Array::from_slice(&[-1i32], &[1, 1]))?;
                if std::env::var("DSV41_PICK_CHECK").is_ok() {
                    let want = Indexer::choose(&scores, count)?;
                    let got = mlx_rs::ops::sort_axis(&picked, -1)?;
                    got.eval()?;
                    let differ = got.as_slice::<i32>().iter().zip(&want).filter(|(a, b)| a != b).count();
                    eprintln!("[pick-check] start {start}, {t} row(s), {rows} compressed rows: {differ} of {} picks differ from the host choice", want.len());
                }
                shared.chosen = None;
                shared.picks = Some((picked, count));
            } else {
            let table = if ablate("choose") && rows > self.index_topk {
                (0..t).flat_map(|_| rows - count..rows).collect()
            } else if rows <= self.index_topk {
                // every completed row is chosen; empties come first, as the reference sorts them
                let mut table = vec![-1i32; (t * rows) as usize];
                for query in 0..t {
                    let visible = ((start + query + 1) / r).min(rows);
                    for row in 0..visible {
                        table[(query * rows + rows - visible + row) as usize] = row;
                    }
                }
                table
            } else {
                let keys = shared.index_keys.as_ref().expect("a key-source layer shares its index keys");
                let scores = match proj.and_then(|p| p.iw.as_ref().zip(p.q_idx.as_ref())) {
                    Some((iw, q)) => indexer.scores_from(iw, q, keys, start, r)?,
                    None => {
                        let qr = rms_norm(&self.base.wq_a.project(&quantize_activation(x)?)?, &self.base.q_norm, self.base.norm_eps)?;
                        indexer.scores(x, &qr, keys, start, r, &self.base.rope)?
                    }
                };
                Indexer::choose(&scores, count)?
            };
            // The fused launches take the pick count as a compile-time constant: a table that widens with every new
            // compressed row (any prompt shorter than the pick limit) recompiled them step after step. Its width is the
            // limit from the start, the missing picks empty (-1), as the kernel already reads empties.
            let width = self.index_topk.max(count);
            let mut padded = vec![-1i32; (t * width) as usize];
            for query in 0..t as usize {
                let (w, c) = (width as usize, count as usize);
                padded[query * w + (w - c)..(query + 1) * w].copy_from_slice(&table[query * c..(query + 1) * c]);
            }
            shared.picks = Some((Array::from_slice(&padded, &[t, width]), width));
            shared.chosen = Some((table, count));
            }
        }
        if self.indexer.is_some() {
            if let Some((p, _)) = shared.picks.clone() {
                attn_prof(1, &[&p], &mut prof)?;
            }
        }
        if prof.is_some() {
            WIDE_PROF.with(|c| c.set(true));
        }
        let old = match &state.window.kv {
            Some(old) => {
                let old_len = start.min(w).min(old.shape()[0]);
                let n = old.shape()[0];
                (old_len > 0).then(|| old.index((n - old_len.., ..)))
            }
            None => None,
        };
        let old_len = old.as_ref().map_or(0, |o| o.shape()[0]);
        let (cos, sin) = self.base.rope.table(start..start + t);
        let (y, kv_all, _) = match fused {
            Some(f) => {
                let (table, count) = shared.picks.as_ref().expect("an index-source layer runs before this one");
                if let Some(ref tr) = shared.tiered_kv {
                    if shared.gathered.is_none() {
                        let (g_kv, _, rem) = tr.gather_sparse(table, None)?;
                        shared.gathered = Some((g_kv, rem));
                    }
                    let (g_kv, rem) = shared.gathered.as_ref().expect("gathered");
                    self.base.core_fused_with(f, x, old.as_ref(), &cos, &sin, start, Some((g_kv, rem, *count)), proj)?
                } else {
                    let pooled = shared.kv.as_ref().expect("a key-source layer runs before this one");
                    self.base.core_fused_with(f, x, old.as_ref(), &cos, &sin, start, Some((pooled, table, *count)), proj)?
                }
            }
            None if wide(t) => {
                let (table, count) = shared.picks.as_ref().expect("an index-source layer runs before this one");
                if let Some(ref tr) = shared.tiered_kv {
                    if shared.gathered.is_none() {
                        let (g_kv, _, rem) = tr.gather_sparse(table, None)?;
                        shared.gathered = Some((g_kv, rem));
                    }
                    let (g_kv, rem) = shared.gathered.as_ref().expect("gathered");
                    self.base.core_wide(x, old.as_ref(), &cos, &sin, start, Some((g_kv, rem, *count)))?
                } else {
                    let pooled = shared.kv.as_ref().expect("a key-source layer runs before this one");
                    self.base.core_wide(x, old.as_ref(), &cos, &sin, start, Some((pooled, table, *count)))?
                }
            }
            None => {
                let (table, count) = shared.chosen.as_ref().expect("an index-source layer ran before this one on the host path (the fused pick leaves no host table)");
                let slots = Slots::with_chosen(t, start, old_len, w, Some((table, *count)));
                let pooled = match (&shared.kv, &shared.tiered_kv) {
                    (Some(kv), _) => kv.clone(),
                    (None, Some(tr)) => match tr.materialize_bf16()? {
                        Some(v) => v,
                        None => Array::zeros::<f32>(&[0, d])?.as_dtype(x.dtype())?,
                    },
                    (None, None) => return Err(Exception::custom("a key-source layer runs before this one")),
                };
                self.base.core_with(x, old.as_ref(), &cos, &sin, &slots, Some(&pooled))?
            }
        };
        let n = kv_all.shape()[0];
        state.window.kv = Some(kv_all.index(((n - w).max(0).., ..)));
        Ok(y)
    }
}

#[cfg(test)]
mod rope_quant_tests {
    use super::*;
    use crate::quant::{
        quantize_activation_fp4_launch, quantize_activation_fp4_ops, quantize_activation_launch,
        quantize_activation_ops,
    };

    fn make_bf16(shape: &[i32], seed: u64) -> Array {
        let total: usize = shape.iter().map(|&x| x as usize).product();
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut vals = Vec::with_capacity(total);
        for i in 0..total {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Mix wide dynamic ranges (near-zero, normal, large, negatives, exact powers of two)
            let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
            let scale = match i % 11 {
                0 => 0.0,
                1 => 1e-4,
                2 => 0.25,
                3 => 6.0,
                4 => 45.0,
                _ => 3.5,
            };
            vals.push(u * scale);
        }
        Array::from_slice(&vals, shape).as_dtype(Dtype::Bfloat16).unwrap()
    }

    fn bf16_bit_diffs(a: &Array, b: &Array) -> usize {
        let aa = a.view_dtype(Dtype::Uint16).unwrap().contiguous().unwrap();
        let bb = b.view_dtype(Dtype::Uint16).unwrap().contiguous().unwrap();
        mlx_rs::transforms::eval([&aa, &bb]).unwrap();
        aa.as_slice::<u16>()
            .iter()
            .zip(bb.as_slice::<u16>())
            .filter(|(x, y)| x != y)
            .count()
    }

    #[test]
    fn rope_quant_fused_zero_bit_diff_and_abba() {
        let rope = Rope::new(64, 1_000_000.0);

        // 1. Exhaustive 0-bit-diff parity check across decode, prefill, inverse, NVFP4 (gs=16, e4m3),
        //    MXFP4 (gs=32, pow2), and FP8 (gs=32, pow2) against stock ops AND 2-launch Metal.
        let fp4_cases = [
            ([1, 1, 512], 16, true, false),
            ([6, 1, 512], 16, true, false),
            ([64, 1, 512], 16, true, false),
            ([257, 1, 512], 16, true, false),
            ([1, 1, 128], 32, false, false),
            ([6, 32, 128], 32, false, false),
            ([128, 32, 128], 32, false, false),
            ([17, 3, 128], 32, false, true),
        ];
        for (idx, &(shape, gs, e4m3, inv)) in fp4_cases.iter().enumerate() {
            let x = make_bf16(&shape, 100 + idx as u64);
            let (cos, sin) = rope.table(1000..1000 + shape[0]);
            let ref_ops = quantize_activation_fp4_ops(&rope.apply_ops(&x, &cos, &sin, inv).unwrap(), gs, e4m3).unwrap();
            let ref_2k = quantize_activation_fp4_launch(&rope.apply_launch(&x, &cos, &sin, inv).unwrap(), gs, e4m3).unwrap();
            let fused = rope.apply_quant_fp4_launch(&x, &cos, &sin, inv, gs, e4m3).unwrap();
            let d_ops = bf16_bit_diffs(&fused, &ref_ops);
            let d_2k = bf16_bit_diffs(&fused, &ref_2k);
            assert_eq!(d_ops, 0, "FP4 fused vs ops mismatch for shape={shape:?} gs={gs} e4m3={e4m3} inv={inv}");
            assert_eq!(d_2k, 0, "FP4 fused vs 2-launch mismatch for shape={shape:?} gs={gs} e4m3={e4m3} inv={inv}");
        }

        let fp8_cases = [
            ([1, 1, 512], false),
            ([6, 1, 512], false),
            ([64, 1, 512], false),
            ([1, 16, 512], true),
            ([6, 16, 512], true),
            ([257, 1, 512], false),
            ([17, 32, 512], true),
        ];
        for (idx, &(shape, inv)) in fp8_cases.iter().enumerate() {
            let x = make_bf16(&shape, 200 + idx as u64);
            let (cos, sin) = rope.table(2000..2000 + shape[0]);
            let ref_ops = quantize_activation_ops(&rope.apply_ops(&x, &cos, &sin, inv).unwrap()).unwrap();
            let ref_2k = quantize_activation_launch(&rope.apply_launch(&x, &cos, &sin, inv).unwrap()).unwrap();
            let fused = rope.apply_quant_fp8_launch(&x, &cos, &sin, inv).unwrap();
            let d_2k = bf16_bit_diffs(&fused, &ref_2k);
            let d_ops_val = fused.ne(&ref_ops).unwrap().as_dtype(Dtype::Int32).unwrap().sum(None).unwrap();
            d_ops_val.eval().unwrap();
            assert_eq!(d_2k, 0, "FP8 fused vs 2-launch raw-bit mismatch for shape={shape:?} inv={inv}");
            assert_eq!(d_ops_val.item::<i32>(), 0, "FP8 fused vs ops value mismatch for shape={shape:?} inv={inv}");
        }

        // 2. Paired ABBA latency benchmark on M5 Ultra (40-layer-equivalent batches)
        let bench_abba = |label: &str, iters: usize, run_unfused: &dyn Fn() -> Array, run_fused: &dyn Fn() -> Array| {
            // Warmup
            for _ in 0..5 {
                run_unfused().eval().unwrap();
                run_fused().eval().unwrap();
            }
            let measure = |f: &dyn Fn() -> Array| -> f64 {
                let t0 = std::time::Instant::now();
                let mut acc = Vec::with_capacity(iters);
                for _ in 0..iters {
                    acc.push(f());
                }
                mlx_rs::transforms::eval(acc.iter()).unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            let a1 = measure(run_unfused);
            let b1 = measure(run_fused);
            let b2 = measure(run_fused);
            let a2 = measure(run_unfused);
            let u_us = 0.5 * (a1 + a2);
            let f_us = 0.5 * (b1 + b2);
            eprintln!("[ABBA rope_quant] {label}: unfused={u_us:.1}us fused={f_us:.1}us speedup={:.2}x (A={a1:.1}/{a2:.1} B={b1:.1}/{b2:.1})", u_us / f_us);
        };

        // Decode: compressed KV [6, 1, 512] FP4 gs=16 e4m3 (vs 2-launch Metal)
        let x_dec_kv = make_bf16(&[6, 1, 512], 301);
        let (c_dec, s_dec) = rope.table(5000..5006);
        mlx_rs::transforms::eval([&x_dec_kv, &c_dec, &s_dec]).unwrap();
        bench_abba(
            "decode_kv_fp4 [6,1,512] vs 2-launch",
            40,
            &|| quantize_activation_fp4_launch(&rope.apply_launch(&x_dec_kv, &c_dec, &s_dec, false).unwrap(), 16, true).unwrap(),
            &|| rope.apply_quant_fp4_launch(&x_dec_kv, &c_dec, &s_dec, false, 16, true).unwrap(),
        );

        // Prefill: indexer query qi [1024, 32, 128] FP4 gs=32 pow2 (vs prior stock ops & vs 2-launch)
        let x_pref_qi = make_bf16(&[1024, 32, 128], 302);
        let (c_pref, s_pref) = rope.table(0..1024);
        mlx_rs::transforms::eval([&x_pref_qi, &c_pref, &s_pref]).unwrap();
        bench_abba(
            "prefill_qi_fp4 [1024,32,128] vs prior-ops",
            10,
            &|| quantize_activation_fp4_ops(&rope.apply_ops(&x_pref_qi, &c_pref, &s_pref, false).unwrap(), 32, false).unwrap(),
            &|| rope.apply_quant_fp4_launch(&x_pref_qi, &c_pref, &s_pref, false, 32, false).unwrap(),
        );
        bench_abba(
            "prefill_qi_fp4 [1024,32,128] vs 2-launch",
            10,
            &|| quantize_activation_fp4_launch(&rope.apply_launch(&x_pref_qi, &c_pref, &s_pref, false).unwrap(), 32, false).unwrap(),
            &|| rope.apply_quant_fp4_launch(&x_pref_qi, &c_pref, &s_pref, false, 32, false).unwrap(),
        );

        // Prefill: q [1024, 32, 512] single-launch rope vs prior apply_ops
        let x_pref_q = make_bf16(&[1024, 32, 512], 303);
        mlx_rs::transforms::eval([&x_pref_q]).unwrap();
        bench_abba(
            "prefill_q_rope [1024,32,512] launch vs ops",
            10,
            &|| rope.apply_ops(&x_pref_q, &c_pref, &s_pref, false).unwrap(),
            &|| rope.apply_launch(&x_pref_q, &c_pref, &s_pref, false).unwrap(),
        );

        // Prefill: SWA kv_new [1024, 1, 512] FP8 vs 2-launch
        let x_pref_kv = make_bf16(&[1024, 1, 512], 304);
        mlx_rs::transforms::eval([&x_pref_kv]).unwrap();
        bench_abba(
            "prefill_kv_fp8 [1024,1,512] vs 2-launch",
            20,
            &|| quantize_activation_launch(&rope.apply_launch(&x_pref_kv, &c_pref, &s_pref, false).unwrap()).unwrap(),
            &|| rope.apply_quant_fp8_launch(&x_pref_kv, &c_pref, &s_pref, false).unwrap(),
        );
    }

    #[test]
    fn cand_mask_from_ids_preserves_block_zero_with_padding() {
        // Row 0 has block 0 valid followed by -1 padding; row 1 has only -1; row 2 has boundary block nblk-1.
        let cids = Array::from_slice(&[0i32, 3, -1, -1, -1, -1, -1, -1, 7, 0, 2, -1], &[3, 4]);
        let mask = SparseAttention::cand_mask_from_ids(&cids, 8).unwrap();
        mask.eval().unwrap();
        assert_eq!(mask.shape(), &[3, 8]);
        let got = mask.as_slice::<bool>();
        let want = [
            true, false, false, true, false, false, false, false,
            false, false, false, false, false, false, false, false,
            true, false, true, false, false, false, false, true,
        ];
        assert_eq!(got, &want);
    }

    #[test]
    #[ignore]
    fn bench_prefill_8layer_row_split_m5_ultra() {
        // Measure prefill `scores_tiled` (`idx_nax`) + `TopK` for a 1024-row chunk (unsplit 1024 rows vs
        // 4-Mac split 256 rows/rank) across 5 previously unsplit layers (L20 + L24/28/32/36).
        let idx = Indexer {
            wq_b: Packed {
                weight: Array::zeros::<u32>(&[1, 1]).unwrap(),
                scales: Array::zeros::<u8>(&[1, 1]).unwrap(),
                group_size: 32,
                bits: 4,
                mode: "mxfp4",
            },
            weights_proj_t: Array::zeros::<f32>(&[1, 32]).unwrap(),
            wk_t: None,
            k_norm: None,
            heads: 32,
            dim: 128,
        };
        let tk = crate::topk::TopK::new().unwrap();
        let q1024 = mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[1024, 32, 128], None).unwrap();
        let iw1024 = mlx_rs::random::uniform::<_, f32>(0.0, 1.0, &[1024, 32], None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let q256 = q1024.index((0..256, .., ..)).contiguous().unwrap();
        let iw256 = iw1024.index((0..256, ..)).contiguous().unwrap();
        let keys_max = mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[262_144, 128], None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        mlx_rs::transforms::eval([&q1024, &iw1024, &q256, &iw256, &keys_max]).unwrap();

        eprintln!("=== M5 Ultra Prefill 1024-Row Chunk Indexer Bench (L20 + L24/28/32/36: Unsplit vs 4-Mac Split) ===");
        eprintln!("{:>6} {:>7} | {:>10} {:>10} | {:>10} {:>10} | {:>8}", "ctx", "nb", "1L_unsplit", "1L_split", "5L_unsplit", "5L_split*", "speedup");
        for &(ctx_k, nb) in &[(64, 32_768i32), (128, 65_536), (256, 131_072), (512, 262_144)] {
            let keys = keys_max.index((0..nb, ..));
            let start = nb * 2 - 1024;
            let measure = |q: &Array, iw: &Array| -> f64 {
                for _ in 0..2 {
                    let sc = idx.scores_tiled(iw, q, &keys, start, 2).unwrap().unwrap();
                    let p = tk.rows(&sc, 512).unwrap();
                    p.eval().unwrap();
                }
                let iters = 4usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let sc = idx.scores_tiled(iw, q, &keys, start, 2).unwrap().unwrap();
                    let p = tk.rows(&sc, 512).unwrap();
                    p.eval().unwrap();
                }
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let t_full = measure(&q1024, &iw1024);
            let t_split = measure(&q256, &iw256);
            // 5 layers (L20 gathers 2560 i32/row = 10 MB -> ~1.3 ms TB5; L24-36 gather 512 i32/row = 2 MB -> ~0.3 ms x 4)
            let rdma_5l = 1.3 + 4.0 * 0.3;
            let five_full = 5.0 * t_full;
            let five_split = 5.0 * t_split + rdma_5l;
            eprintln!(
                "{:>5}K {:>7} | {:>8.2}ms {:>8.2}ms | {:>8.2}ms {:>8.2}ms | {:>7.2}x",
                ctx_k, nb, t_full, t_split, five_full, five_split, five_full / five_split
            );
        }
    }
}
