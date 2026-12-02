//! One DeepSeek-V4.1 mixture-of-experts layer: router, routed experts, shared expert.
//!
//! Follows the reference forward (oMLX `patches/deepseek_v41/language.py`, MIT, itself following
//! DeepSeek's `inference/model.py`): `sqrtsoftplus` scores, top-k by score plus a selection-only bias,
//! weights renormalized and scaled, SwiGLU with a clamp, and FP8 activation rounding in front of every
//! quantized projection.

use mlx_rs::{
    error::Exception,
    ops::{argsort, argsort_axis, indexing::IndexOp, logaddexp, maximum, minimum, sigmoid},
    Array, Dtype,
};

use crate::{ffi, quant::quantize_activation};

fn f32s(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// A projection (or a bank of them) stored packed, as the checkpoint ships it.
#[derive(Clone)]
pub struct Packed {
    pub weight: Array,
    pub scales: Array,
    pub bits: i32,
    pub mode: &'static str,
    pub group_size: i32,
}

impl Packed {
    pub fn mxfp4(weight: Array, scales: Array) -> Self {
        Self { weight, scales, bits: 4, mode: "mxfp4", group_size: 32 }
    }
    pub fn mxfp8(weight: Array, scales: Array) -> Self {
        Self { weight, scales, bits: 8, mode: "mxfp8", group_size: 32 }
    }
    /// Dense projection: `x @ W^T`. A prompt-width call (`DENSE_ROWS` rows or more, bf16) of an MXFP8 weight takes a
    /// dense bf16 copy of it (`dense_copy`: dequantized once, exact for MXFP8) and MLX's bf16 product, as mlx-serve
    /// keeps its attention outputs and the Engram projection dense: 15-32% faster than MLX's MXFP8 product at 2,048 to
    /// 8,192 rows on an M5 Ultra (ms002, 2026-11-29). `DSV41_DENSE_PROMPT=0` keeps the quantized product everywhere.
    pub fn project(&self, x: &Array) -> Result<Array, Exception> {
        if self.bits == 8 && self.mode == "mxfp8" && self.weight.ndim() == 2 && x.ndim() == 2 && x.shape()[0] >= DENSE_ROWS && x.dtype() == mlx_rs::Dtype::Bfloat16 && dense_prompt() {
            let w = dense_copy(self)?;
            return x.matmul(&w);
        }
        // `DSV41_EXACT_ROWS=1` (a check mode, slow): a decode-width call one row at a time, so a row's result does not
        // depend on the call's other rows (MLX picks its quantized kernel by the row count: qmv_mma up to 16 rows,
        // split-K on the matrix units from 8 where rows x outputs >= 16384); with `DSV41_WO_A_NAX=0` a group round's
        // rows are then exact against plain decode
        if exact_rows() && x.ndim() == 2 && x.shape()[0] > 1 && x.shape()[0] < DENSE_ROWS {
            use mlx_rs::ops::indexing::IndexOp;
            let n = x.shape()[0];
            let rows: Vec<Array> = (0..n).map(|i| ffi::qmm(&x.index((i..i + 1, ..)), &self.weight, &self.scales, self.group_size, self.bits, self.mode)).collect::<Result<_, _>>()?;
            return mlx_rs::ops::concatenate_axis(&rows, 0);
        }
        ffi::qmm(x, &self.weight, &self.scales, self.group_size, self.bits, self.mode)
    }
    /// Bank of projections: row `i` of `x` goes through matrix `indices[i]`.
    /// `project` for a decode-width call (`dec_dense` on, an MXFP8 2-D weight, bf16 rows, `dec_dense_min()` to 16
    /// rows): the product over the kept bf16 copy (`dense_copy`, the one the prompt path keeps), the rows padded to 16
    /// with zeros first (MLX's matrix product at 16 rows reads the copy at ~1 TB/s; at 6-15 rows MLX takes slower
    /// kernels) and the first rows of the result kept. Each row's result does not depend on the call's other rows.
    pub fn project_dec(&self, x: &Array) -> Result<Array, Exception> {
        if dec_dense_log() && dec_dense() {
            static WHY: std::sync::Once = std::sync::Once::new();
            WHY.call_once(|| eprintln!("[dec-dense] first call: bits {} mode {} weight {:?} x {:?} {:?}", self.bits, self.mode, self.weight.shape(), x.shape(), x.dtype()));
        }
        if self.bits == 8 && self.mode == "mxfp8" && self.weight.ndim() == 2 && x.ndim() == 2 && x.dtype() == mlx_rs::Dtype::Bfloat16 {
            let r = x.shape()[0];
            let n = self.weight.shape()[0];
            let k = x.shape()[1];
            let nax_min = match wo_b_nax_mode() {
                1 => 4,
                2 => 2,
                _ => i32::MAX,
            };
            if r >= nax_min && r <= 32 && n % 32 == 0 && k % 64 == 0 {
                return self.project_dec_nax(x);
            }
            if dec_dense() && r >= dec_dense_min() && r <= 16 {
                if dec_dense_log() {
                    static SEEN: std::sync::Mutex<[bool; 17]> = std::sync::Mutex::new([false; 17]);
                    if let Ok(mut seen) = SEEN.lock() {
                        if !seen[r as usize] {
                            seen[r as usize] = true;
                            eprintln!("[dec-dense] engaged at {r} rows: weight {:?}", self.weight.shape());
                        }
                    }
                }
                let w = dense_copy(self)?;
                if r == 16 {
                    return x.matmul(&w);
                }
                use mlx_rs::ops::indexing::IndexOp;
                let pad = Array::zeros::<f32>(&[16 - r, x.shape()[1]])?.as_dtype(mlx_rs::Dtype::Bfloat16)?;
                return Ok(mlx_rs::ops::concatenate_axis(&[x.clone(), pad], 0)?.matmul(&w)?.index((0..r, ..)));
            }
        }
        self.project(x)
    }

    fn project_dec_nax(&self, x: &Array) -> Result<Array, Exception> {
        self.project_dec_nax_dtype(x, mlx_rs::Dtype::Bfloat16)
    }

    /// Split-K RM-bucketed MXFP8 NAX projection (`dec_wo_b_nax.metal`) with configurable output dtype (`Bfloat16` or `Float32`).
    pub fn project_dec_nax_dtype(&self, x: &Array, out_dt: mlx_rs::Dtype) -> Result<Array, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let rows = x.shape()[0];
        if rows > 16 {
            let tiles = (rows + 15) / 16;
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut lo = 0;
            for t in 0..tiles {
                let nr = rows / tiles + i32::from(t < rows % tiles);
                parts.push(self.project_dec_nax_dtype(&x.index((lo..lo + nr, ..)), out_dt)?);
                lo += nr;
            }
            return mlx_rs::ops::concatenate_axis(&parts, 0);
        }
        let x_c = x.contiguous()?;
        let n = self.weight.shape()[0];
        let k = x_c.shape()[1];
        let sk = if k % 256 == 0 {
            4
        } else if k % 192 == 0 {
            3
        } else if k % 128 == 0 {
            2
        } else {
            1
        };
        let tiles = n / 32;
        WO_B_NAX_KERNEL.with(|cell| {
            let kern = cell.get_or_init(|| {
                crate::fastk::MetalKernel::new(
                    "dsv41_dec_wo_b_nax",
                    &["x", "w", "scales"],
                    &["out"],
                    include_str!("kernels/dec_wo_b_nax.metal"),
                    include_str!("kernels/dec_nax_header.metal"),
                )
                .map_err(|e| e.what().to_string())
            });
            match kern {
                Ok(kernel) => {
                    let rm = if rows <= 8 { 8 } else { 16 };
                    let out = kernel.apply(
                        &[&x_c, &self.weight, &self.scales],
                        &crate::fastk::Launch {
                            outputs: &[(&[rows, n], out_dt)],
                            grid: [tiles * sk * 32, 1, 1],
                            threadgroup: [sk * 32, 1, 1],
                            ints: &[("RM", rm), ("K", k), ("N", n), ("SK", sk)],
                            dtypes: &[("OT", out_dt)],
                            bools: &[],
                        },
                    )?;
                    Ok(out[0].clone())
                }
                Err(e) => Err(Exception::custom(e.clone())),
            }
        })
    }
    pub fn project_selected(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array, Exception> {
        ffi::gather_qmm(x, &self.weight, &self.scales, indices, self.group_size, self.bits, self.mode, sorted)
    }
    pub fn nbytes(&self) -> usize {
        self.weight.nbytes() + self.scales.nbytes()
    }
}

/// Single-pass 16-row MXFP8 NAX `wo_b` (`wo_b_nax` switch, `DSV41_WO_B_NAX=0|1|2`, default 1, ABBA-verified e22):
/// 0 = MLX `ffi::qmm`, 1 = NAX for R >= 4, 2 = NAX for R >= 2.
pub static WO_B_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn wo_b_nax_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match WO_B_NAX.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_WO_B_NAX").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).min(2);
            WO_B_NAX.store(v, Relaxed);
            v
        }
    }
}

thread_local! {
    static WO_B_NAX_KERNEL: std::cell::OnceCell<Result<crate::fastk::MetalKernel, String>> = const { std::cell::OnceCell::new() };
}

/// Decode-width dense products for MXFP8 weights (Codex item 4, mlx-serve's `DEC_DENSE`; `Packed::project_dec`, used
/// for the attention's `wo_b`): 0 off, 1 on, 2 not decided yet (`DSV41_DEC_DENSE=1` read on first use); the server's
/// `dec_dense` switch. Measured (ms002, `--wob-bench`, a rank's wo_b): MLX's MXFP8 product ~35 us a layer at 6-16 rows
/// (19 at 5), the kept bf16 copy padded to 16 rows ~24 (21 at 16).
pub static DEC_DENSE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn dec_dense() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DEC_DENSE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DEC_DENSE").map(|v| v == "1").unwrap_or(false);
            DEC_DENSE.store(on as u8, Relaxed);
            on
        }
    }
}

/// The fewest rows `project_dec` takes the dense copy for (MLX's MXFP8 product is the faster one up to 5 rows):
/// `DSV41_DEC_DENSE_MIN`, 6 by default (1-16).
fn dec_dense_min() -> i32 {
    static M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("DSV41_DEC_DENSE_MIN").ok().and_then(|v| v.parse().ok()).filter(|v| (1..=16).contains(v)).unwrap_or(6))
}

/// `DSV41_DEC_DENSE_LOG` (a check mode): `project_dec` says once what its first call gets and once a row count where
/// the dense copy serves.
fn dec_dense_log() -> bool {
    static L: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("DSV41_DEC_DENSE_LOG").is_ok())
}

fn exact_rows() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DSV41_EXACT_ROWS").is_ok())
}

/// The fewest rows a projection call takes the dense copy for (decode widths keep the quantized product).
const DENSE_ROWS: i32 = 64;

fn dense_prompt() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DENSE_ON.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DENSE_PROMPT").map(|v| v != "0").unwrap_or(true);
            DENSE_ON.store(on as u8, Relaxed);
            on
        }
    }
}

/// `dense_prompt`'s setting once read (2: not yet); the rank binary's `DSV41_DENSE_ALT` flips it trial by trial.
pub static DENSE_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

thread_local! {
    /// Dense bf16 copies of MXFP8 weights (a transposed view, for `x @ W^T`), keyed by the weight's DATA address and
    /// holding the weight itself, so its buffer cannot be freed and its address reused by another weight while the
    /// entry lives (a handle's address could be: a dropped handle's slot goes to the next array made), and a cloned
    /// `Packed` (a new handle on the same buffer) finds the same copy. A rank's model runs on one thread.
    static DENSE: std::cell::RefCell<std::collections::HashMap<usize, (Array, Array)>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// `p`'s weight as a dense bf16 array viewed as [in, out], made on first use and kept.
fn dense_copy(p: &Packed) -> Result<Array, Exception> {
    p.weight.eval()?;
    let key = unsafe { mlx_sys::mlx_array_data_uint32(p.weight.as_ptr()) } as usize;
    if key == 0 {
        return Err(Exception::custom("a packed weight with no data pointer"));
    }
    if let Some((_, w)) = DENSE.with(|d| d.borrow().get(&key).cloned()) {
        return Ok(w);
    }
    // [out, in] as dequantized; the product reads it through a transposed view (MLX's GEMM takes B transposed)
    let w = ffi::dequantize_mxfp8(&p.weight, &p.scales, mlx_rs::Dtype::Bfloat16)?;
    w.eval()?;
    let w = w.t();
    DENSE.with(|d| d.borrow_mut().insert(key, (p.weight.clone(), w.clone())));
    Ok(w)
}

pub struct MoeLayer {
    /// Router weight transposed to [dim, experts], float32.
    pub gate_wt: Array,
    /// Selection-only bias, [experts], float32.
    pub gate_bias: Array,
    pub routed: [Packed; 3], // w1 (gate), w3 (up), w2 (down), each [experts, out, packed]
    pub shared: [Packed; 3], // the same three for the always-on expert
    pub top_k: i32,
    pub route_scale: f32,
    pub swiglu_limit: f32,
}

/// `DSV41_PROMPT_PROFILE=1`: the prompt expert half's stages evaluated alone and timed, ns summed: router, sort and
/// row copy, gate/up product, activation, down product, shared expert, combine.
pub static MOE_STAGE_NS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

fn moe_prof(stage: usize, arrays: &[&Array], t: &mut Option<std::time::Instant>) -> Result<(), Exception> {
    if let Some(t0) = t {
        mlx_rs::transforms::eval(arrays.iter().copied())?;
        MOE_STAGE_NS[stage].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        *t = Some(std::time::Instant::now());
    }
    Ok(())
}

thread_local! {
    static NAX: std::cell::RefCell<Option<crate::gather_nax::GatherNax>> = const { std::cell::RefCell::new(None) };
}

thread_local! {
    static TOPS: std::cell::RefCell<Option<crate::gather_tops::GatherTops>> = const { std::cell::RefCell::new(None) };
}

/// The native scaled-MXFP4 matrix-unit product (`gather_tops.rs`) where the switch `moe_tops` is on and it serves the call.
fn tops_sorted(x: &Array, w: &Array, scales: &Array, idx: &Array, group: i32) -> Result<Option<Array>, Exception> {
    if !crate::gather_tops::moe_tops() {
        return Ok(None);
    }
    TOPS.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_none() {
            *t = Some(crate::gather_tops::GatherTops::new()?);
        }
        t.as_ref().expect("tops kernels").sorted(x, w, scales, idx, group)
    })
}

fn with_nax<R>(f: impl FnOnce(&crate::gather_nax::GatherNax) -> Result<R, Exception>) -> Result<R, Exception> {
    NAX.with(|n| {
        let mut n = n.borrow_mut();
        if n.is_none() {
            *n = Some(crate::gather_nax::GatherNax::new()?);
        }
        f(n.as_ref().expect("gather kernels"))
    })
}

/// `DSV41_ABLATE2=a,b` (timing labs only, values wrong): "split" gives the expert side's mixing split constant outputs
/// (`FusedMixes::stage_x`), "router" gives the fused expert launch fixed, all-distinct picks in place of its two router
/// launches (`FusedMoe::launch`).
pub fn ablate2(what: &str) -> bool {
    static A: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    A.get_or_init(|| std::env::var("DSV41_ABLATE2").unwrap_or_default()).split(',').any(|a| a == what)
}

/// `DSV41_ROUTE_DUMP=<file>` (a lab switch): a call's expert ids appended to the file as a record (the layer's address
/// u64, rows u32, top_k u32, then rows x top_k u32), from the prompt router and the fused decode router alike, for
/// expert-sharing statistics offline. Reads the ids back (a wait): labs only.
pub fn dump_routes(layer: u64, idx: &Array, top_k: i32) -> Result<(), Exception> {
    static DUMP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(path) = DUMP.get_or_init(|| std::env::var("DSV41_ROUTE_DUMP").ok()) else { return Ok(()) };
    use std::io::Write;
    let flat = idx.as_dtype(Dtype::Uint32)?.contiguous()?;
    flat.eval()?;
    let ids: &[u32] = flat.as_slice();
    let mut rec = Vec::with_capacity(16 + 4 * ids.len());
    rec.extend_from_slice(&layer.to_le_bytes());
    rec.extend_from_slice(&(idx.shape()[0] as u32).to_le_bytes());
    rec.extend_from_slice(&(top_k as u32).to_le_bytes());
    for v in ids {
        rec.extend_from_slice(&v.to_le_bytes());
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(&rec);
    }
    Ok(())
}

impl MoeLayer {
    /// Expert ids ([rows, top_k], uint32) and their weights ([rows, top_k], float32).
    pub fn route(&self, x: &Array) -> Result<(Array, Array), Exception> {
        let raw = x.as_dtype(Dtype::Float32)?.matmul(&self.gate_wt)?;
        let scores = logaddexp(&raw, f32s(0.0))?.sqrt()?; // sqrt(softplus(raw))
        let order = argsort_axis(scores.add(&self.gate_bias)?.negative()?, -1)?;
        let idx = order.index((.., ..self.top_k));
        let picked = scores.take_along_axis(&idx, -1)?;
        let weights = picked
            .divide(picked.sum_axis(-1, true)?.add(f32s(1e-20))?)?
            .multiply(f32s(self.route_scale))?;
        let idx = idx.as_dtype(Dtype::Uint32)?;
        dump_routes(self as *const Self as u64, &idx, self.top_k)?;
        Ok((idx, weights))
    }

    /// `silu(min(gate, limit)) * clip(up, limit)`, times the routing weight when given, cast to the
    /// activation dtype and rounded to FP8: the input of the down projection.
    fn swiglu(&self, gate: &Array, up: &Array, weights: Option<&Array>) -> Result<Array, Exception> {
        let dtype = gate.dtype();
        let mut g = gate.as_dtype(Dtype::Float32)?;
        let mut u = up.as_dtype(Dtype::Float32)?;
        if self.swiglu_limit != 0.0 {
            g = minimum(&g, f32s(self.swiglu_limit))?;
            u = minimum(maximum(&u, f32s(-self.swiglu_limit))?, f32s(self.swiglu_limit))?;
        }
        let mut y = g.multiply(sigmoid(&g)?)?.multiply(&u)?;
        if let Some(w) = weights {
            y = y.multiply(w)?;
        }
        quantize_activation(&y.as_dtype(dtype)?)
    }

    /// This Mac's contribution to the layer output, float32 [rows, dim] (the whole output when the
    /// layer is not sharded).
    ///
    /// `expert_major` sorts the (row, expert) pairs by expert before the banked matmuls, so each
    /// selected expert's weights are read once for all the rows routed to it.
    pub fn partial(&self, x: &Array, expert_major: bool) -> Result<Array, Exception> {
        if self.stock_released() {
            return Err(Exception::custom("the stock expert path's gate/up weights were released (the fused gate/up bank holds them); DSV41_KEEP_STOCK_EXPERTS=1 keeps both"));
        }
        let rows = x.shape()[0];
        let dim = x.shape()[1];
        let k = self.top_k;
        let (idx, weights) = self.route(x)?;
        // mlx-serve's flavour (`attn::set_server_flavour`) feeds the experts the normed input as it is
        let xq = if crate::attn::server_flavour() { x.clone() } else { quantize_activation(x)? };
        let [w1, w3, w2] = &self.routed;

        let routed = if expert_major {
            let flat = idx.reshape(&[-1])?;
            let order = argsort(&flat)?;
            let inverse = argsort(&order)?;
            let token = order.floor_divide(Array::from_slice(&[k as u32], &[1]))?;
            let xs = xq.take_axis(&token, 0)?.reshape(&[rows * k, 1, dim])?;
            let ids = flat.take_axis(&order, 0)?;
            let wts = weights.reshape(&[-1])?.take_axis(&order, 0)?.reshape(&[rows * k, 1, 1])?;
            let gate = w1.project_selected(&xs, &ids, true)?;
            let up = w3.project_selected(&xs, &ids, true)?;
            let y = self.swiglu(&gate, &up, Some(&wts))?;
            w2.project_selected(&y, &ids, true)?
                .reshape(&[rows * k, dim])?
                .take_axis(&inverse, 0)?
                .reshape(&[rows, k, dim])?
                .as_dtype(Dtype::Float32)?
                .sum_axis(1, false)?
        } else {
            let xe = xq.reshape(&[rows, 1, 1, dim])?;
            let gate = w1.project_selected(&xe, &idx, false)?;
            let up = w3.project_selected(&xe, &idx, false)?;
            let y = self.swiglu(&gate, &up, Some(&weights.reshape(&[rows, k, 1, 1])?))?;
            w2.project_selected(&y, &idx, false)?
                .as_dtype(Dtype::Float32)?
                .sum_axes(&[1, 2], false)?
        };

        let [s1, s3, s2] = &self.shared;
        let sy = self.swiglu(&s1.project(&xq)?, &s3.project(&xq)?, None)?;
        let shared = s2.project(&sy)?.as_dtype(Dtype::Float32)?;
        routed.add(shared)
    }

    /// The prompt-width expert half in mlx-serve's flavour (its `moePrefill`): the rows sorted by expert, the gate
    /// and up products as ONE gathered product on the fused gate/up bank `gu` with each sorted entry's input row as
    /// an index (no copy of the rows), the clamped SwiGLU times the routing weight (`moe_act.metal`), the down product,
    /// and a row's k outputs added with the shared expert's in one launch (`moe_combine.metal`); no FP8 roundings.
    /// [rows, dim] in x's dtype (bf16).
    pub fn partial_prompt(&self, x: &Array, gu: &(Array, Array)) -> Result<Array, Exception> {
        thread_local! {
            static K: std::cell::RefCell<Option<(crate::fastk::MetalKernel, crate::fastk::MetalKernel)>> = const { std::cell::RefCell::new(None) };
        }
        let (rows, dim, k) = (x.shape()[0], x.shape()[1], self.top_k);
        let n = rows * k;
        let dt = x.dtype();
        let mut prof = if std::env::var("DSV41_PROMPT_PROFILE").is_ok() {
            x.eval()?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let (idx, weights) = self.route(x)?;
        moe_prof(0, &[&idx, &weights], &mut prof)?;
        let flat = idx.reshape(&[-1])?.as_dtype(Dtype::Uint32)?;
        let order = argsort(&flat)?;
        let inverse = argsort(&order)?.as_dtype(Dtype::Uint32)?;
        let row_of = order.floor_divide(Array::from_slice(&[k as u32], &[1]))?.as_dtype(Dtype::Uint32)?;
        let sidx = flat.take_axis(&order, 0)?;
        let w_sorted = weights.reshape(&[-1])?.take_axis(&order, 0)?.as_dtype(Dtype::Float32)?;
        let [_, _, w2] = &self.routed;
        let w1 = &self.routed[0];
        // the rows copied in sorted order first: MLX's gathered product takes its fast sorted kernel only then (with
        // the rows as indices it was twice as slow, 2026-11-27; the server's fallback copies them too)
        // the server's matrix-unit product where it serves the call (`gather_nax.rs`; `DSV41_MOE_NAX=0` keeps MLX's)
        let nax = std::env::var("DSV41_MOE_NAX").map(|v| v != "0").unwrap_or(true) && w1.mode == "mxfp4";
        // the row-map product (`moe_mapped`, mlx-serve's sortedGatherMappedPrompt): the rows loaded through `row_of`
        // inside the matrix-unit kernel, no copy of them in expert order (a 16K call's copy: 2.3 ms a layer)
        let mapped_y = if nax && crate::gather_nax::moe_mapped() && std::env::var("DSV41_MOE_ROW_INDEX").is_err() {
            with_nax(|g| g.sorted_mapped(x, &row_of, &gu.0, &gu.1, &sidx, w1.group_size))?
        } else {
            None
        };
        if let (Some(ym), true) = (&mapped_y, std::env::var("DSV41_MAPPED_CHECK").is_ok()) {
            // against the copied rows' matrix-unit product: the same arithmetic, so bit for bit
            let xs = x.take_axis(&row_of, 0)?.reshape(&[n, 1, dim])?;
            if let Some(want) = with_nax(|g| g.sorted(&xs, &gu.0, &gu.1, &sidx, w1.group_size))? {
                let diff = ym.ne(&want)?.as_dtype(Dtype::Int32)?.sum(None)?;
                let big = ym.as_dtype(Dtype::Float32)?.subtract(want.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
                mlx_rs::transforms::eval([&diff, &big])?;
                eprintln!("[mapped-check] gate/up {n} rows: {} of {} values differ from the copied rows' product, largest {:.3e}", diff.item::<i32>(), ym.size(), big.item::<f32>());
            }
        }
        let y = if let Some(ym) = mapped_y {
            ym
        } else if std::env::var("DSV41_MOE_ROW_INDEX").is_ok() {
            ffi::gather_qmm_rows(&x.reshape(&[rows, 1, dim])?, &gu.0, &gu.1, &row_of, &sidx, w1.group_size, w1.bits, w1.mode, true)?
        } else {
            let xs = x.take_axis(&row_of, 0)?.reshape(&[n, 1, dim])?;
            moe_prof(1, &[&xs, &sidx, &w_sorted, &inverse], &mut prof)?;
            let tops_y = if w1.mode == "mxfp4" { tops_sorted(&xs, &gu.0, &gu.1, &sidx, w1.group_size)? } else { None };
            if let (Some(t), true) = (&tops_y, std::env::var("DSV41_TOPS_CHECK").is_ok()) {
                // the native path against MLX's sorted product (not bit-equal: fp16 rows, another summation order)
                let want = ffi::gather_qmm(&xs, &gu.0, &gu.1, &sidx, w1.group_size, w1.bits, w1.mode, true)?;
                let big = t.as_dtype(Dtype::Float32)?.subtract(want.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
                let scale = want.as_dtype(Dtype::Float32)?.abs()?.max(None)?;
                mlx_rs::transforms::eval([&big, &scale])?;
                eprintln!("[tops-check] gate/up {n} rows: largest difference {:.3e} of {:.3e}", big.item::<f32>(), scale.item::<f32>());
            }
            match if tops_y.is_some() { tops_y } else if nax { with_nax(|g| g.sorted(&xs, &gu.0, &gu.1, &sidx, w1.group_size))? } else { None } {
                Some(y) => {
                    if std::env::var("DSV41_NAX_CHECK").is_ok() {
                        // the server's canary rule: bit-equal to MLX's sorted product
                        let want = ffi::gather_qmm(&xs, &gu.0, &gu.1, &sidx, w1.group_size, w1.bits, w1.mode, true)?;
                        let diff = y.ne(&want)?.as_dtype(Dtype::Int32)?.sum(None)?;
                        let big = y.as_dtype(Dtype::Float32)?.subtract(want.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
                        mlx_rs::transforms::eval([&diff, &big])?;
                        eprintln!("[nax-check] gate/up {n} rows: {} of {} values differ from MLX's sorted product, largest {:.3e}", diff.item::<i32>(), y.size(), big.item::<f32>());
                    }
                    y
                }
                None => ffi::gather_qmm(&xs, &gu.0, &gu.1, &sidx, w1.group_size, w1.bits, w1.mode, true)?,
            }
        }; // [n, 1, 2 inter]
        moe_prof(2, &[&y], &mut prof)?;
        let inter = y.shape()[y.ndim() - 1] / 2;
        let lim = Array::from_slice(&[self.swiglu_limit], &[1]);
        let (act, out) = K.with(|kk| -> Result<(Array, Array), Exception> {
            let mut kk = kk.borrow_mut();
            if kk.is_none() {
                *kk = Some((
                    crate::fastk::MetalKernel::new("dsv41_moe_act", &["y", "wts", "lim"], &["out"], include_str!("kernels/moe_act.metal"), "")?,
                    crate::fastk::MetalKernel::new("dsv41_moe_combine", &["dn", "inv", "sh"], &["out"], include_str!("kernels/moe_combine.metal"), "")?,
                ));
            }
            let (ka, kc) = kk.as_ref().expect("kernels");
            let total = n * inter;
            let act = ka.apply(
                &[&y.reshape(&[n, 2 * inter])?, &w_sorted, &lim],
                &crate::fastk::Launch { outputs: &[(&[n, 1, inter], dt)], grid: [(total + 255) / 256 * 256, 1, 1], threadgroup: [256, 1, 1], ints: &[("N", inter)], dtypes: &[("T", dt)], bools: &[] },
            )?;
            let act = act[0].clone();
            moe_prof(3, &[&act], &mut prof)?;
            let tops_dn = if w2.mode == "mxfp4" { tops_sorted(&act, &w2.weight, &w2.scales, &sidx, w2.group_size)? } else { None };
            if let (Some(t), true) = (&tops_dn, std::env::var("DSV41_TOPS_CHECK").is_ok()) {
                let want = w2.project_selected(&act, &sidx, true)?;
                let big = t.as_dtype(Dtype::Float32)?.subtract(want.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
                let scale = want.as_dtype(Dtype::Float32)?.abs()?.max(None)?;
                mlx_rs::transforms::eval([&big, &scale])?;
                eprintln!("[tops-check] down {n} rows: largest difference {:.3e} of {:.3e}", big.item::<f32>(), scale.item::<f32>());
            }
            let dn = match if tops_dn.is_some() { tops_dn } else if nax { with_nax(|g| g.sorted(&act, &w2.weight, &w2.scales, &sidx, w2.group_size))? } else { None } {
                Some(y) => y,
                None => w2.project_selected(&act, &sidx, true)?,
            }
            .reshape(&[n, dim])?; // [n, dim]
            moe_prof(4, &[&dn], &mut prof)?;
            let [s1, s3, s2] = &self.shared;
            let sy = self.swiglu_plain(&s1.project(x)?, &s3.project(x)?)?;
            let sh = s2.project(&sy)?.as_dtype(dt)?;
            moe_prof(5, &[&sh], &mut prof)?;
            let total = rows * dim;
            let out = kc.apply(
                &[&dn, &inverse, &sh],
                &crate::fastk::Launch { outputs: &[(&[rows, dim], dt)], grid: [(total + 255) / 256 * 256, 1, 1], threadgroup: [256, 1, 1], ints: &[("D", dim), ("K", k)], dtypes: &[("T", dt)], bools: &[] },
            )?;
            moe_prof(6, &[&out[0]], &mut prof)?;
            Ok((act, out[0].clone()))
        })?;
        let _ = act;
        Ok(out)
    }

    /// The shared expert's SwiGLU without the routing weight or the FP8 rounding (the server's flavour).
    fn swiglu_plain(&self, gate: &Array, up: &Array) -> Result<Array, Exception> {
        let dtype = gate.dtype();
        let mut g = gate.as_dtype(Dtype::Float32)?;
        let mut u = up.as_dtype(Dtype::Float32)?;
        if self.swiglu_limit != 0.0 {
            g = minimum(&g, f32s(self.swiglu_limit))?;
            u = minimum(maximum(&u, f32s(-self.swiglu_limit))?, f32s(self.swiglu_limit))?;
        }
        g.multiply(sigmoid(&g)?)?.multiply(&u)?.as_dtype(dtype)
    }

    /// The whole layer on one Mac. `x`: [rows, dim] in the activation dtype (bf16); returns the same shape and dtype.
    pub fn forward(&self, x: &Array, expert_major: bool) -> Result<Array, Exception> {
        self.partial(x, expert_major)?.as_dtype(x.dtype())
    }

    /// The layer split over a group of Macs: every rank holds a slice of each expert's hidden neurons
    /// (see [`MoeLayer::shard`]), computes its part and the parts are summed over the group.
    pub fn forward_tp(&self, x: &Array, expert_major: bool, group: &crate::dist::Group) -> Result<Array, Exception> {
        group.all_sum(&self.partial(x, expert_major)?)?.as_dtype(x.dtype())
    }

    /// As `forward_tp`, but each rank rounds its partial to the stream's dtype (bf16) before the sum, which halves
    /// what crosses the link. Worth it at prompt-chunk sizes, where a float32 sum of 8192 x 5120 values costs
    /// 20-30 ms per layer; costs one extra rounding per rank.
    pub fn forward_tp_narrow(&self, x: &Array, expert_major: bool, group: &crate::dist::Group) -> Result<Array, Exception> {
        group.all_sum(&self.partial(x, expert_major)?.as_dtype(x.dtype())?)
    }

    /// Rank `rank` of `size`'s slice of the layer: rows of the gate/up projections and the matching
    /// columns of the down projection, for the routed experts and the shared one. The router is kept
    /// whole, so every rank picks the same experts. The slices of all ranks add up to the full layer.
    pub fn shard(&self, rank: i32, size: i32) -> Result<MoeLayer, Exception> {
        let hidden = self.routed[0].weight.shape()[1];
        assert!(hidden % (size * 32) == 0, "expert width must split into whole 32-channel groups per rank");
        let (lo, hi) = (hidden * rank / size, hidden * (rank + 1) / size);
        // A slice is a strided view of the whole bank; the banked matmuls then run about five times slower
        // (measured: 3.5 ms instead of 0.7 ms for one token). Each rank therefore keeps its own packed copy.
        let own = |a: Array| -> Array { a.contiguous().unwrap_or(a) };
        let rows = |p: &Packed, banked: bool| -> Packed {
            let (w, s) = if banked {
                (p.weight.index((.., lo..hi, ..)), p.scales.index((.., lo..hi, ..)))
            } else {
                (p.weight.index((lo..hi, ..)), p.scales.index((lo..hi, ..)))
            };
            Packed { weight: own(w), scales: own(s), ..p.clone() }
        };
        let cols = |p: &Packed, banked: bool| -> Packed {
            let per_word = 32 / p.bits; // packed values per uint32 word
            let (wl, wh, sl, sh) = (lo / per_word, hi / per_word, lo / p.group_size, hi / p.group_size);
            let (w, s) = if banked {
                (p.weight.index((.., .., wl..wh)), p.scales.index((.., .., sl..sh)))
            } else {
                (p.weight.index((.., wl..wh)), p.scales.index((.., sl..sh)))
            };
            Packed { weight: own(w), scales: own(s), ..p.clone() }
        };
        Ok(MoeLayer {
            gate_wt: self.gate_wt.clone(),
            gate_bias: self.gate_bias.clone(),
            routed: [rows(&self.routed[0], true), rows(&self.routed[1], true), cols(&self.routed[2], true)],
            shared: [rows(&self.shared[0], false), rows(&self.shared[1], false), cols(&self.shared[2], false)],
            top_k: self.top_k,
            route_scale: self.route_scale,
            swiglu_limit: self.swiglu_limit,
        })
    }

    /// Releases the routed experts' gate and up weights (keeping their format fields), for a layer whose fused launches
    /// read the fused gate/up bank (`moe_fused::FusedMoe`, a copy of both): only the stock path reads them, and they
    /// held about 45 GB a rank (2026-11-29). The down weights and the router stay.
    pub fn release_stock_gate_up(&mut self) -> Result<usize, Exception> {
        let mut freed = 0usize;
        for p in self.routed.iter_mut().take(2) {
            freed += p.nbytes();
            p.weight = Array::zeros::<u32>(&[0])?;
            p.scales = Array::zeros::<u8>(&[0])?;
        }
        Ok(freed)
    }

    /// Whether `release_stock_gate_up` ran.
    pub fn stock_released(&self) -> bool {
        self.routed[0].weight.size() == 0
    }

    /// Bytes of one routed expert (its three packed matrices).
    pub fn expert_bytes(&self) -> usize {
        let experts = self.routed[0].weight.shape()[0] as usize;
        self.routed.iter().map(Packed::nbytes).sum::<usize>() / experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wo_b_nax_matches_qmm() {
        let (n, k) = (256i32, 512i32);
        let mut s = 0xCAFE_1234_5678_9ABCu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut w = Vec::with_capacity((n * (k / 4)) as usize);
        for _ in 0..(n * (k / 4)) {
            let mut word = 0u32;
            for b in 0..4 {
                let sign = ((next() & 1) as u32) << 7;
                let exp = (5 + (next() % 5) as u32) << 3;
                let man = (next() & 7) as u32;
                word |= (sign | exp | man) << (8 * b);
            }
            w.push(word);
        }
        let sc: Vec<u8> = (0..(n * (k / 32)) as usize).map(|_| 124 + (next() % 5) as u8).collect();
        let p = Packed {
            weight: Array::from_slice(&w, &[n, k / 4]),
            scales: Array::from_slice(&sc, &[n, k / 32]),
            group_size: 32,
            bits: 8,
            mode: "mxfp8".into(),
        };
        for rows in [2i32, 4, 8, 12, 16, 20] {
            let xv: Vec<f32> = (0..(rows * k) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let x = Array::from_slice(&xv, &[rows, k]).as_dtype(Dtype::Bfloat16).unwrap();
            let ref_y = p.project(&x).unwrap();
            let got_y = p.project_dec_nax(&x).unwrap();
            mlx_rs::transforms::eval([&ref_y, &got_y]).unwrap();
            let diff = ref_y.as_dtype(Dtype::Float32).unwrap().subtract(&got_y.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            let mag = ref_y.as_dtype(Dtype::Float32).unwrap().abs().unwrap().max(None).unwrap();
            mlx_rs::transforms::eval([&diff, &mag]).unwrap();
            let rel = diff.item::<f32>() / mag.item::<f32>().max(1e-6);
            assert!(rel < 2e-2, "wo_b_nax rows={rows}: rel err {rel:.3e}");
        }
    }
}
