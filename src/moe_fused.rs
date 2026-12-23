//! The mixture-of-experts layer for a few decode rows (1 to 32; mlx-serve launches at most 6 at once) on two fused Metal launches instead of MLX's banked
//! matmul chain: gate and up of every (row, expert) pair and of the shared expert with the clamped SwiGLU, then the
//! down projections with the sum over a row's experts.
//!
//! The kernels are mlx-serve's `dec_moe_fp4_up` / `dec_moe_fp4_down` (MIT, see `src/kernels/`): they read the
//! checkpoint's packed weights as shipped (routed experts MXFP4, shared expert MXFP8) and decode each weight where it
//! is used. This layer keeps the reference's numerics around them (the router, and the FP8 activation rounding in
//! front of the gate/up and the down projections), so its output equals [`MoeLayer::forward`]'s except where the
//! kernels accumulate in another order: gate and up sums are rounded to bf16 as the banked matmul rounds them, and a
//! row's seven down sums are added in float32 and rounded once where the chain rounds each expert's first.

use mlx_rs::{error::Exception, ops::concatenate_axis, Array, Dtype};

use crate::{
    fastk::{Launch, MetalKernel},
    moe::MoeLayer,
    quant::quantize_activation_ops as quantize_activation,
};

const UP_HEADER: &str = concat!(include_str!("kernels/dec_moe_up_header.metal"), "\n", include_str!("kernels/dec_moe_fp4_header.metal"));
const UP_Q_HEADER: &str = concat!(
    include_str!("kernels/dec_moe_up_header.metal"),
    "\n",
    include_str!("kernels/dec_moe_fp4_header.metal"),
    "\n",
    include_str!("kernels/fp8_header.metal"),
);
const UP_SOURCE: &str = include_str!("kernels/dec_moe_fp4_up.metal");
const DOWN_SOURCE: &str = include_str!("kernels/dec_moe_fp4_down.metal");
const GATE_SOURCE: &str = include_str!("kernels/gate.metal");
const ROUTE_SOURCE: &str = include_str!("kernels/route.metal");
const QUANT_SOURCE: &str = include_str!("kernels/act_quant.metal");
const QUANT_HEADER: &str = include_str!("kernels/fp8_header.metal");

/// The most rows one launch serves. mlx-serve tiles a call past six rows (its `decode.max_rows`); the kernels take the
/// row count as a template argument and serve more in one launch, which `dsv41-overlap-lab --one-launch` times against tiles.
pub const MAX_ROWS: i32 = 32;

/// Multi-row router gate kernel (`gate_rows` switch, `DSV41_GATE_ROWS=0|1|2|3`, default 3, ABBA-verified e22):
/// 0 = `gate.metal` (1 pass per row), 1 = `head_rows.metal` (up to 10 rows),
/// 2 = `head_rows_nax.metal` (NSG=1), 3 = Split-K NAX `gate_nax_sk.metal` (96 TGs trunk / 64 TGs DSpark, reduced in route).
pub static GATE_ROWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(4);

pub fn gate_rows_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match GATE_ROWS.load(Relaxed) {
        v @ 0..=3 => v,
        _ => {
            let v = std::env::var("DSV41_GATE_ROWS").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(3).min(3);
            GATE_ROWS.store(v, Relaxed);
            v
        }
    }
}

/// Skip dummy zero-residual allocation and post-expand reads in TP4 `FusedMoe::forward` (`moe_no_post` switch,
/// `DSV41_MOE_NO_POST=1`, default 0).
pub static MOE_NO_POST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn moe_no_post() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MOE_NO_POST.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MOE_NO_POST").map(|v| v != "0").unwrap_or(false);
            MOE_NO_POST.store(on as u8, Relaxed);
            on
        }
    }
}

/// GPU expert-deduplicated `dec_moe_fp4_up` (`moe_dedup` switch, `DSV41_MOE_DEDUP=1`, default 0):
/// groups duplicate routed expert picks across rows into <=4-row buckets on GPU, reading & unpacking each active
/// expert's MXFP4 weights once per bucket (100% bit-exact).
pub static MOE_DEDUP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn moe_dedup() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MOE_DEDUP.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MOE_DEDUP").map(|v| v != "0").unwrap_or(false);
            MOE_DEDUP.store(on as u8, Relaxed);
            on
        }
    }
}

/// Fused routed MXFP4 gate+up + clamped SwiGLU + FP8 act_quant inside `shared_nax` (`moe_up_q` switch,
/// `DSV41_MOE_UP_Q=0|1|2`, default 0 until ABBA-tuned):
/// 0 = separate `dec_moe_fp4_up` + `dsv41_act_quant`,
/// 1 = fused 16-SG 2-col/SG `dec_moe_fp4_up_q` (eliminates 39 `act_quant` launches/step + 2x `x` reuse),
/// 2 = fused zero-spill specialized `cnt=1|2|3|4` expert-dedup `dec_moe_fp4_up_q_dedup` (compatible with `shared_nax`).
pub static MOE_UP_Q: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn moe_up_q_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match MOE_UP_Q.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_MOE_UP_Q").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0).min(2);
            MOE_UP_Q.store(v, Relaxed);
            v
        }
    }
}

/// Extract shared expert MXFP8 (`shared_gu` 6.08 MB + `s2` 3.04 MB) out of routed `dec_moe_fp4_{up,down}` into
/// Split-K NAX launches (`shared_nax` switch, `DSV41_SHARED_NAX=0|1|2..16`, default 5, ABBA-verified e23):
/// 0 = off, 1 = on for R >= 2, N (2..=16) = on for R >= N.
/// Eliminates R-times `s2` re-reads (1.37-2.09 GB -> 130.8 MB/step), removes `acc[R][2]` register bloat from
/// routed SGs, fuses `act_quant` into `shared_swiglu`, and eliminates per-R PSO specialization on routed MoE kernels.
pub static SHARED_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

pub fn shared_nax_min_rows() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = match SHARED_NAX.load(Relaxed) {
        v @ 0..=16 => v,
        _ => {
            let v = std::env::var("DSV41_SHARED_NAX").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(5).min(16);
            SHARED_NAX.store(v, Relaxed);
            v
        }
    };
    match v {
        0 => i32::MAX,
        1 => 2,
        n => n as i32,
    }
}

pub fn shared_nax() -> bool {
    shared_nax_min_rows() <= 16
}

pub struct FusedMoe {
    up: MetalKernel,
    up_dedup: MetalKernel,
    up_q: MetalKernel,
    up_q_dedup: MetalKernel,
    route_dedup: MetalKernel,
    shared_up_sk: MetalKernel,
    shared_swiglu: MetalKernel,
    down: MetalKernel,
    gate: MetalKernel,
    gate_multi: MetalKernel,
    gate_nax: MetalKernel,
    gate_nax_sk: MetalKernel,
    route: MetalKernel,
    quant: MetalKernel,
    /// 1-element dummy bf16 buffer passed as `res` when `DO_POST == false`.
    dummy_bf16: Array,
    /// The router weight as shipped, [experts, dim] bf16, its selection bias [1, experts] and the routed scale.
    gate_w: Array,
    gate_bias: Array,
    route_scale: Array,
    /// Gate rows then up rows of every routed expert: [experts, 2 n, dim / 8] words and [experts, 2 n, dim / 32] scales.
    gu: (Array, Array),
    /// The shared expert's gate rows then up rows: [2 n, dim / 4] words, [2 n, dim / 32] scales.
    shared_gu: (Array, Array),
    lim: Array,
    /// Unit expand: the down launch then writes the layer output itself.
    post: Array,
    comb: Array,
    n: i32,
    dim: i32,
    /// The router and the FP8 rounding on MLX's stock ops (the reference's own arithmetic) instead of the launches.
    pub stock_glue: bool,
    /// No FP8 rounding of the activations at all: the reference's bf16 flavour, which is what mlx-serve runs.
    pub skip_quant: bool,
}

fn own(a: Array) -> Result<Array, Exception> {
    let a = a.contiguous()?;
    a.eval()?;
    Ok(a)
}

impl FusedMoe {
    /// Builds the kernels and the fused gate/up banks of `layer` (a copy of its gate and up weights: about 4.5 GB for
    /// a whole DeepSeek-V4.1 layer, a quarter of that for a four-way shard).
    pub fn new(layer: &MoeLayer) -> Result<Self, Exception> {
        let [w1, w3, _] = &layer.routed;
        let [s1, s3, _] = &layer.shared;
        if w1.mode != "mxfp4" || w3.mode != "mxfp4" || s1.mode != "mxfp8" || s3.mode != "mxfp8" {
            return Err(Exception::custom("fused MoE serves MXFP4 routed experts and an MXFP8 shared expert"));
        }
        let n = w1.weight.shape()[1];
        let dim = w1.weight.shape()[2] * 8;
        if dim % 1024 != 0 || n % 8 != 0 {
            return Err(Exception::custom("fused MoE needs a width in whole kilo-units and an expert width in whole bytes"));
        }
        let gu = (own(concatenate_axis(&[&w1.weight, &w3.weight], 1)?)?, own(concatenate_axis(&[&w1.scales, &w3.scales], 1)?)?);
        let shared_gu = (own(concatenate_axis(&[&s1.weight, &s3.weight], 0)?)?, own(concatenate_axis(&[&s1.scales, &s3.scales], 0)?)?);
        // Kernel lab: DSV41_UP_SOURCE / DSV41_DOWN_SOURCE / DSV41_MOE_HEADER name files that replace the built-in texts,
        // so a variant of a launch can be timed and checked here before it goes anywhere else.
        let text = |var: &str, builtin: &str| -> String { std::env::var(var).ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_else(|| builtin.to_string()) };
        let (up_source, down_source, header) = (text("DSV41_UP_SOURCE", UP_SOURCE), text("DSV41_DOWN_SOURCE", DOWN_SOURCE), text("DSV41_MOE_HEADER", UP_HEADER));
        let up = MetalKernel::new("dsv41_dec_moe_fp4_up", &["x", "w", "scales", "sw", "sscales", "inds", "wts", "lim"], &["out"], &up_source, &header)?;
        let up_dedup = MetalKernel::new(
            "dsv41_dec_moe_fp4_up_dedup",
            &["x", "w", "scales", "sw", "sscales", "uniq_exp", "uniq_len", "uniq_slots", "uniq_cnt", "wts", "lim"],
            &["out"],
            include_str!("kernels/dec_moe_fp4_up_dedup.metal"),
            &header,
        )?;
        let up_q = MetalKernel::new(
            "dsv41_dec_moe_fp4_up_q",
            &["x", "w", "scales", "inds", "wts", "lim"],
            &["out"],
            include_str!("kernels/dec_moe_fp4_up_q.metal"),
            UP_Q_HEADER,
        )?;
        let up_q_dedup = MetalKernel::new(
            "dsv41_dec_moe_fp4_up_q_dedup",
            &["x", "w", "scales", "uniq_exp", "uniq_len", "uniq_slots", "uniq_cnt", "wts", "lim"],
            &["out"],
            include_str!("kernels/dec_moe_fp4_up_q_dedup.metal"),
            UP_Q_HEADER,
        )?;
        let route_dedup = MetalKernel::new(
            "dsv41_route_dedup",
            &["inds"],
            &["uniq_exp", "uniq_len", "uniq_slots", "uniq_cnt"],
            include_str!("kernels/route_dedup.metal"),
            "",
        )?;
        let shared_up_sk = MetalKernel::new(
            "dsv41_dec_shared_up_sk",
            &["x", "w", "scales"],
            &["out"],
            include_str!("kernels/dec_shared_up_sk.metal"),
            include_str!("kernels/dec_nax_header.metal"),
        )?;
        let shared_swiglu = MetalKernel::new(
            "dsv41_dec_shared_swiglu",
            &["parts", "lim"],
            &["out"],
            include_str!("kernels/dec_shared_swiglu.metal"),
            QUANT_HEADER,
        )?;
        let down = MetalKernel::new(
            "dsv41_dec_moe_fp4_down",
            &["x", "w", "scales", "sw", "sscales", "inds", "res", "post", "comb"],
            &["out"],
            &down_source,
            &header,
        )?;
        let gate = MetalKernel::new("dsv41_gate", &["x", "w"], &["logits"], GATE_SOURCE, "")?;
        let gate_multi = MetalKernel::new("dsv41_head_rows", &["x", "w"], &["logits"], include_str!("kernels/head_rows.metal"), "")?;
        let gate_nax = crate::ends::head_nax_kernel()?;
        let gate_nax_sk = MetalKernel::new(
            "dsv41_gate_nax_sk",
            &["x", "w"],
            &["logits"],
            include_str!("kernels/gate_nax_sk.metal"),
            include_str!("kernels/mpp_tensor_ops.metal"),
        )?;
        // DSV41_ROUTE_SOURCE=<file>: another body for the route kernel with the same inputs (the lab's variants).
        let route_source = match std::env::var("DSV41_ROUTE_SOURCE") {
            Ok(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("DSV41_ROUTE_SOURCE={path}: {e}")),
            Err(_) => ROUTE_SOURCE.to_string(),
        };
        let route = MetalKernel::new("dsv41_route", &["logits", "bias", "scal"], &["idx", "wts"], &route_source, "")?;
        let quant = MetalKernel::new("dsv41_act_quant", &["x"], &["out"], QUANT_SOURCE, QUANT_HEADER)?;
        let experts = layer.gate_wt.shape()[1];
        Ok(Self {
            up,
            up_dedup,
            up_q,
            up_q_dedup,
            route_dedup,
            shared_up_sk,
            shared_swiglu,
            down,
            gate,
            gate_multi,
            gate_nax,
            gate_nax_sk,
            route,
            quant,
            dummy_bf16: own(Array::zeros::<f32>(&[1])?.as_dtype(Dtype::Bfloat16)?)?,
            gate_w: own(layer.gate_wt.t().as_dtype(Dtype::Bfloat16)?)?,
            gate_bias: own(layer.gate_bias.reshape(&[1, experts])?.as_dtype(Dtype::Float32)?)?,
            route_scale: Array::from_slice(&[layer.route_scale], &[1]),
            gu,
            shared_gu,
            lim: Array::from_slice(&[layer.swiglu_limit], &[1]),
            post: Array::from_slice(&[1.0f32; MAX_ROWS as usize], &[MAX_ROWS, 1]),
            comb: Array::from_slice(&[0.0f32; MAX_ROWS as usize], &[MAX_ROWS, 1, 1]),
            n,
            dim,
            stock_glue: false,
            skip_quant: false,
        })
    }

    /// The fused gate/up bank (the routed experts' gate rows then up rows, words and scales), for the prompt path.
    pub fn gu(&self) -> &(Array, Array) {
        &self.gu
    }

    /// The router as two launches (mlx-serve's `gate` and `route`): expert ids [rows, k] uint32 in pick order and
    /// their weights [rows, k] float32, as [`MoeLayer::route`] (scores sqrt(softplus), the bias only picks, weights
    /// normalised and scaled). The logits are summed in another order than MLX's matmul, so a weight can differ in
    /// its last bits and a near tie can pick the other expert.
    pub fn route(&self, x: &Array, k: i32) -> Result<(Array, Array), Exception> {
        let rows = x.shape()[0];
        let experts = self.gate_w.shape()[0];
        let dim = self.gate_w.shape()[1];
        if gate_rows_mode() == 3 && (2..=16).contains(&rows) && x.dtype() == Dtype::Bfloat16 && experts % 32 == 0 && dim % 64 == 0 {
            let nch = dim / 64;
            let sk = if experts <= 128 && nch % 16 == 0 { 16 } else if nch % 8 == 0 { 8 } else if nch % 4 == 0 { 4 } else { 1 };
            let tiles = experts / 32;
            let x_c = x.contiguous()?;
            let parts = self.gate_nax_sk.apply(
                &[&x_c, &self.gate_w],
                &Launch {
                    outputs: &[(&[sk * rows, experts], Dtype::Float32)],
                    grid: [tiles * 32, sk, 1],
                    threadgroup: [32, 1, 1],
                    ints: &[("SK", sk)],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            return self.route_from_sk(&parts[0], k, sk);
        }
        let logits = self.gate_logits(x)?;
        self.route_from(&logits, k)
    }

    /// The router's first launch alone: every expert's score for every row, [rows, experts] float32.
    pub fn gate_logits(&self, x: &Array) -> Result<Array, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let rows = x.shape()[0];
        let experts = self.gate_w.shape()[0];
        let dim = self.gate_w.shape()[1];
        let mode = gate_rows_mode();
        if mode == 2 && (2..=16).contains(&rows) && x.dtype() == Dtype::Bfloat16 && experts % 32 == 0 && dim % 64 == 0 {
            let nsg = 1;
            let tiles = experts / (nsg * 32);
            let out = self.gate_nax.apply(
                &[x, &self.gate_w],
                &Launch {
                    outputs: &[(&[rows, experts], Dtype::Float32)],
                    grid: [tiles * nsg * 32, 1, 1],
                    threadgroup: [nsg * 32, 1, 1],
                    ints: &[("NSG", nsg), ("R", rows)],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            return Ok(out[0].clone());
        }
        if mode == 1 && (2..=16).contains(&rows) && x.dtype() == Dtype::Bfloat16 {
            let sgs = 4; // 384/4 = 96 threadgroups across M5 Ultra cores
            if rows > 10 {
                let n0 = rows / 2;
                let n1 = rows - n0;
                let a = self.gate_multi.apply(
                    &[&x.index((0..n0, ..)), &self.gate_w],
                    &Launch { outputs: &[(&[n0, experts], Dtype::Float32)], grid: [(experts + sgs - 1) / sgs * 32, sgs, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("R", n0)], dtypes: &[], bools: &[] },
                )?;
                let b = self.gate_multi.apply(
                    &[&x.index((n0..rows, ..)), &self.gate_w],
                    &Launch { outputs: &[(&[n1, experts], Dtype::Float32)], grid: [(experts + sgs - 1) / sgs * 32, sgs, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("R", n1)], dtypes: &[], bools: &[] },
                )?;
                return concatenate_axis(&[&a[0], &b[0]], 0);
            }
            let out = self.gate_multi.apply(
                &[x, &self.gate_w],
                &Launch { outputs: &[(&[rows, experts], Dtype::Float32)], grid: [(experts + sgs - 1) / sgs * 32, sgs, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("R", rows)], dtypes: &[], bools: &[] },
            )?;
            return Ok(out[0].clone());
        }
        let sgs = 8;
        let logits = self.gate.apply(
            &[x, &self.gate_w],
            &Launch {
                outputs: &[(&[rows, experts], Dtype::Float32)],
                grid: [(experts + sgs - 1) / sgs * 32, sgs * rows, 1],
                threadgroup: [32, sgs, 1],
                ints: &[("SGS", sgs)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(logits[0].clone())
    }

    /// The router's second launch alone: the `k` best experts of each row of `logits` and their weights.
    pub fn route_from(&self, logits: &Array, k: i32) -> Result<(Array, Array), Exception> {
        self.route_from_sk(logits, k, 1)
    }

    fn route_from_sk(&self, logits: &Array, k: i32, sk: i32) -> Result<(Array, Array), Exception> {
        let (rows, experts) = (logits.shape()[0] / sk, logits.shape()[1]);
        let tg = (experts + 31) / 32 * 32;
        let mut out = self.route.apply(
            &[logits, &self.gate_bias, &self.route_scale],
            &Launch {
                outputs: &[(&[rows, k], Dtype::Uint32), (&[rows, k], Dtype::Float32)],
                grid: [tg, rows, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("K", k), ("SK", sk)],
                dtypes: &[],
                bools: &[("NORM", true)],
            },
        )?;
        let wts = out.pop().expect("route weights");
        let idx = out.pop().expect("route ids");
        Ok((idx, wts))
    }

    /// `quant::quantize_activation` as one launch: the same scale and the same rounding, value for value.
    pub fn act_quant(&self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape().to_vec();
        let size: i32 = shape.iter().product();
        if shape.last().copied().unwrap_or(0) % 32 != 0 {
            return Err(Exception::custom("act_quant needs a last axis in whole groups of 32"));
        }
        let y = self.quant.apply(
            &[x],
            &Launch { outputs: &[(&shape, x.dtype())], grid: [size, 1, 1], threadgroup: [32, 1, 1], ints: &[], dtypes: &[("T", x.dtype())], bools: &[] },
        )?;
        Ok(y[0].clone())
    }

    /// The layer output for rows `x` ([rows, dim], bf16), rows <= [`MAX_ROWS`]: [rows, dim], bf16.
    pub fn forward(&self, layer: &MoeLayer, x: &Array) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        if moe_no_post() {
            let y = self.launch(layer, x, &self.dummy_bf16, &self.post, &self.comb, 1, false)?;
            return y.reshape(&[rows, self.dim]);
        }
        let res = Array::zeros::<f32>(&[rows, 1, self.dim])?.as_dtype(Dtype::Bfloat16)?;
        let y = self.launch(layer, x, &res, &self.post.index_rows(rows)?, &self.comb.index_rows(rows)?, 1, true)?;
        y.reshape(&[rows, self.dim])
    }

    /// The layer output written back into the stream in the same launch (`hc::hc_post`): `residual` [rows, n, dim]
    /// bf16, `post` [rows, n] and `comb` [rows, n, n] float32; returns the new stream [rows, n, dim].
    pub fn forward_post(&self, layer: &MoeLayer, x: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
        let copies = residual.shape()[1];
        self.launch(layer, x, residual, post, comb, copies, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(&self, layer: &MoeLayer, x: &Array, res: &Array, post: &Array, comb: &Array, copies: i32, do_post: bool) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        let k = layer.top_k;
        if rows < 1 || rows > MAX_ROWS || x.shape()[1] != self.dim || x.dtype() != Dtype::Bfloat16 || res.dtype() != Dtype::Bfloat16 {
            return Err(Exception::custom("fused MoE takes 1 to 32 bf16 rows of the layer's width"));
        }
        let (idx, wts) = if crate::moe::ablate2("router") {
            // timing only: fixed, all-distinct picks (row r takes experts 6r .. 6r + 5) and equal weights, no router launches
            let experts = self.gate_bias.shape()[1];
            let ids: Vec<u32> = (0..rows * k).map(|i| (i % experts) as u32).collect();
            (Array::from_slice(&ids, &[rows, k]), Array::full::<f32>(&[rows, k], Array::from_f32(1.0 / k as f32))?)
        } else if self.stock_glue {
            layer.route(x)?
        } else {
            self.route(x, k)?
        };
        crate::moe::dump_routes(layer as *const MoeLayer as u64, &idx, k)?;
        self.launch_routed(layer, x, &idx, &wts, res, post, comb, copies, do_post)
    }

    /// The layer output for rows that are routed already (`idx` [rows, k] uint32, `wts` [rows, k] float32): the up
    /// and down launches alone, which is what one tile of an mlx-serve step costs (it routes all of a step's rows
    /// once and tiles only these two launches). [rows, dim], bf16.
    pub fn forward_routed(&self, layer: &MoeLayer, x: &Array, idx: &Array, wts: &Array) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        if moe_no_post() {
            let y = self.launch_routed(layer, x, idx, wts, &self.dummy_bf16, &self.post, &self.comb, 1, false)?;
            return y.reshape(&[rows, self.dim]);
        }
        let res = Array::zeros::<f32>(&[rows, 1, self.dim])?.as_dtype(Dtype::Bfloat16)?;
        let y = self.launch_routed(layer, x, idx, wts, &res, &self.post.index_rows(rows)?, &self.comb.index_rows(rows)?, 1, true)?;
        y.reshape(&[rows, self.dim])
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_routed(&self, layer: &MoeLayer, x: &Array, idx: &Array, wts: &Array, res: &Array, post: &Array, comb: &Array, copies: i32, do_post: bool) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        let k = layer.top_k;
        if rows < 1 || rows > MAX_ROWS || idx.shape() != [rows, k] || wts.shape() != [rows, k] {
            return Err(Exception::custom("fused MoE: 1 to 32 rows, each with its k routes"));
        }
        let xq = if self.skip_quant {
            x.clone()
        } else if self.stock_glue {
            quantize_activation(x)?
        } else {
            self.act_quant(x)?
        };
        // `DSV41_UP_ONE_EXPERT=1` (timing only, values wrong): every pick of the up launch points at expert 0, so its
        // reads repeat one expert's weights: against the real routes it shows whether repeated reads come from the cache
        static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let one = if *ONE.get_or_init(|| std::env::var("DSV41_UP_ONE_EXPERT").is_ok()) { Some(Array::zeros::<u32>(idx.shape())?) } else { None };
        let idx_up = one.as_ref().unwrap_or(idx);
        let [_, _, w2] = &layer.routed;
        let [_, _, s2] = &layer.shared;
        let use_shared_nax = rows >= shared_nax_min_rows()
            && !moe_dedup()
            && (2..=16).contains(&rows)
            && self.dim % 256 == 0
            && self.n % 64 == 0
            && s2.mode == "mxfp8"
            && s2.bits == 8
            && s2.group_size == 32;
        if use_shared_nax {
            // 1. Shared expert Split-K NAX gate+up -> fused SwiGLU+act_quant -> Split-K NAX down (reads shared_gu & s2 ONCE!)
            let n2 = 2 * self.n;
            let nch = self.dim / 64;
            let (sk_out, sk_in) = if nch % 8 == 0 {
                (4, 2)
            } else if nch % 4 == 0 {
                (4, 1)
            } else if nch % 2 == 0 {
                (2, 1)
            } else {
                (1, 1)
            };
            let rm = if rows <= 8 { 8 } else { 16 };
            let xq_c = xq.contiguous()?;
            let parts = self.shared_up_sk.apply(
                &[&xq_c, &self.shared_gu.0, &self.shared_gu.1],
                &Launch {
                    outputs: &[(&[sk_out, rows, n2], Dtype::Float32)],
                    grid: [(n2 / 32) * sk_in * 32, sk_out, 1],
                    threadgroup: [sk_in * 32, 1, 1],
                    ints: &[("RM", rm), ("K", self.dim), ("N2", n2), ("SK_IN", sk_in), ("SK_OUT", sk_out)],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            let do_quant = !self.skip_quant && !self.stock_glue;
            let s_act = self.shared_swiglu.apply(
                &[&parts[0], &self.lim],
                &Launch {
                    outputs: &[(&[rows, self.n], Dtype::Bfloat16)],
                    grid: [(self.n + 63) / 64 * 64, rows, 1],
                    threadgroup: [64, 1, 1],
                    ints: &[("SK_OUT", sk_out)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("DO_QUANT", do_quant)],
                },
            )?;
            let s_actq = if self.skip_quant || do_quant {
                s_act[0].clone()
            } else {
                quantize_activation(&s_act[0])?
            };
            let shared_y = s2.project_dec_nax_dtype(&s_actq, Dtype::Bfloat16)?;

            // 2. Routed-only up & down (DO_SHARED=false: zero acc[R][2] bloat, R=1 single PSO!)
            let up_q_mode = moe_up_q_mode();
            let actq = if up_q_mode == 2 && self.n % 32 == 0 && (2..=16).contains(&rows) && k <= 16 {
                let total = rows * k;
                let dd = self.route_dedup.apply(
                    &[idx_up],
                    &Launch {
                        outputs: &[
                            (&[total], Dtype::Uint32),
                            (&[total], Dtype::Uint32),
                            (&[total, 4], Dtype::Uint32),
                            (&[1], Dtype::Uint32),
                        ],
                        grid: [32, 1, 1],
                        threadgroup: [32, 1, 1],
                        ints: &[("R", rows), ("TOPK", k)],
                        dtypes: &[],
                        bools: &[],
                    },
                )?;
                let fused_out = self.up_q_dedup.apply(
                    &[&xq, &self.gu.0, &self.gu.1, &dd[0], &dd[1], &dd[2], &dd[3], wts, &self.lim],
                    &Launch {
                        outputs: &[(&[rows, k, self.n], Dtype::Bfloat16)],
                        grid: [(self.n / 32) * total * 512, 1, 1],
                        threadgroup: [512, 1, 1],
                        ints: &[("K", self.dim), ("N", self.n), ("TOPK", k)],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[("DO_QUANT", do_quant)],
                    },
                )?;
                if self.skip_quant || do_quant {
                    fused_out[0].clone()
                } else {
                    quantize_activation(&fused_out[0])?
                }
            } else if up_q_mode >= 1 && self.n % 32 == 0 {
                let total = rows * k;
                let fused_out = self.up_q.apply(
                    &[&xq, &self.gu.0, &self.gu.1, idx_up, wts, &self.lim],
                    &Launch {
                        outputs: &[(&[rows, k, self.n], Dtype::Bfloat16)],
                        grid: [(self.n / 32) * total * 512, 1, 1],
                        threadgroup: [512, 1, 1],
                        ints: &[("K", self.dim), ("N", self.n), ("TOPK", k)],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[("DO_QUANT", do_quant)],
                    },
                )?;
                if self.skip_quant || do_quant {
                    fused_out[0].clone()
                } else {
                    quantize_activation(&fused_out[0])?
                }
            } else {
                let act = self.up.apply(
                    &[&xq, &self.gu.0, &self.gu.1, &self.shared_gu.0, &self.shared_gu.1, idx_up, wts, &self.lim],
                    &Launch {
                        outputs: &[(&[rows, k, self.n], Dtype::Bfloat16)],
                        grid: [32 * self.n * (k * rows), 1, 1],
                        threadgroup: [64, 1, 1],
                        ints: &[("R", 1), ("K", self.dim), ("N", self.n), ("TOPK", k)],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[("DO_SHARED", false)],
                    },
                )?;
                if self.skip_quant {
                    act[0].clone()
                } else if self.stock_glue {
                    quantize_activation(&act[0])?
                } else {
                    self.act_quant(&act[0])?
                }
            };
            let units = self.n / 32;
            let nc = [1, 2, 4, 8].into_iter().find(|c| units % (32 / c) == 0).unwrap_or(8);
            if self.dim % (2 * nc) != 0 || nc * copies > 32 {
                return Err(Exception::custom("fused MoE: the down launch does not tile this width"));
            }
            let tg = 32 * k;
            let post_f32 = if do_post { post.as_dtype(Dtype::Float32)? } else { self.post.clone() };
            let comb_f32 = if do_post { comb.as_dtype(Dtype::Float32)? } else { self.comb.clone() };
            let y = self.down.apply(
                &[&actq, &w2.weight, &w2.scales, &shared_y, &s2.scales, idx, res, &post_f32, &comb_f32],
                &Launch {
                    outputs: &[(&[rows, copies, self.dim], Dtype::Bfloat16)],
                    grid: [self.dim / (2 * nc) * rows * tg, 1, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[("K", self.n), ("N", self.dim), ("TOPK", k), ("HC", copies), ("NC", nc)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("DO_POST", do_post), ("DO_SHARED", false)],
                },
            )?;
            return Ok(y[0].clone());
        }
        let act = if moe_dedup() && rows >= 2 && rows <= 16 && k <= 16 {
            let total = rows * k;
            let dd = self.route_dedup.apply(
                &[idx_up],
                &Launch {
                    outputs: &[
                        (&[total], Dtype::Uint32),
                        (&[total], Dtype::Uint32),
                        (&[total, 4], Dtype::Uint32),
                        (&[1], Dtype::Uint32),
                    ],
                    grid: [32, 1, 1],
                    threadgroup: [32, 1, 1],
                    ints: &[("R", rows), ("TOPK", k)],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            self.up_dedup.apply(
                &[&xq, &self.gu.0, &self.gu.1, &self.shared_gu.0, &self.shared_gu.1, &dd[0], &dd[1], &dd[2], &dd[3], wts, &self.lim],
                &Launch {
                    outputs: &[(&[rows, k + 1, self.n], Dtype::Bfloat16)],
                    grid: [32 * self.n * (k * rows + 1), 1, 1],
                    threadgroup: [64, 1, 1],
                    ints: &[("R", rows), ("K", self.dim), ("N", self.n), ("TOPK", k)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[],
                },
            )?
        } else {
            self.up.apply(
                &[&xq, &self.gu.0, &self.gu.1, &self.shared_gu.0, &self.shared_gu.1, idx_up, wts, &self.lim],
                &Launch {
                    outputs: &[(&[rows, k + 1, self.n], Dtype::Bfloat16)],
                    grid: [32 * self.n * (k * rows + 1), 1, 1],
                    threadgroup: [64, 1, 1],
                    ints: &[("R", rows), ("K", self.dim), ("N", self.n), ("TOPK", k)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("DO_SHARED", true)],
                },
            )?
        };
        // The reference rounds the activation to FP8 in front of the down projection.
        let actq = if self.skip_quant {
            act[0].clone()
        } else if self.stock_glue {
            quantize_activation(&act[0])?
        } else {
            self.act_quant(&act[0])?
        };
        // Output columns a down threadgroup takes: the fewest whose lanes split a row's units evenly, else 8.
        let units = self.n / 32;
        let nc = [1, 2, 4, 8].into_iter().find(|c| units % (32 / c) == 0).unwrap_or(8);
        if self.dim % (2 * nc) != 0 || nc * copies > 32 {
            return Err(Exception::custom("fused MoE: the down launch does not tile this width"));
        }
        let tg = 32 * (k + 2);
        let post_f32 = if do_post { post.as_dtype(Dtype::Float32)? } else { self.post.clone() };
        let comb_f32 = if do_post { comb.as_dtype(Dtype::Float32)? } else { self.comb.clone() };
        let y = self.down.apply(
            &[&actq, &w2.weight, &w2.scales, &s2.weight, &s2.scales, idx, res, &post_f32, &comb_f32],
            &Launch {
                outputs: &[(&[rows, copies, self.dim], Dtype::Bfloat16)],
                grid: [self.dim / (2 * nc) * rows * tg, 1, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("K", self.n), ("N", self.dim), ("TOPK", k), ("HC", copies), ("NC", nc)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[("DO_POST", do_post), ("DO_SHARED", true)],
            },
        )?;
        Ok(y[0].clone())
    }
}

trait Rows {
    fn index_rows(&self, rows: i32) -> Result<Array, Exception>;
}
impl Rows for Array {
    /// The first `rows` rows.
    fn index_rows(&self, rows: i32) -> Result<Array, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        Ok(self.index(..rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::{MoeLayer, Packed};

    #[test]
    fn gate_sk_and_moe_dedup_and_no_post_match_baseline() {
        let (experts, dim, n, top_k) = (64i32, 1024i32, 64i32, 6i32);
        let mut s = 0xBEEF_CAFE_1357_2468u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let make_fp4 = |shape_w: &[i32], shape_s: &[i32], next: &mut dyn FnMut() -> u64| -> Packed {
            let nw: usize = shape_w.iter().map(|&d| d as usize).product();
            let ns: usize = shape_s.iter().map(|&d| d as usize).product();
            let w: Vec<u32> = (0..nw).map(|_| next() as u32).collect();
            let sc: Vec<u8> = (0..ns).map(|_| 124 + (next() % 5) as u8).collect();
            Packed { weight: Array::from_slice(&w, shape_w), scales: Array::from_slice(&sc, shape_s), group_size: 32, bits: 4, mode: "mxfp4".into() }
        };
        let make_fp8 = |shape_w: &[i32], shape_s: &[i32], next: &mut dyn FnMut() -> u64| -> Packed {
            let nw: usize = shape_w.iter().map(|&d| d as usize).product();
            let ns: usize = shape_s.iter().map(|&d| d as usize).product();
            let mut w = Vec::with_capacity(nw);
            for _ in 0..nw {
                let mut word = 0u32;
                for b in 0..4 {
                    let sign = ((next() & 1) as u32) << 7;
                    let exp = (5 + (next() % 5) as u32) << 3;
                    let man = (next() & 7) as u32;
                    word |= (sign | exp | man) << (8 * b);
                }
                w.push(word);
            }
            let sc: Vec<u8> = (0..ns).map(|_| 124 + (next() % 5) as u8).collect();
            Packed { weight: Array::from_slice(&w, shape_w), scales: Array::from_slice(&sc, shape_s), group_size: 32, bits: 8, mode: "mxfp8".into() }
        };
        let gw_v: Vec<f32> = (0..(dim * experts) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let gb_v: Vec<f32> = (0..experts as usize).map(|_| ((next() % 401) as f32 / 1000.0) - 0.2).collect();
        let layer = MoeLayer {
            gate_wt: Array::from_slice(&gw_v, &[dim, experts]).as_dtype(Dtype::Bfloat16).unwrap(),
            gate_bias: Array::from_slice(&gb_v, &[experts]),
            routed: [
                make_fp4(&[experts, n, dim / 8], &[experts, n, dim / 32], &mut next),
                make_fp4(&[experts, n, dim / 8], &[experts, n, dim / 32], &mut next),
                make_fp4(&[experts, dim, n / 8], &[experts, dim, n / 32], &mut next),
            ],
            shared: [
                make_fp8(&[n, dim / 4], &[n, dim / 32], &mut next),
                make_fp8(&[n, dim / 4], &[n, dim / 32], &mut next),
                make_fp8(&[dim, n / 4], &[dim, n / 32], &mut next),
            ],
            top_k,
            route_scale: 1.0,
            swiglu_limit: 7.0,
        };
        let mut fm = FusedMoe::new(&layer).unwrap();
        fm.skip_quant = true;

        for rows in [4i32, 12, 16] {
            let xv: Vec<f32> = (0..(rows * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let x = Array::from_slice(&xv, &[rows, dim]).as_dtype(Dtype::Bfloat16).unwrap();

            // 1. Test Split-K NAX gate (gate_rows=3) vs stock gate (gate_rows=0)
            GATE_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            let (i0, w0) = fm.route(&x, top_k).unwrap();
            GATE_ROWS.store(3, std::sync::atomic::Ordering::Relaxed);
            let (i3, w3) = fm.route(&x, top_k).unwrap();
            GATE_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            mlx_rs::transforms::eval([&i0, &w0, &i3, &w3]).unwrap();
            assert_eq!(i0.as_slice::<u32>(), i3.as_slice::<u32>(), "gate_rows=3 idx mismatch at R={rows}");
            let wd = w0.subtract(&w3).unwrap().abs().unwrap().max(None).unwrap();
            wd.eval().unwrap();
            assert!(wd.item::<f32>() < 1e-4, "gate_rows=3 wts diff {} at R={rows}", wd.item::<f32>());

            // 2. Test moe_dedup=1 + moe_no_post=1 with heavy expert overlap (>4 rows sharing expert 3!)
            let mut ids = Vec::with_capacity((rows * top_k) as usize);
            let mut wts = Vec::with_capacity((rows * top_k) as usize);
            for r in 0..rows {
                // Force heavy sharing (expert 3 on every row -> tests >4-row multi-bucket split!)
                ids.extend_from_slice(&[3u32, (r % 3) as u32, (5 + (r % 2)) as u32, (10 + r) as u32, 20, 21]);
                wts.extend_from_slice(&[0.25f32, 0.2, 0.15, 0.15, 0.15, 0.1]);
            }
            let idx_a = Array::from_slice(&ids, &[rows, top_k]);
            let wts_a = Array::from_slice(&wts, &[rows, top_k]);

            MOE_DEDUP.store(0, std::sync::atomic::Ordering::Relaxed);
            MOE_NO_POST.store(0, std::sync::atomic::Ordering::Relaxed);
            let y_ref = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();

            MOE_DEDUP.store(1, std::sync::atomic::Ordering::Relaxed);
            MOE_NO_POST.store(1, std::sync::atomic::Ordering::Relaxed);
            let y_new = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();
            MOE_DEDUP.store(0, std::sync::atomic::Ordering::Relaxed);
            MOE_NO_POST.store(0, std::sync::atomic::Ordering::Relaxed);

            mlx_rs::transforms::eval([&y_ref, &y_new]).unwrap();
            let diff = y_ref.as_dtype(Dtype::Float32).unwrap().subtract(&y_new.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "moe_dedup + moe_no_post must be bit-exact at R={rows}");

            // 3. Test shared_nax=1 (Split-K NAX shared_up_sk + swiglu + s2 project_dec_nax + routed-only up/down)
            SHARED_NAX.store(1, std::sync::atomic::Ordering::Relaxed);
            MOE_UP_Q.store(0, std::sync::atomic::Ordering::Relaxed);
            let y_sh = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();
            SHARED_NAX.store(0, std::sync::atomic::Ordering::Relaxed);
            y_sh.eval().unwrap();
            let a_ref = y_ref.as_dtype(Dtype::Float32).unwrap();
            let a_sh = y_sh.as_dtype(Dtype::Float32).unwrap();
            mlx_rs::transforms::eval([&a_ref, &a_sh]).unwrap();
            let max_err = a_ref.as_slice::<f32>().iter().zip(a_sh.as_slice::<f32>()).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
            let max_mag = a_ref.as_slice::<f32>().iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(max_err / max_mag < 3e-2, "shared_nax rows={rows}: rel err {:.3e} (max {max_err:.3e})", max_err / max_mag);

            // 4. Test moe_up_q=1 (fused up+act_quant) and moe_up_q=2 (fused zero-spill dedup cnt=1|2|3|4 + act_quant)
            // with REAL FP8 activation quantization (`skip_quant = false`): must be 100% BIT-EXACT to moe_up_q=0!
            fm.skip_quant = false;
            SHARED_NAX.store(1, std::sync::atomic::Ordering::Relaxed);
            MOE_UP_Q.store(0, std::sync::atomic::Ordering::Relaxed);
            let y_q0 = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();
            MOE_UP_Q.store(1, std::sync::atomic::Ordering::Relaxed);
            let y_q1 = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();
            MOE_UP_Q.store(2, std::sync::atomic::Ordering::Relaxed);
            let y_q2 = fm.forward_routed(&layer, &x, &idx_a, &wts_a).unwrap();
            MOE_UP_Q.store(0, std::sync::atomic::Ordering::Relaxed);
            SHARED_NAX.store(0, std::sync::atomic::Ordering::Relaxed);
            fm.skip_quant = true;
            mlx_rs::transforms::eval([&y_q0, &y_q1, &y_q2]).unwrap();
            let d1 = y_q0.as_dtype(Dtype::Float32).unwrap().subtract(&y_q1.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            let d2 = y_q0.as_dtype(Dtype::Float32).unwrap().subtract(&y_q2.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            mlx_rs::transforms::eval([&d1, &d2]).unwrap();
            assert_eq!(d1.item::<f32>(), 0.0, "moe_up_q=1 must be bit-exact with act_quant at R={rows}");
            assert_eq!(d2.item::<f32>(), 0.0, "moe_up_q=2 (dedup) must be bit-exact with act_quant at R={rows}");
        }
    }
}
