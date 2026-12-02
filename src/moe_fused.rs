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
const UP_SOURCE: &str = include_str!("kernels/dec_moe_fp4_up.metal");
const DOWN_SOURCE: &str = include_str!("kernels/dec_moe_fp4_down.metal");
const GATE_SOURCE: &str = include_str!("kernels/gate.metal");
const ROUTE_SOURCE: &str = include_str!("kernels/route.metal");
const QUANT_SOURCE: &str = include_str!("kernels/act_quant.metal");
const QUANT_HEADER: &str = include_str!("kernels/fp8_header.metal");

/// The most rows one launch serves. mlx-serve tiles a call past six rows (its `decode.max_rows`); the kernels take the
/// row count as a template argument and serve more in one launch, which `dsv41-overlap-lab --one-launch` times against tiles.
pub const MAX_ROWS: i32 = 32;

/// Multi-row router gate kernel (`gate_rows` switch, `DSV41_GATE_ROWS=0|1|2`, default 0):
/// 0 = `gate.metal` (1 pass per row), 1 = `head_rows.metal` (1 pass over `gate_w` for up to 10 rows, bit-exact),
/// 2 = `head_rows_nax.metal` (single-pass NAX for 2..=16 rows, `NSG = 1`).
pub static GATE_ROWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn gate_rows_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match GATE_ROWS.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_GATE_ROWS").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0).min(2);
            GATE_ROWS.store(v, Relaxed);
            v
        }
    }
}

pub struct FusedMoe {
    up: MetalKernel,
    down: MetalKernel,
    gate: MetalKernel,
    gate_multi: MetalKernel,
    gate_nax: MetalKernel,
    route: MetalKernel,
    quant: MetalKernel,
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
            down,
            gate,
            gate_multi,
            gate_nax,
            route,
            quant,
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
        let (rows, experts) = (logits.shape()[0], logits.shape()[1]);
        let tg = (experts + 31) / 32 * 32;
        let mut out = self.route.apply(
            &[logits, &self.gate_bias, &self.route_scale],
            &Launch {
                outputs: &[(&[rows, k], Dtype::Uint32), (&[rows, k], Dtype::Float32)],
                grid: [tg, rows, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("K", k)],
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
        let res = Array::zeros::<f32>(&[rows, 1, self.dim])?.as_dtype(Dtype::Bfloat16)?;
        let y = self.launch(layer, x, &res, &self.post.index_rows(rows)?, &self.comb.index_rows(rows)?, 1)?;
        y.reshape(&[rows, self.dim])
    }

    /// The layer output written back into the stream in the same launch (`hc::hc_post`): `residual` [rows, n, dim]
    /// bf16, `post` [rows, n] and `comb` [rows, n, n] float32; returns the new stream [rows, n, dim].
    pub fn forward_post(&self, layer: &MoeLayer, x: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
        let copies = residual.shape()[1];
        self.launch(layer, x, residual, post, comb, copies)
    }

    fn launch(&self, layer: &MoeLayer, x: &Array, res: &Array, post: &Array, comb: &Array, copies: i32) -> Result<Array, Exception> {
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
        self.launch_routed(layer, x, &idx, &wts, res, post, comb, copies)
    }

    /// The layer output for rows that are routed already (`idx` [rows, k] uint32, `wts` [rows, k] float32): the up
    /// and down launches alone, which is what one tile of an mlx-serve step costs (it routes all of a step's rows
    /// once and tiles only these two launches). [rows, dim], bf16.
    pub fn forward_routed(&self, layer: &MoeLayer, x: &Array, idx: &Array, wts: &Array) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        let res = Array::zeros::<f32>(&[rows, 1, self.dim])?.as_dtype(Dtype::Bfloat16)?;
        let y = self.launch_routed(layer, x, idx, wts, &res, &self.post.index_rows(rows)?, &self.comb.index_rows(rows)?, 1)?;
        y.reshape(&[rows, self.dim])
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_routed(&self, layer: &MoeLayer, x: &Array, idx: &Array, wts: &Array, res: &Array, post: &Array, comb: &Array, copies: i32) -> Result<Array, Exception> {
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
        let act = self.up.apply(
            &[&xq, &self.gu.0, &self.gu.1, &self.shared_gu.0, &self.shared_gu.1, idx_up, wts, &self.lim],
            &Launch {
                outputs: &[(&[rows, k + 1, self.n], Dtype::Bfloat16)],
                grid: [32 * self.n * (k * rows + 1), 1, 1],
                threadgroup: [64, 1, 1],
                ints: &[("R", rows), ("K", self.dim), ("N", self.n), ("TOPK", k)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[],
            },
        )?;
        // The reference rounds the activation to FP8 in front of the down projection.
        let actq = if self.skip_quant {
            act[0].clone()
        } else if self.stock_glue {
            quantize_activation(&act[0])?
        } else {
            self.act_quant(&act[0])?
        };
        let [_, _, w2] = &layer.routed;
        let [_, _, s2] = &layer.shared;
        // Output columns a down threadgroup takes: the fewest whose lanes split a row's units evenly, else 8.
        let units = self.n / 32;
        let nc = [1, 2, 4, 8].into_iter().find(|c| units % (32 / c) == 0).unwrap_or(8);
        if self.dim % (2 * nc) != 0 || nc * copies > 32 {
            return Err(Exception::custom("fused MoE: the down launch does not tile this width"));
        }
        let tg = 32 * (k + 2);
        let y = self.down.apply(
            &[&actq, &w2.weight, &w2.scales, &s2.weight, &s2.scales, idx, res, &post.as_dtype(Dtype::Float32)?, &comb.as_dtype(Dtype::Float32)?],
            &Launch {
                outputs: &[(&[rows, copies, self.dim], Dtype::Bfloat16)],
                grid: [self.dim / (2 * nc) * rows * tg, 1, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("K", self.n), ("N", self.dim), ("TOPK", k), ("HC", copies), ("NC", nc), ("R", rows)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[],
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
