//! Hyper-connections: the residual stream is carried as `hc_mult` (4) parallel copies. Before each
//! sublayer a small float32 projection of the stream yields three sets of mixing weights: `pre`
//! collapses the copies into the sublayer input, `post` writes the sublayer output back into each copy
//! and `comb` (a 4x4 matrix made doubly stochastic by Sinkhorn iterations) remixes the copies.
//!
//! Reference arithmetic: oMLX `patches/deepseek_v41/language.py` (`_hc_mixes`, `hc_pre`, `norm`,
//! `_hc_post_reference`) and `hyper_connection.py` (`sinkhorn_reference`). Shapes here keep the token
//! rows flattened: the stream is [rows, 4, dim].

use mlx_rs::{
    error::Exception,
    ops::{indexing::IndexOp, sigmoid, softmax_axis},
    Array, Dtype,
};

fn f32s(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// RMS norm with a learned gain, computed in float32 and returned in the dtype of `x`.
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array, Exception> {
    let f = x.as_dtype(Dtype::Float32)?;
    let scale = f.multiply(&f)?.mean_axis(-1, true)?.add(f32s(eps))?.rsqrt()?;
    f.multiply(scale)?.multiply(weight.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())
}

pub struct Mixes {
    /// [rows, n]
    pub pre: Array,
    /// [rows, n]
    pub post: Array,
    /// [rows, n, n]
    pub comb: Array,
}

/// mlx-serve's wide stage shapes (`deepseek_v41.zig`: `HC_TG`, `hc_mix_rows`, `hc_mix_cols`).
const WIDE_TG: i32 = 1024;
const WIDE_ROWS_A_TILE: i32 = 4;
fn wide_cols(mix: i32) -> i32 {
    [6, 4, 3, 2, 1].into_iter().find(|c| mix % c == 0).unwrap_or(1)
}

/// Decode-width calls in the server's flavour take `FusedMixes::stage_x` for the FFN side (`DSV41_HC_STAGE_X=0` keeps
/// the write-back and the three-launch input stage).
pub fn stage_x_on(rows: i32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    rows <= 16 && crate::attn::server_flavour() && *ON.get_or_init(|| std::env::var("DSV41_HC_STAGE_X").map(|v| v != "0").unwrap_or(true))
}

/// Rows from which the prompt layers take the wide stages (`DSV41_HC_WIDE=0` keeps the decode stages at every width).
pub fn wide_hc(rows: i32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    rows >= 64 && *ON.get_or_init(|| std::env::var("DSV41_HC_WIDE").map(|v| v != "0").unwrap_or(true))
}

pub struct HyperConnection {
    /// Projection transposed to [n * dim, (2 + n) * n], float32.
    pub fn_t: Array,
    /// [3], float32.
    pub scale: Array,
    /// [(2 + n) * n], float32.
    pub base: Array,
    pub n: i32,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: usize,
}

impl HyperConnection {
    /// Mixing weights for a stream `x` of shape [rows, n, dim].
    pub fn mixes(&self, x: &Array) -> Result<Mixes, Exception> {
        let n = self.n;
        let rows = x.shape()[0];
        let flat = x.reshape(&[rows, -1])?.as_dtype(Dtype::Float32)?;
        let inv_rms = flat.multiply(&flat)?.mean_axis(-1, true)?.add(f32s(self.norm_eps))?.rsqrt()?;
        let mixes = flat.matmul(&self.fn_t)?.multiply(inv_rms)?;
        let eps = f32s(self.hc_eps);
        let pre = sigmoid(mixes.index((.., ..n)).multiply(self.scale.index(0))?.add(self.base.index(..n))?)?.add(&eps)?;
        let post = sigmoid(mixes.index((.., n..2 * n)).multiply(self.scale.index(1))?.add(self.base.index(n..2 * n))?)?
            .multiply(f32s(2.0))?;
        let comb = mixes
            .index((.., 2 * n..))
            .multiply(self.scale.index(2))?
            .add(self.base.index(2 * n..))?
            .reshape(&[rows, n, n])?;
        let mut comb = softmax_axis(&comb, -1, None)?.add(&eps)?;
        // Sinkhorn: columns first, then (rows, columns) for the remaining iterations.
        comb = comb.divide(comb.sum_axis(-2, true)?.add(&eps)?)?;
        for _ in 1..self.sinkhorn_iters {
            comb = comb.divide(comb.sum_axis(-1, true)?.add(&eps)?)?;
            comb = comb.divide(comb.sum_axis(-2, true)?.add(&eps)?)?;
        }
        Ok(Mixes { pre, post, comb })
    }
}

/// The mixing weights with the three activations and the Sinkhorn iterations in one Metal launch (mlx-serve's
/// `hc_split`, MIT, `src/kernels/hc_split.metal`) instead of about ninety stock ops: the projection of the stream is
/// computed as in [`HyperConnection::mixes`], the launch does the rest. The same arithmetic in the same order, with
/// Metal's `exp` where MLX's sigmoid and softmax are: the weights agree to float32 rounding.
/// Single-pass FFN `hc_stage_v2` (`hc_stage_v2` switch, `DSV41_HC_STAGE_V2=0|1`, default 0):
/// expands (x, y) ONCE per row and reads `fn_rows` (1.97 MB) ONCE across all R <= 16 rows via Split-K SK=8.
pub static HC_STAGE_V2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn hc_stage_v2() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match HC_STAGE_V2.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_HC_STAGE_V2").map(|v| v != "0").unwrap_or(false);
            HC_STAGE_V2.store(on as u8, Relaxed);
            on
        }
    }
}

pub struct FusedMixes {
    kernel: crate::fastk::MetalKernel,
    /// mlx-serve's wide prompt stages (`prompt/hc_fuse.zig`, kernels copied unchanged): `hc_mix_norm.metal` (the mixes
    /// and the collapse rms-normed, one launch over the stream), `hc_mix.metal` (the mixes alone, row tiles of 4 so the
    /// projection is read once a tile) and `hc_expand_norm.metal` (the write-back into a new stream with the next
    /// sublayer's collapse rms-normed, one threadgroup a row).
    wide_mix: crate::fastk::MetalKernel,
    wide_mix_norm: crate::fastk::MetalKernel,
    wide_expand_norm: crate::fastk::MetalKernel,
    /// mlx-serve's decode-width stage with the write-back (`hcStage` with an expand: `hc_stage_head.metal`,
    /// `hc_stage_load_expand.metal`, `hc_stage_tail.metal`, copied unchanged and joined as the server joins them): the
    /// sublayer output written back into the stream, the next sublayer's collapse rms-normed and its mixes, one launch.
    stage_x: crate::fastk::MetalKernel,
    stage_expand_rms: crate::fastk::MetalKernel,
    stage_fn_sk: crate::fastk::MetalKernel,
    /// `hc_in.metal` and `hc_split2.metal`: the whole input stage of a sublayer in two launches around MLX's
    /// projection of the stream (`input_stage`).
    input: crate::fastk::MetalKernel,
    split2: crate::fastk::MetalKernel,
    iters: i32,
    /// `hc_in2.metal`: the whole input stage in ONE launch, the projection of the stream included.
    input2: crate::fastk::MetalKernel,
    /// `hc_in3.metal`: the sublayer input, the stream's inverse rms and its projection from one launch on several
    /// threadgroups a row, and the projection in its checkpoint orientation [(2 + n) n, n dim] for it.
    input3: crate::fastk::MetalKernel,
    fn_rows: Array,
    /// The three scales spread over the (2 + n) n mix logits.
    scale: Array,
    /// The mix logits' base, float32 [(2 + n) n].
    base: Array,
    eps: Array,
}

impl FusedMixes {
    pub fn new(hc: &HyperConnection) -> Result<Self, Exception> {
        let n = hc.n as usize;
        let s: Vec<f32> = hc.scale.as_dtype(Dtype::Float32)?.as_slice::<f32>().to_vec();
        let mut scale = vec![s[0]; n];
        scale.extend(std::iter::repeat(s[1]).take(n));
        scale.extend(std::iter::repeat(s[2]).take(n * n));
        Ok(Self {
            kernel: crate::fastk::MetalKernel::new("dsv41_hc_split", &["z", "eps"], &["pre", "post", "comb"], include_str!("kernels/hc_split.metal"), "")?,
            wide_mix: crate::fastk::MetalKernel::new("dsv41_hc_mix", &["x", "fn", "scale", "base", "eps"], &["z"], include_str!("kernels/hc_mix.metal"), "")?,
            stage_x: crate::fastk::MetalKernel::new(
                "dsv41_hc_stage_x",
                &["x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps"],
                &["h_out", "z", "x1"],
                concat!(include_str!("kernels/hc_stage_head.metal"), include_str!("kernels/hc_stage_load_expand.metal"), include_str!("kernels/hc_stage_tail.metal")),
                "",
            )?,
            stage_expand_rms: crate::fastk::MetalKernel::new(
                "dsv41_hc_expand_rms",
                &["x", "y", "spost", "scomb", "cpre", "w", "eps"],
                &["h_out", "x1", "inv_rms_x"],
                include_str!("kernels/hc_expand_rms.metal"),
                "",
            )?,
            stage_fn_sk: crate::fastk::MetalKernel::new(
                "dsv41_hc_fn_sk",
                &["x1", "inv_rms_x", "fn", "scale", "base"],
                &["z"],
                include_str!("kernels/hc_fn_sk.metal"),
                "",
            )?,
            wide_mix_norm: crate::fastk::MetalKernel::new("dsv41_hc_mix_norm", &["x", "fn", "scale", "base", "eps", "cpre", "w", "w2"], &["z", "h_out", "h2"], include_str!("kernels/hc_mix_norm.metal"), "")?,
            wide_expand_norm: crate::fastk::MetalKernel::new("dsv41_hc_expand_norm", &["y", "res", "post", "comb", "cpre", "w", "eps"], &["h_out", "x1"], include_str!("kernels/hc_expand_norm.metal"), "#define CARRIER_INIT\n#define X1_AT(i) x1[i]\n")?,
            input: crate::fastk::MetalKernel::new("dsv41_hc_in", &["x", "pre", "w", "eps"], &["out", "inv"], include_str!("kernels/hc_in.metal"), "")?,
            input3: crate::fastk::MetalKernel::new("dsv41_hc_in3", &["x", "pre", "w", "fnr", "eps"], &["out", "inv", "z0"], include_str!("kernels/hc_in3.metal"), "")?,
            fn_rows: {
                let f = hc.fn_t.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 0])?.contiguous()?;
                f.eval()?;
                f
            },
            input2: crate::fastk::MetalKernel::new(
                "dsv41_hc_in2",
                &["x", "pre", "w", "fn_t", "scale", "base", "eps"],
                &["out", "pre_o", "post_o", "comb_o"],
                include_str!("kernels/hc_in2.metal"),
                "",
            )?,
            split2: crate::fastk::MetalKernel::new(
                "dsv41_hc_split2",
                &["z", "inv", "scale", "base", "eps"],
                &["pre", "post", "comb"],
                include_str!("kernels/hc_split2.metal"),
                // one multiply, one multiply, one add: the op chain's order, each rounded on its own
                "inline float dsv41_hc_z(const device float* z, float iv, const device float* scale, const device float* base, uint k) {\n  const float a = z[k] * iv;\n  const float b = a * scale[k];\n  return b + base[k];\n}\n",
            )?,
            scale: Array::from_slice(&scale, &[((2 + n) * n) as i32]),
            base: {
                let b = hc.base.as_dtype(Dtype::Float32)?;
                b.eval()?;
                b
            },
            eps: Array::from_slice(&[hc.norm_eps, hc.hc_eps], &[2]),
            iters: hc.sinkhorn_iters as i32,
        })
    }

    /// The attention side's input stage at prompt width as mlx-serve runs it (`hcMixNormFused`, then `hcSplitWide`):
    /// the mixes of the stream and its collapse with `pre_in` rms-normed by `weight` in one launch, then the split.
    pub fn input_stage_wide(&self, h: &Array, pre_in: &Array, weight: &Array) -> Result<(Array, Mixes), Exception> {
        let shape = h.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let mix = (2 + n) * n;
        let (tg, r) = (WIDE_TG, WIDE_ROWS_A_TILE);
        let cols = wide_cols(mix);
        let mut out = self.wide_mix_norm.apply(
            &[h, &self.fn_rows, &self.scale, &self.base, &self.eps, &pre_in.as_dtype(Dtype::Float32)?, weight, weight],
            &crate::fastk::Launch {
                outputs: &[(&[rows, mix], Dtype::Float32), (&[rows, dim], h.dtype()), (&[1], h.dtype())],
                grid: [(mix / cols + 1) * tg, (rows + r - 1) / r, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("TG", tg), ("R", r), ("M", cols), ("HC", n), ("H2", 0)],
                dtypes: &[("T", h.dtype())],
                bools: &[],
            },
        )?;
        let _h2 = out.pop();
        let x = out.pop().expect("h_out");
        let z = out.pop().expect("z");
        Ok((x, self.split_only(&z)?))
    }

    /// A sublayer's write-back `y` [rows, dim] into the stream `res` (by the sublayer's `post` and `comb`) and the NEXT
    /// sublayer's input stage at prompt width, as mlx-serve runs them (`hcExpandNormLaunch`, then `hcMixWide` over the
    /// new stream and `hcSplitWide`): the new stream and its collapse with `cpre` rms-normed by `weight` in one launch,
    /// then this side's mixes of the new stream, then the split. Returns (new stream, sublayer input, mixes).
    #[allow(clippy::too_many_arguments)]
    pub fn expand_input_wide(&self, y: &Array, res: &Array, post: &Array, comb: &Array, cpre: &Array, weight: &Array) -> Result<(Array, Array, Mixes), Exception> {
        let shape = res.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let tg = WIDE_TG;
        let yt = y.as_dtype(res.dtype())?;
        let mut out = self.wide_expand_norm.apply(
            &[&yt, res, post, comb, &cpre.as_dtype(Dtype::Float32)?, weight, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, dim], res.dtype()), (&[rows, n, dim], res.dtype())],
                grid: [tg, rows, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("TG", tg), ("HC", n)],
                dtypes: &[("T", res.dtype())],
                bools: &[],
            },
        )?;
        let x1 = out.pop().expect("x1");
        let x = out.pop().expect("h_out");
        let mixes = self.mixes_wide(&x1)?;
        Ok((x1, x, mixes))
    }

    /// A sublayer's write-back `y` [rows, dim] into the stream `x` (by its `post` and `comb`) and the next sublayer's input
    /// stage at decode width, as mlx-serve runs them (`hcStage` with an expand, then `hc_split`): two launches where the
    /// write-back, the input launch, MLX's projection and the split took six. Returns (new stream, sublayer input, mixes).
    pub fn stage_x(&self, y: &Array, x: &Array, post: &Array, comb: &Array, cpre: &Array, weight: &Array) -> Result<(Array, Array, Mixes), Exception> {
        let shape = x.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let mix = (2 + n) * n;
        let tg = WIDE_TG;
        if hc_stage_v2() && (2..=16).contains(&rows) && x.dtype() == Dtype::Bfloat16 && (n * dim) % (8 * 256) == 0 {
            let yt = y.as_dtype(x.dtype())?;
            let cpre32 = cpre.as_dtype(Dtype::Float32)?;
            let mut st = self.stage_expand_rms.apply(
                &[x, &yt, post, comb, &cpre32, weight, &self.eps],
                &crate::fastk::Launch {
                    outputs: &[(&[rows, dim], x.dtype()), (&[rows, n, dim], x.dtype()), (&[rows], Dtype::Float32)],
                    grid: [tg, rows, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[("TG", tg), ("HC", n), ("ND", (dim + tg - 1) / tg)],
                    dtypes: &[("T", x.dtype())],
                    bools: &[],
                },
            )?;
            let inv_rms_x = st.pop().expect("inv_rms_x");
            let x1 = st.pop().expect("x1");
            let h = st.pop().expect("h_out");
            let rm = if rows <= 8 { 8 } else { 16 };
            let sk = 8;
            let z = self.stage_fn_sk.apply(
                &[&x1, &inv_rms_x, &self.fn_rows, &self.scale, &self.base],
                &crate::fastk::Launch {
                    outputs: &[(&[rows, mix], Dtype::Float32)],
                    grid: [mix * sk * 32, 1, 1],
                    threadgroup: [sk * 32, 1, 1],
                    ints: &[("HC", n), ("RM", rm), ("SK", sk)],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            if crate::moe::ablate2("split") {
                let ones = |sh: &[i32]| -> Result<Array, Exception> { Ok(Array::ones::<f32>(sh)?.multiply(Array::from_f32(0.25))?) };
                return Ok((x1, h, Mixes { pre: ones(&[rows, n])?, post: ones(&[rows, n])?, comb: ones(&[rows, n, n])? }));
            }
            return Ok((x1, h, self.split_only(&z[0])?));
        }
        let mut out = self.stage_x.apply(
            &[x, &y.as_dtype(x.dtype())?, post, comb, &cpre.as_dtype(Dtype::Float32)?, weight, &self.fn_rows, &self.scale, &self.base, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, dim], x.dtype()), (&[rows, mix], Dtype::Float32), (&[rows, n, dim], x.dtype())],
                grid: [(mix + 1) * tg, rows, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("TG", tg), ("HC", n), ("ND", (dim + tg - 1) / tg)],
                dtypes: &[("T", x.dtype())],
                bools: &[],
            },
        )?;
        let x1 = out.pop().expect("x1");
        let z = out.pop().expect("z");
        let h = out.pop().expect("h_out");
        if crate::moe::ablate2("split") {
            // timing only: constant mixes in place of the split launch
            let ones = |sh: &[i32]| -> Result<Array, Exception> { Ok(Array::ones::<f32>(sh)?.multiply(Array::from_f32(0.25))?) };
            return Ok((x1, h, Mixes { pre: ones(&[rows, n])?, post: ones(&[rows, n])?, comb: ones(&[rows, n, n])? }));
        }
        Ok((x1, h, self.split_only(&z)?))
    }

    /// The mixes of a stream at prompt width (`hc_mix.metal`, then the split): mlx-serve's `hcMixWide`.
    pub fn mixes_wide(&self, x: &Array) -> Result<Mixes, Exception> {
        let rows = x.shape()[0];
        let mix = self.scale.shape()[0];
        if crate::moe::ablate2("mixwide") {
            // timing only (`DSV41_ABLATE2=mixwide`, values wrong): constant mixes in place of `hc_mix.metal` and the split
            let n = ((1.0 + mix as f64).sqrt() as i32) - 1;
            let c = |sh: &[i32]| -> Result<Array, Exception> { Ok(Array::ones::<f32>(sh)?.multiply(Array::from_f32(0.25))?) };
            return Ok(Mixes { pre: c(&[rows, n])?, post: c(&[rows, n])?, comb: c(&[rows, n, n])? });
        }
        let (tg, r) = (WIDE_TG, WIDE_ROWS_A_TILE);
        let cols = wide_cols(mix);
        let z = self.wide_mix.apply(
            &[x, &self.fn_rows, &self.scale, &self.base, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, mix], Dtype::Float32)],
                grid: [mix / cols * tg, (rows + r - 1) / r, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("TG", tg), ("R", r), ("M", cols)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        self.split_only(&z[0])
    }

    /// The split alone (`hc_split.metal`): pre, post and comb from mix logits `z` [rows, (2 + n) n] that already carry
    /// scale and base (what mlx-serve's `in_proj` leaves).
    pub fn split_only(&self, z: &Array) -> Result<Mixes, Exception> {
        let rows = z.shape()[0];
        let n = ((1.0 + z.shape()[1] as f64).sqrt() as i32) - 1;
        let iters = self.iters;
        let mut out = self.kernel.apply(
            &[z, &self.eps],
            &crate::fastk::Launch { outputs: &[(&[rows, n], Dtype::Float32), (&[rows, n], Dtype::Float32), (&[rows, n, n], Dtype::Float32)], grid: [32, rows, 1], threadgroup: [32, 1, 1], ints: &[("HC", n), ("ITERS", iters)], dtypes: &[], bools: &[] },
        )?;
        let comb = out.pop().expect("comb");
        let post = out.pop().expect("post");
        let pre = out.pop().expect("pre");
        Ok(Mixes { pre, post, comb })
    }

    /// Mixing weights for a stream `x` of shape [rows, n, dim], as [`HyperConnection::mixes`].
    pub fn mixes(&self, hc: &HyperConnection, x: &Array) -> Result<Mixes, Exception> {
        let n = hc.n;
        let rows = x.shape()[0];
        let flat = x.reshape(&[rows, -1])?.as_dtype(Dtype::Float32)?;
        let inv_rms = flat.multiply(&flat)?.mean_axis(-1, true)?.add(f32s(hc.norm_eps))?.rsqrt()?;
        let z = flat.matmul(&hc.fn_t)?.multiply(inv_rms)?.multiply(&self.scale)?.add(&hc.base)?;
        let mut out = self.kernel.apply(
            &[&z, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, n], Dtype::Float32), (&[rows, n], Dtype::Float32), (&[rows, n, n], Dtype::Float32)],
                grid: [32, rows, 1],
                threadgroup: [32, 1, 1],
                ints: &[("HC", n), ("ITERS", hc.sinkhorn_iters as i32)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let comb = out.pop().expect("comb");
        let post = out.pop().expect("post");
        let pre = out.pop().expect("pre");
        Ok(Mixes { pre, post, comb })
    }
}

impl FusedMixes {
    /// A sublayer's whole input stage from one read of the stream `h` [rows, n, dim]: its input (the copies collapsed
    /// with the incoming mix `pre_in`, then RMSNorm with gain `weight`) and its own mixing weights. Where the thread
    /// runs the fast forms (`quant::set_fast`) and the width tiles, that is `input_stage_launch`; else
    /// [`hc_pre_norm`] and [`FusedMixes::mixes`], which stay the path to compare against (and
    /// `rms_norm(hc_pre(..))` with [`HyperConnection::mixes`] the reference). `DSV41_HC_IN=0` (lab) keeps the two calls.
    pub fn input_stage(&self, hc: &HyperConnection, h: &Array, pre_in: &Array, weight: &Array, eps: f32) -> Result<(Array, Mixes), Exception> {
        let dim = h.shape()[2];
        // DSV41_HC_IN: 3 (the default) = three launches around MLX's own projection of the stream: the mixing weights
        // stay within 3e-7 of the op chain's. 2 = two launches with the projection in the first (`hc_in3.metal`): 30 us
        // a stage against 89 at 6 to 12 rows, but the projection's 20,480 products a logit are then summed in another
        // order, which moves a mixing weight by up to 4e-4 (the sum is ill-conditioned in float32 in ANY order; the
        // serving engine's fused stage has its own order too). 1 = one launch on one threadgroup a row (slower: lab
        // only). 0 = the two calls (`hc_pre_norm`, `mixes`).
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("DSV41_HC_IN").ok().as_deref() {
            Some("0") => 0,
            Some("2") => 2,
            Some("1") => 1,
            _ if std::env::var_os("DSV41_PRENORM_CHAIN").is_some() => 0,
            _ => 3,
        });
        if crate::quant::fast() && dim % 1024 == 0 && dim <= 8192 && mode != 0 {
            return match mode {
                3 => self.input_stage_launch(hc, h, pre_in, weight, eps),
                1 => self.input_stage_one(hc, h, pre_in, weight, eps),
                _ => self.input_stage_two(hc, h, pre_in, weight, eps),
            };
        }
        Ok((hc_pre_norm(h, pre_in, weight, eps)?, self.mixes(hc, h)?))
    }

    /// `input_stage` on two launches: `hc_in3.metal` (the sublayer input, the stream's inverse rms and its projection,
    /// a row's work spread over seven threadgroups) and `hc_split2.metal` (scale, base, the activations, Sinkhorn).
    /// Float32 arithmetic and the reference's casts; the row sums are taken in the kernel's order, so the mix logits
    /// differ from the op chain's in their last bits (see `dsv41-overlap-lab --hcin` for what that does to the weights).
    pub fn input_stage_two(&self, hc: &HyperConnection, h: &Array, pre_in: &Array, weight: &Array, eps: f32) -> Result<(Array, Mixes), Exception> {
        let shape = h.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let mix = (2 + n) * n;
        // projection threadgroups a row: four logits each where that divides the count, else one each
        let g = if mix % 4 == 0 { mix / 4 } else { mix };
        let (pre_in, w) = (pre_in.as_dtype(Dtype::Float32)?, weight.as_dtype(Dtype::Float32)?);
        let mut first = self.input3.apply(
            &[h, &pre_in, &w, &self.fn_rows, &Array::from_slice(&[eps, hc.norm_eps], &[2])],
            &crate::fastk::Launch {
                outputs: &[(&[rows, dim], h.dtype()), (&[rows], Dtype::Float32), (&[rows, mix], Dtype::Float32)],
                grid: [1024, rows * (1 + g), 1],
                threadgroup: [1024, 1, 1],
                ints: &[("N", n), ("D", dim), ("PER", dim / 1024), ("G", g), ("KP", mix / g)],
                dtypes: &[("T", h.dtype())],
                bools: &[],
            },
        )?;
        let z0 = first.pop().expect("z0");
        let inv = first.pop().expect("inv");
        let x = first.pop().expect("out");
        let mut out = self.split2.apply(
            &[&z0, &inv, &self.scale, &hc.base.as_dtype(Dtype::Float32)?, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, n], Dtype::Float32), (&[rows, n], Dtype::Float32), (&[rows, n, n], Dtype::Float32)],
                grid: [32, rows, 1],
                threadgroup: [32, 1, 1],
                ints: &[("HC", n), ("ITERS", hc.sinkhorn_iters as i32)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let comb = out.pop().expect("comb");
        let post = out.pop().expect("post");
        let pre = out.pop().expect("pre");
        Ok((x, Mixes { pre, post, comb }))
    }

    /// `input_stage` as ONE launch (`hc_in2.metal`): the sublayer input and the mixing weights from one read of the
    /// stream, the projection of the stream included (each row's threadgroup reads the projection's 2 MB; MLX's own
    /// product for 2 to 15 rows of this shape costs about 55 us, which is what this saves beside the launches).
    /// Float32 arithmetic and the reference's casts; three sums over the row are taken in another order than the op
    /// chain's (see the kernel), so the mix logits differ in their last bits and the weights by a few parts in a million.
    pub fn input_stage_one(&self, hc: &HyperConnection, h: &Array, pre_in: &Array, weight: &Array, eps: f32) -> Result<(Array, Mixes), Exception> {
        let shape = h.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let (pre_in, w) = (pre_in.as_dtype(Dtype::Float32)?, weight.as_dtype(Dtype::Float32)?);
        let mut out = self.input2.apply(
            &[h, &pre_in, &w, &hc.fn_t, &self.scale, &hc.base.as_dtype(Dtype::Float32)?, &Array::from_slice(&[eps, hc.norm_eps, hc.hc_eps], &[3])],
            &crate::fastk::Launch {
                outputs: &[(&[rows, dim], h.dtype()), (&[rows, n], Dtype::Float32), (&[rows, n], Dtype::Float32), (&[rows, n, n], Dtype::Float32)],
                grid: [1024, rows, 1],
                threadgroup: [1024, 1, 1],
                ints: &[("N", n), ("D", dim), ("PER", dim / 1024), ("HC", n), ("ITERS", hc.sinkhorn_iters as i32)],
                dtypes: &[("T", h.dtype())],
                bools: &[],
            },
        )?;
        let comb = out.pop().expect("comb");
        let post = out.pop().expect("post");
        let pre = out.pop().expect("pre");
        let x = out.pop().expect("out");
        Ok((x, Mixes { pre, post, comb }))
    }

    /// `input_stage` on three launches: `hc_in.metal` (the sublayer input, and the stream's inverse rms from the same
    /// read), MLX's product of the stream with the projection (it reads the weight once for all rows), and
    /// `hc_split2.metal` (scale, base, the three activations and Sinkhorn). Against the two calls it replaces: the
    /// same float32 arithmetic and the same casts, but the two sums of squares are taken in another order than MLX's
    /// reductions, so a row's norm scale and its inverse rms can differ in their last float32 bit.
    pub fn input_stage_launch(&self, hc: &HyperConnection, h: &Array, pre_in: &Array, weight: &Array, eps: f32) -> Result<(Array, Mixes), Exception> {
        let shape = h.shape().to_vec();
        let (rows, n, dim) = (shape[0], shape[1], shape[2]);
        let (pre_in, w) = (pre_in.as_dtype(Dtype::Float32)?, weight.as_dtype(Dtype::Float32)?);
        let mut first = self.input.apply(
            &[h, &pre_in, &w, &Array::from_slice(&[eps, hc.norm_eps], &[2])],
            &crate::fastk::Launch {
                outputs: &[(&[rows, dim], h.dtype()), (&[rows], Dtype::Float32)],
                grid: [1024, rows, 1],
                threadgroup: [1024, 1, 1],
                ints: &[("N", n), ("D", dim), ("PER", dim / 1024)],
                dtypes: &[("T", h.dtype())],
                bools: &[],
            },
        )?;
        let inv = first.pop().expect("inv");
        let x = first.pop().expect("out");
        let z0 = h.reshape(&[rows, -1])?.as_dtype(Dtype::Float32)?.matmul(&hc.fn_t)?;
        let mut out = self.split2.apply(
            &[&z0, &inv, &self.scale, &hc.base.as_dtype(Dtype::Float32)?, &self.eps],
            &crate::fastk::Launch {
                outputs: &[(&[rows, n], Dtype::Float32), (&[rows, n], Dtype::Float32), (&[rows, n, n], Dtype::Float32)],
                grid: [32, rows, 1],
                threadgroup: [32, 1, 1],
                ints: &[("HC", n), ("ITERS", hc.sinkhorn_iters as i32)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let comb = out.pop().expect("comb");
        let post = out.pop().expect("post");
        let pre = out.pop().expect("pre");
        Ok((x, Mixes { pre, post, comb }))
    }
}

thread_local! {
    static PRE_KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
    static POST_KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
    /// How `hc_post_launch` sums its four products (see `kernels/hc_post.metal`).
    static POST_ORDER: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// Chooses the summing of `hc_post_launch` on this thread (for the check against the op chain): see the kernel.
pub fn set_post_order(order: i32) {
    POST_ORDER.with(|f| f.set(order));
}

/// Collapse the stream copies into one sublayer input: sum_i x[:, i, :] * pre[:, i]. One launch where the thread runs
/// the fast forms (`quant::set_fast`), else the op chain.
pub fn hc_pre(x: &Array, pre: &Array) -> Result<Array, Exception> {
    if crate::quant::fast() && x.shape()[2] % 1024 == 0 {
        return hc_pre_launch(x, pre);
    }
    hc_pre_ops(x, pre)
}

/// `hc_pre` as one launch (`kernels/hc_pre.metal`).
pub fn hc_pre_launch(x: &Array, pre: &Array) -> Result<Array, Exception> {
    let shape = x.shape().to_vec();
    let (rows, n, dim) = (shape[0], shape[1], shape[2]);
    PRE_KERNEL.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            *k = Some(crate::fastk::MetalKernel::new("dsv41_hc_pre", &["x", "pre"], &["out"], include_str!("kernels/hc_pre.metal"), "")?);
        }
        let pre = pre.as_dtype(Dtype::Float32)?;
        let y = k.as_ref().expect("kernel").apply(
            &[x, &pre],
            &crate::fastk::Launch { outputs: &[(&[rows, dim], x.dtype())], grid: [dim, rows, 1], threadgroup: [1024, 1, 1], ints: &[("N", n), ("D", dim)], dtypes: &[("T", x.dtype())], bools: &[] },
        )?;
        Ok(y[0].clone())
    })
}

thread_local! {
    static PRE_NORM_KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
}

/// The mHC input stage of a sublayer: the copies collapsed with `pre`, then RMSNorm with gain `weight`
/// (`rms_norm(hc_pre(x, pre), weight, eps)`, which stays the reference). One launch where the thread runs the fast
/// forms (`quant::set_fast`) and the width tiles (a multiple of 1024, at most 8192), else the reference chain.
pub fn hc_pre_norm(x: &Array, pre: &Array, weight: &Array, eps: f32) -> Result<Array, Exception> {
    // DSV41_PRENORM_CHAIN=1 (lab): the collapse's launch and RMSNorm on stock ops, as before this launch existed.
    static CHAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dim = x.shape()[2];
    if crate::quant::fast() && dim % 1024 == 0 && dim <= 8192 && !*CHAIN.get_or_init(|| std::env::var_os("DSV41_PRENORM_CHAIN").is_some()) {
        return hc_pre_norm_launch(x, pre, weight, eps);
    }
    rms_norm(&hc_pre(x, pre)?, weight, eps)
}

/// `hc_pre_norm` as one launch (`kernels/hc_pre_norm.metal`): float32 accumulation and both casts of the reference
/// chain; the squares are summed in another order than MLX's reduction, so the row's scale can differ in its last
/// float32 bit and a value now and then lands on the other side of a rounding to the stream's dtype.
pub fn hc_pre_norm_launch(x: &Array, pre: &Array, weight: &Array, eps: f32) -> Result<Array, Exception> {
    let shape = x.shape().to_vec();
    let (rows, n, dim) = (shape[0], shape[1], shape[2]);
    PRE_NORM_KERNEL.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            *k = Some(crate::fastk::MetalKernel::new("dsv41_hc_pre_norm", &["x", "pre", "w", "eps"], &["out"], include_str!("kernels/hc_pre_norm.metal"), "")?);
        }
        let (pre, w) = (pre.as_dtype(Dtype::Float32)?, weight.as_dtype(Dtype::Float32)?);
        let y = k.as_ref().expect("kernel").apply(
            &[x, &pre, &w, &f32s(eps)],
            &crate::fastk::Launch { outputs: &[(&[rows, dim], x.dtype())], grid: [1024, rows, 1], threadgroup: [1024, 1, 1], ints: &[("N", n), ("D", dim), ("PER", dim / 1024)], dtypes: &[("T", x.dtype())], bools: &[] },
        )?;
        Ok(y[0].clone())
    })
}

/// `hc_pre` on MLX's stock ops (the reference's arithmetic).
pub fn hc_pre_ops(x: &Array, pre: &Array) -> Result<Array, Exception> {
    x.as_dtype(Dtype::Float32)?
        .multiply(pre.expand_dims(-1)?)?
        .sum_axis(-2, false)?
        .as_dtype(x.dtype())
}

/// Write the sublayer output `y` ([rows, dim]) back into the stream ([rows, n, dim]):
/// out[:, j, :] = post[:, j] * y + sum_i comb[:, i, j] * residual[:, i, :].
pub fn hc_post(y: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
    // The op chain stays the only path: the launch below differs from it in the last bit of about 12% of values
    // whichever way its four products are summed (MLX's matmul rounds the [4, 4] x [4, dim] product some other way),
    // and nothing here trades exactness for a few launches.
    hc_post_ops(y, residual, post, comb)
}

/// `hc_post` as one launch (`kernels/hc_post.metal`). NOT used by `hc_post`: see there; kept for the lab's comparison.
pub fn hc_post_launch(y: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
    let shape = residual.shape().to_vec();
    let (rows, n, dim) = (shape[0], shape[1], shape[2]);
    POST_KERNEL.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            *k = Some(crate::fastk::MetalKernel::new("dsv41_hc_post", &["y", "res", "post", "comb"], &["out"], include_str!("kernels/hc_post.metal"), "")?);
        }
        let (post, comb) = (post.as_dtype(Dtype::Float32)?, comb.as_dtype(Dtype::Float32)?);
        let out = k.as_ref().expect("kernel").apply(
            &[y, residual, &post, &comb],
            &crate::fastk::Launch {
                outputs: &[(&[rows, n, dim], y.dtype())],
                grid: [dim, n, rows],
                threadgroup: [1024, 1, 1],
                ints: &[("N", n), ("D", dim), ("ORDER", POST_ORDER.with(|f| f.get()))],
                dtypes: &[("T", y.dtype())],
                bools: &[],
            },
        )?;
        Ok(out[0].clone())
    })
}

/// `hc_post` on MLX's stock ops (the reference's arithmetic).
pub fn hc_post_ops(y: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
    let written = post.expand_dims(-1)?.multiply(y.expand_dims(-2)?)?;
    let remixed = comb.swap_axes(-1, -2)?.matmul(residual.as_dtype(Dtype::Float32)?)?;
    written.add(remixed)?.as_dtype(y.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_stage_v2_matches_baseline() {
        let (n, dim) = (4i32, 512i32);
        let mix = (2 + n) * n;
        let mut s = 0x1122_3344_5566_7788u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let rf = |len: usize, next: &mut dyn FnMut() -> u64| -> Vec<f32> {
            (0..len).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect()
        };
        let hc = HyperConnection {
            n,
            fn_t: Array::from_slice(&rf((n * dim * mix) as usize, &mut next), &[n * dim, mix]).as_dtype(Dtype::Bfloat16).unwrap(),
            scale: Array::from_slice(&[0.01f32, 0.01, 0.01], &[3]),
            base: Array::from_slice(&rf(mix as usize, &mut next), &[mix]),
            norm_eps: 1e-6,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        };
        let fm = FusedMixes::new(&hc).unwrap();
        let w = Array::from_slice(&vec![1.0f32; dim as usize], &[dim]).as_dtype(Dtype::Bfloat16).unwrap();
        for rows in [2i32, 4, 8, 9, 16] {
            let x = Array::from_slice(&rf((rows * n * dim) as usize, &mut next), &[rows, n, dim]).as_dtype(Dtype::Bfloat16).unwrap();
            let y = Array::from_slice(&rf((rows * dim) as usize, &mut next), &[rows, dim]).as_dtype(Dtype::Bfloat16).unwrap();
            let post = Array::from_slice(&rf((rows * n) as usize, &mut next), &[rows, n]);
            let comb = Array::from_slice(&rf((rows * n * n) as usize, &mut next), &[rows, n, n]);
            let cpre = Array::from_slice(&rf((rows * n) as usize, &mut next), &[rows, n]);

            HC_STAGE_V2.store(0, std::sync::atomic::Ordering::Relaxed);
            let (x0, h0, m0) = fm.stage_x(&y, &x, &post, &comb, &cpre, &w).unwrap();
            HC_STAGE_V2.store(1, std::sync::atomic::Ordering::Relaxed);
            let (x1, h1, m1) = fm.stage_x(&y, &x, &post, &comb, &cpre, &w).unwrap();
            HC_STAGE_V2.store(0, std::sync::atomic::Ordering::Relaxed);

            let chk = |name: &str, a: &Array, b: &Array, tol: f32| {
                let d = a.as_dtype(Dtype::Float32).unwrap().subtract(&b.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
                d.eval().unwrap();
                assert!(d.item::<f32>() <= tol, "hc_stage_v2 rows={rows} {name} max_err={}", d.item::<f32>());
            };
            chk("x1", &x0, &x1, 0.0);
            chk("h_out", &h0, &h1, 1e-4);
            chk("pre", &m0.pre, &m1.pre, 1e-5);
            chk("post", &m0.post, &m1.post, 1e-5);
            chk("comb", &m0.comb, &m1.comb, 1e-5);
        }
    }
}
