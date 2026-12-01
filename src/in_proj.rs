//! The attention input of a layer on mlx-serve's fused `in_proj` launches (`dec_in_proj_stage.metal`,
//! `dec_in_proj.metal`; MIT, see `src/kernels/`): the stream's collapse and RMSNorm, then, from that one read, the
//! query and key/value low-rank projections (`wq_a`, `wkv`: MXFP8, fused into one weight at load), the indexer's
//! `weights_proj`, the compressor's rows and the stage's hyper-connection mix logits.
//!
//! This is the server's bf16 flavour: the projections read the normed activation as it is, without the reference's
//! FP8 rounding in front of them. One or two launches for what the op chain does in about forty.

use mlx_rs::{error::Exception, ops::concatenate_axis, Array, Dtype};

use crate::{
    fastk::{Launch, MetalKernel},
    hc::HyperConnection,
    moe::Packed,
};

const HEADER: &str = concat!(include_str!("kernels/mxfp8_qmv_header.metal"), "\n", include_str!("kernels/dec_in_proj_header.metal"));
const INS: [&str; 12] = ["x", "cpre", "attn_w", "eps", "hin", "fn_w", "scale", "base", "wq", "wsc", "wp", "cw"];
const OUTS: [&str; 6] = ["h", "qa", "kv", "iw", "comp", "z"];
/// Output rows a threadgroup, and the most rows a launch takes (the kernels stage rows in threadgroup memory).
const RT: i32 = 4;
/// The most rows a launch takes: the server's decode `max_rows` (6), or `DSV41_DEC_TILE_ROWS` (a lab switch, 1-12: the
/// `wq_b` launch stages about 2.5 KB of threadgroup memory a row, so 12 is the most that fits 32 KB). `block.rs` tiles
/// the `in_proj` and `wq_b` launches of a step with it.
pub fn max_rows() -> i32 {
    static R: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("DSV41_DEC_TILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, 12))
}

pub struct InProj {
    main: MetalKernel,
    stage: MetalKernel,
    /// `wq_a`'s rows then `wkv`'s, as shipped: [nq, dim / 4] words and [nq, dim / 32] scales.
    wq: Array,
    wsc: Array,
    qa: i32,
    nq: i32,
    /// The mix projection in its checkpoint orientation [mix, n dim] float32, its scales and base.
    fn_w: Array,
    scale: Array,
    base: Array,
    attn_w: Array,
    eps: Array,
    /// The indexer's `weights_proj` [nw, dim] and the compressor's `wkv` [nc, dim], bf16, where the layer has them.
    wp: Option<Array>,
    cw: Option<Array>,
    comp_f32: bool,
    dim: i32,
}

pub struct Out {
    /// rms(collapse(x, cpre), attn_norm) [rows, dim].
    pub h: Array,
    /// The query's and the key/value's low-rank projections, before their norms: [rows, qa] and [rows, nq - qa].
    pub qa: Array,
    pub kv: Array,
    pub iw: Option<Array>,
    pub comp: Option<Array>,
    /// The stage's mix logits [rows, (2 + n) n] float32: the input of `hc_split`.
    pub z: Array,
}

fn own(a: Array) -> Result<Array, Exception> {
    let a = a.contiguous()?;
    a.eval()?;
    Ok(a)
}

impl InProj {
    /// `weights_proj` and `comp_wkv` as stored ([rows, dim] bf16); `comp_f32`: the compressor pools in float32
    /// (ratio 2). `eps`: the RMSNorm's and the hyper-connection's.
    #[allow(clippy::too_many_arguments)]
    pub fn new(wq_a: &Packed, wkv: &Packed, hc: &HyperConnection, attn_norm: &Array, norm_eps: f32, weights_proj: Option<&Array>, comp_wkv: Option<&Array>, comp_f32: bool) -> Result<Self, Exception> {
        if wq_a.mode != "mxfp8" || wkv.mode != "mxfp8" || wq_a.group_size != 32 {
            return Err(Exception::custom("in_proj: wq_a and wkv must be MXFP8 with groups of 32"));
        }
        let (qa, nk) = (wq_a.weight.shape()[0], wkv.weight.shape()[0]);
        let dim = attn_norm.shape()[0];
        let mix = (2 + hc.n) * hc.n;
        Ok(Self {
            main: MetalKernel::new("dsv41_dec_in_proj", &INS, &OUTS, include_str!("kernels/dec_in_proj.metal"), HEADER)?,
            stage: MetalKernel::new("dsv41_dec_in_proj_stage", &["x", "cpre", "w", "eps"], &["h"], include_str!("kernels/dec_in_proj_stage.metal"), HEADER)?,
            wq: own(concatenate_axis(&[wq_a.weight.clone(), wkv.weight.clone()], 0)?)?,
            wsc: own(concatenate_axis(&[wq_a.scales.clone(), wkv.scales.clone()], 0)?)?,
            qa,
            nq: qa + nk,
            fn_w: own(hc.fn_t.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 0])?)?,
            scale: {
                // the three scales spread over the mix logits, as the kernel reads them
                let s: Vec<f32> = hc.scale.as_dtype(Dtype::Float32)?.as_slice::<f32>().to_vec();
                let n = hc.n as usize;
                let mut v = vec![s[0]; n];
                v.extend(std::iter::repeat(s[1]).take(n));
                v.extend(std::iter::repeat(s[2]).take(n * n));
                Array::from_slice(&v, &[mix])
            },
            base: own(hc.base.as_dtype(Dtype::Float32)?)?,
            attn_w: own(attn_norm.as_dtype(Dtype::Bfloat16)?)?,
            eps: Array::from_slice(&[norm_eps, hc.hc_eps], &[2]),
            wp: weights_proj.map(|a| own(a.as_dtype(Dtype::Bfloat16)?)).transpose()?,
            cw: comp_wkv.map(|a| own(a.as_dtype(Dtype::Bfloat16)?)).transpose()?,
            comp_f32,
            dim,
        })
    }

    /// The launch for stream `x` [rows, n, dim] (bf16, 1 to 6 rows) and the incoming mix `cpre` [rows, n].
    pub fn run(&self, x: &Array, cpre: &Array) -> Result<Out, Exception> {
        let rows = x.shape()[0];
        if !(1..=max_rows()).contains(&rows) || x.dtype() != Dtype::Bfloat16 || x.shape()[2] != self.dim {
            return Err(Exception::custom("in_proj takes 1 to 6 bf16 rows of the model's width"));
        }
        let cpre = cpre.as_dtype(Dtype::Float32)?;
        let threads = self.dim / 8;
        let fuse = rows <= 1;
        // past one row the stream is collapsed once by the stage launch instead of once a threadgroup
        let hin = if fuse {
            None
        } else {
            let h = self.stage.apply(
                &[x, &cpre, &self.attn_w, &self.eps],
                &Launch { outputs: &[(&[rows, self.dim], Dtype::Bfloat16)], grid: [rows * threads, 1, 1], threadgroup: [threads, 1, 1], ints: &[("D", self.dim)], dtypes: &[], bools: &[] },
            )?;
            Some(h[0].clone())
        };
        let (nw, nc) = (self.wp.as_ref().map(|a| a.shape()[0]).unwrap_or(0), self.cw.as_ref().map(|a| a.shape()[0]).unwrap_or(0));
        let ct = if self.comp_f32 { Dtype::Float32 } else { Dtype::Bfloat16 };
        let groups = (self.nq + nw + nc) / RT + (self.fn_w.shape()[0]);
        let mix = self.fn_w.shape()[0];
        let h_shape: Vec<i32> = if fuse { vec![rows, self.dim] } else { vec![1] };
        let out = self.main.apply(
            &[x, &cpre, &self.attn_w, &self.eps, hin.as_ref().unwrap_or(x), &self.fn_w, &self.scale, &self.base, &self.wq, &self.wsc, self.wp.as_ref().unwrap_or(x), self.cw.as_ref().unwrap_or(x)],
            &Launch {
                outputs: &[
                    (&h_shape, Dtype::Bfloat16),
                    (&[rows, self.qa], Dtype::Bfloat16),
                    (&[rows, self.nq - self.qa], Dtype::Bfloat16),
                    (&[rows, nw.max(1)], Dtype::Bfloat16),
                    (&[rows, nc.max(1)], ct),
                    (&[rows, mix], Dtype::Float32),
                ],
                grid: [groups * threads, 1, 1],
                threadgroup: [threads, 1, 1],
                ints: &[("R", rows), ("RT", RT), ("NQ", self.nq), ("QA", self.qa), ("NW", nw), ("NC", nc), ("D", self.dim)],
                dtypes: &[("CT", ct)],
                bools: &[("FUSE", fuse)],
            },
        )?;
        Ok(Out {
            h: hin.unwrap_or_else(|| out[0].clone()),
            qa: out[1].clone(),
            kv: out[2].clone(),
            iw: (nw > 0).then(|| out[3].clone()),
            comp: (nc > 0).then(|| out[4].clone()),
            z: out[5].clone(),
        })
    }
}
