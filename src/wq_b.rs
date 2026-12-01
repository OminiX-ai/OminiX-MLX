//! The query side of a layer's attention on mlx-serve's fused `wq_b` launch (`dec_wq_b.metal`; MIT, see
//! `src/kernels/`): the query latent's RMSNorm and its expansion to the heads with the rope tail, the indexer's query
//! where the layer has one, the key/value row (norm, rope, FP8 round trip) and the hyper-connection split of the
//! stage's mix logits. One launch for 1 to 6 rows, each at its own position.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::{
    attn::Rope,
    fastk::{Launch, MetalKernel},
    moe::Packed,
};

const HEADER: &str = concat!(include_str!("kernels/fp8_header.metal"), "\n", include_str!("kernels/dec_wq_b_header.metal"));
const INS: [&str; 13] = ["qa", "qn", "w_q", "s_q", "w_i", "s_i", "kv", "kvn", "periods", "periods_i", "pos", "z", "eps"];
const OUTS: [&str; 6] = ["q", "q_idx", "kv_row", "pre", "post", "comb"];
const SGS: i32 = 8;
/// Threadgroups that walk the units (mlx-serve uses four a GPU core, 320 where it does not know the cores).
const GROUPS: i32 = 320;

pub struct WqB {
    kernel: MetalKernel,
    q_norm: Array,
    kv_norm: Array,
    w_q: Array,
    s_q: Array,
    /// The indexer's query expansion (words, scales, heads, head width), where the layer has one.
    idx: Option<(Array, Array, i32, i32)>,
    periods: Array,
    periods_i: Array,
    eps: Array,
    heads: i32,
    head_dim: i32,
    sinkhorn_iters: i32,
    rope_dim: i32,
}

pub struct Out {
    /// [rows, heads, head_dim], roped.
    pub q: Array,
    /// [rows, index heads, index head width] float32.
    pub q_idx: Option<Array>,
    /// [rows, head_dim]: the row the window keeps.
    pub kv_row: Array,
    pub pre: Array,
    pub post: Array,
    pub comb: Array,
}

impl WqB {
    #[allow(clippy::too_many_arguments)]
    pub fn new(wq_b: &Packed, q_norm: &Array, kv_norm: &Array, rope: &Rope, heads: i32, head_dim: i32, idx: Option<(&Packed, i32, i32, &Rope)>, norm_eps: f32, hc_eps: f32, sinkhorn_iters: i32) -> Result<Self, Exception> {
        if wq_b.mode != "mxfp8" || wq_b.weight.shape()[0] != heads * head_dim {
            return Err(Exception::custom("wq_b: an MXFP8 weight of heads x head_dim rows"));
        }
        Ok(Self {
            kernel: MetalKernel::new("dsv41_dec_wq_b", &INS, &OUTS, include_str!("kernels/dec_wq_b.metal"), HEADER)?,
            q_norm: q_norm.clone(),
            kv_norm: kv_norm.clone(),
            w_q: wq_b.weight.clone(),
            s_q: wq_b.scales.clone(),
            idx: idx.map(|(p, h, d, _)| (p.weight.clone(), p.scales.clone(), h, d)),
            periods: rope.periods(),
            periods_i: idx.map(|(_, _, _, r)| r.periods()).unwrap_or_else(|| rope.periods()),
            eps: Array::from_slice(&[norm_eps, hc_eps], &[2]),
            heads,
            head_dim,
            sinkhorn_iters,
            rope_dim: rope.dim,
        })
    }

    /// `qa` [rows, 1280] and `kv` [rows, 512] (the `in_proj` launch's), `z` [rows, 24] float32, `pos` the rows' positions.
    pub fn run(&self, qa: &Array, kv: &Array, z: &Array, pos: &[i32]) -> Result<Out, Exception> {
        let rows = qa.shape()[0];
        if !(1..=crate::in_proj::max_rows()).contains(&rows) || pos.len() as i32 != rows {
            return Err(Exception::custom("wq_b takes 1 to 6 rows, each with its position"));
        }
        let (ni, ih, id) = self.idx.as_ref().map(|i| (i.2 * i.3, i.2, i.3)).unwrap_or((0, 0, 0));
        let (w_i, s_i) = self.idx.as_ref().map(|i| (&i.0, &i.1)).unwrap_or((&self.w_q, &self.s_q));
        let hc = z.shape()[1] / 6; // (2 + hc) hc = 24 for hc = 4
        let idx_shape: Vec<i32> = if ni > 0 { vec![rows, ih, id] } else { vec![1] };
        let o = self.kernel.apply(
            &[qa, &self.q_norm, &self.w_q, &self.s_q, w_i, s_i, kv, &self.kv_norm, &self.periods, &self.periods_i, &Array::from_slice(pos, &[rows]), z, &self.eps],
            &Launch {
                outputs: &[
                    (&[rows, self.heads, self.head_dim], qa.dtype()),
                    (&idx_shape, Dtype::Float32),
                    (&[rows, self.head_dim], qa.dtype()),
                    (&[rows, hc], Dtype::Float32),
                    (&[rows, hc], Dtype::Float32),
                    (&[rows, hc, hc], Dtype::Float32),
                ],
                grid: [GROUPS * SGS * 32, 1, 1],
                threadgroup: [SGS * 32, 1, 1],
                ints: &[("R", rows), ("SGS", SGS), ("G", GROUPS), ("NQ", self.heads * self.head_dim), ("NI", ni), ("HC", hc), ("ITERS", self.sinkhorn_iters), ("RD", self.rope_dim)],
                dtypes: &[("T", qa.dtype())],
                bools: &[],
            },
        )?;
        Ok(Out { q: o[0].clone(), q_idx: (ni > 0).then(|| o[1].clone()), kv_row: o[2].clone(), pre: o[3].clone(), post: o[4].clone(), comb: o[5].clone() })
    }
}
