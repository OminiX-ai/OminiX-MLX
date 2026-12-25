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
const NAX_HEADER: &str = concat!(include_str!("kernels/fp8_header.metal"), "\n", include_str!("kernels/dec_nax_header.metal"));
const INS: [&str; 13] = ["qa", "qn", "w_q", "s_q", "w_i", "s_i", "kv", "kvn", "periods", "periods_i", "pos", "z", "eps"];
const OUTS: [&str; 6] = ["q", "q_idx", "kv_row", "pre", "post", "comb"];
const PREP_INS: [&str; 8] = ["qa", "qn", "kv", "kvn", "periods", "pos", "z", "eps"];
const PREP_OUTS: [&str; 5] = ["qr", "kv_row", "pre", "post", "comb"];
const NAX_INS: [&str; 8] = ["qr", "w_q", "s_q", "w_i", "s_i", "periods", "periods_i", "pos"];
const NAX_OUTS: [&str; 2] = ["q", "q_idx"];
const SGS: i32 = 8;
/// Threadgroups that walk the units (mlx-serve uses four a GPU core, 320 where it does not know the cores).
const GROUPS: i32 = 320;

/// Single-pass 16-row zero-TG-memory NAX `wq_b` (`wq_b_nax` switch, `DSV41_WQ_B_NAX=0|1|2`, e21 default 2):
/// 0 = tiled scalar `dec_wq_b.metal`, 1 = NAX for R >= 7, 2 = NAX for R >= 4 (+3.16% wall / +4.07% own on 5x73K ABBA).
pub static WQ_B_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn nax_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match WQ_B_NAX.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_WQ_B_NAX").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(2).min(2);
            WQ_B_NAX.store(v, Relaxed);
            v
        }
    }
}

pub fn use_nax(rows: i32) -> bool {
    let min_r = match nax_mode() {
        1 => 7,
        2 => 4,
        _ => i32::MAX,
    };
    rows >= min_r
}

/// Split-K (SK=4, NSG=1, RM=8|16) NAX `wq_b` (`wq_b_sk` switch, `DSV41_WQ_B_SK=0|1|2..16`, default 1, ABBA-verified e23):
/// 0 = off, 1 = on for all NAX rows, N (2..=16) = on for R >= N.
/// Raises TG count from 64 -> 256 (35 non-index) / 96 -> 384 (8 index) across 80 GPU cores and removes 26 per-R PSOs.
pub static WQ_B_SK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

pub fn wq_b_sk_min_rows() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = match WQ_B_SK.load(Relaxed) {
        v @ 0..=16 => v,
        _ => {
            let v = std::env::var("DSV41_WQ_B_SK").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).min(16);
            WQ_B_SK.store(v, Relaxed);
            v
        }
    };
    match v {
        0 => i32::MAX,
        1 => 1,
        n => n as i32,
    }
}

pub fn wq_b_sk() -> bool {
    wq_b_sk_min_rows() <= 16
}

pub struct WqB {
    kernel: MetalKernel,
    prep: MetalKernel,
    nax: MetalKernel,
    nax_sk: MetalKernel,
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
            prep: MetalKernel::new("dsv41_dec_wq_b_prep", &PREP_INS, &PREP_OUTS, include_str!("kernels/dec_wq_b_prep.metal"), include_str!("kernels/fp8_header.metal"))?,
            nax: MetalKernel::new("dsv41_dec_wq_b_nax", &NAX_INS, &NAX_OUTS, include_str!("kernels/dec_wq_b_nax.metal"), NAX_HEADER)?,
            nax_sk: MetalKernel::new("dsv41_dec_wq_b_nax_sk", &NAX_INS, &NAX_OUTS, include_str!("kernels/dec_wq_b_nax_sk.metal"), NAX_HEADER)?,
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

    /// Single-pass 16-row NAX `wq_b`: runs `dec_wq_b_prep` (hc_split + kv_row + qr norm) followed by zero-TG-mem
    /// `dec_wq_b_nax` covering all 1..=16 rows in ONE pass over `w_q` and `w_i`.
    pub fn run_nax(&self, qa: &Array, kv: &Array, z: &Array, pos: &[i32]) -> Result<Out, Exception> {
        let rows = qa.shape()[0];
        let nq = self.heads * self.head_dim;
        let (ni, ih, id) = self.idx.as_ref().map(|i| (i.2 * i.3, i.2, i.3)).unwrap_or((0, 0, 0));
        if !(1..=16).contains(&rows) || pos.len() as i32 != rows || qa.dtype() != Dtype::Bfloat16 || nq % 32 != 0 || ni % 32 != 0 {
            return Err(Exception::custom("wq_b_nax: expects 1..=16 bf16 rows with 32-aligned NQ/NI"));
        }
        let hc = z.shape()[1] / 6;
        let pos_arr = Array::from_slice(pos, &[rows]);
        let prep_out = self.prep.apply(
            &[qa, &self.q_norm, kv, &self.kv_norm, &self.periods, &pos_arr, z, &self.eps],
            &Launch {
                outputs: &[
                    (&[rows, 1280], qa.dtype()),
                    (&[rows, self.head_dim], qa.dtype()),
                    (&[rows, hc], Dtype::Float32),
                    (&[rows, hc], Dtype::Float32),
                    (&[rows, hc, hc], Dtype::Float32),
                ],
                grid: [(1 + 2 * rows) * 128, 1, 1],
                threadgroup: [128, 1, 1],
                ints: &[("R", rows), ("HC", hc), ("ITERS", self.sinkhorn_iters), ("RD", self.rope_dim)],
                dtypes: &[("T", qa.dtype())],
                bools: &[],
            },
        )?;
        let (w_i, s_i) = self.idx.as_ref().map(|i| (&i.0, &i.1)).unwrap_or((&self.w_q, &self.s_q));
        let idx_shape: Vec<i32> = if ni > 0 { vec![rows, ih, id] } else { vec![1] };
        let nax_out = if rows >= wq_b_sk_min_rows() {
            let sk = 4;
            let rm = if rows <= 8 { 8 } else { 16 };
            let tiles = (nq + ni) / 32;
            self.nax_sk.apply(
                &[&prep_out[0], &self.w_q, &self.s_q, w_i, s_i, &self.periods, &self.periods_i, &pos_arr],
                &Launch {
                    outputs: &[(&[rows, self.heads, self.head_dim], qa.dtype()), (&idx_shape, Dtype::Float32)],
                    grid: [tiles * sk * 32, 1, 1],
                    threadgroup: [sk * 32, 1, 1],
                    ints: &[("RM", rm), ("SK", sk), ("NQ", nq), ("NI", ni), ("RD", self.rope_dim)],
                    dtypes: &[("T", qa.dtype())],
                    bools: &[],
                },
            )?
        } else {
            let nsg = 4;
            let total_rows = nq + ni;
            let tiles = (total_rows + nsg * 32 - 1) / (nsg * 32);
            self.nax.apply(
                &[&prep_out[0], &self.w_q, &self.s_q, w_i, s_i, &self.periods, &self.periods_i, &pos_arr],
                &Launch {
                    outputs: &[(&[rows, self.heads, self.head_dim], qa.dtype()), (&idx_shape, Dtype::Float32)],
                    grid: [tiles * nsg * 32, 1, 1],
                    threadgroup: [nsg * 32, 1, 1],
                    ints: &[("R", rows), ("NSG", nsg), ("NQ", nq), ("NI", ni), ("RD", self.rope_dim)],
                    dtypes: &[("T", qa.dtype())],
                    bools: &[],
                },
            )?
        };
        Ok(Out {
            q: nax_out[0].clone(),
            q_idx: (ni > 0).then(|| nax_out[1].clone()),
            kv_row: prep_out[1].clone(),
            pre: prep_out[2].clone(),
            post: prep_out[3].clone(),
            comb: prep_out[4].clone(),
        })
    }

    /// Runs `run_nax` (tiled at 16 rows when `rows > 16`) when `wq_b_nax` is active for `rows`,
    /// else tiles `run` at `in_proj::max_rows()`.
    pub fn run_any(&self, qa: &Array, kv: &Array, z: &Array, pos: &[i32]) -> Result<Out, Exception> {
        use mlx_rs::ops::{concatenate_axis, indexing::IndexOp};
        let rows = qa.shape()[0];
        let nax = use_nax(rows) && qa.dtype() == Dtype::Bfloat16;
        let max_r = if nax { 16 } else { crate::in_proj::max_rows() };
        if rows <= max_r {
            return if nax { self.run_nax(qa, kv, z, pos) } else { self.run(qa, kv, z, pos) };
        }
        let tiles = (rows + max_r - 1) / max_r;
        let mut parts = Vec::with_capacity(tiles as usize);
        let mut lo = 0;
        for t in 0..tiles {
            let n = rows / tiles + i32::from(t < rows % tiles);
            let (qt, kt, zt) = (qa.index((lo..lo + n, ..)), kv.index((lo..lo + n, ..)), z.index((lo..lo + n, ..)));
            let pt = &pos[lo as usize..(lo + n) as usize];
            parts.push(if nax { self.run_nax(&qt, &kt, &zt, pt)? } else { self.run(&qt, &kt, &zt, pt)? });
            lo += n;
        }
        let join = |f: &dyn Fn(&Out) -> Array| concatenate_axis(&parts.iter().map(f).collect::<Vec<_>>(), 0);
        let q_idx = if parts[0].q_idx.is_some() { Some(join(&|p| p.q_idx.clone().unwrap())?) } else { None };
        Ok(Out {
            q: join(&|p| p.q.clone())?,
            q_idx,
            kv_row: join(&|p| p.kv_row.clone())?,
            pre: join(&|p| p.pre.clone())?,
            post: join(&|p| p.post.clone())?,
            comb: join(&|p| p.comb.clone())?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wq_b_nax_matches_scalar() {
        let (heads, head_dim, ih, id, rd) = (4i32, 512i32, 4i32, 128i32, 64i32);
        let (nq, ni, k) = (heads * head_dim, ih * id, 1280i32);
        let mut s = 0x1357_9BDF_2468_ACE0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let make_mxfp8 = |n: i32, next: &mut dyn FnMut() -> u64| -> Packed {
            let mut w = Vec::with_capacity((n * (k / 4)) as usize);
            for _ in 0..(n * (k / 4)) as usize {
                let b = |x: u64| ((x & 0x80) | (((x >> 3) % 14) << 3) | (x & 7)) as u32;
                let r = next();
                w.push(b(r) | (b(r >> 8) << 8) | (b(r >> 16) << 16) | (b(r >> 24) << 24));
            }
            let sc = vec![124u8; (n * (k / 32)) as usize];
            Packed {
                weight: Array::from_slice(&w, &[n, k / 4]),
                scales: Array::from_slice(&sc, &[n, k / 32]),
                group_size: 32,
                bits: 8,
                mode: "mxfp8".into(),
            }
        };
        let wq_p = make_mxfp8(nq, &mut next);
        let wi_p = make_mxfp8(ni, &mut next);
        let qn = Array::from_slice(&vec![1.0f32; k as usize], &[k]).as_dtype(Dtype::Bfloat16).unwrap();
        let kvn = Array::from_slice(&vec![1.0f32; head_dim as usize], &[head_dim]).as_dtype(Dtype::Bfloat16).unwrap();
        let rope = Rope::new(rd, 10000.0);
        let wqb = WqB::new(&wq_p, &qn, &kvn, &rope, heads, head_dim, Some((&wi_p, ih, id, &rope)), 1e-6, 1e-6, 20).unwrap();

        let prev = WQ_B_NAX.swap(0, std::sync::atomic::Ordering::Relaxed);
        for rows in [4i32, 6, 9, 15, 16] {
            let qav: Vec<f32> = (0..(rows * k) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let kvv: Vec<f32> = (0..(rows * head_dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let zv: Vec<f32> = (0..(rows * 24) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let qa = Array::from_slice(&qav, &[rows, k]).as_dtype(Dtype::Bfloat16).unwrap();
            let kv = Array::from_slice(&kvv, &[rows, head_dim]).as_dtype(Dtype::Bfloat16).unwrap();
            let z = Array::from_slice(&zv, &[rows, 24]);
            let pos: Vec<i32> = (0..rows).map(|i| 100 + i * 13).collect();

            WQ_B_NAX.store(0, std::sync::atomic::Ordering::Relaxed);
            let r_ref = wqb.run_any(&qa, &kv, &z, &pos).unwrap();
            WQ_B_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            let r_nax = wqb.run_nax(&qa, &kv, &z, &pos).unwrap();
            WQ_B_SK.store(1, std::sync::atomic::Ordering::Relaxed);
            let r_sk = wqb.run_nax(&qa, &kv, &z, &pos).unwrap();
            WQ_B_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            let chk = |name: &str, a: &Array, b: &Array, tol: f32| {
                let af = a.as_dtype(Dtype::Float32).unwrap();
                let bf = b.as_dtype(Dtype::Float32).unwrap();
                af.eval().unwrap();
                bf.eval().unwrap();
                let (as_, bs_) = (af.as_slice::<f32>(), bf.as_slice::<f32>());
                let err = as_.iter().zip(bs_).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                let mag = as_.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
                assert!(err / mag < tol, "wq_b_nax rows={rows} {name}: rel err {:.3e} (max {err:.3e})", err / mag);
            };
            chk("q", &r_ref.q, &r_nax.q, 2e-2);
            chk("q_sk", &r_nax.q, &r_sk.q, 2e-2);
            chk("kv_row", &r_ref.kv_row, &r_nax.kv_row, 1e-6);
            chk("pre", &r_ref.pre, &r_nax.pre, 1e-6);
            chk("post", &r_ref.post, &r_nax.post, 1e-6);
            chk("comb", &r_ref.comb, &r_nax.comb, 1e-6);
            // q_idx is FP4-quantized so check exact agreement rate > 99% (bf16 rounding near FP4 midpoint can flip 1 bin)
            let qi_a = r_ref.q_idx.unwrap();
            let qi_b = r_nax.q_idx.unwrap();
            let qi_sk = r_sk.q_idx.unwrap();
            mlx_rs::transforms::eval([&qi_a, &qi_b, &qi_sk]).unwrap();
            let (as_, bs_, sks_) = (qi_a.as_slice::<f32>(), qi_b.as_slice::<f32>(), qi_sk.as_slice::<f32>());
            let exact = as_.iter().zip(bs_).filter(|(x, y)| (*x - *y).abs() < 1e-5).count();
            assert!(exact * 100 >= as_.len() * 99, "wq_b_nax rows={rows} q_idx exact {exact}/{}", as_.len());
            let exact_sk = bs_.iter().zip(sks_).filter(|(x, y)| (*x - *y).abs() < 1e-5).count();
            assert!(exact_sk * 100 >= bs_.len() * 99, "wq_b_sk rows={rows} q_idx exact {exact_sk}/{}", bs_.len());
        }
        WQ_B_NAX.store(prev, std::sync::atomic::Ordering::Relaxed);
    }
}
