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
const NAX_HEADER: &str = concat!(include_str!("kernels/dec_in_proj_header.metal"), "\n", include_str!("kernels/dec_nax_header.metal"));
const INS: [&str; 12] = ["x", "cpre", "attn_w", "eps", "hin", "fn_w", "scale", "base", "wq", "wsc", "wp", "cw"];
const OUTS: [&str; 6] = ["h", "qa", "kv", "iw", "comp", "z"];
const NAX_INS: [&str; 11] = ["x", "hin", "inv_rms_x", "fn_w", "scale", "base", "eps", "wq", "wsc", "wp", "cw"];
const NAX_OUTS: [&str; 5] = ["qa", "kv", "iw", "comp", "z"];
/// Output rows a threadgroup, and the most rows a launch takes (the kernels stage rows in threadgroup memory).
const RT: i32 = 4;

/// Single-pass 16-row Split-K NAX `in_proj` (`in_proj_nax` switch, `DSV41_IN_PROJ_NAX=0|1|2|3`, default 3, ABBA-verified e23):
/// 0 = tiled scalar `dec_in_proj.metal`, 1 = NAX for R >= 7, 2 = NAX for R >= 4 everywhere,
/// 3 = NAX for R >= 4 in group/draft batches and R >= 7 in lone 1-stream sparse decode.
pub static IN_PROJ_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(4);

thread_local! {
    static GROUP_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn set_group_scope(on: bool) {
    GROUP_SCOPE.with(|c| c.set(on));
}

pub fn nax_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match IN_PROJ_NAX.load(Relaxed) {
        v @ 0..=3 => v,
        _ => {
            let v = std::env::var("DSV41_IN_PROJ_NAX").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(3).min(3);
            IN_PROJ_NAX.store(v, Relaxed);
            v
        }
    }
}

pub fn use_nax(rows: i32) -> bool {
    let min_r = match nax_mode() {
        1 => 7,
        2 => 4,
        3 => if GROUP_SCOPE.with(|c| c.get()) { 4 } else { 7 },
        _ => i32::MAX,
    };
    rows >= min_r
}

/// The most rows a launch takes: the server's decode `max_rows` (6), or `DSV41_DEC_TILE_ROWS` (a lab switch, 1-12: the
/// `wq_b` launch stages about 2.5 KB of threadgroup memory a row, so 12 is the most that fits 32 KB). `block.rs` tiles
/// the `in_proj` and `wq_b` launches of a step with it.
pub fn max_rows() -> i32 {
    static R: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("DSV41_DEC_TILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, 12))
}

pub struct InProj {
    main: MetalKernel,
    nax: MetalKernel,
    stage: MetalKernel,
    stage_rms: MetalKernel,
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
            nax: MetalKernel::new("dsv41_dec_in_proj_nax", &NAX_INS, &NAX_OUTS, include_str!("kernels/dec_in_proj_nax.metal"), NAX_HEADER)?,
            stage: MetalKernel::new("dsv41_dec_in_proj_stage", &["x", "cpre", "w", "eps"], &["h"], include_str!("kernels/dec_in_proj_stage.metal"), HEADER)?,
            stage_rms: MetalKernel::new("dsv41_dec_in_proj_stage_rms", &["x", "cpre", "w", "eps"], &["h", "inv_rms_x"], include_str!("kernels/dec_in_proj_stage_rms.metal"), HEADER)?,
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

    /// Single-pass 16-row zero-TG-mem NAX `in_proj`: runs `stage` once for `h` [R, D], then 1 launch over all
    /// `wq_a + wkv` (MXFP8 NAX), `wp`/`cw` (bf16 NAX), and `fn_w` (1 pass over `fn_w` for all R rows).
    pub fn run_nax(&self, x: &Array, cpre: &Array) -> Result<Out, Exception> {
        let rows = x.shape()[0];
        let (nw, nc) = (self.wp.as_ref().map(|a| a.shape()[0]).unwrap_or(0), self.cw.as_ref().map(|a| a.shape()[0]).unwrap_or(0));
        if !(1..=16).contains(&rows) || x.dtype() != Dtype::Bfloat16 || x.shape()[2] != self.dim || self.dim % 64 != 0 || self.qa % 32 != 0 || self.nq % 32 != 0 || nw % 32 != 0 || nc % 32 != 0 {
            return Err(Exception::custom("in_proj_nax: expects 1..=16 bf16 rows with 32/64-aligned dims"));
        }
        let x = x.contiguous()?;
        let cpre = cpre.as_dtype(Dtype::Float32)?;
        let threads = self.dim / 8;
        let st = self.stage_rms.apply(
            &[&x, &cpre, &self.attn_w, &self.eps],
            &Launch {
                outputs: &[(&[rows, self.dim], Dtype::Bfloat16), (&[rows], Dtype::Float32)],
                grid: [rows * threads, 1, 1],
                threadgroup: [threads, 1, 1],
                ints: &[("D", self.dim)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let hin = st[0].clone();
        let inv_rms_x = st[1].clone();
        let ct = if self.comp_f32 { Dtype::Float32 } else { Dtype::Bfloat16 };
        let mix = self.fn_w.shape()[0];
        let total_tgs = (self.nq + nw + nc) / 32 + mix;
        let nch = self.dim / 64;
        let sk = if nch % 8 == 0 { 8 } else if nch % 4 == 0 { 4 } else if nch % 2 == 0 { 2 } else { 1 };
        let rm = if rows <= 8 { 8 } else { 16 };
        let out = self.nax.apply(
            &[&x, &hin, &inv_rms_x, &self.fn_w, &self.scale, &self.base, &self.eps, &self.wq, &self.wsc, self.wp.as_ref().unwrap_or(&hin), self.cw.as_ref().unwrap_or(&hin)],
            &Launch {
                outputs: &[
                    (&[rows, self.qa], Dtype::Bfloat16),
                    (&[rows, self.nq - self.qa], Dtype::Bfloat16),
                    (&[rows, nw.max(1)], Dtype::Bfloat16),
                    (&[rows, nc.max(1)], ct),
                    (&[rows, mix], Dtype::Float32),
                ],
                grid: [total_tgs * sk * 32, 1, 1],
                threadgroup: [sk * 32, 1, 1],
                ints: &[("RM", rm), ("D", self.dim), ("QA", self.qa), ("NQ", self.nq), ("NW", nw), ("NC", nc), ("SK", sk)],
                dtypes: &[("CT", ct)],
                bools: &[],
            },
        )?;
        Ok(Out {
            h: hin,
            qa: out[0].clone(),
            kv: out[1].clone(),
            iw: (nw > 0).then(|| out[2].clone()),
            comp: (nc > 0).then(|| out[3].clone()),
            z: out[4].clone(),
        })
    }

    /// Runs `run_nax` (tiled at 16 rows when `rows > 16`) when `in_proj_nax` is active for `rows`,
    /// else tiles `run` at `max_rows()`.
    pub fn run_any(&self, x: &Array, cpre: &Array) -> Result<Out, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let rows = x.shape()[0];
        let nax = use_nax(rows) && x.dtype() == Dtype::Bfloat16;
        let max_r = if nax { 16 } else { max_rows() };
        if rows <= max_r {
            return if nax { self.run_nax(x, cpre) } else { self.run(x, cpre) };
        }
        let tiles = (rows + max_r - 1) / max_r;
        let mut parts = Vec::with_capacity(tiles as usize);
        let mut lo = 0;
        for t in 0..tiles {
            let n = rows / tiles + i32::from(t < rows % tiles);
            let (xt, ct) = (x.index((lo..lo + n, .., ..)), cpre.index((lo..lo + n, ..)));
            parts.push(if nax { self.run_nax(&xt, &ct)? } else { self.run(&xt, &ct)? });
            lo += n;
        }
        let join = |f: &dyn Fn(&Out) -> Array| concatenate_axis(&parts.iter().map(f).collect::<Vec<_>>(), 0);
        Ok(Out {
            h: join(&|p| p.h.clone())?,
            qa: join(&|p| p.qa.clone())?,
            kv: join(&|p| p.kv.clone())?,
            iw: parts[0].iw.as_ref().map(|_| join(&|p| p.iw.clone().unwrap())).transpose()?,
            comp: parts[0].comp.as_ref().map(|_| join(&|p| p.comp.clone().unwrap())).transpose()?,
            z: join(&|p| p.z.clone())?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_proj_nax_matches_scalar() {
        let (dim, qa, nk, nw, nc, hc_n) = (512i32, 128i32, 64i32, 32i32, 64i32, 4i32);
        let mut s = 0x2468_ACE0_1357_9BDFu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let make_mxfp8 = |n: i32, next: &mut dyn FnMut() -> u64| -> Packed {
            let mut w = Vec::with_capacity((n * (dim / 4)) as usize);
            for _ in 0..(n * (dim / 4)) as usize {
                let b = |x: u64| ((x & 0x80) | (((x >> 3) % 14) << 3) | (x & 7)) as u32;
                let r = next();
                w.push(b(r) | (b(r >> 8) << 8) | (b(r >> 16) << 16) | (b(r >> 24) << 24));
            }
            Packed {
                weight: Array::from_slice(&w, &[n, dim / 4]),
                scales: Array::from_slice(&vec![124u8; (n * (dim / 32)) as usize], &[n, dim / 32]),
                group_size: 32,
                bits: 8,
                mode: "mxfp8".into(),
            }
        };
        let wq_a = make_mxfp8(qa, &mut next);
        let wkv = make_mxfp8(nk, &mut next);
        let mix = (2 + hc_n) * hc_n;
        let fn_v: Vec<f32> = (0..(hc_n * dim * mix) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let hc = HyperConnection {
            fn_t: Array::from_slice(&fn_v, &[hc_n * dim, mix]),
            scale: Array::from_slice(&[0.5f32, 0.5, 0.5], &[3]),
            base: Array::from_slice(&vec![0.1f32; mix as usize], &[mix]),
            n: hc_n,
            norm_eps: 1e-6,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        };
        let attn_w = Array::from_slice(&vec![1.0f32; dim as usize], &[dim]).as_dtype(Dtype::Bfloat16).unwrap();
        let wpv: Vec<f32> = (0..(nw * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let cwv: Vec<f32> = (0..(nc * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let wp = Array::from_slice(&wpv, &[nw, dim]).as_dtype(Dtype::Bfloat16).unwrap();
        let cw = Array::from_slice(&cwv, &[nc, dim]).as_dtype(Dtype::Bfloat16).unwrap();
        let ip = InProj::new(&wq_a, &wkv, &hc, &attn_w, 1e-6, Some(&wp), Some(&cw), true).unwrap();

        let prev = IN_PROJ_NAX.swap(0, std::sync::atomic::Ordering::Relaxed);
        for rows in [4i32, 6, 9, 15, 16] {
            let xv: Vec<f32> = (0..(rows * hc_n * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let cv: Vec<f32> = (0..(rows * hc_n) as usize).map(|_| 0.25f32).collect();
            let x = Array::from_slice(&xv, &[rows, hc_n, dim]).as_dtype(Dtype::Bfloat16).unwrap();
            let cpre = Array::from_slice(&cv, &[rows, hc_n]);
            IN_PROJ_NAX.store(0, std::sync::atomic::Ordering::Relaxed);
            let r_ref = ip.run_any(&x, &cpre).unwrap();
            let r_nax = ip.run_nax(&x, &cpre).unwrap();
            let chk = |name: &str, a: &Array, b: &Array, tol: f32| {
                let af = a.as_dtype(Dtype::Float32).unwrap();
                let bf = b.as_dtype(Dtype::Float32).unwrap();
                af.eval().unwrap();
                bf.eval().unwrap();
                let (as_, bs_) = (af.as_slice::<f32>(), bf.as_slice::<f32>());
                let err = as_.iter().zip(bs_).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
                let mag = as_.iter().map(|u| u.abs()).fold(1.0f32, f32::max);
                assert!(err / mag < tol, "in_proj_nax rows={rows} {name}: rel err {:.3e} (max {err:.3e})", err / mag);
            };
            chk("h", &r_ref.h, &r_nax.h, 1e-6);
            chk("qa", &r_ref.qa, &r_nax.qa, 1e-2);
            chk("kv", &r_ref.kv, &r_nax.kv, 1e-2);
            chk("iw", &r_ref.iw.unwrap(), &r_nax.iw.unwrap(), 1e-2);
            chk("comp", &r_ref.comp.unwrap(), &r_nax.comp.unwrap(), 1e-4);
            chk("z", &r_ref.z, &r_nax.z, 1e-4);
        }
        IN_PROJ_NAX.store(prev, std::sync::atomic::Ordering::Relaxed);
    }
}
