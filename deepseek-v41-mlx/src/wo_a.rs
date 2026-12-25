//! The attention's output as mlx-serve's fused `wo_a` launch makes it (`dec_wo_a.metal`, the server's k6; MIT, see
//! `src/kernels/`): the split partials of the weighted sum merged (the sink in the denominator), each head's rotated
//! tail turned back, and the grouped low-rank projection `wo_a` on its exact MXFP8 copy, in ONE dispatch where the op
//! chain takes four or five (merge, inverse rope, FP8 rounding, grouped product, cast). A threadgroup owns a tile of one
//! output group's rows and one of the group's heads; the last of a tile's heads to arrive adds the heads' partial sums
//! in head order (an arrival counter the launcher holds, which counts modulo the heads of a group, so the same zeroed
//! array serves every dispatch that runs after the one before it). MLX's encoder runs independent dispatches at once
//! (a batch's tiles, a multi-row call's tiles), so the launcher keeps a pool of counters and gives each launch the next:
//! two launches that share a counter are 16 apart, and a layer's launches all wait for the layer before. The server's flavour: the merged heads go into the sums unrounded (f32; bf16 on the
//! matrix units' path), where the publisher reference rounds them to FP8 first.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::{
    attn_fused::Partials,
    fastk::{Launch, MetalKernel},
};

const HEADER: &str = concat!(
    include_str!("kernels/mxfp8_qmv_header.metal"),
    "\n",
    include_str!("kernels/dec_wo_a_header.metal"),
    "\n",
    include_str!("kernels/dec_nax_header.metal")
);
const INS: [&str; 9] = ["pacc", "pm", "pl", "sink", "meta", "periods", "w", "scales", "counter"];
const OUTS: [&str; 2] = ["out", "parts"];
/// Words of the arrival counter (a word per tile of every group).
const COUNTER_WORDS: i32 = 1024;
/// The most rows a launch takes: the server's decode `max_rows` (6), or 16 when `wo_a_nax16=1` and single-bf16 NAX
/// is active (`DSV41_WO_A_NAX16=1` / runtime switch `wo_a_nax16`), or `DSV41_WO_A_TILE_ROWS` (1-8).
pub static NAX16: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn nax16() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match NAX16.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_WO_A_NAX16").map(|v| v != "0").unwrap_or(false);
            NAX16.store(on as u8, Relaxed);
            on
        }
    }
}

pub fn max_rows() -> i32 {
    static R: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let base = *R.get_or_init(|| std::env::var("DSV41_WO_A_TILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, 8));
    if nax16() && NAX_MODE.load(std::sync::atomic::Ordering::Relaxed) == 1 && std::env::var("DSV41_WO_A_NAX").map(|v| v != "0").unwrap_or(true) {
        16
    } else {
        base
    }
}

/// The matrix units' path at run time (the server's `wo_a_nax` switch: 0 = f32 vector units, 1 = single-bf16 NAX,
/// 2 = hi/lo bf16 split NAX matching f32 precision at NAX speed; `DSV41_WO_A_NAX=0` turns NAX off for good).
pub static NAX_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

pub struct WoA {
    kernel: MetalKernel,
    /// The same launch reading each row's own position (`dec_wo_a_rows.metal`): a batch of sessions' rows.
    rows_kernel: MetalKernel,
    counters: Vec<Array>,
    next: std::sync::atomic::AtomicUsize,
    /// The matrix units (M5 and newer) from four rows on, as the server takes them; `DSV41_WO_A_NAX=0` keeps the
    /// vector units at every width.
    nax: bool,
}

impl WoA {
    pub fn new() -> Result<Self, Exception> {
        let counters: Vec<Array> = (0..16).map(|_| Array::from_slice(&[0u32; COUNTER_WORDS as usize], &[COUNTER_WORDS])).collect();
        for c in &counters {
            c.eval()?;
        }
        if let Ok(v) = std::env::var("DSV41_WO_A_NAX") {
            if let Ok(m) = v.parse::<u8>() {
                NAX_MODE.store(m.min(2), std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(Self {
            kernel: MetalKernel::new("dsv41_dec_wo_a", &INS, &OUTS, include_str!("kernels/dec_wo_a.metal"), HEADER)?,
            rows_kernel: MetalKernel::new("dsv41_dec_wo_a_rows", &INS, &OUTS, include_str!("kernels/dec_wo_a_rows.metal"), HEADER)?,
            counters,
            next: std::sync::atomic::AtomicUsize::new(0),
            nax: std::env::var("DSV41_WO_A_NAX").map(|v| v != "0").unwrap_or(true),
        })
    }

    /// `oa` [rows, groups * o_lora] in `out` from the partials `p` ([rows, heads, splits, 512] f32 and two
    /// [rows, heads, splits]) of rows at positions `pos0`, `pos0 + 1`, ...; `sink` [heads] f32; `inv` the inverse
    /// rotary periods ([rd / 2], the negated periods); `w` / `scales` wo_a's MXFP8 words [groups, o_lora, k / 4] and
    /// scales [groups, o_lora, k / 32], k = 512 x the heads of a group. None where the launch does not serve the shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, p: &Partials, sink: &Array, pos0: i32, inv: &Array, rd: i32, w: &Array, scales: &Array, out: Dtype) -> Result<Option<Array>, Exception> {
        self.run_at(p, sink, &[pos0], false, inv, rd, w, scales, out)
    }

    /// `run` with each row's own position (`pos`, a row each), for a batch of sessions' rows.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rows(&self, p: &Partials, sink: &Array, pos: &[i32], inv: &Array, rd: i32, w: &Array, scales: &Array, out: Dtype) -> Result<Option<Array>, Exception> {
        if pos.len() as i32 != p.acc.shape()[0] {
            return Ok(None);
        }
        self.run_at(p, sink, pos, true, inv, rd, w, scales, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_at(&self, p: &Partials, sink: &Array, pos: &[i32], per_row: bool, inv: &Array, rd: i32, w: &Array, scales: &Array, out: Dtype) -> Result<Option<Array>, Exception> {
        let ps = p.acc.shape().to_vec();
        let ws = w.shape().to_vec();
        if ps.len() != 4 || ws.len() != 3 {
            return Ok(None);
        }
        let (rows, heads, splits, d) = (ps[0], ps[1], ps[2], ps[3]);
        let (groups, ol) = (ws[0], ws[1]);
        if !(1..=max_rows()).contains(&rows) || !(1..=8).contains(&splits) || d != 512 || groups < 1 || heads % groups != 0 {
            return Ok(None);
        }
        let hpg = heads / groups;
        let nax = if self.nax && rows >= 4 { NAX_MODE.load(std::sync::atomic::Ordering::Relaxed).min(2) } else { 0 };
        let (nsg, nr) = if nax > 0 { (4, 32) } else { (8, 8) };
        let nt = nsg * nr;
        if ol < nt || ol % nt != 0 || groups * (ol / nt) > COUNTER_WORDS || ws[2] * 4 != hpg * d || sink.size() as i32 != heads || inv.size() as i32 != rd / 2 {
            return Ok(None);
        }
        let tg = nsg * 32;
        let ow = groups * ol;
        let meta = Array::from_slice(pos, &[pos.len() as i32]);
        let res = (if per_row { &self.rows_kernel } else { &self.kernel }).apply(
            &[&p.acc, &p.m, &p.l, sink, &meta, inv, w, scales, &self.counters[self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.counters.len()]],
            &Launch {
                outputs: &[(&[rows, ow], out), (&[hpg, rows, ow], Dtype::Float32)],
                grid: [ol / nt * tg, heads, 1],
                threadgroup: [tg, 1, 1],
                ints: &[("R", rows), ("S", splits), ("H", heads), ("D", d), ("RD", rd), ("HPG", hpg), ("OL", ol), ("OW", ow), ("NSG", nsg), ("NR", nr), ("NAX", nax as i32)],
                dtypes: &[("OT", out)],
                bools: &[],
            },
        )?;
        Ok(Some(res[0].clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn wo_a_hilo_nax_matches_f32_vector() {
        let _g = TEST_LOCK.lock().unwrap();
        let wo = WoA::new().expect("wo_a");
        let (rows, heads, splits, d, groups, ol, rd) = (6i32, 4i32, 2i32, 512i32, 1i32, 128i32, 64i32);
        let hpg = heads / groups;
        let kw = (hpg * d / 4) as usize;
        let kg = (hpg * d / 32) as usize;
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut acc_v = Vec::with_capacity((rows * heads * splits * d) as usize);
        for _ in 0..rows * heads * splits * d {
            acc_v.push(((next() % 20001) as f32 / 10000.0) - 1.0);
        }
        let p = Partials {
            acc: Array::from_slice(&acc_v, &[rows, heads, splits, d]),
            m: Array::from_slice(&vec![0.1f32; (rows * heads * splits) as usize], &[rows, heads, splits]),
            l: Array::from_slice(&vec![1.0f32; (rows * heads * splits) as usize], &[rows, heads, splits]),
            splits,
        };
        let sink = Array::from_slice(&vec![-10.0f32; heads as usize], &[heads]);
        let inv = Array::from_slice(&(0..rd / 2).map(|k| 10000.0f32.powf((2 * k) as f32 / rd as f32)).collect::<Vec<_>>(), &[rd / 2]);
        let mut w_v = Vec::with_capacity((groups * ol) as usize * kw);
        for _ in 0..(groups * ol) as usize * kw {
            // Valid non-NaN e4m3 bytes (exponent < 15)
            let b = |x: u64| ((x & 0x80) | (((x >> 3) % 14) << 3) | (x & 7)) as u32;
            let r = next();
            w_v.push(b(r) | (b(r >> 8) << 8) | (b(r >> 16) << 16) | (b(r >> 24) << 24));
        }
        let w = Array::from_slice(&w_v, &[groups, ol, kw as i32]);
        let scales = Array::from_slice(&vec![125u8; (groups * ol) as usize * kg], &[groups, ol, kg as i32]);
        let pos = [10, 21, 32, 43, 54, 65];

        let run_mode = |rows_path: bool, mode: u8| {
            NAX_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
            let out = if rows_path {
                wo.run_rows(&p, &sink, &pos, &inv, rd, &w, &scales, Dtype::Float32).unwrap().unwrap()
            } else {
                wo.run(&p, &sink, 10, &inv, rd, &w, &scales, Dtype::Float32).unwrap().unwrap()
            };
            out.eval().unwrap();
            out.as_slice::<f32>().to_vec()
        };
        let max_err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        for rows_path in [false, true] {
            let ref_f32 = run_mode(rows_path, 0);
            let nax_bf16 = run_mode(rows_path, 1);
            let nax_hilo = run_mode(rows_path, 2);
            let max_mag = ref_f32.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let err1 = max_err(&ref_f32, &nax_bf16) / max_mag;
            let err2 = max_err(&ref_f32, &nax_hilo) / max_mag;
            eprintln!("wo_a (rows={rows_path}) rel err vs f32 vector: single-bf16={err1:.3e}, hi/lo={err2:.3e} ({:.0}x better)", err1 / err2.max(1e-12));
            assert!(err2 < err1 * 0.01 && err2 < 1e-4, "hi/lo NAX rel err {err2:.3e} should beat single-bf16 {err1:.3e}");
        }
        NAX_MODE.store(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn wo_a_nax16_matches_tiled_nax() {
        let _g = TEST_LOCK.lock().unwrap();
        use mlx_rs::ops::indexing::IndexOp;
        let wo = WoA::new().expect("wo_a");
        let (heads, splits, d, groups, ol, rd) = (4i32, 2i32, 512i32, 1i32, 128i32, 64i32);
        let hpg = heads / groups;
        let kw = (hpg * d / 4) as usize;
        let kg = (hpg * d / 32) as usize;
        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let sink = Array::from_slice(&vec![-10.0f32; heads as usize], &[heads]);
        let inv = Array::from_slice(&(0..rd / 2).map(|k| 10000.0f32.powf((2 * k) as f32 / rd as f32)).collect::<Vec<_>>(), &[rd / 2]);
        let mut w_v = Vec::with_capacity((groups * ol) as usize * kw);
        for _ in 0..(groups * ol) as usize * kw {
            let b = |x: u64| ((x & 0x80) | (((x >> 3) % 14) << 3) | (x & 7)) as u32;
            let r = next();
            w_v.push(b(r) | (b(r >> 8) << 8) | (b(r >> 16) << 16) | (b(r >> 24) << 24));
        }
        let w = Array::from_slice(&w_v, &[groups, ol, kw as i32]);
        let scales = Array::from_slice(&vec![125u8; (groups * ol) as usize * kg], &[groups, ol, kg as i32]);

        for rows in [9i32, 12, 15, 16] {
            let mut acc_v = Vec::with_capacity((rows * heads * splits * d) as usize);
            for _ in 0..rows * heads * splits * d {
                acc_v.push(((next() % 20001) as f32 / 10000.0) - 1.0);
            }
            let p = Partials {
                acc: Array::from_slice(&acc_v, &[rows, heads, splits, d]),
                m: Array::from_slice(&vec![0.1f32; (rows * heads * splits) as usize], &[rows, heads, splits]),
                l: Array::from_slice(&vec![1.0f32; (rows * heads * splits) as usize], &[rows, heads, splits]),
                splits,
            };
            let pos: Vec<i32> = (0..rows).map(|i| 10 + i * 7).collect();
            // Reference: balanced <=6-row tiled NAX=1 (matching `attend_rows_multi`, every tile >= 4 so NAX=1)
            NAX_MODE.store(1, std::sync::atomic::Ordering::Relaxed);
            NAX16.store(0, std::sync::atomic::Ordering::Relaxed);
            let mut ref_vals = Vec::with_capacity((rows * groups * ol) as usize);
            let tiles = (rows + 5) / 6;
            let mut lo = 0;
            for t in 0..tiles {
                let n = rows / tiles + i32::from(t < rows % tiles);
                let pt = Partials {
                    acc: p.acc.index((lo..lo + n, .., .., ..)),
                    m: p.m.index((lo..lo + n, .., ..)),
                    l: p.l.index((lo..lo + n, .., ..)),
                    splits,
                };
                let o = wo.run_rows(&pt, &sink, &pos[lo as usize..(lo + n) as usize], &inv, rd, &w, &scales, Dtype::Float32).unwrap().unwrap();
                o.eval().unwrap();
                ref_vals.extend_from_slice(o.as_slice::<f32>());
                lo += n;
            }
            // Single-pass 16-row NAX
            NAX16.store(1, std::sync::atomic::Ordering::Relaxed);
            let got = wo.run_rows(&p, &sink, &pos, &inv, rd, &w, &scales, Dtype::Float32).unwrap().unwrap();
            got.eval().unwrap();
            let got_v = got.as_slice::<f32>();
            let max_err = ref_vals.iter().zip(got_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_mag = ref_vals.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            eprintln!("wo_a_nax16 rows={rows}: max_err={max_err:.3e}, rel_err={:.3e}", max_err / max_mag);
            assert!(max_err / max_mag < 1e-6, "wo_a_nax16 rows={rows}: rel err {:.3e} (max {max_err:.3e})", max_err / max_mag);
            // Also test contiguous pos path (`dec_wo_a.metal`)
            let got_c = wo.run(&p, &sink, 10, &inv, rd, &w, &scales, Dtype::Float32).unwrap().unwrap();
            got_c.eval().unwrap();
            assert_eq!(got_c.shape(), &[rows, groups * ol]);
        }
        NAX16.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}
