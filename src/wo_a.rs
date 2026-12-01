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
/// The most rows a launch takes: the server's decode `max_rows` (6), or `DSV41_WO_A_TILE_ROWS` (a lab switch, 1-8: the
/// matrix-unit path multiplies 8-row fragments).
pub fn max_rows() -> i32 {
    static R: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("DSV41_WO_A_TILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, 8))
}

/// The matrix units' path at run time (the server's `wo_a_nax` switch; `DSV41_WO_A_NAX=0` turns it off for good):
/// it rounds the merged heads to bf16 before the product, so from four rows a row's result depends on its launch's
/// other rows (`--stacked-diff`: a session beside three others parted from itself alone at layer 0's `wo_a`, 6.5e-3;
/// with the vector units every width is row-exact).
pub static NAX_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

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
        let nax = self.nax && rows >= 4 && NAX_ON.load(std::sync::atomic::Ordering::Relaxed);
        let (nsg, nr) = if nax { (4, 32) } else { (8, 8) };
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
