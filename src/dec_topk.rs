//! mlx-serve's k4 decode top-k (`decode/topk.zig`; kernels `dec_topk*.metal`, MIT, see `src/kernels/`): the index
//! scores' picks of 1-6 decode rows and the candidate source's blocks.
//!
//! A row of up to `ROUTE_EPT` scores a thread is one threadgroup's registers. A longer one is first reduced to its
//! blocks (a block's value is its largest score): a pick lies among the K + 1 best blocks, so the picks come from the
//! keys of those blocks. The candidate source keeps KB blocks for the later index layers, whose scores arrive gathered
//! to them (`IdxScore::scores_gather`); a row beyond one threadgroup's blocks is cut in chunks and merged. The picks
//! are the generic `TopK`'s: ids ascending, ties to the lower id, -1 past a row's reach.
//!
//! Why: at a 128K context the engine's decode steps cost 2.3 ms more than at 8K, all of it in the eight index-source
//! layers (each scored every compressed key and took a one-threadgroup top-k of them); the production server's grow
//! 0.44 ms at 160K (window 77, 2026-11-28).

use std::sync::OnceLock;

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = include_str!("kernels/dec_topk_header.metal");
/// The most elements a threadgroup selects among (`dec_scan` counts ties and keys above in 16 bits each).
const MAX_ELEMENTS: i64 = 65535;
/// Registers per thread an instantiation holds: scores in a pick, blocks in a whole-row or chunk launch, pairs in a merge.
const MAX_EPT: i64 = 64;
/// Scores a thread holds before a plain row goes the way of its blocks.
const ROUTE_EPT: i64 = 16;
/// Blocks a thread holds in a whole-row launch: more when it makes the candidate blocks.
const WHOLE_BPT_CAND: i64 = 16;

/// Runtime switch for whole-row top-k picks BPT (`topk_whole_bpt`, `DSV41_TOPK_WHOLE_BPT`, default 8, ABBA-verified e22).
/// Raising from 4 to 8 keeps 65K-131K ratio-2 index layers single-launch instead of 2-launch chunk+merge.
pub static TOPK_WHOLE_BPT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn whole_bpt_picks() -> i64 {
    use std::sync::atomic::Ordering::Relaxed;
    match TOPK_WHOLE_BPT.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_TOPK_WHOLE_BPT").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(8).clamp(4, 16);
            TOPK_WHOLE_BPT.store(v, Relaxed);
            v as i64
        }
        v => v.clamp(4, 16) as i64,
    }
}
/// Blocks a chunk covers when it selects the KB best; the picks' route cuts a row in `MAX_CHUNKS` chunks at most.
const CHUNK_BLOCKS_CAND: i64 = 16384;
/// Chunks a row may have.
const MAX_CHUNKS: i64 = 8;
/// Maximum rows a call takes (capped at runtime by `idx_score::max_rows()`, up to 16).
pub const MAX_ROWS: i32 = 16;

/// The model's shapes: picks a row, keys a block, blocks the candidate source keeps.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub k: i32,
    pub bs: i32,
    pub kb: i32,
}

/// A launch: threads in x and y (the threadgroup `tg` wide), outputs, template ints, and the pick's GATHER flag.
struct Plan {
    threads: [i64; 2],
    tg: i64,
    outs: Vec<(Vec<i32>, Dtype)>,
    ints: Vec<(&'static str, i32)>,
    gather: Option<bool>,
}

fn pow2_ceil(x: i64) -> i64 {
    (x.max(1) as u64).next_power_of_two() as i64
}

fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

pub struct DecTopK {
    pick: MetalKernel,
    blocks: MetalKernel,
    chunk: MetalKernel,
    merge: MetalKernel,
    /// Stands in for the `cand` a direct pick never reads.
    absent: Array,
}

/// The threadgroup width every pipeline was granted: production's `probe` (halved until the widest instantiation of
/// each pipeline launches; M1/M2 grant fewer than 1024).
static TG: OnceLock<i64> = OnceLock::new();

impl DecTopK {
    pub fn new() -> Result<Self, Exception> {
        let k = Self {
            pick: MetalKernel::new("dsv41_dec_topk", &["scores", "meta", "cand"], &["picks"], include_str!("kernels/dec_topk.metal"), HEADER)?,
            blocks: MetalKernel::new("dsv41_dec_topk_blocks", &["scores", "meta"], &["picks", "cand"], include_str!("kernels/dec_topk_blocks.metal"), HEADER)?,
            chunk: MetalKernel::new("dsv41_dec_topk_chunk", &["scores", "meta"], &["ck", "cid"], include_str!("kernels/dec_topk_chunk.metal"), HEADER)?,
            merge: MetalKernel::new("dsv41_dec_topk_merge", &["scores", "meta", "ck", "cid"], &["picks", "cand"], include_str!("kernels/dec_topk_merge.metal"), HEADER)?,
            absent: Array::from_slice(&[0i32], &[1]),
        };
        if TG.get().is_none() {
            let tg = k.probe()?;
            let _ = TG.set(tg);
        }
        Ok(k)
    }

    fn tg() -> i64 {
        *TG.get().unwrap_or(&1024)
    }

    fn probe(&self) -> Result<i64, Exception> {
        let mut tg = 1024i64;
        loop {
            match self.probe_once(tg) {
                Ok(()) => return Ok(tg),
                Err(e) if tg > 64 && format!("{e:?}").contains("Thread group size") => tg /= 2,
                Err(e) => return Err(e),
            }
        }
    }

    fn probe_once(&self, tg: i64) -> Result<(), Exception> {
        let g = Geom { k: 512, bs: 8, kb: 2048 };
        let cases: [(i64, bool); 5] = [
            (ROUTE_EPT * tg, false),
            (whole_blocks(g.k as i64 + 1, tg) * g.bs as i64, false),
            (whole_blocks(g.kb as i64, tg) * g.bs as i64, true),
            (MAX_CHUNKS * CHUNK_BLOCKS_CAND * g.bs as i64, true),
            (MAX_CHUNKS * CHUNK_BLOCKS_CAND * g.bs as i64, false),
        ];
        for (n, made) in cases {
            let x = Array::zeros::<f32>(&[1, n as i32])?;
            if let Some((picks, _)) = self.select_tg(g, tg, &x, None, (n - 1) as i32, 1, made)? {
                picks.eval()?;
            }
        }
        let x = Array::zeros::<f32>(&[1, g.kb * g.bs])?;
        let cand = Array::zeros::<i32>(&[1, g.kb])?;
        if let Some((picks, _)) = self.select_tg(g, tg, &x, Some(&cand), g.kb * g.bs, 1, false)? {
            picks.eval()?;
        }
        Ok(())
    }

    /// The picks (and with `made`, the candidate source's blocks) of `scores` [R, n] f32 for rows at positions p0..
    /// (row r sees the ids below (p0 + r + 1) / ratio); with `cand` ([R, kb] i32, the source's blocks) the scores are
    /// the [R, kb * bs] gathered to them. Returns `picks` [R, k] i32 (ids ascending, -1 past a row's reach and as
    /// padding) and `cand` [R, kb] i32 (ascending, -1 padded) when made and the row has more than kb blocks. None:
    /// no instantiation covers the shape (the caller's chain).
    pub fn select(&self, g: Geom, scores: &Array, cand: Option<&Array>, p0: i32, ratio: i32, made: bool) -> Result<Option<(Array, Option<Array>)>, Exception> {
        self.select_tg(g, Self::tg(), scores, cand, p0, ratio, made)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_tg(&self, g: Geom, tg: i64, scores: &Array, cand: Option<&Array>, p0: i32, ratio: i32, made: bool) -> Result<Option<(Array, Option<Array>)>, Exception> {
        let sh = scores.shape();
        if scores.dtype() != Dtype::Float32 || sh.len() != 2 || sh[0] < 1 || sh[0] > crate::idx_score::max_rows() || sh[1] < 1 || g.k <= 0 || g.k > 1024 || g.bs <= 0 || g.kb <= 0 || ratio < 1 {
            return Ok(None);
        }
        let (rows, n) = (sh[0] as i64, sh[1] as i64);
        let meta = Array::from_slice(&[p0, ratio], &[2]);
        if let Some(c) = cand {
            let cs = c.shape();
            if c.dtype() != Dtype::Int32 || cs.len() != 2 || cs[0] != sh[0] || cs[1] != g.kb || n != (g.kb * g.bs) as i64 {
                return Ok(None);
            }
            let Some(plan) = pick_plan(g, tg, rows, n, true) else { return Ok(None) };
            return Ok(Some((run(&self.pick, &[scores, &meta, c], &plan)?.remove(0), None)));
        }
        let made = made && ceil_div(n, g.bs as i64) > g.kb as i64;
        if !made && n <= ROUTE_EPT * tg {
            let Some(plan) = pick_plan(g, tg, rows, n, false) else { return Ok(None) };
            return Ok(Some((run(&self.pick, &[scores, &meta, &self.absent], &plan)?.remove(0), None)));
        }
        let kbl = if made { g.kb as i64 } else { g.k as i64 + 1 };
        let mut out = if let Some(plan) = whole_plan(g, tg, rows, n, kbl) {
            run(&self.blocks, &[scores, &meta], &plan)?
        } else {
            let Some((chunk, merge)) = long_plans(g, tg, rows, n, kbl) else { return Ok(None) };
            let pairs = run(&self.chunk, &[scores, &meta], &chunk)?;
            run(&self.merge, &[scores, &meta, &pairs[0], &pairs[1]], &merge)?
        };
        let picks = out.remove(0);
        Ok(Some((picks, if made { Some(out.remove(0)) } else { None })))
    }
}

/// A row in registers: `n` scores, or with `gather` the slots of the candidate blocks.
fn pick_plan(g: Geom, tg: i64, rows: i64, n: i64, gather: bool) -> Option<Plan> {
    let ept = pow2_ceil(ceil_div(n, tg));
    if ept > MAX_EPT || n > MAX_ELEMENTS {
        return None;
    }
    Some(Plan {
        threads: [tg, rows],
        tg,
        outs: vec![(vec![rows as i32, g.k], Dtype::Int32)],
        ints: vec![("TG", tg as i32), ("EPT", ept as i32), ("K", g.k), ("BS", g.bs), ("KB", g.kb)],
        gather: Some(gather),
    })
}

/// The blocks a whole-row launch of `kbl` best blocks covers.
fn whole_blocks(kbl: i64, tg: i64) -> i64 {
    (if kbl >= 1024 { WHOLE_BPT_CAND } else { whole_bpt_picks() }) * tg
}

/// A row of up to `whole_blocks`: the `kbl` best blocks and the picks in one threadgroup.
fn whole_plan(g: Geom, tg: i64, rows: i64, n: i64, kbl: i64) -> Option<Plan> {
    let nblk = ceil_div(n, g.bs as i64);
    if nblk > whole_blocks(kbl, tg) {
        return None;
    }
    Some(Plan {
        threads: [tg, rows],
        tg,
        outs: vec![(vec![rows as i32, g.k], Dtype::Int32), (vec![rows as i32, kbl as i32], Dtype::Int32)],
        ints: vec![("TG", tg as i32), ("K", g.k), ("KBLK", kbl as i32), ("BS", g.bs), ("BPT", pow2_ceil(ceil_div(nblk, tg)) as i32)],
        gather: None,
    })
}

/// A longer row: a threadgroup a chunk of blocks selects its `kbl` best, one a row merges the chunks.
fn long_plans(g: Geom, tg: i64, rows: i64, n: i64, kbl: i64) -> Option<(Plan, Plan)> {
    let nblk = ceil_div(n, g.bs as i64);
    let per = if kbl >= 1024 { CHUNK_BLOCKS_CAND } else { pow2_ceil(ceil_div(nblk, MAX_CHUNKS)).clamp(tg, CHUNK_BLOCKS_CAND) };
    let chunks = ceil_div(nblk, per);
    // The merge holds the chunks' pairs; 16 a thread compiles to a pipeline the offline limits measure at 64 threads.
    let held = ceil_div(pow2_ceil(chunks) * kbl, tg);
    let ept = if held == 16 && kbl >= 1024 { 17 } else { held };
    if chunks > MAX_CHUNKS || ept > MAX_EPT || per % tg != 0 || chunks * kbl > MAX_ELEMENTS {
        return None;
    }
    let chunk = Plan {
        threads: [chunks * tg, rows],
        tg,
        outs: vec![(vec![rows as i32, chunks as i32, kbl as i32], Dtype::Uint32), (vec![rows as i32, chunks as i32, kbl as i32], Dtype::Int32)],
        ints: vec![("TG", tg as i32), ("K", g.k), ("KBLK", kbl as i32), ("BS", g.bs), ("BPT", (per / tg) as i32)],
        gather: None,
    };
    let merge = Plan {
        threads: [tg, rows],
        tg,
        outs: vec![(vec![rows as i32, g.k], Dtype::Int32), (vec![rows as i32, kbl as i32], Dtype::Int32)],
        ints: vec![("TG", tg as i32), ("K", g.k), ("KBLK", kbl as i32), ("BS", g.bs), ("EPT", ept as i32)],
        gather: None,
    };
    Some((chunk, merge))
}

fn run(kernel: &MetalKernel, inputs: &[&Array], plan: &Plan) -> Result<Vec<Array>, Exception> {
    let outs: Vec<(&[i32], Dtype)> = plan.outs.iter().map(|(s, d)| (s.as_slice(), *d)).collect();
    let bools: Vec<(&str, bool)> = plan.gather.map(|g| vec![("GATHER", g)]).unwrap_or_default();
    kernel.apply(
        inputs,
        &Launch {
            outputs: &outs,
            grid: [plan.threads[0] as i32, plan.threads[1] as i32, 1],
            threadgroup: [plan.tg as i32, 1, 1],
            ints: &plan.ints,
            dtypes: &[],
            bools: &bools,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k4_handles_nine_copy_draft_rows_exact() {
        let idx = crate::idx_score::IdxScore::new().unwrap();
        let dt = DecTopK::new().unwrap();
        let prev = crate::idx_score::K4_MAX_ROWS.swap(16, std::sync::atomic::Ordering::Relaxed);
        let rows = 9i32;
        let nkeys = 1024i32;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let qv: Vec<f32> = (0..(rows * 32 * 128) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let kv: Vec<f32> = (0..(nkeys * 128) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let wv: Vec<f32> = (0..(rows * 32) as usize).map(|_| (next() % 1000) as f32 / 1000.0).collect();
        let q = Array::from_slice(&qv, &[rows, 32, 128]);
        let keys = Array::from_slice(&kv, &[nkeys, 128]).as_dtype(Dtype::Bfloat16).unwrap();
        let w = Array::from_slice(&wv, &[rows, 32]).as_dtype(Dtype::Bfloat16).unwrap();
        let scores = idx.scores(&q, &w, &keys, 900, 1).unwrap().expect("9 rows k4 scores");
        let g = Geom { k: 512, bs: 8, kb: 64 };
        let (picks, blocks) = dt.select(g, &scores, None, 900, 1, true).unwrap().expect("9 rows k4 select");
        let cands = blocks.expect("candidate blocks");
        let gathered = idx.scores_gather(&q, &w, &keys, 900, 1, &cands).unwrap().expect("9 rows k4 gather");
        let (gpicks, _) = dt.select(g, &gathered, Some(&cands), 900, 1, false).unwrap().expect("9 rows k4 gathered select");
        picks.eval().unwrap();
        gpicks.eval().unwrap();
        assert_eq!(picks.shape(), &[rows, 512]);
        assert_eq!(gpicks.shape(), &[rows, 512]);
        // Every gathered pick must be a valid key id in range (or -1)
        let pv = gpicks.as_slice::<i32>();
        assert!(pv.iter().all(|&id| id >= -1 && id < nkeys));
        crate::idx_score::K4_MAX_ROWS.store(prev, std::sync::atomic::Ordering::Relaxed);
    }
}
