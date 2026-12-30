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

/// Runtime switch for MCF query-centric 4-Mac sharded sparse indexer (`mcf_indexer`, `DSV41_MCF_INDEXER=0|1`,
/// default on for TP>1 when compressed rows >= `mcf_min_rows()`): each rank scores its stationary 1/world
/// block-aligned key shard, packs local top-K (and Layer-20 top-KB blocks), runs one compact TB5 RDMA `all_gather`,
/// and merges bit-exact global top-K/top-KB on GPU. Also enables 8/8-layer prefill row splitting (L20 + L24-36).
pub static MCF_INDEXER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn mcf_indexer() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MCF_INDEXER.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MCF_INDEXER").map(|v| v != "0").unwrap_or(true);
            MCF_INDEXER.store(on as u8, Relaxed);
            on
        }
    }
}

/// Minimum compressed key rows before decode/verify `pick_k4` activates MCF sharding (`mcf_min_rows`,
/// `DSV41_MCF_MIN_ROWS`, default 98304 = 192K tokens at ratio 2 — empirically calibrated via 4-layer
/// cold-DRAM paired ABBA on M5 Ultra: break-even at 128K, 1.4x-1.95x faster at 256K-1M).
pub static MCF_MIN_ROWS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn mcf_min_rows() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    match MCF_MIN_ROWS.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_MCF_MIN_ROWS")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(98_304)
                .clamp(4096, 524_288);
            MCF_MIN_ROWS.store(v, Relaxed);
            v
        }
        v => v.clamp(4096, 524_288),
    }
}

/// Block-aligned contiguous shard `[row_start..row_end)` (and block range `[blk_start..blk_end)`) owned by
/// `rank` of `world` over `nrows` compressed keys with block size `bs`.
pub fn mcf_shard_range(nrows: i32, bs: i32, rank: i32, world: i32) -> (i32, i32, i32, i32) {
    let nblk = (nrows + bs - 1) / bs;
    let blk_start = ((nblk as i64 * rank as i64) / world as i64) as i32;
    let blk_end = ((nblk as i64 * (rank + 1) as i64) / world as i64) as i32;
    let row_start = (blk_start * bs).min(nrows);
    let row_end = (blk_end * bs).min(nrows);
    (row_start, row_end, blk_start, blk_end)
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
    mcf_pack: MetalKernel,
    mcf_merge: MetalKernel,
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
            mcf_pack: MetalKernel::new("dsv41_dec_topk_mcf_pack", &["scores", "picks", "cand", "meta"], &["out"], include_str!("kernels/dec_topk_mcf_pack.metal"), HEADER)?,
            mcf_merge: MetalKernel::new("dsv41_dec_topk_mcf_merge", &["all"], &["out"], include_str!("kernels/dec_topk_mcf_merge.metal"), HEADER)?,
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

    /// Packs this rank's local top-`K` picks (and optionally Layer-20 top-`KB` candidate blocks) into a contiguous
    /// `[rows, total, 2]` `Int32` tensor of `(dec_key_bits, global_id)` pairs for a single TB5 RDMA `all_gather`.
    #[allow(clippy::too_many_arguments)]
    pub fn mcf_pack_local(
        &self,
        g: Geom,
        local_scores: &Array,
        local_picks: &Array,
        local_cand: Option<&Array>,
        p0_local: i32,
        ratio: i32,
        row_start: i32,
        blk_start: i32,
        local_nblk: i32,
        pack_cand: bool,
    ) -> Result<Array, Exception> {
        let rows = local_scores.shape()[0];
        let total = if pack_cand { g.k + g.kb } else { g.k };
        let has_cand_ids = i32::from(local_cand.is_some());
        let cand_arr = local_cand.unwrap_or(&self.absent);
        let meta = Array::from_slice(&[p0_local, ratio, row_start, blk_start, local_nblk, has_cand_ids], &[6]);
        let grid_x = ((total + 255) / 256) * 256;
        let out = self.mcf_pack.apply(
            &[local_scores, local_picks, cand_arr, &meta],
            &Launch {
                outputs: &[(&[rows, total, 2], Dtype::Int32)],
                grid: [grid_x, rows, 1],
                threadgroup: [256, 1, 1],
                ints: &[("K", g.k), ("KB", g.kb), ("BS", g.bs)],
                dtypes: &[],
                bools: &[("PACK_CAND", pack_cand)],
            },
        )?;
        Ok(out.into_iter().next().expect("mcf_pack output"))
    }

    /// Reduces `[world * rows, total, 2]` `Int32` gathered `(dec_key_bits, global_id)` pairs across all ranks into
    /// bit-exact global `picks [rows, K]` (and optional `cand_ids [rows, KB]` when `pack_cand`).
    pub fn mcf_merge_global(
        &self,
        g: Geom,
        all: &Array,
        world: i32,
        pack_cand: bool,
    ) -> Result<Option<(Array, Option<Array>)>, Exception> {
        let sh = all.shape();
        if all.dtype() != Dtype::Int32 || sh.len() != 3 || sh[2] != 2 || world < 2 || sh[0] % world != 0 {
            return Ok(None);
        }
        let rows = sh[0] / world;
        let expected_total = if pack_cand { g.k + g.kb } else { g.k };
        if rows < 1 || sh[1] != expected_total {
            return Ok(None);
        }
        let tg = Self::tg();
        let cand_k = world as i64 * g.k as i64;
        let ept_k = pow2_ceil(ceil_div(cand_k, tg));
        if ept_k > MAX_EPT || cand_k > MAX_ELEMENTS {
            return Ok(None);
        }
        let ept_kb = if pack_cand {
            let cand_kb = world as i64 * g.kb as i64;
            let e = pow2_ceil(ceil_div(cand_kb, tg));
            if e > MAX_EPT || cand_kb > MAX_ELEMENTS {
                return Ok(None);
            }
            e
        } else {
            0
        };
        let all_c = mlx_rs::ops::contiguous(all)?;
        let picks = self
            .mcf_merge
            .apply(
                &[&all_c],
                &Launch {
                    outputs: &[(&[rows, g.k], Dtype::Int32)],
                    grid: [tg as i32, rows, 1],
                    threadgroup: [tg as i32, 1, 1],
                    ints: &[
                        ("TG", tg as i32),
                        ("EPT", ept_k as i32),
                        ("WORLD", world),
                        ("SLICE_LEN", g.k),
                        ("OFFSET", 0),
                        ("K_OUT", g.k),
                    ],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .remove(0);
        let cand_ids = if pack_cand {
            let c = self
                .mcf_merge
                .apply(
                    &[&all_c],
                    &Launch {
                        outputs: &[(&[rows, g.kb], Dtype::Int32)],
                        grid: [tg as i32, rows, 1],
                        threadgroup: [tg as i32, 1, 1],
                        ints: &[
                            ("TG", tg as i32),
                            ("EPT", ept_kb as i32),
                            ("WORLD", world),
                            ("SLICE_LEN", g.kb),
                            ("OFFSET", g.k),
                            ("K_OUT", g.kb),
                        ],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .remove(0);
            Some(c)
        } else {
            None
        };
        Ok(Some((picks, cand_ids)))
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

    #[test]
    fn mcf_sharded_indexer_bit_exact_across_regimes() {
        use mlx_rs::ops::{concatenate_axis, indexing::IndexOp};

        let idx = crate::idx_score::IdxScore::new().unwrap();
        let dt = DecTopK::new().unwrap();
        let prev_max = crate::idx_score::K4_MAX_ROWS.swap(16, std::sync::atomic::Ordering::Relaxed);
        let prev_shared = crate::idx_score::IDX_SHARED.swap(0, std::sync::atomic::Ordering::Relaxed);

        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };

        // Cover:
        // 1. world=4, made=true, local_nblk <= kb (20003 rows => nblk=2501, local ~625 <= 2048), partial final block, ratio=2
        // 2. world=4, made=true, local_nblk > kb (70005 rows => nblk=8751, local ~2188 > 2048), ratio=2, T=6
        // 3. world=4, made=false, mid-rank causal cutoff (rank 3 all -inf, pinned in rank 2), ratio=2, T=6
        // 4. world=4, made=true, fewer than K visible keys (lens < 512), ratio=1, T=3
        // 5. world=2, made=true, ratio=1, T=9, with deliberate cross-rank exact ties
        let cases: &[(i32, i32, i32, i32, i32, bool, bool)] = &[
            (4, 20_003, 6, 40_000, 2, true, true),
            (4, 70_005, 6, 140_000, 2, true, false),
            (4, 20_003, 6, 26_000, 2, true, false),
            (4, 18_000, 3, 210, 1, true, false),
            (2, 20_003, 9, 19_990, 1, true, true),
            (4, 32_768, 1, 65_530, 2, false, true),
        ];

        let g = Geom { k: 512, bs: 8, kb: 2048 };
        for &(world, nrows, rows, p0, ratio, made, inject_ties) in cases {
            let mut kv: Vec<f32> = (0..(nrows * 128) as usize)
                .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
                .collect();
            if inject_ties {
                // Copy key 10 into each rank's shard to force exact f32 score ties across ranks.
                let k0: Vec<f32> = kv[10 * 128..11 * 128].to_vec();
                for rk in 1..world {
                    let (rs, re, _, _) = mcf_shard_range(nrows, g.bs, rk, world);
                    if rs + 10 < re {
                        kv[((rs + 10) * 128) as usize..((rs + 11) * 128) as usize].copy_from_slice(&k0);
                    }
                }
            }
            let keys = Array::from_slice(&kv, &[nrows, 128]).as_dtype(Dtype::Bfloat16).unwrap();
            let qv: Vec<f32> = (0..(rows * 32 * 128) as usize)
                .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
                .collect();
            let wv: Vec<f32> = (0..(rows * 32) as usize)
                .map(|_| (next() % 1001) as f32 / 1000.0)
                .collect();
            let q = Array::from_slice(&qv, &[rows, 32, 128]);
            let w = Array::from_slice(&wv, &[rows, 32]).as_dtype(Dtype::Bfloat16).unwrap();
            mlx_rs::transforms::eval([&keys, &q, &w]).unwrap();

            // Unsharded reference
            let full_scores = idx.scores(&q, &w, &keys, p0, ratio).unwrap().unwrap();
            let (ref_picks, ref_cand) = dt.select(g, &full_scores, None, p0, ratio, made).unwrap().unwrap();

            // Simulated world-rank MCF sharded pipeline
            let pack_cand = made && (nrows + g.bs - 1) / g.bs > g.kb;
            let mut packed_ranks = Vec::with_capacity(world as usize);
            for rk in 0..world {
                let (row_start, row_end, blk_start, blk_end) = mcf_shard_range(nrows, g.bs, rk, world);
                let local_nblk = blk_end - blk_start;
                let p0_local = p0 - row_start * ratio;
                let local_keys = keys.index((row_start..row_end, ..));
                let local_scores = idx.scores(&q, &w, &local_keys, p0_local, ratio).unwrap().unwrap();
                let (local_picks, local_cand) = dt.select(g, &local_scores, None, p0_local, ratio, pack_cand).unwrap().unwrap();
                let packed = dt
                    .mcf_pack_local(
                        g,
                        &local_scores,
                        &local_picks,
                        local_cand.as_ref(),
                        p0_local,
                        ratio,
                        row_start,
                        blk_start,
                        local_nblk,
                        pack_cand,
                    )
                    .unwrap();
                packed_ranks.push(packed);
            }
            let gathered = concatenate_axis(&packed_ranks, 0).unwrap();
            let (got_picks, got_cand) = dt.mcf_merge_global(g, &gathered, world, pack_cand).unwrap().unwrap();

            mlx_rs::transforms::eval([&ref_picks, &got_picks]).unwrap();
            assert_eq!(
                ref_picks.as_slice::<i32>(),
                got_picks.as_slice::<i32>(),
                "MCF picks mismatch for world={world} nrows={nrows} rows={rows} p0={p0} ratio={ratio} made={made} ties={inject_ties}"
            );
            assert_eq!(ref_cand.is_some(), got_cand.is_some());
            if let (Some(rc), Some(gc)) = (ref_cand, got_cand) {
                mlx_rs::transforms::eval([&rc, &gc]).unwrap();
                assert_eq!(
                    rc.as_slice::<i32>(),
                    gc.as_slice::<i32>(),
                    "MCF cand_ids mismatch for world={world} nrows={nrows} rows={rows} p0={p0} ratio={ratio} ties={inject_ties}"
                );
            }
        }

        crate::idx_score::IDX_SHARED.store(prev_shared, std::sync::atomic::Ordering::Relaxed);
        crate::idx_score::K4_MAX_ROWS.store(prev_max, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    #[ignore]
    fn bench_mcf_sharded_indexer_m5_ultra() {
        use mlx_rs::ops::{concatenate_axis, indexing::IndexOp};

        let idx = crate::idx_score::IdxScore::new().unwrap();
        let dt = DecTopK::new().unwrap();
        let prev_max = crate::idx_score::K4_MAX_ROWS.swap(16, std::sync::atomic::Ordering::Relaxed);
        let prev_shared = crate::idx_score::IDX_SHARED.load(std::sync::atomic::Ordering::Relaxed);
        let g = Geom { k: 512, bs: 8, kb: 2048 };
        let world = 4i32;

        // Allocate 4 distinct key buffers (modeling the 4 full-context index-source layers L2/L8/L14/L20)
        // so SLC cannot artificially cache a single buffer across layers, and warm up M5 Ultra GPU clocks first.
        let max_nb = 524_288i32; // 1M tokens at ratio=2 (~134 MB BF16 per layer, 536 MB across 4 layers)
        let layers_keys: Vec<Array> = (0..4)
            .map(|_| {
                mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[max_nb, 128], None)
                    .unwrap()
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap()
            })
            .collect();
        let q12 = mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[12, 32, 128], None).unwrap();
        let w12 = mlx_rs::random::uniform::<_, f32>(0.0, 1.0, &[12, 32], None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        mlx_rs::transforms::eval(layers_keys.iter().chain([&q12, &w12])).unwrap();

        // Warm up GPU boost clock (200ms)
        let warm_a = mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[2048, 2048], None).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
        warm_a.eval().unwrap();
        let tw = std::time::Instant::now();
        while tw.elapsed().as_millis() < 250 {
            warm_a.matmul(&warm_a).unwrap().eval().unwrap();
        }

        // Measure 4 full layers (L2, L8, L14, L20) per decode/verify step in paired ABBA order.
        let measure_step_ms = |iters: usize, f: &dyn Fn() -> Vec<Array>| -> f64 {
            for _ in 0..2 {
                let v = f();
                mlx_rs::transforms::eval(v.iter()).unwrap();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let v = f();
                mlx_rs::transforms::eval(v.iter()).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };

        eprintln!("=== M5 Ultra 4-Layer (L2+L8+L14+L20) Cold-DRAM Paired ABBA Bench: Unsharded vs MCF 4-Mac Sharded ===");
        eprintln!(
            "{:>6} {:>7} {:>3} | {:>10} {:>10} | {:>10} {:>10} | {:>9} {:>8} {:>9}",
            "ctx", "nb", "T", "4L_full_s0", "4L_full_s1", "4L_mcf_s0", "4L_mcf_s1", "+4x_rdma", "speedup", "saved/step"
        );
        for &(ctx_k, nb) in &[(64, 32_768), (128, 65_536), (256, 131_072), (512, 262_144), (1024, 524_288)] {
            let p0 = nb * 2 - 2;
            let (rs, re, bs0, be0) = mcf_shard_range(nb, g.bs, 0, world);
            let local_nblk = be0 - bs0;
            let p0_local = p0 - rs * 2;
            let full_k: Vec<Array> = layers_keys.iter().map(|k| k.index((0..nb, ..))).collect();
            let loc_k: Vec<Array> = layers_keys.iter().map(|k| k.index((rs..re, ..))).collect();
            let iters = if nb >= 262_144 { 8 } else { 14 };

            for &rows in &[1i32, 6, 12] {
                let q = q12.index((0..rows, .., ..)).contiguous().unwrap();
                let w = w12.index((0..rows, ..)).contiguous().unwrap();
                mlx_rs::transforms::eval([&q, &w]).unwrap();

                let pack_cand_l20 = (nb + g.bs - 1) / g.bs > g.kb;
                crate::idx_score::IDX_SHARED.store(0, std::sync::atomic::Ordering::Relaxed);
                let mk_dummy = |pack_cand: bool| {
                    let ls0 = idx.scores(&q, &w, &loc_k[0], p0_local, 2).unwrap().unwrap();
                    let (lp0, lc0) = dt.select(g, &ls0, None, p0_local, 2, pack_cand).unwrap().unwrap();
                    let pk0 = dt.mcf_pack_local(g, &ls0, &lp0, lc0.as_ref(), p0_local, 2, rs, bs0, local_nblk, pack_cand).unwrap();
                    let g0 = concatenate_axis(&[pk0.clone(), pk0.clone(), pk0.clone(), pk0.clone()], 0).unwrap();
                    g0.eval().unwrap();
                    g0
                };
                let g_plain = mk_dummy(false);
                let g_l20 = mk_dummy(pack_cand_l20);

                let run_4l_full = || -> Vec<Array> {
                    let mut out = Vec::with_capacity(5);
                    for li in 0..4 {
                        let made = li == 3;
                        let sc = idx.scores(&q, &w, &full_k[li], p0, 2).unwrap().unwrap();
                        let (pk, cand) = dt.select(g, &sc, None, p0, 2, made).unwrap().unwrap();
                        out.push(pk);
                        if let Some(c) = cand {
                            out.push(c);
                        }
                    }
                    out
                };
                let run_4l_mcf = || -> Vec<Array> {
                    let mut out = Vec::with_capacity(9);
                    for li in 0..4 {
                        let pack_cand = li == 3 && pack_cand_l20;
                        let sc = idx.scores(&q, &w, &loc_k[li], p0_local, 2).unwrap().unwrap();
                        let (lp, lc) = dt.select(g, &sc, None, p0_local, 2, pack_cand).unwrap().unwrap();
                        let pk = dt.mcf_pack_local(g, &sc, &lp, lc.as_ref(), p0_local, 2, rs, bs0, local_nblk, pack_cand).unwrap();
                        let g_ref = if pack_cand { &g_l20 } else { &g_plain };
                        let (gp, gc) = dt.mcf_merge_global(g, g_ref, world, pack_cand).unwrap().unwrap();
                        out.push(pk);
                        out.push(gp);
                        if let Some(c) = gc {
                            out.push(c);
                        }
                    }
                    out
                };

                // Paired ABBA for s0 (idx_shared=0) and s1 (idx_shared=1)
                crate::idx_score::IDX_SHARED.store(0, std::sync::atomic::Ordering::Relaxed);
                let fa1 = measure_step_ms(iters, &run_4l_full);
                let ma1 = measure_step_ms(iters, &run_4l_mcf);
                let ma2 = measure_step_ms(iters, &run_4l_mcf);
                let fa2 = measure_step_ms(iters, &run_4l_full);
                let full_s0 = 0.5 * (fa1 + fa2);
                let mcf_s0 = 0.5 * (ma1 + ma2);

                crate::idx_score::IDX_SHARED.store(1, std::sync::atomic::Ordering::Relaxed);
                let fb1 = measure_step_ms(iters, &run_4l_full);
                let mb1 = measure_step_ms(iters, &run_4l_mcf);
                let mb2 = measure_step_ms(iters, &run_4l_mcf);
                let fb2 = measure_step_ms(iters, &run_4l_full);
                let full_s1 = 0.5 * (fb1 + fb2);
                let mcf_s1 = 0.5 * (mb1 + mb2);

                // 4 TB5 RDMA all_gather calls across L2/L8/L14/L20: 25us base + payload / (8 GB/s)
                let rdma_plain = 0.025 + (rows as f64) * 512.0 * 8.0 * 3.0 / 8e6;
                let rdma_l20 = 0.025 + (rows as f64) * (if pack_cand_l20 { 2560.0 } else { 512.0 }) * 8.0 * 3.0 / 8e6;
                let rdma_4l = 3.0 * rdma_plain + rdma_l20;

                let best_full = full_s0.min(full_s1);
                let best_mcf = mcf_s0.min(mcf_s1) + rdma_4l;
                eprintln!(
                    "{:>5}K {:>7} {:>3} | {:>8.3}ms {:>8.3}ms | {:>8.3}ms {:>8.3}ms | {:>7.3}ms {:>7.2}x {:>+8.3}ms",
                    ctx_k,
                    nb,
                    rows,
                    full_s0,
                    full_s1,
                    mcf_s0,
                    mcf_s1,
                    best_mcf,
                    best_full / best_mcf,
                    best_full - best_mcf
                );
            }
        }
        crate::idx_score::IDX_SHARED.store(prev_shared, std::sync::atomic::Ordering::Relaxed);
        crate::idx_score::K4_MAX_ROWS.store(prev_max, std::sync::atomic::Ordering::Relaxed);
    }
}
