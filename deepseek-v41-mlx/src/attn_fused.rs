//! Decode attention for several rows in ONE launch, each row against its own keys.
//!
//! The model keeps one 512-wide key/value row a position, shared by every head. A decoding row attends over its
//! window (a ring holding the last `window` positions' rows) and then over up to K rows picked from the compressed
//! cache. `dec_attn_rows.metal` computes that for up to 16 rows of up to [`SLOTS`] different requests: a threadgroup
//! is one row, one run of keys ("split") and 16 heads, and it leaves each split's unnormalised weighted keys, largest
//! score and weight sum; `attn_merge_rows.metal` joins a row's splits with the head's sink logit and turns the result
//! back by the row's position (the inverse rotary step) when asked.
//!
//! Both kernels come from the mlx-serve build this crate is measured against (see the provenance line in each file).
//! Set `DSV41_ATTN_SOURCE` / `DSV41_ATTN_MERGE_SOURCE` to a file to try another body with the same inputs.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = ominix_ops::metal_headers::MPP_TENSOR_OPS;
const SOURCE: &str = include_str!("kernels/dec_attn_rows.metal");
const MERGE_SOURCE: &str = include_str!("kernels/attn_merge_rows.metal");
const MERGE_HEADER: &str = include_str!("kernels/unrope_header.metal");

/// Head width (the key/value row's width).
pub const D: i32 = 512;
/// Requests one launch reads keys from: 4 + 3 x 8 inputs and 3 outputs are the 31 buffers a Metal function binds.
pub const SLOTS: usize = 8;
/// Keys a split holds at most, and splits a row has at most.
pub const BK: i32 = 128;
pub const MAX_SPLITS: i32 = 8;
/// Splits a launch takes at most (the merge reads any number).
pub const LAUNCH_MAX_SPLITS: i32 = 32;

/// One query row: its window ends at position `kpos`; `rpos` is the position its output is turned back by; its keys
/// are slot `slot`'s, of which `nc` compressed rows exist, and its picks are row `trow` of the slot's pick table.
#[derive(Clone, Copy, Debug)]
pub struct AttnRow {
    pub kpos: i32,
    pub rpos: i32,
    pub slot: i32,
    pub nc: i32,
    pub trow: i32,
}

/// One request's keys: the window ring `[cap, 512]` (bf16), and with picks its compressed rows `[n, 512]` (bf16) and
/// pick table `[rows, K]` (int32, -1 = none).
pub struct Slot<'a> {
    pub ring: &'a Array,
    pub comp: Option<&'a Array>,
    pub topk: Option<&'a Array>,
}

/// The splits for `keys` keys: at most [`BK`] keys each, and about 32 for a short list (a lone row's parallelism).
pub fn splits_for(keys: i32) -> Option<i32> {
    let least = (keys + BK - 1) / BK;
    if least > MAX_SPLITS {
        return None;
    }
    Some(least.max(MAX_SPLITS.min((keys + 31) / 32)))
}

/// The fewest splits that hold `keys` keys.
pub fn fewest_splits(keys: i32) -> Option<i32> {
    let least = ((keys + BK - 1) / BK).max(1);
    (least <= MAX_SPLITS).then_some(least)
}

pub struct Partials {
    pub acc: Array,
    pub m: Array,
    pub l: Array,
    pub splits: i32,
}

pub struct FusedAttn {
    partials: MetalKernel,
    /// `dec_attn_rows_stacked.metal`: the same launch reading every row's window from one stacked ring array.
    partials_stacked: MetalKernel,
    /// `attn_rows_wide.metal`: a prompt's rows with their windows read straight from the prompt's key array.
    partials_wide: MetalKernel,
    /// `attn_rows_flash.metal`: a prompt's rows in one pass (no partials, no merge).
    rows_flash: MetalKernel,
    merge: MetalKernel,
    /// The row pick's top-k launch (see `SparseAttention`'s fused path).
    pub topk: crate::topk::TopK,
    /// The output's grouped low-rank projection as one launch on the stored factor (`grouped_dot.metal`).
    pub wo_a: MetalKernel,
    /// mlx-serve's fused merge + inverse rope + grouped MXFP8 `wo_a` (`wo_a.rs`).
    pub wo_a_k6: crate::wo_a::WoA,
    /// mlx-serve's fused index scores (`idx_score.rs`).
    pub idx_score: crate::idx_score::IdxScore,
    /// mlx-serve's k4 decode top-k (`dec_topk.rs`): picks by blocks, the candidate source's blocks as ids.
    pub dec_topk: crate::dec_topk::DecTopK,
}

fn source(var: &str, default: &str) -> String {
    match std::env::var(var) {
        Ok(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{var}={path}: {e}")),
        Err(_) => default.to_string(),
    }
}

impl FusedAttn {
    pub fn new() -> Result<Self, Exception> {
        let mut ins: Vec<String> = ["q", "rows", "meta", "scal"].iter().map(|s| s.to_string()).collect();
        for base in ["ring", "comp", "topk"] {
            for s in 0..SLOTS {
                ins.push(format!("{base}{s}"));
            }
        }
        let ins: Vec<&str> = ins.iter().map(|s| s.as_str()).collect();
        let partials = MetalKernel::new("dsv41_dec_attn_rows", &ins, &["pacc", "pm", "pl"], &source("DSV41_ATTN_SOURCE", SOURCE), HEADER)?;
        let partials_stacked = MetalKernel::new("dsv41_dec_attn_rows_stacked", &ins, &["pacc", "pm", "pl"], include_str!("kernels/dec_attn_rows_stacked.metal"), HEADER)?;
        let partials_wide = MetalKernel::new("dsv41_attn_rows_wide", &["q", "rows", "meta", "scal", "ring0", "comp0", "topk0"], &["pacc", "pm", "pl"], &source("DSV41_ATTN_WIDE_SOURCE", include_str!("kernels/attn_rows_wide.metal")), HEADER)?;
        let rows_flash = MetalKernel::new("dsv41_attn_rows_flash", &["q", "rows", "meta", "scal", "ring0", "comp0", "topk0", "sink", "periods"], &["out"], include_str!("kernels/attn_rows_flash.metal"), HEADER)?;
        let merge = MetalKernel::new(
            "dsv41_attn_merge_rows",
            &["pacc", "pm", "pl", "sink", "rpos", "periods"],
            &["out"],
            &source("DSV41_ATTN_MERGE_SOURCE", MERGE_SOURCE),
            MERGE_HEADER,
        )?;
        Ok(Self { partials, partials_stacked, partials_wide, rows_flash, merge, topk: crate::topk::TopK::new()?, wo_a: MetalKernel::new("dsv41_grouped_dot", &["x", "w"], &["out"], include_str!("kernels/grouped_dot.metal"), "")?, wo_a_k6: crate::wo_a::WoA::new()?, idx_score: crate::idx_score::IdxScore::new()?, dec_topk: crate::dec_topk::DecTopK::new()? })
    }

    /// Each split's partial sums for rows `q` (`[rows, heads, 512]`, bf16, heads a multiple of 16).
    #[allow(clippy::too_many_arguments)]
    pub fn partials(&self, q: &Array, rows: &[AttnRow], slots: &[Slot], k: i32, window: i32, cap: i32, scale: f32, splits: i32) -> Result<Partials, Exception> {
        self.partials_with(q, rows, slots, k, window, cap, scale, splits, None)
    }

    /// `partials` with every row's window in ONE ring array (`ring`, a batch's stacked rings): row i's ring starts at
    /// row `ring_off[i]` of it. The slots still bring their compressed rows and picks.
    #[allow(clippy::too_many_arguments)]
    pub fn partials_stacked(&self, q: &Array, rows: &[AttnRow], ring: &Array, ring_off: &[i32], slots: &[Slot], k: i32, window: i32, cap: i32, scale: f32, splits: i32) -> Result<Partials, Exception> {
        self.partials_with(q, rows, slots, k, window, cap, scale, splits, Some((ring, ring_off)))
    }

    #[allow(clippy::too_many_arguments)]
    fn partials_with(&self, q: &Array, rows: &[AttnRow], slots: &[Slot], k: i32, window: i32, cap: i32, scale: f32, splits: i32, stacked: Option<(&Array, &[i32])>) -> Result<Partials, Exception> {
        let shape = q.shape().to_vec();
        let (r, h) = (rows.len() as i32, shape[1]);
        assert!(shape.len() == 3 && shape[0] == r && shape[2] == D && h % 16 == 0 && q.dtype() == Dtype::Bfloat16);
        assert!(!slots.is_empty() && slots.len() <= SLOTS && (1..=LAUNCH_MAX_SPLITS).contains(&splits));
        let stride = if stacked.is_some() { 5 } else { 4 };
        let mut rv = Vec::with_capacity(stride * rows.len());
        for (i, row) in rows.iter().enumerate() {
            assert!((row.slot as usize) < slots.len());
            rv.extend_from_slice(&[row.kpos, row.slot, if k > 0 { row.nc } else { 0 }, row.trow]);
            if let Some((_, off)) = stacked {
                rv.push(off[i]);
            }
        }
        let rows_a = Array::from_slice(&rv, &[stride as i32 * r]);
        let meta = Array::from_slice(&[window, cap], &[2]);
        let scal = Array::from_slice(&[scale], &[1]);
        let mut inputs: Vec<&Array> = vec![q, &rows_a, &meta, &scal];
        let at = |s: usize| &slots[if s < slots.len() { s } else { 0 }]; // a slot no row names repeats the first
        let ring_of = |s: usize| match stacked {
            Some((ring, _)) => ring,
            None => at(s).ring,
        };
        for s in 0..SLOTS {
            inputs.push(ring_of(s));
        }
        for s in 0..SLOTS {
            inputs.push(if k > 0 { at(s).comp.expect("compressed rows") } else { ring_of(s) });
        }
        for s in 0..SLOTS {
            inputs.push(if k > 0 { at(s).topk.expect("picks") } else { &rows_a });
        }
        let mut out = (if stacked.is_some() { &self.partials_stacked } else { &self.partials }).apply(
            &inputs,
            &Launch {
                outputs: &[(&[r, h, splits, D], Dtype::Float32), (&[r, h, splits], Dtype::Float32), (&[r, h, splits], Dtype::Float32)],
                grid: [h / 16 * 128, r, splits],
                threadgroup: [128, 1, 1],
                ints: &[("S", splits), ("K", k), ("H", h)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[],
            },
        )?;
        let l = out.pop().unwrap();
        let m = out.pop().unwrap();
        let acc = out.pop().unwrap();
        Ok(Partials { acc, m, l, splits })
    }

    /// `partials` for a prompt's rows `q` ([rows, heads, 512], bf16): row i at position `pos[i]`, its window read straight
    /// from `kv` (the prompt's key rows, the first at position `first`), its picks row i of `topk` over `comp` (`nc`
    /// rows). The same arithmetic on the same values as the ring path (`attn_rows_wide.metal`).
    #[allow(clippy::too_many_arguments)]
    pub fn partials_wide(&self, q: &Array, pos: &[i32], kv: &Array, first: i32, comp: Option<&Array>, topk: Option<&Array>, nc: i32, k: i32, window: i32, scale: f32, splits: i32) -> Result<Partials, Exception> {
        let shape = q.shape().to_vec();
        let (r, h) = (shape[0], shape[1]);
        assert!(shape.len() == 3 && shape[0] == pos.len() as i32 && shape[2] == D && h % 16 == 0 && q.dtype() == Dtype::Bfloat16 && kv.dtype() == Dtype::Bfloat16);
        assert!((1..=LAUNCH_MAX_SPLITS).contains(&splits));
        let mut rv = Vec::with_capacity(4 * pos.len());
        for (i, &p) in pos.iter().enumerate() {
            rv.extend_from_slice(&[p, 0, if k > 0 { nc } else { 0 }, i as i32]);
        }
        let rows_a = Array::from_slice(&rv, &[4 * r]);
        let meta = Array::from_slice(&[window, 0, first], &[3]);
        let scal = Array::from_slice(&[scale], &[1]);
        let comp_in = if k > 0 { comp.expect("compressed rows") } else { kv };
        let topk_in = if k > 0 { topk.expect("picks") } else { &rows_a };
        let mut out = self.partials_wide.apply(
            &[q, &rows_a, &meta, &scal, kv, comp_in, topk_in],
            &Launch {
                outputs: &[(&[r, h, splits, D], Dtype::Float32), (&[r, h, splits], Dtype::Float32), (&[r, h, splits], Dtype::Float32)],
                grid: [h / 16 * 128, r, splits],
                threadgroup: [128, 1, 1],
                ints: &[("S", splits), ("K", k), ("H", h)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[],
            },
        )?;
        let l = out.pop().unwrap();
        let m = out.pop().unwrap();
        let acc = out.pop().unwrap();
        Ok(Partials { acc, m, l, splits })
    }

    /// `partials_wide` and `merge` in one pass (`attn_rows_flash.metal`): the heads `[rows, heads, 512]` of a prompt's rows,
    /// the sink added and the rotated tail turned back by each row's position (`inverse`), as `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn rows_flash(&self, q: &Array, pos: &[i32], kv: &Array, first: i32, comp: Option<&Array>, topk: Option<&Array>, nc: i32, k: i32, window: i32, scale: f32, splits: i32, sink: &Array, inverse: Option<(&Array, i32)>, out: Dtype) -> Result<Array, Exception> {
        let shape = q.shape().to_vec();
        let (r, h) = (shape[0], shape[1]);
        assert!(shape.len() == 3 && shape[0] == pos.len() as i32 && shape[2] == D && h % 16 == 0 && q.dtype() == Dtype::Bfloat16 && kv.dtype() == Dtype::Bfloat16);
        assert!((1..=LAUNCH_MAX_SPLITS).contains(&splits));
        let mut rv = Vec::with_capacity(4 * pos.len());
        for (i, &p) in pos.iter().enumerate() {
            rv.extend_from_slice(&[p, 0, if k > 0 { nc } else { 0 }, i as i32]);
        }
        let rows_a = Array::from_slice(&rv, &[4 * r]);
        let meta = Array::from_slice(&[window, 0, first], &[3]);
        let scal = Array::from_slice(&[scale], &[1]);
        let comp_in = if k > 0 { comp.expect("compressed rows") } else { kv };
        let topk_in = if k > 0 { topk.expect("picks") } else { &rows_a };
        let none = Array::from_slice(&[0.0f32], &[1]);
        let (periods, rd) = match inverse {
            Some((p, rd)) => (p, rd),
            None => (&none, 0),
        };
        let y = self.rows_flash.apply(
            &[q, &rows_a, &meta, &scal, kv, comp_in, topk_in, sink, periods],
            &Launch {
                outputs: &[(&[r, h, D], out)],
                grid: [h / 16 * 128, r, 1],
                threadgroup: [128, 1, 1],
                ints: &[("S", splits), ("K", k), ("H", h), ("RD", rd)],
                dtypes: &[("T", Dtype::Bfloat16), ("OT", out)],
                bools: &[],
            },
        )?;
        Ok(y[0].clone())
    }

    /// The heads `[rows, heads, 512]` from the partials: `sink` is the heads' sink logit (`[heads]`, f32); `inverse`
    /// gives the rotary periods and the rotated tail's width to turn each row back by its `rpos`.
    pub fn merge(&self, p: &Partials, rows: &[AttnRow], sink: &Array, inverse: Option<(&Array, i32)>, out: Dtype) -> Result<Array, Exception> {
        let shape = p.m.shape().to_vec();
        let (r, h) = (shape[0], shape[1]);
        let rpos: Vec<i32> = rows.iter().map(|x| x.rpos).collect();
        let rpos = Array::from_slice(&rpos, &[r]);
        let none = Array::from_slice(&[0.0f32], &[1]);
        let (periods, rd) = match inverse {
            Some((p, rd)) => (p, rd),
            None => (&none, 0),
        };
        let y = self.merge.apply(
            &[&p.acc, &p.m, &p.l, sink, &rpos, periods],
            &Launch {
                outputs: &[(&[r, h, D], out)],
                grid: [D, h, r],
                threadgroup: [D, 1, 1],
                ints: &[("D", D), ("S", p.splits), ("RD", rd)],
                dtypes: &[("OT", out)],
                bools: &[],
            },
        )?;
        Ok(y[0].clone())
    }

    /// Partials and merge: the heads of every row.
    #[allow(clippy::too_many_arguments)]
    pub fn heads(&self, q: &Array, rows: &[AttnRow], slots: &[Slot], k: i32, window: i32, cap: i32, scale: f32, splits: i32, sink: &Array, inverse: Option<(&Array, i32)>) -> Result<Array, Exception> {
        let p = self.partials(q, rows, slots, k, window, cap, scale, splits)?;
        self.merge(&p, rows, sink, inverse, q.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    /// Verifies `attn_rows_wide.metal` and `attn_rows_flash.metal` handle `first > 0` (`old == None`,
    /// SWA Bounded Replay boundary condition where `pos - window + 1 < first`) without out-of-bounds reads,
    /// matching exact masked attention over `kv[0 ..= pos - first]` plus global compressed picks `comp`.
    #[test]
    fn wide_and_flash_respect_nonzero_first_floor_for_swa_replay() {
        let fa = FusedAttn::new().unwrap();
        let (t, h, d, window, first, nc, k) = (160i32, 16i32, D, 128i32, 4096i32, 64i32, 16i32);
        let scale = (d as f64).powf(-0.5) as f32;
        let q = Array::from_slice(
            &(0..(t * h * d) as usize).map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.01).collect::<Vec<_>>(),
            &[t, h, d],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let kv = Array::from_slice(
            &(0..(t * d) as usize).map(|i| (((i * 29) % 97) as f32 - 48.0) * 0.01).collect::<Vec<_>>(),
            &[t, d],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let comp = Array::from_slice(
            &(0..(nc * d) as usize).map(|i| (((i * 31) % 89) as f32 - 44.0) * 0.01).collect::<Vec<_>>(),
            &[nc, d],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let topk_v: Vec<i32> = (0..t).flat_map(|r| (0..k).map(move |j| (r + j) % nc)).collect();
        let topk = Array::from_slice(&topk_v, &[t, k]);
        let sink = Array::from_slice(&vec![-2.0f32; h as usize], &[h]);
        let pos: Vec<i32> = (0..t).map(|i| first + i).collect();
        let rows: Vec<AttnRow> = (0..t).map(|i| AttnRow { kpos: first + i, rpos: first + i, slot: 0, nc, trow: i }).collect();
        let splits = fewest_splits(window + k).unwrap();

        let p = fa.partials_wide(&q, &pos, &kv, first, Some(&comp), Some(&topk), nc, k, window, scale, splits).unwrap();
        let o_wide = fa.merge(&p, &rows, &sink, None, Dtype::Float32).unwrap();
        let o_flash = fa.rows_flash(&q, &pos, &kv, first, Some(&comp), Some(&topk), nc, k, window, scale, splits, &sink, None, Dtype::Float32).unwrap();

        // Exact reference at row 0 (nw = 1: only key 0!) and row 50 (nw = 51 < 128) and row 150 (nw = 128 full window).
        mlx_rs::transforms::eval([&q, &kv, &comp, &o_wide, &o_flash]).unwrap();
        let qf = q.as_dtype(Dtype::Float32).unwrap();
        let kvf = kv.as_dtype(Dtype::Float32).unwrap();
        let compf = comp.as_dtype(Dtype::Float32).unwrap();
        for &r in &[0i32, 50, 150] {
            let p_at = first + r;
            let lo = first.max(p_at - window + 1);
            let kw = kvf.index((lo - first..p_at - first + 1, ..)); // [nw, d]
            let picks_r: Vec<i32> = (0..k).map(|j| (r + j) % nc).collect();
            let kc = compf.take_axis(Array::from_slice(&picks_r, &[k]), 0).unwrap(); // [k, d]
            let keys = mlx_rs::ops::concatenate_axis(&[kw, kc], 0).unwrap(); // [nw + k, d]
            let qr = qf.index((r, .., ..)); // [h, d]
            let scores = qr.matmul(keys.t()).unwrap().multiply(Array::from_slice(&[scale], &[1])).unwrap(); // [h, nw + k]
            let sink_col = sink.reshape(&[h, 1]).unwrap();
            let all_logits = mlx_rs::ops::concatenate_axis(&[scores, sink_col], 1).unwrap();
            let probs = mlx_rs::ops::softmax_axis(&all_logits, 1, None).unwrap();
            let p_keys = probs.index((.., ..keys.shape()[0]));
            let expected = p_keys.matmul(&keys).unwrap(); // [h, d]

            let got_w = o_wide.index((r, .., ..));
            let got_f = o_flash.index((r, .., ..));
            let err_w = expected.subtract(&got_w).unwrap().abs().unwrap().max(None).unwrap();
            let err_f = expected.subtract(&got_f).unwrap().abs().unwrap().max(None).unwrap();
            mlx_rs::transforms::eval([&err_w, &err_f]).unwrap();
            assert!(err_w.item::<f32>() < 1e-3, "wide row {r} (first={first}) err={}", err_w.item::<f32>());
            assert!(err_f.item::<f32>() < 1e-3, "flash row {r} (first={first}) err={}", err_f.item::<f32>());
        }
    }

    /// ADR 0007 Phase 1/3 Exit Gate (`--active-sparse-probe` equivalent):
    /// Verifies 32 hybrid (Tier A NVFP4 RAM + Tier B Paged NVMe + L1 tail + masked -1 picks +
    /// multi-query MTP q=1..4) attention cases match pure-L1 BF16 `FusedAttn::heads` with
    /// `max_diff == 0.000000` (exact 0-bit-diff!).
    #[test]
    fn active_sparse_probe_32_cases_zero_diff() {
        use ominix_ops::active_kv::{ActiveTieredRows, PagedNvmeKvStore};
        use std::sync::Arc;

        let fa = FusedAttn::new().unwrap();
        let dir = std::env::temp_dir().join(format!("dsv41_active_probe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PagedNvmeKvStore::new(&dir, 64 << 20, 4 << 20, 4).unwrap();

        let (h, d, window, cap, k) = (16i32, 512i32, 128i32, 144i32, 64i32);
        let scale = (d as f64).powf(-0.5) as f32;
        let sink = Array::from_slice(&vec![-2.0f32; h as usize], &[h]);
        let splits = splits_for(window + k).unwrap();

        let ring = Array::from_slice(
            &(0..(cap * d) as usize).map(|i| (((i * 23) % 83) as f32 - 41.0) * 0.01).collect::<Vec<_>>(),
            &[cap, d],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();

        for case in 0..32usize {
            let total_rows = (128 + (case % 4) * 64) as i32; // 128..320 rows
            let q_rows = (1 + (case % 4)) as i32;            // 1..4 MTP query rows
            let spill_nvme = (case >= 16) && (total_rows >= 192);

            // Build NVFP4-quantized KV rows matching DS4F forward `quantize_activation_fp4(..., 16, true)`
            let raw = Array::from_slice(
                &(0..(total_rows * d) as usize)
                    .map(|i| (((i.wrapping_mul(37 + case * 7)) % 97) as f32 - 48.0) * 0.03)
                    .collect::<Vec<_>>(),
                &[total_rows, d],
            )
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
            let comp_ref = crate::quant::quantize_activation_fp4(&raw, 16, true)
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();

            let q = Array::from_slice(
                &(0..(q_rows * h * d) as usize)
                    .map(|i| (((i.wrapping_mul(17 + case)) % 67) as f32 - 33.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[q_rows, h, d],
            )
            .as_dtype(Dtype::Bfloat16)
            .unwrap();

            // Deterministic picks covering Tier B, Tier A, L1 tail, duplicates, and -1 masked padding
            let mut picks = vec![-1i32; (q_rows * k) as usize];
            for qr in 0..q_rows as usize {
                let valid = if case % 5 == 0 { (k as usize) / 2 } else { k as usize };
                for j in 0..valid {
                    picks[qr * (k as usize) + j] = ((qr * 19 + j * 7 + case * 11) % (total_rows as usize)) as i32;
                }
            }
            let topk_ref = Array::from_slice(&picks, &[q_rows, k]);

            // Reference Pure-L1 attention
            let rows_ref: Vec<AttnRow> = (0..q_rows)
                .map(|r| AttnRow { kpos: 300 + r, rpos: 300 + r, slot: 0, nc: total_rows, trow: r })
                .collect();
            let out_ref = fa
                .heads(
                    &q,
                    &rows_ref,
                    &[Slot { ring: &ring, comp: Some(&comp_ref), topk: Some(&topk_ref) }],
                    k,
                    window,
                    cap,
                    scale,
                    splits,
                    &sink,
                    None,
                )
                .unwrap();

            // ADR 0007 Active Tiered (Tier A NVFP4 RAM + optional Tier B NVMe + L1 hot tail)
            let mut tiered = ActiveTieredRows::new(d, 0, (case % 4) as u16, Some(Arc::clone(&store)));
            tiered.append(&comp_ref, None).unwrap();
            let _ = tiered.maybe_spill_to_tier_a(32, 32).unwrap();
            if spill_nvme {
                let _ = tiered.spill_tier_a_to_nvme(32).unwrap();
                if case % 2 == 0 {
                    // Force cold NVMe F_NOCACHE pread on half of Tier B cases
                    store.hot_cache().evict_session(tiered.session_id);
                }
            }
            let (g_comp, _, g_topk) = tiered.gather_sparse(&topk_ref, None).unwrap();
            let nc_g = g_comp.shape()[0];
            let rows_g: Vec<AttnRow> = (0..q_rows)
                .map(|r| AttnRow { kpos: 300 + r, rpos: 300 + r, slot: 0, nc: nc_g, trow: r })
                .collect();
            let out_g = fa
                .heads(
                    &q,
                    &rows_g,
                    &[Slot { ring: &ring, comp: Some(&g_comp), topk: Some(&g_topk) }],
                    k,
                    window,
                    cap,
                    scale,
                    splits,
                    &sink,
                    None,
                )
                .unwrap();

            let diff = out_ref
                .as_dtype(Dtype::Float32)
                .unwrap()
                .subtract(&out_g.as_dtype(Dtype::Float32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap();
            diff.eval().unwrap();
            let max_diff = diff.item::<f32>();
            assert_eq!(
                max_diff, 0.0,
                "ADR 0007 active sparse probe failed on case {case} (nvme={spill_nvme}, q={q_rows}, rows={total_rows}): max_diff={max_diff}"
            );
            store.release_session(tiered.session_id);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
