//! Pre-allocated, O(1) rollback-capable Dual-Bank Loop KV & Lightning Indexer caches for GLM-5.4.
//!
//! Memory layout at 1M context:
//! - 78 physical full KV banks (`full_layers[0..78]`): 512 + 64 = 576 BF16 dims/tok
//! - 28 Cycle-1 compact SWA tail KV banks (`swa_layers[0..28]`): retains only the trailing
//!   `loop_swa_window + ROLLBACK_MARGIN` (~160) tokens (~5 MB total across all 28 layers!)
//!   instead of full context, with O(1) lossless MTP speculative rollback!
//! - 21 full Lightning Indexer banks + Layer 78 MTP bank.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

const STEP_ALLOC: i32 = 256;
/// Extra historical tokens retained in Cycle-1 SWA caches so shared system-prompt cloning
/// and multi-KB tool-call rollbacks stay lossless while keeping SWA RAM compact on 40K-100K sessions.
const SWA_ROLLBACK_MARGIN: i32 = 16_384;

/// Full-context KV + optional WHT Lightning Indexer cache for one physical layer.
///
/// ADR 0007 extension: when `OMINIX_ACTIVE_FP4_KV=1` / `GLM54_ACTIVE_FP4_KV=1` (or `*_ACTIVE_NVME_KV_DIR`)
/// is active and context exceeds the hot BF16 tail window, `kv_latent` (512 dims) spills into Tier A
/// NVFP4 `gs=16` RAM (`288 B/row`) while `k_pe` (64 dims) stays lossless BF16 (`128 B/row`) ->
/// `416 B/row` (`2.77×` reduction: `87.75 GiB -> 31.7 GiB / 1M`!), and optionally overflows oldest
/// pages to Tier B Paged NVMe (`PagedNvmeKvStore`). Pure-L1 sessions incur zero overhead.
pub struct LayerCache {
    pub kv_latent: Option<Array>,
    pub k_pe: Option<Array>,
    pub idx_k: Option<Array>,
    pub tiered: Option<ominix_ops::active_kv::ActiveTieredRows>,
    pub group_idx: u16,
    pub offset: i32,
    pub idx_offset: i32,
    pub has_indexer: bool,
}

impl LayerCache {
    pub fn new(has_indexer: bool) -> Self {
        Self::new_in_group(has_indexer, 0)
    }

    pub fn new_in_group(has_indexer: bool, group_idx: u16) -> Self {
        Self {
            kv_latent: None,
            k_pe: None,
            idx_k: None,
            tiered: None,
            group_idx,
            offset: 0,
            idx_offset: 0,
            has_indexer,
        }
    }

    #[inline]
    pub fn is_pure_l1(&self) -> bool {
        self.tiered.as_ref().is_none_or(|t| t.is_pure_l1())
    }

    pub fn reset(&mut self) {
        if let Some(ref t) = self.tiered {
            if let Some(ref s) = t.nvme_store {
                s.release_session(t.session_id);
            }
        }
        self.kv_latent = None;
        self.k_pe = None;
        self.idx_k = None;
        self.tiered = None;
        self.offset = 0;
        self.idx_offset = 0;
    }

    /// O(1) lossless rollback used after MTP speculative verification.
    pub fn truncate(&mut self, new_offset: i32) {
        let clamped = new_offset.max(0).min(self.offset);
        if let Some(ref mut tr) = self.tiered {
            tr.cut(clamped);
            self.offset = tr.used;
        } else {
            self.offset = clamped;
        }
        if self.has_indexer {
            self.idx_offset = self.offset.min(self.idx_offset);
        }
    }

    /// Materializes contiguous `[1, 1, offset, D]` BF16 `(kv_latent, k_pe)` across L1 / Tier A / Tier B.
    pub fn materialize_mla_4d(&self) -> Result<Option<(Array, Array)>, Exception> {
        if self.offset == 0 {
            return Ok(None);
        }
        if let Some(ref tr) = self.tiered {
            let Some(kv_2d) = tr.materialize_bf16()? else {
                return Ok(None);
            };
            let kpe_2d = tr.materialize_kpe_bf16()?;
            let n = kv_2d.shape()[0];
            let d_kv = kv_2d.shape()[1];
            let d_pe = kpe_2d.shape()[1];
            return Ok(Some((
                kv_2d.reshape(&[1, 1, n, d_kv])?,
                kpe_2d.reshape(&[1, 1, n, d_pe])?,
            )));
        }
        let (Some(kv), Some(pe)) = (&self.kv_latent, &self.k_pe) else {
            return Ok(None);
        };
        Ok(Some((
            kv.index((.., .., ..self.offset, ..)),
            pe.index((.., .., ..self.offset, ..)),
        )))
    }

    pub fn clone_prefix(&self, keep: i32) -> Result<Option<Self>, Exception> {
        if keep <= 0 || self.offset < keep {
            return Ok(None);
        }
        let (old_kv, old_pe) = match self.materialize_mla_4d()? {
            Some(pair) => pair,
            None => return Ok(None),
        };
        if self.has_indexer && (self.idx_offset < keep || self.idx_k.is_none()) {
            return Ok(None);
        }

        let new_cap = ((keep / STEP_ALLOC) + 1) * STEP_ALLOC;
        let pad_len = new_cap - keep;
        let b = old_kv.shape()[0];
        let d_kv = old_kv.shape()[3];
        let d_pe = old_pe.shape()[3];

        let kv_valid = old_kv.index((.., .., ..keep, ..));
        let pe_valid = old_pe.index((.., .., ..keep, ..));
        let kv_pad = mlx_rs::ops::zeros_dtype(&[b, 1, pad_len, d_kv], Dtype::Bfloat16)?;
        let pe_pad = mlx_rs::ops::zeros_dtype(&[b, 1, pad_len, d_pe], Dtype::Bfloat16)?;
        let kv_buf = mlx_rs::ops::concatenate_axis(&[&kv_valid, &kv_pad], 2)?;
        let pe_buf = mlx_rs::ops::concatenate_axis(&[&pe_valid, &pe_pad], 2)?;

        let idx_k = if self.has_indexer {
            let old_ik = self.idx_k.as_ref().unwrap();
            let d_ik = old_ik.shape()[3];
            let ik_valid = old_ik.index((.., .., ..keep, ..));
            let ik_pad = mlx_rs::ops::zeros_dtype(&[b, 1, pad_len, d_ik], Dtype::Bfloat16)?;
            Some(mlx_rs::ops::concatenate_axis(&[&ik_valid, &ik_pad], 2)?)
        } else {
            None
        };

        Ok(Some(Self {
            kv_latent: Some(kv_buf),
            k_pe: Some(pe_buf),
            idx_k,
            tiered: None,
            group_idx: self.group_idx,
            offset: keep,
            idx_offset: if self.has_indexer { keep } else { 0 },
            has_indexer: self.has_indexer,
        }))
    }

    /// ADR 0007 tiered MLA update: stays 100% Pure-L1 returning `Some((all_kv, all_kpe))` when
    /// active sparse KV is off or below the spill threshold; once promoted into Tier A/B, returns
    /// `None` so sparse decode gathers only Top-2048 rows without materializing the full cache.
    pub fn update_mla_tiered(
        &mut self,
        new_kv: &Array,
        new_kpe: &Array,
    ) -> Result<Option<(Array, Array)>, Exception> {
        use ominix_ops::active_kv::{
            active_fp4_enabled, active_hot_tail_rows, active_spill_block_rows,
            force_active_sparse_kv, global_active_nvme_store, ActiveTieredRows,
        };
        let b = new_kv.shape()[0];
        let l = new_kv.shape()[2];
        let d_kv = new_kv.shape()[3];
        let d_pe = new_kpe.shape()[3];
        let active_on = b == 1 && d_kv % 16 == 0 && (active_fp4_enabled() || self.tiered.is_some());
        let hot_tail = active_hot_tail_rows();
        let block_rows = active_spill_block_rows();

        if !active_on || (self.tiered.is_none() && self.offset + l < hot_tail + block_rows) {
            return self.update_mla(new_kv, new_kpe).map(Some);
        }

        if self.tiered.is_none() {
            let store = global_active_nvme_store();
            let mut tr = ActiveTieredRows::new(d_kv, d_pe, self.group_idx, store);
            if self.offset > 0 {
                if let (Some(kv), Some(pe)) = (self.kv_latent.take(), self.k_pe.take()) {
                    let kv_2d = kv.index((0, 0, ..self.offset, ..));
                    let pe_2d = pe.index((0, 0, ..self.offset, ..));
                    tr.append(&kv_2d, Some(&pe_2d))?;
                }
            }
            self.kv_latent = None;
            self.k_pe = None;
            self.tiered = Some(tr);
        }

        let tr = self.tiered.as_mut().expect("tiered initialized");
        let new_kv_2d = new_kv.reshape(&[l, d_kv])?;
        let new_pe_2d = new_kpe.reshape(&[l, d_pe])?;
        tr.append(&new_kv_2d, Some(&new_pe_2d))?;
        tr.maybe_spill_to_tier_a(hot_tail, block_rows)?;
        if tr.nvme_store.is_some() {
            let max_tier_a_rows = if force_active_sparse_kv() {
                block_rows
            } else {
                std::env::var("GLM54_ACTIVE_TIER_A_MAX_ROWS")
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .unwrap_or(8_192)
            };
            let _ = tr.spill_tier_a_to_nvme(max_tier_a_rows)?;
        }
        self.offset = tr.used;
        Ok(None)
    }

    /// Gathers ONLY the selected `[l, k_sel]` Top-K rows from Tier A NVFP4 RAM / Tier B NVMe
    /// into `[l, 1, k_sel, d_kv]` and `[l, 1, k_sel, d_pe]` BF16 arrays.
    pub fn gather_sparse_mla(
        &self,
        idx_2d: &Array,
        l: i32,
        k_sel: i32,
        d_kv: i32,
        d_pe: i32,
    ) -> Result<(Array, Array), Exception> {
        let tr = self
            .tiered
            .as_ref()
            .ok_or_else(|| Exception::custom("gather_sparse_mla called on non-tiered LayerCache"))?;
        let (g_kv, g_kpe_opt, rem) = tr.gather_sparse(idx_2d, None)?;
        let g_kpe = g_kpe_opt.ok_or_else(|| Exception::custom("missing k_pe in tiered gather"))?;
        if tr.nvme_rows == 0 {
            // Tier A fast path: g_kv is already [l*k_sel, d_kv], g_kpe is [l*k_sel, d_pe]!
            Ok((
                g_kv.reshape(&[l, 1, k_sel, d_kv])?,
                g_kpe.reshape(&[l, 1, k_sel, d_pe])?,
            ))
        } else {
            // Tier B deduped path: gather unique rows by remapped indices [l, k_sel]
            let safe = mlx_rs::ops::maximum(&rem, &Array::from_int(0))?.reshape(&[l * k_sel])?;
            let kv_sel = g_kv.take_axis(&safe, 0)?.reshape(&[l, 1, k_sel, d_kv])?;
            let kpe_sel = g_kpe.take_axis(&safe, 0)?.reshape(&[l, 1, k_sel, d_pe])?;
            Ok((kv_sel, kpe_sel))
        }
    }

    pub fn update_mla(&mut self, new_kv: &Array, new_kpe: &Array) -> Result<(Array, Array), Exception> {
        let b = new_kv.shape()[0];
        let l = new_kv.shape()[2];
        let d_kv = new_kv.shape()[3];
        let d_pe = new_kpe.shape()[3];
        let prev = self.offset;
        let next = prev + l;

        let need_grow = match &self.kv_latent {
            None => true,
            Some(buf) => next > buf.shape()[2],
        };

        if need_grow {
            let new_cap = ((next + STEP_ALLOC - 1) / STEP_ALLOC) * STEP_ALLOC;
            let mut kv_buf = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap, d_kv], Dtype::Bfloat16)?;
            let mut pe_buf = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap, d_pe], Dtype::Bfloat16)?;
            if prev > 0 {
                if let (Some(old_kv), Some(old_pe)) = (&self.kv_latent, &self.k_pe) {
                    let old_kv_valid = old_kv.index((.., .., ..prev, ..));
                    let old_pe_valid = old_pe.index((.., .., ..prev, ..));
                    let kv_pad = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap - prev, d_kv], Dtype::Bfloat16)?;
                    let pe_pad = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap - prev, d_pe], Dtype::Bfloat16)?;
                    kv_buf = mlx_rs::ops::concatenate_axis(&[&old_kv_valid, &kv_pad], 2)?;
                    pe_buf = mlx_rs::ops::concatenate_axis(&[&old_pe_valid, &pe_pad], 2)?;
                }
            }
            self.kv_latent = Some(kv_buf);
            self.k_pe = Some(pe_buf);
        }

        let old_kv = self.kv_latent.take().unwrap();
        let old_pe = self.k_pe.take().unwrap();
        let new_kv_bf = if new_kv.dtype() == Dtype::Bfloat16 {
            new_kv.clone()
        } else {
            new_kv.as_dtype(Dtype::Bfloat16)?
        };
        let new_pe_bf = if new_kpe.dtype() == Dtype::Bfloat16 {
            new_kpe.clone()
        } else {
            new_kpe.as_dtype(Dtype::Bfloat16)?
        };

        let upd_kv = slice_update_axis2(&old_kv, &new_kv_bf, prev)?;
        let upd_pe = slice_update_axis2(&old_pe, &new_pe_bf, prev)?;
        drop(old_kv);
        drop(old_pe);
        self.offset = next;
        let out_kv = upd_kv.index((.., .., ..next, ..));
        let out_pe = upd_pe.index((.., .., ..next, ..));
        self.kv_latent = Some(upd_kv);
        self.k_pe = Some(upd_pe);

        Ok((out_kv, out_pe))
    }

    pub fn update_indexer(&mut self, new_ik: &Array) -> Result<Array, Exception> {
        let b = new_ik.shape()[0];
        let l = new_ik.shape()[2];
        let d_ik = new_ik.shape()[3];
        let prev = self.idx_offset;
        let next = prev + l;

        let need_grow = match &self.idx_k {
            None => true,
            Some(buf) => next > buf.shape()[2],
        };

        if need_grow {
            let new_cap = ((next + STEP_ALLOC - 1) / STEP_ALLOC) * STEP_ALLOC;
            let mut ik_buf = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap, d_ik], Dtype::Bfloat16)?;
            if prev > 0 {
                if let Some(old_ik) = &self.idx_k {
                    let valid = old_ik.index((.., .., ..prev, ..));
                    let pad = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap - prev, d_ik], Dtype::Bfloat16)?;
                    ik_buf = mlx_rs::ops::concatenate_axis(&[&valid, &pad], 2)?;
                }
            }
            self.idx_k = Some(ik_buf);
        }

        let old_ik = self.idx_k.take().unwrap();
        let new_ik_bf = if new_ik.dtype() == Dtype::Bfloat16 {
            new_ik.clone()
        } else {
            new_ik.as_dtype(Dtype::Bfloat16)?
        };
        let upd_ik = slice_update_axis2(&old_ik, &new_ik_bf, prev)?;
        drop(old_ik);
        self.idx_offset = next;
        let out_ik = upd_ik.index((.., .., ..next, ..));
        self.idx_k = Some(upd_ik);
        Ok(out_ik)
    }
}

/// Compact contiguous sliding-tail KV cache for Cycle-1+ SWA Bank B (`loop_swa_window = 128`).
///
/// Stores logical sequence positions `[start_pos .. offset)` contiguously in buffer indices
/// `[0 .. offset - start_pos)`. Automatically compacts when capacity fills while always retaining
/// `swa_window - 1 + SWA_ROLLBACK_MARGIN` historical positions so O(1) MTP rollback is 100% lossless!
pub struct SwaLayerCache {
    pub kv_latent: Option<Array>,
    pub k_pe: Option<Array>,
    pub swa_window: i32,
    pub start_pos: i32,
    pub offset: i32,
}

impl SwaLayerCache {
    pub fn new(swa_window: i32) -> Self {
        Self {
            kv_latent: None,
            k_pe: None,
            swa_window: swa_window.max(1),
            start_pos: 0,
            offset: 0,
        }
    }

    pub fn reset(&mut self) {
        self.kv_latent = None;
        self.k_pe = None;
        self.start_pos = 0;
        self.offset = 0;
    }

    /// O(1) lossless rollback (valid for any rollback within `offset - start_pos`, guaranteed >= `SWA_ROLLBACK_MARGIN`).
    pub fn truncate(&mut self, new_offset: i32) {
        if new_offset <= 0 {
            self.reset();
            return;
        }
        let clamped = new_offset.min(self.offset);
        if clamped < self.start_pos {
            // Should only happen on explicit external prefix-reset below SWA tail; caller must re-prefill.
            self.reset();
        } else {
            self.offset = clamped;
        }
    }

    /// Whether `truncate(keep)` / `clone_prefix(keep)` can losslessly preserve the full
    /// `swa_window` ending at `keep`.
    pub fn can_reuse_prefix(&self, keep: i32) -> bool {
        if keep <= 0 || self.offset < keep {
            return false;
        }
        let need_from = (keep - self.swa_window + 1).max(0);
        self.start_pos <= need_from
    }

    /// Clone only the active SWA tail ending at logical position `keep`.
    pub fn clone_prefix(&self, keep: i32) -> Result<Option<Self>, Exception> {
        if !self.can_reuse_prefix(keep) {
            return Ok(None);
        }
        let (Some(old_kv), Some(old_pe)) = (&self.kv_latent, &self.k_pe) else {
            return Ok(None);
        };

        let copy_from_pos = (keep - (self.swa_window - 1 + SWA_ROLLBACK_MARGIN)).max(self.start_pos);
        let rel_start = copy_from_pos - self.start_pos;
        let rel_end = keep - self.start_pos;
        let kept_len = rel_end - rel_start;
        let new_cap = (kept_len + self.swa_window + 128).max(STEP_ALLOC);
        let pad_len = new_cap - kept_len;

        let b = old_kv.shape()[0];
        let d_kv = old_kv.shape()[3];
        let d_pe = old_pe.shape()[3];

        let kv_valid = old_kv.index((.., .., rel_start..rel_end, ..));
        let pe_valid = old_pe.index((.., .., rel_start..rel_end, ..));
        let kv_pad = mlx_rs::ops::zeros_dtype(&[b, 1, pad_len, d_kv], Dtype::Bfloat16)?;
        let pe_pad = mlx_rs::ops::zeros_dtype(&[b, 1, pad_len, d_pe], Dtype::Bfloat16)?;
        let kv_buf = mlx_rs::ops::concatenate_axis(&[&kv_valid, &kv_pad], 2)?;
        let pe_buf = mlx_rs::ops::concatenate_axis(&[&pe_valid, &pe_pad], 2)?;

        Ok(Some(Self {
            kv_latent: Some(kv_buf),
            k_pe: Some(pe_buf),
            swa_window: self.swa_window,
            start_pos: copy_from_pos,
            offset: keep,
        }))
    }

    /// Append `new_kv [B, 1, L, D_kv]` and `new_kpe [B, 1, L, D_pe]` at logical positions `[prev .. prev + L)`.
    /// Returns `(win_kv, win_kpe, win_start_pos)` covering ONLY the exact needed SWA window
    /// `[max(0, prev - swa_window + 1) .. prev + L)`!
    pub fn update_swa(
        &mut self,
        new_kv: &Array,
        new_kpe: &Array,
    ) -> Result<(Array, Array, i32), Exception> {
        let b = new_kv.shape()[0];
        let l = new_kv.shape()[2];
        let d_kv = new_kv.shape()[3];
        let d_pe = new_kpe.shape()[3];
        let prev = self.offset;
        let next = prev + l;

        let rel_write = prev - self.start_pos;
        let need_realloc = match &self.kv_latent {
            None => true,
            Some(buf) => rel_write + l > buf.shape()[2],
        };

        if need_realloc {
            let keep_hist = (self.swa_window - 1 + SWA_ROLLBACK_MARGIN).max(0);
            let new_start = (prev - keep_hist).max(self.start_pos).max(0);
            let copied = prev - new_start;
            let min_cap = copied + l + STEP_ALLOC;
            let new_cap = ((min_cap + STEP_ALLOC - 1) / STEP_ALLOC) * STEP_ALLOC;

            let (kv_buf, pe_buf) = if copied > 0 {
                let old_kv = self.kv_latent.as_ref().unwrap();
                let old_pe = self.k_pe.as_ref().unwrap();
                let rs = new_start - self.start_pos;
                let re = prev - self.start_pos;
                let kv_v = old_kv.index((.., .., rs..re, ..));
                let pe_v = old_pe.index((.., .., rs..re, ..));
                let kv_p = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap - copied, d_kv], Dtype::Bfloat16)?;
                let pe_p = mlx_rs::ops::zeros_dtype(&[b, 1, new_cap - copied, d_pe], Dtype::Bfloat16)?;
                (
                    mlx_rs::ops::concatenate_axis(&[&kv_v, &kv_p], 2)?,
                    mlx_rs::ops::concatenate_axis(&[&pe_v, &pe_p], 2)?,
                )
            } else {
                (
                    mlx_rs::ops::zeros_dtype(&[b, 1, new_cap, d_kv], Dtype::Bfloat16)?,
                    mlx_rs::ops::zeros_dtype(&[b, 1, new_cap, d_pe], Dtype::Bfloat16)?,
                )
            };
            self.kv_latent = Some(kv_buf);
            self.k_pe = Some(pe_buf);
            self.start_pos = new_start;
        }

        let write_idx = prev - self.start_pos;
        let old_kv = self.kv_latent.take().unwrap();
        let old_pe = self.k_pe.take().unwrap();
        let new_kv_bf = if new_kv.dtype() == Dtype::Bfloat16 {
            new_kv.clone()
        } else {
            new_kv.as_dtype(Dtype::Bfloat16)?
        };
        let new_pe_bf = if new_kpe.dtype() == Dtype::Bfloat16 {
            new_kpe.clone()
        } else {
            new_kpe.as_dtype(Dtype::Bfloat16)?
        };

        let upd_kv = slice_update_axis2(&old_kv, &new_kv_bf, write_idx)?;
        let upd_pe = slice_update_axis2(&old_pe, &new_pe_bf, write_idx)?;
        drop(old_kv);
        drop(old_pe);
        self.offset = next;

        // Slice strictly the active sliding window needed by queries at [prev .. next)
        let win_start_pos = (prev - self.swa_window + 1).max(self.start_pos).max(0);
        let rel_win_start = win_start_pos - self.start_pos;
        let rel_win_end = next - self.start_pos;
        let out_kv = upd_kv.index((.., .., rel_win_start..rel_win_end, ..));
        let out_pe = upd_pe.index((.., .., rel_win_start..rel_win_end, ..));
        self.kv_latent = Some(upd_kv);
        self.k_pe = Some(upd_pe);

        Ok((out_kv, out_pe, win_start_pos))
    }
}

fn slice_update_axis2(dst: &Array, upd: &Array, start: i32) -> Result<Array, Exception> {
    let sh = dst.shape();
    let l = upd.shape()[2];
    let starts = [0i32, 0, start, 0];
    let stops = [sh[0], sh[1], start + l, sh[3]];
    let strides = [1i32, 1, 1, 1];
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_slice_update(
            &mut out,
            dst.as_ptr(),
            upd.as_ptr(),
            starts.as_ptr(),
            4,
            stops.as_ptr(),
            4,
            strides.as_ptr(),
            4,
            stream.as_ptr(),
        );
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_slice_update failed on KV cache"));
        }
        Ok(Array::from_ptr(out))
    }
}

/// Complete Dual-Bank Loop Cache for GLM-5.4:
/// - `full_layers[0..num_hidden_layers]`: Prelude + Loop Cycle-0 + Coda full KV & full Indexer banks
/// - `swa_layers[0..(loop_cycles - 1) * loop_layers]`: Compact SWA Bank B caches for Cycle 1+
/// - `mtp_layer`: Optional Layer 78 MTP KV & Indexer cache
/// - `rope_delta`: MRoPE position offset accumulated by multimodal vision grids
pub struct ModelCache {
    pub full_layers: Vec<LayerCache>,
    pub swa_layers: Vec<SwaLayerCache>,
    pub mtp_layer: Option<LayerCache>,
    pub rope_delta: i32,
}

impl ModelCache {
    pub fn new(
        indexer_flags: &[bool],
        num_swa_layers: usize,
        swa_window: i32,
        has_mtp: bool,
    ) -> Self {
        // Assign indexer-group IDs so layers sharing a full Lightning Indexer map to the same group (21 groups)
        let mut cur_group: u16 = 0;
        let mut full_layers = Vec::with_capacity(indexer_flags.len());
        for (i, &f) in indexer_flags.iter().enumerate() {
            if f && i > 0 {
                cur_group = cur_group.saturating_add(1);
            }
            full_layers.push(LayerCache::new_in_group(f, cur_group));
        }
        let swa_layers = (0..num_swa_layers)
            .map(|_| SwaLayerCache::new(swa_window))
            .collect();
        let mtp_layer = if has_mtp {
            Some(LayerCache::new_in_group(true, cur_group.saturating_add(1)))
        } else {
            None
        };
        Self {
            full_layers,
            swa_layers,
            mtp_layer,
            rope_delta: 0,
        }
    }

    pub fn offset(&self) -> i32 {
        self.full_layers.first().map_or(0, |c| c.offset)
    }

    pub fn mtp_offset(&self) -> i32 {
        self.mtp_layer.as_ref().map_or(0, |c| c.offset)
    }

    pub fn truncate_main(&mut self, new_offset: i32) {
        for c in &mut self.full_layers {
            c.truncate(new_offset);
        }
        for c in &mut self.swa_layers {
            c.truncate(new_offset);
        }
    }

    pub fn truncate_mtp(&mut self, new_offset: i32) {
        if let Some(c) = &mut self.mtp_layer {
            c.truncate(new_offset);
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.full_layers {
            c.reset();
        }
        for c in &mut self.swa_layers {
            c.reset();
        }
        if let Some(c) = &mut self.mtp_layer {
            c.reset();
        }
        self.rope_delta = 0;
    }

    pub fn eval_all(&self) -> Result<(), Exception> {
        let mut refs: Vec<&Array> =
            Vec::with_capacity(self.full_layers.len() * 3 + self.swa_layers.len() * 2 + 3);
        for c in &self.full_layers {
            if let Some(a) = &c.kv_latent {
                refs.push(a);
            }
            if let Some(a) = &c.k_pe {
                refs.push(a);
            }
            if let Some(tr) = &c.tiered {
                if let Some(a) = &tr.tier_a_packed {
                    refs.push(a);
                }
                if let Some(a) = &tr.tier_a_kpe {
                    refs.push(a);
                }
                if let Some(a) = &tr.hot_tail {
                    refs.push(a);
                }
                if let Some(a) = &tr.hot_tail_kpe {
                    refs.push(a);
                }
            }
            if let Some(a) = &c.idx_k {
                refs.push(a);
            }
        }
        for c in &self.swa_layers {
            if let Some(a) = &c.kv_latent {
                refs.push(a);
            }
            if let Some(a) = &c.k_pe {
                refs.push(a);
            }
        }
        if let Some(m) = &self.mtp_layer {
            if let Some(a) = &m.kv_latent {
                refs.push(a);
            }
            if let Some(a) = &m.k_pe {
                refs.push(a);
            }
            if let Some(a) = &m.idx_k {
                refs.push(a);
            }
        }
        if !refs.is_empty() {
            mlx_rs::transforms::eval(refs)?;
        }
        Ok(())
    }

    /// Check whether this cache can be safely truncated or cloned at `keep` tokens without
    /// losing Cycle-1 SWA window history, Lightning Indexer keys, or MTP cache entries.
    pub fn can_reuse_prefix(&self, keep: usize, use_mtp: bool) -> bool {
        if keep < 16 {
            return false;
        }
        let keep_i32 = keep as i32;
        for c in &self.full_layers {
            let has_kv = c.tiered.is_some() || (c.kv_latent.is_some() && c.k_pe.is_some());
            if c.offset < keep_i32 || !has_kv {
                return false;
            }
            if c.has_indexer && (c.idx_offset < keep_i32 || c.idx_k.is_none()) {
                return false;
            }
        }
        for c in &self.swa_layers {
            if !c.can_reuse_prefix(keep_i32) {
                return false;
            }
        }
        if use_mtp {
            if let Some(m) = &self.mtp_layer {
                if m.offset < keep_i32 || m.idx_offset < keep_i32 || m.kv_latent.is_none() {
                    return false;
                }
            }
        }
        true
    }

    /// Materialize a fresh owned `ModelCache` containing the first `keep` tokens.
    pub fn clone_prefix(&self, keep: usize, use_mtp: bool) -> Result<Option<Self>, Exception> {
        if keep < 16 {
            return Ok(None);
        }
        let keep_i32 = keep as i32;
        let mut full_layers = Vec::with_capacity(self.full_layers.len());
        for c in &self.full_layers {
            match c.clone_prefix(keep_i32)? {
                Some(cloned) => full_layers.push(cloned),
                None => return Ok(None),
            }
        }
        let mut swa_layers = Vec::with_capacity(self.swa_layers.len());
        for c in &self.swa_layers {
            match c.clone_prefix(keep_i32)? {
                Some(cloned) => swa_layers.push(cloned),
                None => return Ok(None),
            }
        }
        let mtp_layer = match &self.mtp_layer {
            Some(m) if use_mtp => match m.clone_prefix(keep_i32)? {
                Some(cloned) => Some(cloned),
                None => return Ok(None),
            },
            Some(_) => Some(LayerCache::new(true)),
            None => None,
        };
        let cloned = Self {
            full_layers,
            swa_layers,
            mtp_layer,
            rope_delta: self.rope_delta,
        };
        cloned.eval_all()?;
        Ok(Some(cloned))
    }

    /// ADR 0007 Phase 2: Extracts a compact Cold L2 NVMe snapshot (NVFP4 `gs=16` on `kv_latent`,
    /// lossless BF16 on `k_pe`, `idx_k`, SWA tail banks, and MTP layer).
    pub fn to_cold_snapshot(
        &self,
        model_tag: &str,
        tokens: Vec<i32>,
    ) -> Result<ominix_ops::kv_store::ColdSnapshot, Exception> {
        use ominix_ops::kv_store::*;
        let mut tensors = Vec::with_capacity(self.full_layers.len() * 3 + self.swa_layers.len() * 2 + 3);
        for (i, c) in self.full_layers.iter().enumerate() {
            if let Some((kv, pe)) = c.materialize_mla_4d()? {
                let rows = kv.shape()[2] as usize;
                let d_kv = kv.shape()[3] as usize;
                let d_pe = pe.shape()[3] as usize;
                tensors.push(encode_mlx_bf16_tensor(ROLE_KV_LATENT, i as u16, &kv, rows, d_kv, 0, true)?);
                tensors.push(encode_mlx_bf16_tensor(ROLE_K_PE, i as u16, &pe, rows, d_pe, 0, false)?);
            }
            if c.has_indexer && c.idx_offset > 0 {
                if let Some(ref ik) = c.idx_k {
                    let valid = ik.index((.., .., ..c.idx_offset, ..));
                    tensors.push(encode_mlx_bf16_tensor(
                        ROLE_IDX_K,
                        i as u16,
                        &valid,
                        c.idx_offset as usize,
                        ik.shape()[3] as usize,
                        0,
                        false,
                    )?);
                }
            }
        }
        for (i, s) in self.swa_layers.iter().enumerate() {
            let valid_len = (s.offset - s.start_pos).max(0) as usize;
            if valid_len > 0 {
                if let (Some(ref kv), Some(ref pe)) = (&s.kv_latent, &s.k_pe) {
                    let kv_v = kv.index((.., .., ..valid_len as i32, ..));
                    let pe_v = pe.index((.., .., ..valid_len as i32, ..));
                    tensors.push(encode_mlx_bf16_tensor(
                        ROLE_SWA_KV,
                        i as u16,
                        &kv_v,
                        valid_len,
                        kv.shape()[3] as usize,
                        s.start_pos,
                        false,
                    )?);
                    tensors.push(encode_mlx_bf16_tensor(
                        ROLE_SWA_KPE,
                        i as u16,
                        &pe_v,
                        valid_len,
                        pe.shape()[3] as usize,
                        s.offset,
                        false,
                    )?);
                }
            }
        }
        if let Some(ref m) = self.mtp_layer {
            if let Some((kv, pe)) = m.materialize_mla_4d()? {
                let rows = kv.shape()[2] as usize;
                tensors.push(encode_mlx_bf16_tensor(
                    ROLE_MTP_KV,
                    0,
                    &kv,
                    rows,
                    kv.shape()[3] as usize,
                    0,
                    true,
                )?);
                tensors.push(encode_mlx_bf16_tensor(
                    ROLE_MTP_KPE,
                    0,
                    &pe,
                    rows,
                    pe.shape()[3] as usize,
                    0,
                    false,
                )?);
            }
            if m.idx_offset > 0 {
                if let Some(ref ik) = m.idx_k {
                    let valid = ik.index((.., .., ..m.idx_offset, ..));
                    tensors.push(encode_mlx_bf16_tensor(
                        ROLE_MTP_IDX,
                        0,
                        &valid,
                        m.idx_offset as usize,
                        ik.shape()[3] as usize,
                        0,
                        false,
                    )?);
                }
            }
        }
        let hash = prefix_hash(model_tag, &tokens);
        Ok(ColdSnapshot {
            hash,
            model_tag: model_tag.to_string(),
            tokens,
            rope_delta: self.rope_delta,
            tensors,
        })
    }

    /// ADR 0007 Phase 2: Restores a `ModelCache` from a loaded Cold L2 NVMe snapshot.
    pub fn from_cold_snapshot(
        &mut self,
        snap: &ominix_ops::kv_store::ColdSnapshot,
    ) -> Result<(), Exception> {
        use ominix_ops::kv_store::*;
        self.reset();
        self.rope_delta = snap.rope_delta;
        for spec in &snap.tensors {
            let arr = decode_mlx_bf16_4d(spec)?;
            let l = spec.layer_idx as usize;
            let rows = spec.rows as i32;
            match spec.role {
                ROLE_KV_LATENT if l < self.full_layers.len() => {
                    self.full_layers[l].kv_latent = Some(arr);
                    self.full_layers[l].offset = rows;
                }
                ROLE_K_PE if l < self.full_layers.len() => {
                    self.full_layers[l].k_pe = Some(arr);
                }
                ROLE_IDX_K if l < self.full_layers.len() => {
                    self.full_layers[l].idx_k = Some(arr);
                    self.full_layers[l].idx_offset = rows;
                }
                ROLE_SWA_KV if l < self.swa_layers.len() => {
                    self.swa_layers[l].kv_latent = Some(arr);
                    self.swa_layers[l].start_pos = spec.aux_i32;
                }
                ROLE_SWA_KPE if l < self.swa_layers.len() => {
                    self.swa_layers[l].k_pe = Some(arr);
                    self.swa_layers[l].offset = spec.aux_i32;
                }
                ROLE_MTP_KV => {
                    if let Some(ref mut m) = self.mtp_layer {
                        m.kv_latent = Some(arr);
                        m.offset = rows;
                    }
                }
                ROLE_MTP_KPE => {
                    if let Some(ref mut m) = self.mtp_layer {
                        m.k_pe = Some(arr);
                    }
                }
                ROLE_MTP_IDX => {
                    if let Some(ref mut m) = self.mtp_layer {
                        m.idx_k = Some(arr);
                        m.idx_offset = rows;
                    }
                }
                _ => {}
            }
        }
        self.eval_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm54_layer_cache_tiered_sparse_gather_and_cold_snapshot_roundtrip() {
        use ominix_ops::active_kv::{ACTIVE_FP4_KV_SWITCH, FORCE_ACTIVE_SPARSE_SWITCH};
        use std::sync::atomic::Ordering;

        let prev_fp4 = ACTIVE_FP4_KV_SWITCH.swap(1, Ordering::Relaxed);
        let prev_force = FORCE_ACTIVE_SPARSE_SWITCH.swap(1, Ordering::Relaxed);

        let mut lc = LayerCache::new_in_group(true, 0);
        let raw_kv = mlx_rs::ops::ones_dtype(&[1, 1, 160, 512], Dtype::Bfloat16).unwrap();
        let raw_pe = mlx_rs::ops::ones_dtype(&[1, 1, 160, 64], Dtype::Bfloat16).unwrap();
        let res = lc.update_mla_tiered(&raw_kv, &raw_pe).unwrap();
        assert!(res.is_none(), "expected promotion into Tier A active NVFP4");
        assert!(!lc.is_pure_l1());
        assert_eq!(lc.offset, 160);

        let idx_2d = Array::from_slice(&[0i32, 15, 64, 159], &[1, 4]);
        let (g_kv, g_pe) = lc.gather_sparse_mla(&idx_2d, 1, 4, 512, 64).unwrap();
        mlx_rs::transforms::eval([&g_kv, &g_pe]).unwrap();
        assert_eq!(g_kv.shape(), &[1, 1, 4, 512]);
        assert_eq!(g_pe.shape(), &[1, 1, 4, 64]);

        // Cold L2 snapshot save + restore roundtrip
        let mut mc = ModelCache::new(&[true, false], 1, 128, true);
        mc.full_layers[0] = lc;
        mc.full_layers[0]
            .update_indexer(&mlx_rs::ops::ones_dtype(&[1, 1, 160, 128], Dtype::Bfloat16).unwrap())
            .unwrap();
        mc.rope_delta = -12;
        let toks: Vec<i32> = (1..=160).collect();
        let snap = mc.to_cold_snapshot("glm-5.4", toks).unwrap();
        let mut mc2 = ModelCache::new(&[true, false], 1, 128, true);
        mc2.from_cold_snapshot(&snap).unwrap();
        assert_eq!(mc2.offset(), 160);
        assert_eq!(mc2.rope_delta, -12);

        ACTIVE_FP4_KV_SWITCH.store(prev_fp4, Ordering::Relaxed);
        FORCE_ACTIVE_SPARSE_SWITCH.store(prev_force, Ordering::Relaxed);
    }
}
