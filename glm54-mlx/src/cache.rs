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
pub struct LayerCache {
    pub kv_latent: Option<Array>,
    pub k_pe: Option<Array>,
    pub idx_k: Option<Array>,
    pub offset: i32,
    pub idx_offset: i32,
    pub has_indexer: bool,
}

impl LayerCache {
    pub fn new(has_indexer: bool) -> Self {
        Self {
            kv_latent: None,
            k_pe: None,
            idx_k: None,
            offset: 0,
            idx_offset: 0,
            has_indexer,
        }
    }

    pub fn reset(&mut self) {
        self.kv_latent = None;
        self.k_pe = None;
        self.idx_k = None;
        self.offset = 0;
        self.idx_offset = 0;
    }

    /// O(1) lossless rollback used after MTP speculative verification.
    pub fn truncate(&mut self, new_offset: i32) {
        let clamped = new_offset.max(0).min(self.offset);
        self.offset = clamped;
        if self.has_indexer {
            self.idx_offset = clamped.min(self.idx_offset);
        }
    }

    pub fn clone_prefix(&self, keep: i32) -> Result<Option<Self>, Exception> {
        if keep <= 0 || self.offset < keep {
            return Ok(None);
        }
        let (Some(old_kv), Some(old_pe)) = (&self.kv_latent, &self.k_pe) else {
            return Ok(None);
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
            offset: keep,
            idx_offset: if self.has_indexer { keep } else { 0 },
            has_indexer: self.has_indexer,
        }))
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
        let full_layers = indexer_flags.iter().map(|&f| LayerCache::new(f)).collect();
        let swa_layers = (0..num_swa_layers)
            .map(|_| SwaLayerCache::new(swa_window))
            .collect();
        let mtp_layer = if has_mtp {
            Some(LayerCache::new(true))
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
            if c.offset < keep_i32 || c.kv_latent.is_none() || c.k_pe.is_none() {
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
}
