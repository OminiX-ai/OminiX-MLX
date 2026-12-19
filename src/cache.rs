//! Pre-allocated, O(1) rollback-capable KV & Lightning Indexer caches for GLM-5.3.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

const STEP_ALLOC: i32 = 256;

/// Single-stream pre-allocated cache storing `(kv_latent [1, 1, cap, kv_lora_rank], k_pe [1, 1, cap, qk_rope_head_dim])`
/// and optional indexer keys `idx_k [1, 1, cap, index_head_dim]` for "full" indexer layers.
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

    /// Clone the prefix `[..keep]` into a brand-new owned, contiguous preallocated cache buffer
    /// (`refcount == 1`) so sibling root tasks share the system prompt KV cache in ~1 ms without
    /// evicting or aliasing the donor slot.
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

        // Always allocate strictly more than `keep` so `concatenate_axis` yields a fresh
        // owned buffer (never sharing storage with the donor) and gives headroom for appends.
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

    /// Append `new_kv [B, 1, L, D_kv]` and `new_kpe [B, 1, L, D_pe]` and return `(all_kv, all_kpe)`
    /// sliced up to `offset + L`.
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

        // Move-donate buffer into slice_update so MLX updates in-place with zero copy when refcount==1!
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

    /// Append `new_ik [B, 1, L, D_idx]` and return `all_ik [B, 1, idx_offset + L, D_idx]`.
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

/// In-graph MLX `slice_update` along axis 2 of a 4D `[B, H, Cap, D]` cache tensor.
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

pub struct ModelCache {
    pub layers: Vec<LayerCache>,
    pub mtp_layer: Option<LayerCache>,
}

impl ModelCache {
    pub fn new(indexer_flags: &[bool], has_mtp: bool) -> Self {
        let layers = indexer_flags.iter().map(|&f| LayerCache::new(f)).collect();
        let mtp_layer = if has_mtp {
            Some(LayerCache::new(true))
        } else {
            None
        };
        Self { layers, mtp_layer }
    }

    pub fn offset(&self) -> i32 {
        self.layers.first().map_or(0, |c| c.offset)
    }

    pub fn mtp_offset(&self) -> i32 {
        self.mtp_layer.as_ref().map_or(0, |c| c.offset)
    }

    pub fn truncate_main(&mut self, new_offset: i32) {
        for c in &mut self.layers {
            c.truncate(new_offset);
        }
    }

    pub fn truncate_mtp(&mut self, new_offset: i32) {
        if let Some(c) = &mut self.mtp_layer {
            c.truncate(new_offset);
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.layers {
            c.reset();
        }
        if let Some(c) = &mut self.mtp_layer {
            c.reset();
        }
    }

    /// Evaluate cached arrays to keep MLX's lazy graph bounded across decode steps.
    pub fn eval_all(&self) -> Result<(), Exception> {
        let mut refs: Vec<&Array> = Vec::with_capacity(self.layers.len() * 3 + 3);
        for c in &self.layers {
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

    /// Materialize a fresh owned `ModelCache` containing the first `keep` tokens from `self`.
    /// Calls `eval_all()` immediately so all temporary slice views on `self` are released before
    /// the donor resumes in-place `slice_update_axis2`.
    pub fn clone_prefix(&self, keep: usize, use_mtp: bool) -> Result<Option<Self>, Exception> {
        if keep < 16 {
            return Ok(None);
        }
        let keep_i32 = keep as i32;
        let mut layers = Vec::with_capacity(self.layers.len());
        for c in &self.layers {
            match c.clone_prefix(keep_i32)? {
                Some(cloned) => layers.push(cloned),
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
        let cloned = Self { layers, mtp_layer };
        cloned.eval_all()?;
        Ok(Some(cloned))
    }
}
