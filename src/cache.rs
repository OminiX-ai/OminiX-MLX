//! Hybrid KV + GDP Recurrent State Cache for Mistral 5 Flash (`NemoChonk-Flash-422B`).
//!
//! - 40 GDP layers hold fixed-size recurrent state `ssm_state [local_heads, 64, 128]` F32 (320 KB)
//!   and `conv_state [3, 7040]` BF16 (42 KB) -> only `14.5 MB` total across all 40 GDP layers!
//! - Supports:
//!   1. **Exact MTP Speculative Rollback**: during `K`-draft verify (`T = K + 1`), GDP layers store
//!      per-token `spec_ssm_snaps [T, H, 64, 128]` and `spec_conv_history [3 + T, 7040]`. After rank-0
//!      decides `n_accept in 1..=T`, `commit_spec_accept(n_accept)` rolls EVERY GDP and DSA layer
//!      back to exact position `base + n_accept` in O(1) with zero recomputation!
//!   2. **Hybrid Prefix Checkpoints (`PrefixCheckpoint`)**: saves `(pos, 40x (ssm_state, conv_state))`
//!      snapshots (~14.5 MB each) at the system/tools/model-settings boundary and at turn boundaries
//!      so BOTH Turn 2..50 continuations (~99% hit) AND brand-new Turn 1 tasks sharing the system
//!      prompt (~95% hit) skip prefill with zero sibling eviction!

use mlx_rs::{
    error::Exception,
    ops::indexing::{IndexMutOp, IndexOp},
    Array, Dtype,
};

use crate::config::{Mistral5Config, MixerKind};

const KV_STEP: i32 = 256;

/// Per-layer GDP recurrent + causal conv1d state.
#[derive(Clone)]
pub struct GdpState {
    pub conv_state: Array,                // [3, conv_dim] BF16
    pub ssm_state: Array,                 // [local_heads, 64, 128] F32
    pub spec_conv_history: Option<Array>, // [3 + T, conv_dim] BF16 (populated during MTP verify)
    pub spec_ssm_snaps: Option<Array>,    // [T, local_heads, 64, 128] F32 (populated during MTP verify)
}

impl GdpState {
    pub fn zeros(local_heads: i32, conv_dim: i32, head_v: i32, head_k: i32) -> Result<Self, Exception> {
        Ok(Self {
            conv_state: Array::zeros::<f32>(&[3, conv_dim])?.as_dtype(Dtype::Bfloat16)?,
            ssm_state: Array::zeros::<f32>(&[local_heads, head_v, head_k])?,
            spec_conv_history: None,
            spec_ssm_snaps: None,
        })
    }

    /// Roll back after verifying `T` speculative tokens when `n_accept` (`1..=T`) were accepted.
    pub fn commit_spec_accept(&mut self, n_accept: i32) -> Result<(), Exception> {
        if let Some(hist) = self.spec_conv_history.take() {
            // hist has [old_s0, old_s1, old_s2, x_0, x_1, ..., x_{T-1}]
            // After accepting `n_accept` tokens (indices 0..n_accept), the last 3 inputs are
            // hist[n_accept .. n_accept + 3]!
            self.conv_state = mlx_rs::ops::contiguous(&hist.index((n_accept..n_accept + 3, ..)))?;
        }
        if let Some(snaps) = self.spec_ssm_snaps.take() {
            let idx = (n_accept - 1).max(0);
            self.ssm_state = mlx_rs::ops::contiguous(&snaps.index((idx, .., .., ..)))?;
        }
        Ok(())
    }

    pub fn deep_clone(&self) -> Result<Self, Exception> {
        Ok(Self {
            conv_state: mlx_rs::ops::contiguous(&self.conv_state)?,
            ssm_state: mlx_rs::ops::contiguous(&self.ssm_state)?,
            spec_conv_history: None,
            spec_ssm_snaps: None,
        })
    }
}

/// Per-layer DSA Sparse MQA KV cache + Indexer K cache (`1` KV head of 256 BF16 + `128` BF16 indexer K).
#[derive(Clone)]
pub struct DsaCache {
    pub k: Option<Array>,         // [cap, 256] BF16
    pub v: Option<Array>,         // [cap, 256] BF16
    pub indexer_k: Option<Array>, // [cap, 128] BF16
    pub offset: i32,
    pub indexer_offset: i32,
    pub has_indexer: bool,
}

impl DsaCache {
    pub fn new(has_indexer: bool) -> Self {
        Self {
            k: None,
            v: None,
            indexer_k: None,
            offset: 0,
            indexer_offset: 0,
            has_indexer,
        }
    }

    fn ensure_buf(buf: &mut Option<Array>, cur: i32, needed: i32, dim: i32) -> Result<(), Exception> {
        let need_alloc = match buf {
            None => true,
            Some(a) => needed > a.shape()[0],
        };
        if need_alloc {
            let new_cap = ((needed + KV_STEP - 1) / KV_STEP) * KV_STEP;
            let new_arr = Array::zeros::<f32>(&[new_cap, dim])?.as_dtype(Dtype::Bfloat16)?;
            if let Some(old) = buf.take() {
                if cur > 0 {
                    let old_valid = old.index((..cur, ..));
                    let tail = new_arr.index((cur.., ..));
                    *buf = Some(mlx_rs::ops::concatenate_axis(&[&old_valid, &tail], 0)?);
                } else {
                    *buf = Some(new_arr);
                }
            } else {
                *buf = Some(new_arr);
            }
        }
        Ok(())
    }

    /// Append `k_idx: [T, 128]` BF16 into indexer K cache (called before `append_kv`).
    pub fn append_indexer_k(&mut self, k_idx: &Array) -> Result<(), Exception> {
        let t = k_idx.shape()[0];
        let dim = k_idx.shape()[1];
        let end = self.indexer_offset + t;
        Self::ensure_buf(&mut self.indexer_k, self.indexer_offset, end, dim)?;
        if let Some(buf) = self.indexer_k.as_mut() {
            buf.index_mut((self.indexer_offset..end, ..), k_idx);
        }
        self.indexer_offset = end;
        Ok(())
    }

    pub fn indexer_k_slice(&self, n: i32) -> Result<Array, Exception> {
        let buf = self
            .indexer_k
            .as_ref()
            .ok_or_else(|| Exception::custom("indexer_k cache empty"))?;
        Ok(buf.index((..n, ..)))
    }

    /// Append `k_new, v_new: [T, 256]` BF16 and return `(k_all [N, 256], v_all [N, 256])`.
    pub fn append_kv(&mut self, k_new: &Array, v_new: &Array) -> Result<(Array, Array), Exception> {
        let t = k_new.shape()[0];
        let dim = k_new.shape()[1];
        let end = self.offset + t;
        Self::ensure_buf(&mut self.k, self.offset, end, dim)?;
        Self::ensure_buf(&mut self.v, self.offset, end, dim)?;
        if let Some(kb) = self.k.as_mut() {
            kb.index_mut((self.offset..end, ..), k_new);
        }
        if let Some(vb) = self.v.as_mut() {
            vb.index_mut((self.offset..end, ..), v_new);
        }
        self.offset = end;
        let k_all = self.k.as_ref().unwrap().index((..end, ..));
        let v_all = self.v.as_ref().unwrap().index((..end, ..));
        Ok((k_all, v_all))
    }

    pub fn truncate(&mut self, new_len: i32) {
        let clamped = new_len.max(0).min(self.offset);
        self.offset = clamped;
        self.indexer_offset = clamped.min(self.indexer_offset);
    }

    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
        self.indexer_k = None;
        self.offset = 0;
        self.indexer_offset = 0;
    }

    /// Zero-eviction prefix clone of `[0..keep]` into fresh owned buffers!
    pub fn clone_prefix(&self, keep: i32) -> Result<Self, Exception> {
        let keep = keep.max(0).min(self.offset);
        if keep == 0 {
            return Ok(Self::new(self.has_indexer));
        }
        let k = match &self.k {
            Some(buf) => Some(mlx_rs::ops::contiguous(&buf.index((..keep, ..)))?),
            None => None,
        };
        let v = match &self.v {
            Some(buf) => Some(mlx_rs::ops::contiguous(&buf.index((..keep, ..)))?),
            None => None,
        };
        let indexer_k = if self.has_indexer {
            match &self.indexer_k {
                Some(buf) if keep <= self.indexer_offset => {
                    Some(mlx_rs::ops::contiguous(&buf.index((..keep, ..)))?)
                }
                _ => None,
            }
        } else {
            None
        };
        let has_ik = indexer_k.is_some();
        Ok(Self {
            k,
            v,
            indexer_k,
            offset: keep,
            indexer_offset: if has_ik { keep } else { 0 },
            has_indexer: self.has_indexer,
        })
    }
}

/// Saved snapshot of all 40 GDP recurrent states at an exact token offset `pos` (~14.5 MB).
#[derive(Clone)]
pub struct GdpCheckpoint {
    pub pos: i32,
    pub gdp_states: Vec<GdpState>, // indexed by gdp_idx (0..39)
    pub last_hidden: Option<Array>, // [1, D] BF16 hidden state at `pos - 1` (for exact MTP bridge!)
}

#[derive(Clone)]
pub enum BlockCache {
    Gdp(GdpState),
    Dsa(DsaCache),
}

/// Complete hybrid model cache for 52 main blocks + 1 MTP DSA block + GDP prefix checkpoints.
pub struct ModelCache {
    pub blocks: Vec<BlockCache>,
    pub mtp_dsa: Option<DsaCache>,
    pub offset: i32,
    pub last_hidden: Option<Array>, // [1, D] BF16 hidden state at `offset - 1`
    pub checkpoints: Vec<GdpCheckpoint>,
    /// Model geometry for zero-reset
    local_gdp_heads: i32,
    gdp_conv_dim: i32,
    gdp_head_v: i32,
    gdp_head_k: i32,
}

impl ModelCache {
    pub fn new(cfg: &Mistral5Config, world_size: i32, has_mtp: bool) -> Result<Self, Exception> {
        let local_gdp_heads = cfg.params.gdp.n_qk_heads / world_size;
        let head_k = cfg.params.gdp.qk_head_dim;
        let head_v = cfg.params.gdp.v_head_dim;
        let nh = cfg.params.gdp.num_householder;
        let gdp_conv_dim = local_gdp_heads * (head_k + nh * head_k + nh * head_v);

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for spec in &cfg.blocks {
            match spec.mixer {
                MixerKind::Gdp => {
                    blocks.push(BlockCache::Gdp(GdpState::zeros(
                        local_gdp_heads,
                        gdp_conv_dim,
                        head_v,
                        head_k,
                    )?));
                }
                MixerKind::Dsa => {
                    blocks.push(BlockCache::Dsa(DsaCache::new(spec.has_indexer)));
                }
            }
        }
        let mtp_dsa = if has_mtp {
            Some(DsaCache::new(true))
        } else {
            None
        };
        Ok(Self {
            blocks,
            mtp_dsa,
            offset: 0,
            last_hidden: None,
            checkpoints: Vec::new(),
            local_gdp_heads,
            gdp_conv_dim,
            gdp_head_v: head_v,
            gdp_head_k: head_k,
        })
    }

    pub fn main_offset(&self) -> i32 {
        self.offset
    }

    pub fn mtp_offset(&self) -> i32 {
        self.mtp_dsa.as_ref().map_or(0, |c| c.offset)
    }

    /// Save a lightweight GDP recurrent snapshot (~14.5 MB) at the current `self.offset`.
    /// Keeps at most `max_checkpoints` entries (preserving the earliest system-prompt checkpoint!).
    pub fn save_checkpoint(
        &mut self,
        max_checkpoints: usize,
        last_hidden: Option<Array>,
    ) -> Result<(), Exception> {
        if let Some(h) = last_hidden {
            self.last_hidden = Some(h);
        }
        if self.offset <= 0 {
            return Ok(());
        }
        if let Some(last) = self.checkpoints.last_mut() {
            if last.pos == self.offset {
                if last.last_hidden.is_none() {
                    last.last_hidden = self.last_hidden.clone();
                }
                return Ok(());
            }
        }
        let mut gdp_states = Vec::new();
        for blk in &self.blocks {
            if let BlockCache::Gdp(st) = blk {
                gdp_states.push(st.deep_clone()?);
            }
        }
        self.checkpoints.push(GdpCheckpoint {
            pos: self.offset,
            gdp_states,
            last_hidden: self.last_hidden.clone(),
        });
        // Keep checkpoint[0] (system/tools prefix) + most recent checkpoints
        if self.checkpoints.len() > max_checkpoints && max_checkpoints >= 2 {
            self.checkpoints.remove(1);
        }
        Ok(())
    }

    /// Largest saved checkpoint position `<= max_pos` (or `self.offset` if `self.offset <= max_pos`).
    pub fn best_restore_pos(&self, max_pos: i32) -> i32 {
        let mut best = 0i32;
        if self.offset <= max_pos {
            best = best.max(self.offset);
        }
        for cp in &self.checkpoints {
            if cp.pos <= max_pos && cp.pos > best {
                best = cp.pos;
            }
        }
        best
    }

    /// Restore this cache in-place to an exact saved checkpoint `target_pos` (`<= self.offset`).
    pub fn restore_to_pos(&mut self, target_pos: i32) -> Result<bool, Exception> {
        if target_pos == self.offset {
            if let Some(mtp) = &mut self.mtp_dsa {
                let mtp_keep = if self.last_hidden.is_some() {
                    (target_pos - 1).max(0)
                } else {
                    target_pos
                };
                mtp.truncate(mtp_keep);
            }
            return Ok(true);
        }
        let Some(cp_idx) = self.checkpoints.iter().rposition(|c| c.pos == target_pos) else {
            return Ok(false);
        };
        let cp = self.checkpoints[cp_idx].clone();
        let mut g = 0usize;
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(st) => {
                    *st = cp.gdp_states[g].deep_clone()?;
                    g += 1;
                }
                BlockCache::Dsa(c) => {
                    c.truncate(target_pos);
                }
            }
        }
        if let Some(mtp) = &mut self.mtp_dsa {
            let mtp_keep = if cp.last_hidden.is_some() {
                (target_pos - 1).max(0)
            } else {
                target_pos
            };
            mtp.truncate(mtp_keep);
        }
        self.last_hidden = cp.last_hidden;
        self.offset = target_pos;
        self.checkpoints.retain(|c| c.pos <= target_pos);
        Ok(true)
    }

    /// Zero-eviction clone of this cache at an exact saved checkpoint `target_pos` (or `self.offset`).
    pub fn clone_at_pos(&self, target_pos: i32) -> Result<Option<Self>, Exception> {
        let (gdp_source, lh): (Vec<GdpState>, Option<Array>) = if target_pos == self.offset {
            let mut v = Vec::new();
            for blk in &self.blocks {
                if let BlockCache::Gdp(st) = blk {
                    v.push(st.deep_clone()?);
                }
            }
            (v, self.last_hidden.clone())
        } else if let Some(cp) = self.checkpoints.iter().rev().find(|c| c.pos == target_pos) {
            let mut v = Vec::with_capacity(cp.gdp_states.len());
            for st in &cp.gdp_states {
                v.push(st.deep_clone()?);
            }
            (v, cp.last_hidden.clone())
        } else {
            return Ok(None);
        };

        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut g = 0usize;
        for blk in &self.blocks {
            match blk {
                BlockCache::Gdp(_) => {
                    blocks.push(BlockCache::Gdp(gdp_source[g].clone()));
                    g += 1;
                }
                BlockCache::Dsa(c) => {
                    blocks.push(BlockCache::Dsa(c.clone_prefix(target_pos)?));
                }
            }
        }
        let mtp_keep = if lh.is_some() {
            (target_pos - 1).max(0)
        } else {
            target_pos
        };
        let mtp_dsa = match &self.mtp_dsa {
            Some(c) => Some(c.clone_prefix(mtp_keep)?),
            None => None,
        };
        let mut new_cache = Self {
            blocks,
            mtp_dsa,
            offset: target_pos,
            last_hidden: lh.clone(),
            checkpoints: Vec::new(),
            local_gdp_heads: self.local_gdp_heads,
            gdp_conv_dim: self.gdp_conv_dim,
            gdp_head_v: self.gdp_head_v,
            gdp_head_k: self.gdp_head_k,
        };
        // Preserve the cloned position as checkpoint[0] for future sibling clones!
        new_cache.save_checkpoint(8, lh)?;
        Ok(Some(new_cache))
    }

    /// Commit MTP speculative verify rollback across ALL 40 GDP layers and 12 DSA layers!
    pub fn commit_spec_accept(&mut self, base_offset: i32, n_accept: i32) -> Result<(), Exception> {
        let new_len = base_offset + n_accept;
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(st) => st.commit_spec_accept(n_accept)?,
                BlockCache::Dsa(c) => c.truncate(new_len),
            }
        }
        self.offset = new_len;
        Ok(())
    }

    pub fn truncate_mtp(&mut self, new_len: i32) {
        if let Some(m) = &mut self.mtp_dsa {
            m.truncate(new_len);
        }
    }

    pub fn reset(&mut self) {
        for blk in &mut self.blocks {
            match blk {
                BlockCache::Gdp(st) => {
                    if let Ok(z) = GdpState::zeros(
                        self.local_gdp_heads,
                        self.gdp_conv_dim,
                        self.gdp_head_v,
                        self.gdp_head_k,
                    ) {
                        *st = z;
                    }
                }
                BlockCache::Dsa(c) => c.reset(),
            }
        }
        if let Some(m) = &mut self.mtp_dsa {
            m.reset();
        }
        self.offset = 0;
        self.last_hidden = None;
        self.checkpoints.clear();
    }
}
