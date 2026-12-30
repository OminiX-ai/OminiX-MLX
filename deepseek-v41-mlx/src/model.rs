//! One rank's resident model: every trunk layer held in memory for the life of the process, the experts as this
//! rank's shard of a tensor-parallel split (`MoeLayer::shard`), the attention, the mixes, the n-gram lookups and
//! the two ends whole on every rank. With a group, each layer's expert sublayer is summed across the ranks; every
//! other step gives every rank the same values, so the ranks stay in step without further exchange.
//!
//! This is the reference path on stock ops (the first serving milestone of ADR 0001): correctness first. A request
//! is one `Session`: the prompt goes through `extend` in one call, generated tokens one call each.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, transforms::eval, Array};

use crate::{
    attn::{Shared, SparseState, WindowState},
    block::{SparseBlock, WindowBlock},
    dist::Group,
    ends::Ends,
    engram::{Engram, Hasher},
    weights::Checkpoint,
};

enum Block {
    Window(WindowBlock),
    Sparse(SparseBlock),
}

pub struct RankModel {
    pub dspark: Option<Dspark>,
    ends: Ends,
    blocks: Vec<Block>,
    /// (layer, table index in the hasher, lookup)
    engrams: Vec<(usize, usize, Engram)>,
    hasher: Hasher,
    fused: Vec<crate::block::FusedBlock>,
}

/// What one request keeps between calls.
#[derive(Clone)]
pub struct Session {
    windows: Vec<WindowState>,
    sparse: Vec<SparseState>,
    history: Vec<[i64; 3]>,
    /// With DSpark loaded: the main rows (`RankModel::step_block`'s) of the last prompt rows that reached the target
    /// layers, and the first one's position, for `Batch::enter` to commit into the stages' rings.
    main_rows: Option<(i32, Array)>,
    /// Tokens read so far.
    pub position: i32,
    /// Prompt-width calls return every row's logits (the session check compares them); off, only the last row's.
    pub all_logits: bool,
}

impl Session {
    /// Bytes this rank holds for the session: every state array's buffer (a cache entry's cost; buffers shared with
    /// another session are counted for both).
    pub fn nbytes(&self) -> usize {
        let mut n = 0usize;
        for a in self.pending() {
            n += a.nbytes();
        }
        if let Some((_, a)) = &self.main_rows {
            n += a.nbytes();
        }
        n
    }

    /// The session's state arrays (rings, compressed rows, index keys, carries): what a step leaves to evaluate.
    pub fn pending(&self) -> Vec<&Array> {
        let mut v = Vec::new();
        for w in &self.windows {
            v.extend(w.kv.iter());
        }
        for sp in &self.sparse {
            v.extend(sp.window.kv.iter());
            v.extend(sp.kv.buffers());
            v.extend(sp.index_keys.buffer());
            v.extend(sp.kv16.buffer());
            if let Some((a, b)) = &sp.carry.0 {
                v.push(a);
                v.push(b);
            }
        }
        v
    }

    /// Extracts evaluated, contiguous tensors for L2 NVMe KV persistence (`kv_disk.rs`), trimming `Rows` to `used`
    /// and `main_rows` to at most the last 128 rows (lossless for `Batch::commit_main`).
    pub fn to_disk_snapshot(&self, hash: String, tokens: Vec<i32>) -> Result<crate::kv_disk::DiskSnapshot, Exception> {
        use crate::kv_disk::*;
        let mut tensors: Vec<(TensorDesc, Array)> = Vec::new();
        let mut push_arr = |tag: u8, layer: usize, a: &Array| -> Result<(), Exception> {
            if a.size() == 0 {
                return Ok(());
            }
            let c = if a.is_contiguous() { a.clone() } else { a.contiguous()? };
            let desc = desc_of_snapshot(tag, layer, &c)?;
            tensors.push((desc, c));
            Ok(())
        };
        for (l, w) in self.windows.iter().enumerate() {
            if let Some(a) = &w.kv {
                push_arr(TAG_WINDOW_KV, l, a)?;
            }
        }
        for (l, sp) in self.sparse.iter().enumerate() {
            if let Some(a) = &sp.window.kv {
                push_arr(TAG_SPARSE_WINDOW_KV, l, a)?;
            }
            if let Some(a) = sp.kv.view() {
                push_arr(TAG_SPARSE_KV, l, &a)?;
            }
            if let Some(a) = sp.index_keys.view() {
                push_arr(TAG_SPARSE_INDEX_KEYS, l, &a)?;
            }
            if let Some((c0, c1)) = &sp.carry.0 {
                if c0.shape()[0] > 0 && c1.shape()[0] > 0 {
                    push_arr(TAG_SPARSE_CARRY_0, l, c0)?;
                    push_arr(TAG_SPARSE_CARRY_1, l, c1)?;
                }
            }
        }
        let (mut main_pos, mut has_main) = (0i32, false);
        if let Some((pos0, a)) = &self.main_rows {
            let n = a.shape()[0];
            if n > 0 {
                let keep = n.min(128);
                let trimmed = if n > keep { a.index((n - keep.., ..)) } else { a.clone() };
                main_pos = pos0 + (n - keep);
                has_main = true;
                push_arr(TAG_MAIN_ROWS, 0, &trimmed)?;
            }
        }
        // Evaluate all contiguous arrays on the main Metal thread so the background writer only reads immutable pointers.
        eval(tensors.iter().map(|(_, a)| a))?;
        Ok(DiskSnapshot {
            hash,
            position: self.position,
            num_blocks: self.windows.len() as u32,
            history: self.history.clone(),
            main_pos,
            has_main,
            tokens,
            tensors,
            stripe: None,
        })
    }

    /// Reconstructs a `Session` from a loaded L2 NVMe snapshot (bit-exact; `kv16` left empty).
    pub fn from_disk_snapshot(loaded: crate::kv_disk::LoadedSnapshot) -> Result<Self, Exception> {
        use crate::attn::{Carry, Rows};
        use crate::kv_disk::*;
        let nb = loaded.num_blocks as usize;
        let mut windows = vec![WindowState::default(); nb];
        let mut sparse = vec![SparseState::default(); nb];
        let mut carry0: Vec<Option<Array>> = vec![None; nb];
        let mut carry1: Vec<Option<Array>> = vec![None; nb];
        let mut main_arr: Option<Array> = None;

        for (desc, arr) in loaded.tensors {
            let l = desc.layer as usize;
            match desc.tag {
                TAG_WINDOW_KV if l < nb => windows[l].kv = Some(arr),
                TAG_SPARSE_WINDOW_KV if l < nb => sparse[l].window.kv = Some(arr),
                TAG_SPARSE_KV if l < nb => {
                    let mut rows = Rows::of(Some(arr));
                    rows.maybe_compact_active()?;
                    sparse[l].kv = rows;
                }
                TAG_SPARSE_INDEX_KEYS if l < nb => sparse[l].index_keys = Rows::of(Some(arr)),
                TAG_SPARSE_CARRY_0 if l < nb => carry0[l] = Some(arr),
                TAG_SPARSE_CARRY_1 if l < nb => carry1[l] = Some(arr),
                TAG_MAIN_ROWS => main_arr = Some(arr),
                _ => return Err(Exception::custom(format!("kv_disk: invalid tag {} layer {}", desc.tag, l))),
            }
        }
        for l in 0..nb {
            if let (Some(c0), Some(c1)) = (carry0[l].take(), carry1[l].take()) {
                sparse[l].carry = Carry(Some((c0, c1)));
            }
        }
        let main_rows = if loaded.has_main {
            main_arr.map(|a| (loaded.main_pos, a))
        } else {
            None
        };
        Ok(Session {
            windows,
            sparse,
            history: loaded.history,
            main_rows,
            position: loaded.position,
            all_logits: false,
        })
    }

    /// Slices a cloned `Session` back to `cut_pos` (`0 < cut_pos < self.position`) for SWA Bounded Replay:
    /// keeps the global compressed CSA2 KV and index keys up to `cut_pos / ratio` per key-source layer,
    /// clears all 40 SWA rings, pooling carries, `kv16`, and DSpark `main_rows`, resets `position = cut_pos`,
    /// and restores the exact Engram `history` immediately preceding `cut_pos`.
    ///
    /// Callers MUST subsequently feed at least `window` (128) tokens through prompt-width prefill before
    /// caching the session or entering a decode batch so every SWA ring and `main_rows` is rebuilt.
    pub fn slice_global_kv(
        &mut self,
        cut_pos: i32,
        layer_ratios: &[Option<(i32, bool)>],
        history: [i64; 3],
    ) -> Result<(), Exception> {
        if cut_pos <= 0 || cut_pos >= self.position {
            return Err(Exception::custom(format!(
                "swa_replay: invalid cut_pos {} for session at position {}",
                cut_pos, self.position
            )));
        }
        if layer_ratios.len() != self.sparse.len() {
            return Err(Exception::custom(format!(
                "swa_replay: layer count mismatch {} vs {}",
                layer_ratios.len(),
                self.sparse.len()
            )));
        }
        for w in &mut self.windows {
            w.kv = None;
        }
        for (l, sp) in self.sparse.iter_mut().enumerate() {
            sp.window.kv = None;
            sp.carry = crate::attn::Carry(None);
            sp.kv16 = crate::attn::Rows::default();
            if let Some((ratio, has_indexer)) = layer_ratios[l] {
                if ratio <= 0 || cut_pos % ratio != 0 {
                    return Err(Exception::custom(format!(
                        "swa_replay: cut_pos {cut_pos} not aligned to layer {l} ratio {ratio}"
                    )));
                }
                let target_rows = cut_pos / ratio;
                if sp.kv.used() < target_rows {
                    return Err(Exception::custom(format!(
                        "swa_replay: layer {l} kv has {} rows < target {target_rows}",
                        sp.kv.used()
                    )));
                }
                sp.kv.cut(target_rows);
                if has_indexer {
                    if sp.index_keys.used() < target_rows {
                        return Err(Exception::custom(format!(
                            "swa_replay: layer {l} index_keys has {} rows < target {target_rows}",
                            sp.index_keys.used()
                        )));
                    }
                    sp.index_keys.cut(target_rows);
                }
            }
        }
        self.main_rows = None;
        for slot in &mut self.history {
            *slot = history;
        }
        self.position = cut_pos;
        Ok(())
    }

    /// Extracts one canonical LMKDN chunk (`[token_start .. token_start + token_count)`) directly
    /// from this session's MLX unified-memory KV cache buffers (`LongKv` + `IndexerKey` on
    /// `[2, 8, 14, 20]`, optional 40-layer `SwaWindow`, and optional odd-boundary `CarryState`),
    /// returning contiguous evaluated BF16 MLX arrays ready for zero-copy `UnifiedSliceBridge` export.
    pub fn extract_kdn_slot(
        &self,
        chunk_id: lmkdn::ChunkId,
        token_start: usize,
        token_count: usize,
        include_swa: bool,
    ) -> Result<crate::kdn_bridge::MlxUnifiedSlot, Exception> {
        use crate::kdn_bridge::{MlxUnifiedSlot, MlxUnifiedTensor};
        use lmkdn::dsv41::{
            dsv41_long_layer_rows, DSV41_C2_LAYERS, DSV41_INDEXER_DIM, DSV41_LONG_KV_DIM,
            DSV41_LONG_SOURCE_LAYERS, DSV41_SWA_DIM, DSV41_SWA_LAYER_COUNT,
            DSV41_SWA_WINDOW_TOKENS,
        };
        use lmkdn::profile::KvTensorRole;
        use mlx_rs::Dtype;

        if token_count == 0 {
            return Err(Exception::custom("kdn extract: token_count must be > 0"));
        }
        let end_tok = token_start
            .checked_add(token_count)
            .ok_or_else(|| Exception::custom("kdn extract: token range overflow"))?;
        if end_tok > self.position.max(0) as usize {
            return Err(Exception::custom(format!(
                "kdn extract: token range {token_start}..{end_tok} exceeds session position {}",
                self.position
            )));
        }
        if self.sparse.len() < 21 {
            return Err(Exception::custom(format!(
                "kdn extract: session has only {} sparse layers (need >= 21)",
                self.sparse.len()
            )));
        }

        let mut to_eval: Vec<Array> = Vec::new();
        let mut long_specs: Vec<(u16, usize, usize, usize)> = Vec::new();
        let mut idx_specs: Vec<(u16, usize, usize, usize)> = Vec::new();
        let mut swa_specs: Vec<(u16, usize, usize, usize)> = Vec::new();
        let mut carry_specs: Vec<(u16, usize, usize, usize)> = Vec::new();

        let prep_bf16_2d = |arr: Array| -> Result<Array, Exception> {
            let a = if arr.dtype() == Dtype::Bfloat16 {
                arr
            } else {
                arr.as_dtype(Dtype::Bfloat16)?
            };
            if a.is_contiguous() { Ok(a) } else { a.contiguous() }
        };

        for &layer_idx in &DSV41_LONG_SOURCE_LAYERS {
            let li = layer_idx as usize;
            let sp = &self.sparse[li];
            let is_c2 = DSV41_C2_LAYERS.contains(&layer_idx);
            let expected_rows = dsv41_long_layer_rows(layer_idx, token_count)
                .map_err(|e| Exception::custom(format!("kdn extract: {e}")))?;
            let row_start = if is_c2 {
                if token_start % 2 != 0 {
                    return Err(Exception::custom(format!(
                        "kdn extract: C2 layer {layer_idx} requires even token_start, got {token_start}"
                    )));
                }
                token_start / 2
            } else {
                token_start
            };
            let row_end = row_start + expected_rows;

            // KDN slots outlive this session. A contiguous slice can still own the
            // full dequantized sequence. Gather just this block before storing it.
            let count = expected_rows as i32;
            // Pure BF16 sessions already own a shared buffer. Keep their
            // zero-copy export path and do not build any gather indices.
            let ids = (sp.kv.tiered.is_some() || sp.index_keys.tiered.is_some()).then(|| {
                Array::from_slice(
                    &(row_start as i32..row_end as i32).collect::<Vec<_>>(),
                    &[count],
                )
            });
            let gather = |rows: &crate::attn::Rows, dim: usize, name: &str| -> Result<Array, Exception> {
                let invalid = || Exception::custom(format!(
                    "kdn extract: {name} layer {layer_idx} cannot cover {row_start}..{row_end} (dim {dim})"
                ));
                if rows.used() < row_end as i32 {
                    return Err(invalid());
                }
                let block = if let Some(tier) = &rows.tiered {
                    if tier.dim != dim as i32 || tier.used < row_end as i32 {
                        return Err(invalid());
                    }
                    let indices = ids.as_ref().ok_or_else(invalid)?.reshape(&[1, count])?;
                    let (kv, _, remap) = tier.gather_sparse(&indices, None)?;
                    // The GPU emits one row per ID. Restore source order for
                    // deduplicated, host-planned NVMe reads.
                    if tier.nvme_rows == 0 {
                        kv
                    } else {
                        kv.take_axis(remap.reshape(&[count])?, 0)?
                    }
                } else {
                    let a = rows.buffer().ok_or_else(invalid)?;
                    if a.ndim() != 2 || a.shape()[0] < row_end as i32 || a.shape()[1] != dim as i32 {
                        return Err(invalid());
                    }
                    match &ids {
                        Some(ids) => a.take_axis(ids, 0)?,
                        None => a.index((row_start as i32..row_end as i32, ..)),
                    }
                };
                prep_bf16_2d(block)
            };
            let kv = gather(&sp.kv, DSV41_LONG_KV_DIM, "LongKv")?;
            long_specs.push((layer_idx, expected_rows, DSV41_LONG_KV_DIM, to_eval.len()));
            to_eval.push(kv);

            let keys = gather(&sp.index_keys, DSV41_INDEXER_DIM, "IndexerKey")?;
            idx_specs.push((layer_idx, expected_rows, DSV41_INDEXER_DIM, to_eval.len()));
            to_eval.push(keys);

            if is_c2 && (end_tok % 2 != 0) {
                if let Some((c0, _)) = &sp.carry.0 {
                    if c0.shape()[0] >= 1 && (c0.shape()[1] as usize) == DSV41_LONG_KV_DIM {
                        let c_arr = prep_bf16_2d(c0.index((..1, ..)))?;
                        carry_specs.push((layer_idx, 1, DSV41_LONG_KV_DIM, to_eval.len()));
                        to_eval.push(c_arr);
                    }
                }
            }
        }

        if include_swa {
            let n_layers = self
                .windows
                .len()
                .max(self.sparse.len())
                .min(DSV41_SWA_LAYER_COUNT as usize);
            for li in 0..n_layers {
                let swa_opt = self
                    .windows
                    .get(li)
                    .and_then(|w| w.kv.as_ref())
                    .or_else(|| self.sparse.get(li).and_then(|sp| sp.window.kv.as_ref()));
                if let Some(a) = swa_opt {
                    let total_r = a.shape()[0] as usize;
                    if total_r > 0 && (a.shape()[1] as usize) == DSV41_SWA_DIM {
                        let keep = total_r.min(DSV41_SWA_WINDOW_TOKENS);
                        let trimmed = if total_r > keep {
                            a.index(((total_r - keep) as i32.., ..))
                        } else {
                            a.clone()
                        };
                        let swa_arr = prep_bf16_2d(trimmed)?;
                        swa_specs.push((li as u16, keep, DSV41_SWA_DIM, to_eval.len()));
                        to_eval.push(swa_arr);
                    }
                }
            }
        }

        eval(to_eval.iter())?;
        let mut slots_arr: Vec<Option<Array>> = to_eval.into_iter().map(Some).collect();
        let take_tensors = |specs: Vec<(u16, usize, usize, usize)>,
                            role: KvTensorRole,
                            pool: &mut [Option<Array>]|
         -> Result<Vec<MlxUnifiedTensor>, Exception> {
            specs
                .into_iter()
                .map(|(layer_idx, rows, dim, pos)| {
                    let array = pool[pos].take().expect("unique tensor slot");
                    MlxUnifiedTensor::from_evaluated_bf16(role, layer_idx, rows, dim, array)
                        .map_err(|e| Exception::custom(format!("kdn extract: {e}")))
                })
                .collect()
        };

        let long_kv = take_tensors(long_specs, KvTensorRole::LongKv, &mut slots_arr)?;
        let indexer_keys = take_tensors(idx_specs, KvTensorRole::IndexerKey, &mut slots_arr)?;
        let swa_window = take_tensors(swa_specs, KvTensorRole::SwaWindow, &mut slots_arr)?;
        let carry_states = take_tensors(carry_specs, KvTensorRole::CarryState, &mut slots_arr)?;
        let swa_elided = swa_window.is_empty();

        Ok(MlxUnifiedSlot {
            chunk_id,
            token_start,
            token_count,
            long_kv,
            indexer_keys,
            swa_window,
            carry_states,
            swa_elided,
        })
    }

    /// Assembles a live MLX `Session` directly from ordered contiguous `MlxUnifiedSlot`s imported
    /// via `UnifiedSliceBridge<MlxUnifiedKvBackend>` (`0..total_tokens`).
    ///
    /// When the trailing slot has `swa_window` empty (`swa_elided == true`), `windows[0..2]` and
    /// `sparse[2..40].window` are left empty and the caller uses `SwaRecomputeHint` /
    /// `SliceAt { pos: tail_start_offset, prev }` so MLX recomputes ONLY the 128-token SWA tail.
    pub fn from_kdn_slots(
        slots: &[crate::kdn_bridge::MlxUnifiedSlot],
        num_blocks: usize,
        num_engrams: usize,
        history: [i64; 3],
    ) -> Result<Self, Exception> {
        use crate::attn::{Carry, Rows};
        use lmkdn::dsv41::DSV41_LONG_SOURCE_LAYERS;
        use mlx_rs::ops::concatenate_axis;

        if slots.is_empty() {
            return Err(Exception::custom("kdn assemble: empty slot list"));
        }
        let nb = num_blocks.max(40);
        let mut windows = vec![WindowState::default(); nb];
        let mut sparse = vec![SparseState::default(); nb];

        let mut expected_start = 0usize;
        for s in slots {
            if s.token_start != expected_start {
                return Err(Exception::custom(format!(
                    "kdn assemble: non-contiguous slot token_start={} (expected {expected_start})",
                    s.token_start
                )));
            }
            expected_start = expected_start
                .checked_add(s.token_count)
                .ok_or_else(|| Exception::custom("kdn assemble: token_count overflow"))?;
        }
        let total_tokens = expected_start;

        let mut to_eval: Vec<Array> = Vec::new();
        let mut assembled_long: Vec<(usize, Array)> = Vec::with_capacity(DSV41_LONG_SOURCE_LAYERS.len());
        let mut assembled_idx: Vec<(usize, Array)> = Vec::with_capacity(DSV41_LONG_SOURCE_LAYERS.len());

        for &layer_idx in &DSV41_LONG_SOURCE_LAYERS {
            let li = layer_idx as usize;
            if li >= nb {
                return Err(Exception::custom(format!(
                    "kdn assemble: source layer {li} >= num_blocks {nb}"
                )));
            }
            let mut l_parts: Vec<Array> = Vec::with_capacity(slots.len());
            let mut i_parts: Vec<Array> = Vec::with_capacity(slots.len());
            for s in slots {
                let lt = s
                    .long_kv
                    .iter()
                    .find(|t| t.layer_idx == layer_idx)
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "kdn assemble: slot {} missing LongKv layer {layer_idx}",
                            s.chunk_id.short_hex()
                        ))
                    })?;
                l_parts.push(lt.array.clone());
                let it = s
                    .indexer_keys
                    .iter()
                    .find(|t| t.layer_idx == layer_idx)
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "kdn assemble: slot {} missing IndexerKey layer {layer_idx}",
                            s.chunk_id.short_hex()
                        ))
                    })?;
                i_parts.push(it.array.clone());
            }
            let l_cat = if l_parts.len() == 1 {
                l_parts.pop().unwrap()
            } else {
                concatenate_axis(&l_parts, 0)?
            };
            let i_cat = if i_parts.len() == 1 {
                i_parts.pop().unwrap()
            } else {
                concatenate_axis(&i_parts, 0)?
            };
            to_eval.push(l_cat.clone());
            to_eval.push(i_cat.clone());
            assembled_long.push((li, l_cat));
            assembled_idx.push((li, i_cat));
        }

        eval(to_eval.iter())?;
        for (li, arr) in assembled_long {
            let mut rows = Rows::of(Some(arr));
            rows.maybe_compact_active()?;
            sparse[li].kv = rows;
            sparse[li].carry = Carry(None);
        }
        for (li, arr) in assembled_idx {
            sparse[li].index_keys = Rows::of(Some(arr));
        }

        // Install trailing SWA window tensors when transmitted (TransferPolicy::FullLossless)
        if let Some(last) = slots.last() {
            for t in &last.swa_window {
                let li = t.layer_idx as usize;
                if li < 2 && li < nb {
                    windows[li].kv = Some(t.array.clone());
                } else if li < nb {
                    sparse[li].window.kv = Some(t.array.clone());
                }
            }
        }

        Ok(Session {
            windows,
            sparse,
            history: vec![history; num_engrams],
            main_rows: None,
            position: total_tokens as i32,
            all_logits: false,
        })
    }
}

/// Host time of decode-width steps, in nanoseconds: the engram hash lookups, the engram layers' own evaluation, building
/// the rest of the step's graph, and the final evaluation (which is where the GPU and the group are waited for).
pub static TIMES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
fn tick(slot: usize, from: std::time::Instant) {
    TIMES[slot].fetch_add(from.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a tensor group splits the attention heads over its ranks as well as the experts (mlx-serve's layout).
/// `DSV41_HEADS_WHOLE=1` keeps every rank's heads whole (the layout before 2026-11-27).
fn heads_split() -> bool {
    std::env::var("DSV41_HEADS_WHOLE").is_err()
}

/// `DSV41_GRAPH_COUNT=1`: the MLX primitives a decode step asks for, by name, through `libdsv41shim.dylib`
/// (`csrc/graph_shim.cpp`, mlx-serve's tally; loaded from the library path at the first count).
/// The lab libmlx's GPU timeline phases (`mlx_gpu_timeline_mark`, exported by the rebuilt libmlx; looked up at run
/// time with `MLX_GPU_TIMELINE` set, a no-op otherwise and on the released library).
pub mod timeline {
    use std::ffi::{c_char, c_void, CString};
    use std::sync::OnceLock;

    type Mark = unsafe extern "C" fn(*const c_char);
    extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    fn mark_fn() -> Option<Mark> {
        static F: OnceLock<Option<Mark>> = OnceLock::new();
        *F.get_or_init(|| {
            std::env::var("MLX_GPU_TIMELINE").ok()?;
            let n = CString::new("mlx_gpu_timeline_mark").ok()?;
            // RTLD_DEFAULT on macOS
            let p = unsafe { dlsym(-2isize as *mut c_void, n.as_ptr()) };
            (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, Mark>(p) })
        })
    }

    static PREFIX: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    static LAYERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Decode-width calls mark each layer while set (a timeline of one call's layers: an admission's opening).
    pub fn set_layers_marked(on: bool) {
        LAYERS.store(on && mark_fn().is_some(), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn layers_marked() -> bool {
        LAYERS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The prefix phases are marked with now.
    pub fn prefix() -> String {
        PREFIX.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// A prefix for the phases marked from now on (a trial's number, to tell a warm read from the first).
    pub fn set_prefix(p: &str) {
        if let Ok(mut g) = PREFIX.lock() {
            *g = p.to_string();
        }
    }

    pub fn mark(phase: &str) {
        if let Some(m) = mark_fn() {
            let p = PREFIX.lock().map(|g| g.clone()).unwrap_or_default();
            if let Ok(c) = CString::new(format!("{p}{phase}")) {
                unsafe { m(c.as_ptr()) }
            }
        }
    }

    /// The lab libmlx writes its timeline file only when a buffer ends 2 s after its last write: one tiny GPU
    /// buffer 2.2 s after the run's last work writes the whole run (called at the rank binary's end).
    pub fn flush() {
        // the lab libmlx's timeline and per-primitive profile both write on that rule
        if mark_fn().is_none() && std::env::var("MLX_GPU_PROFILE").is_err() {
            return;
        }
        mark("flush");
        std::thread::sleep(std::time::Duration::from_millis(2200));
        let one = mlx_rs::Array::from_slice(&[1.0f32], &[1]);
        if let Ok(a) = one.add(&one) {
            let _ = a.eval();
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
    }
}

/// `DSV41_LAYER_SUMS=1`: every prompt layer's stream (and each row group's attention output) summed, kept lazily
/// (no wait added) for the rank binary to compare between reads of the same text: the first layer where they part.
pub mod layer_sums {
    use mlx_rs::{error::Exception, Array, Dtype};
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<(String, Array)>> = const { RefCell::new(Vec::new()) };
    }

    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DSV41_LAYER_SUMS").is_ok())
    }

    /// Keeps [sum, sum of absolute values] of `x` in f32 under `name`.
    pub fn push(name: String, x: &Array) -> Result<(), Exception> {
        if !on() {
            return Ok(());
        }
        let f = x.as_dtype(Dtype::Float32)?;
        let both = mlx_rs::ops::stack_axis(&[f.sum(None)?, f.abs()?.sum(None)?], 0)?;
        LOG.with(|l| l.borrow_mut().push((name, both)));
        Ok(())
    }

    /// The sums kept since the last call, evaluated.
    pub fn take() -> Result<Vec<(String, [f32; 2])>, Exception> {
        let v = LOG.with(|l| std::mem::take(&mut *l.borrow_mut()));
        mlx_rs::transforms::eval(v.iter().map(|(_, a)| a))?;
        Ok(v.into_iter().map(|(n, a)| {
            let s = a.as_slice::<f32>();
            (n, [s[0], s[1]])
        }).collect())
    }
}

pub mod graph_count {
    use std::ffi::{c_char, c_void, CString};
    use std::sync::OnceLock;

    use mlx_rs::Array;

    type Add = unsafe extern "C" fn(*const mlx_sys::mlx_array, usize) -> i32;
    type Report = unsafe extern "C" fn(*mut c_char, usize) -> i32;
    extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    fn fns() -> Option<(Add, Report)> {
        static F: OnceLock<Option<(Add, Report)>> = OnceLock::new();
        *F.get_or_init(|| {
            std::env::var("DSV41_GRAPH_COUNT").ok()?;
            let lib = CString::new("libdsv41shim.dylib").ok()?;
            let h = unsafe { dlopen(lib.as_ptr(), 2) };
            if h.is_null() {
                eprintln!("[graph-count] libdsv41shim.dylib not found on the library path");
                return None;
            }
            let (a, r) = (CString::new("dsv41_graph_count_add").ok()?, CString::new("dsv41_graph_count_report").ok()?);
            let (a, r) = unsafe { (dlsym(h, a.as_ptr()), dlsym(h, r.as_ptr())) };
            if a.is_null() || r.is_null() {
                return None;
            }
            Some(unsafe { (std::mem::transmute::<*mut c_void, Add>(a), std::mem::transmute::<*mut c_void, Report>(r)) })
        })
    }

    /// Tallies the unscheduled primitives under `roots` (call it just before they are evaluated).
    pub fn count(roots: &[&Array]) {
        if let Some((add, _)) = fns() {
            let v: Vec<mlx_sys::mlx_array> = roots.iter().map(|a| a.as_ptr()).collect();
            unsafe { add(v.as_ptr(), v.len()) };
        }
    }

    /// The tally so far, cleared.
    pub fn report() -> Option<String> {
        let (_, rep) = fns()?;
        let mut buf = vec![0u8; 1 << 16];
        unsafe { rep(buf.as_mut_ptr() as *mut c_char, buf.len()) };
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Some(String::from_utf8_lossy(&buf[..end]).into_owned())
    }
}

/// `DSV41_SUM_CHECK` totals over decode steps: sums checked, sums that differed.
pub static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// DSpark's drafter as mlx-serve runs it (the release's stages `mtp.0` to `mtp.2`; see the DSPARK DESIGN notes and
/// ADR 0001): main rows from the trunk's layers 37-39, three window-attention stages with 128 experts (top 3) over a
/// block of the committed token and four noise tokens, the trunk's head through the last stage's norm, and a Markov
/// bigram bias chained position by position.
pub struct Dspark {
    pub stages: Vec<crate::block::WindowBlock>,
    pub fused: Vec<crate::block::FusedBlock>,
    pub main_proj: crate::moe::Packed,
    pub main_norm: Array,
    pub norm: Array,
    /// [vocabulary, rank] bf16, whole on every rank (a row is read for each chained token).
    pub markov_embed: Array,
    /// [this rank's vocabulary rows, rank] bf16 (the head's split).
    pub markov_head: Array,
    /// The whole Markov head on every rank, for the chain over gathered logits (`DSV41_DSPARK_GATHER_STEPS=1` keeps a
    /// gather a chain step instead).
    pub markov_whole: Option<Array>,
    /// The confidence head [dim + rank] float32.
    pub conf: Array,
    pub targets: Vec<usize>,
    pub block: i32,
    pub noise: i32,
}

/// Runner-up speculative branch drafted alongside Branch A inside the Markov chain at zero extra DSpark stage cost.
struct TreeAltDraft {
    /// `[b0, b1, ..., b_{B-1}]` (length `B`, where `b0 != a0` is the highest-probability runner-up at stage pos 0).
    tokens: Vec<i32>,
    /// Calibrated confidence logits for `b1..b_{B-1}` conditioned on `b0` (length `B - 1`).
    cont_confs: Vec<f32>,
    /// Draft softmax probabilities of `a0` and `b0` at stage pos 0 (used to estimate conditional `p(b0 | a0 rejected)`).
    q_a0: f32,
    q_b0: f32,
    /// Draft log-probabilities `[B - 1, local_cols]` for `b1..b_{B-1}` when `T > 0` ratio verification is enabled.
    log_q_cont: Option<Array>,
}

/// A request's DSpark round policy (`policy.rs`, the server's measured-cost rules for one request): the verify's
/// cost learned from the rounds, whether to draft at all, the draft's own cost, and counters for the report.
#[derive(Default, Clone)]
pub struct RoundPolicy {
    pub cost: crate::policy::GroupCost,
    pub drafting: crate::policy::GroupDrafting,
    pub draft_ms: f32,
    /// Rounds that drafted, drafts verified, drafts accepted, the sum of the drafts' predicted acceptances.
    pub drafted: u64,
    pub verified: u64,
    pub accepted: u64,
    pub predicted: f64,
    /// 2-branch lone speculative tree telemetry: rounds that verified an alt branch, alt-branch hits, rescued tokens.
    pub tree_branched: u64,
    pub tree_hits: u64,
    pub tree_rescued: u64,
    /// Hybrid DSpark -> Copy suffix extension telemetry: extended rounds, extra tokens proposed, extra tokens accepted.
    pub copy_ext_rounds: u64,
    pub copy_ext_proposed: u64,
    pub copy_ext_accepted: u64,
    /// `DSV41_DSPARK_FIXED=1`: verify every draft (the first form), no policy.
    pub fixed: bool,
}

/// Rank-0 callback used by Hybrid DSpark -> Copy Suffix Extension (`dspark_copy_extend`): given DSpark's
/// freshly drafted tokens `[d0..d4]` and maximum extra tokens `max_ext`, returns `Some((ext_tokens, p_ext))`
/// when the virtual tail `[...history, d0..d4]` matches the session's prompt/output or `SharedCopyPool`.
pub type CopyExtendFn<'a> = &'a mut dyn FnMut(&[i32], usize) -> Option<(Vec<i32>, f32)>;

/// Hybrid DSpark -> Copy Suffix Extension (`dspark_copy_extend` switch, `DSV41_DSPARK_COPY_EXTEND=0|1`,
/// default on for greedy lone rounds): appends zero-GPU-cost copy continuation tokens after DSpark's 5-token
/// draft whenever `P(all 5 accepted) >= 0.35` and `policy::choose_group_rows` beats linear DSpark alone,
/// piggybacking on the existing post-draft `rank0_says_all` sync (0 extra draft ms, 0 extra RDMA round-trips).
pub static DSPARK_COPY_EXTEND: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn dspark_copy_extend() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DSPARK_COPY_EXTEND.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DSPARK_COPY_EXTEND").map(|v| v != "0").unwrap_or(true);
            DSPARK_COPY_EXTEND.store(on as u8, Relaxed);
            on
        }
    }
}

/// Whether a round's ring rows are made after its verdict (`DSV41_COMMIT_LATE=1`, or the server's `commit_late`
/// switch), as before 2026-11-29, rather than queued behind the verify for every block row.
pub static COMMIT_LATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn commit_late() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match COMMIT_LATE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_COMMIT_LATE").is_ok();
            COMMIT_LATE.store(on as u8, Relaxed);
            on
        }
    }
}

/// MLX's memory as it stands, GB: (active, cache, peak).
pub fn mlx_memory() -> (f64, f64, f64) {
    let (mut a, mut c, mut p) = (0usize, 0usize, 0usize);
    unsafe {
        mlx_sys::mlx_get_active_memory(&mut a);
        mlx_sys::mlx_get_cache_memory(&mut c);
        mlx_sys::mlx_get_peak_memory(&mut p);
    }
    let gb = |x: usize| x as f64 / (1u64 << 30) as f64;
    (gb(a), gb(c), gb(p))
}

/// The calls a prompt read of `len` tokens takes (`extend_chunked`): one call up to `chunk` (0: always one); else a
/// first call of `first_call` tokens when the read is longer than it and one full call (the next call's Engram rows
/// read behind it), then calls of `chunk`, a remainder under 2,048 tokens going with the call before it (calls of
/// 1,024 and 1,568 rows round differently from the one-call read: 17% and 12% of the largest logit on 12 layers; 2,048
/// rows and more do not, `--chunk-check` 2026-11-29). Every rank must use the same widths.
pub fn prompt_call_widths(len: usize, chunk: usize) -> Vec<usize> {
    if chunk == 0 || len <= chunk {
        return vec![len];
    }
    let first = FIRST_CALL.load(std::sync::atomic::Ordering::Relaxed);
    let first = if first == usize::MAX {
        // default 4,096: first-sight 57K reads on four Macs 6.97 -> 6.73 s (window 131, 2026-11-29: the first 16K call
        // waited 500-572 ms for its Engram rows, a 4K one 123-156 ms with the next call's rows read behind it)
        let v = std::env::var("DSV41_FIRST_CALL").ok().and_then(|v| v.parse().ok()).unwrap_or(4096usize);
        FIRST_CALL.store(v, std::sync::atomic::Ordering::Relaxed);
        v
    } else {
        first
    };
    let head = if first >= 1024 && first < chunk && len > first + chunk { first } else { 0 };
    let mut widths: Vec<usize> = Vec::new();
    if head > 0 {
        widths.push(head);
    }
    let mut left = len - head;
    while left > 0 {
        let w = left.min(chunk);
        widths.push(w);
        left -= w;
    }
    if widths.len() > 1 && *widths.last().expect("a last call") < 2048 {
        let last = widths.pop().expect("a last call");
        *widths.last_mut().expect("a call before it") += last;
    }
    widths
}

/// `extend_chunked`'s first call width (`first_call` switch; usize::MAX: not read from `DSV41_FIRST_CALL` yet).
pub static FIRST_CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// `DSV41_LAYER_SYNC=1` (timing labs only): `step_block` waits for every layer and adds its time here, ns by layer.
pub static LAYER_NS: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

fn layer_sync() -> bool {
    layer_sync_level() > 0
}

/// `DSV41_LAYER_SYNC`: 0 unset; 1 a wait after every layer; 2 also one after each layer's attention and its sum, the
/// attention half's time added to `ATTN_HALF_NS` (timing labs only).
pub fn layer_sync_level() -> u8 {
    static S: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("DSV41_LAYER_SYNC") {
        Ok(v) if v == "2" => 2,
        Ok(_) => 1,
        Err(_) => 0,
    })
}

/// With `DSV41_LAYER_SYNC=2`: ns of the layers' input projections, attention and its cross-rank sum, summed.
pub static ATTN_HALF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a round reads its sessions' next rows' Engram rows into the row store while the drafter runs
/// (`DSV41_ENGRAM_PREFETCH=0` off, or the server's `engram_prefetch` switch): a session's last token is new each round,
/// so its n-gram rows came from the drive inside the verify's first Engram layer (1.6 ms a step of an AgentX run,
/// eng_d, 2026-11-29); read during the draft they come from the store.
pub static ENGRAM_PREFETCH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn engram_prefetch() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ENGRAM_PREFETCH.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_ENGRAM_PREFETCH").map(|v| v != "0").unwrap_or(true);
            ENGRAM_PREFETCH.store(on as u8, Relaxed);
            on
        }
    }
}

/// Whether a round queues its sampling (and the sampling's gather) BEFORE the commit's projections
/// (`DSV41_SAMPLE_FIRST=1`, or the server's `sample_first` switch): the verdict's readback then waits for the verify alone
/// and the projections run on the GPU while the host reads the verdict, rolls back and builds the next draft.
pub static SAMPLE_FIRST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn sample_first() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match SAMPLE_FIRST.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            // default on: window 124 (2026-11-29, four Macs, alternating turns of 20 rounds) 20.98 -> 20.58 ms a lone
            // round after 160K, 19.68 -> 18.92 after 64K; the sampled tokens unchanged (12-layer lab, off/on/alternating)
            let on = std::env::var("DSV41_SAMPLE_FIRST").map(|v| v != "0").unwrap_or(true);
            SAMPLE_FIRST.store(on as u8, Relaxed);
            on
        }
    }
}

/// A sampling's launches, queued (`RankModel::sample_start`): its readback is `sample_end`.
pub enum SamplePending {
    /// argmax over the whole vocabulary on this rank
    Whole(Array),
    /// each row's best (value, token) of every rank, gathered: [ranks x n, 2], and n
    Gathered(Array, usize),
}

struct RatioPending {
    all: Array,
    /// `[R, C]` f32: either pre-scaled `p_scaled` (`raw_logits = false`) or raw `logits` (`raw_logits = true`).
    p_rows: Array,
    /// Per-row `1/T` (applied on rejected rows when `raw_logits = true`).
    inv_t: Vec<f32>,
    raw_logits: bool,
    r_total: usize,
    whole: bool,
    lo: i32,
}

/// A lone DSpark round's host parts, ns summed (`--dspark` prints them): rank 0's draft decision (a gather), unused,
/// rank 0's verify width (a gather), the verify's snapshot and graph (`step_block` returns before the GPU is done),
/// the wait for the verify's best tokens (the GPU, the sampling gather and the readback).
pub static LONE_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn lone_tick(i: usize, t: std::time::Instant) {
    LONE_NS[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// Set by `extend_chunked` for every call but a prompt's last: the call stops at the CED split after the key
    /// source's compressed rows of all its rows (`extend_lazy_given`).
    static CED_DEFER_TAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set by `extend_chunked_no_logits` for `stable` prompt prefix reads whose logits are immediately discarded.
    static SKIP_LOGITS_TL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Fused residual resampling kernel (`kernels/ratio_residual.metal`) for `verify_ratio_end`.
    static RATIO_RES_KERNEL: std::cell::OnceCell<Result<crate::fastk::MetalKernel, String>> = const { std::cell::OnceCell::new() };
    /// Fused single-pass `verify_ratio_start` kernel (`kernels/ratio_prep.metal`).
    static RATIO_PREP_KERNEL: std::cell::OnceCell<Result<crate::fastk::MetalKernel, String>> = const { std::cell::OnceCell::new() };
    /// Fused single-pass Markov draft reduction kernel (`kernels/markov_step_reduce.metal`).
    static MARKOV_STEP_KERNEL: std::cell::OnceCell<Result<crate::fastk::MetalKernel, String>> = const { std::cell::OnceCell::new() };
}

/// Trim redundant synchronous/lazy work (`pend_trim` switch, `DSV41_PEND_TRIM=0` to disable, e21 default on):
/// (1) drop `log_q_all` from blocking draft `eval()`, (2) skip Gumbel/argmax on ratio-draft rows in `verify_ratio_start`,
/// (3) omit already-evaluated 40 window rings from end-of-round `async_eval(pend)`.
pub static PEND_TRIM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn pend_trim() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match PEND_TRIM.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_PEND_TRIM").map(|v| v != "0").unwrap_or(true);
            PEND_TRIM.store(on as u8, Relaxed);
            on
        }
    }
}

/// Single-pass fused Metal kernels for speculative ratio verification (`ratio_fused` switch, `DSV41_RATIO_FUSED=0|1|2`,
/// e21 default 2): 1 = fused residual resampling in `verify_ratio_end`, 2 = also fused `verify_ratio_start` reading raw
/// logits once without allocating `p_scaled` or `noise` (+1.52% wall / +1.12% own on 5x73K ABBA over mode 1).
pub static RATIO_FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn ratio_fused_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match RATIO_FUSED.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_RATIO_FUSED").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(2).min(2);
            RATIO_FUSED.store(v, Relaxed);
            v
        }
    }
}

/// Single-pass fused Metal Markov step reduction (`markov_fused` switch, `DSV41_MARKOV_FUSED=1`, default off):
/// replaces `noise_rows` + bf16->f32 bias cast + add/mul/add/max/argmax/logsumexp with 1 launch per Markov step.
pub static MARKOV_FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn markov_fused() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MARKOV_FUSED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MARKOV_FUSED").map(|v| v != "0").unwrap_or(false);
            MARKOV_FUSED.store(on as u8, Relaxed);
            on
        }
    }
}

/// Minimum extra tokens beyond `window` (128) to activate CED in prompt prefill (`ced_extra` switch, `DSV41_CED_EXTRA`,
/// default 256 => 384 tokens; lowering to 16 => 144 tokens activates CED on short 144..383-token turns).
pub static CED_EXTRA: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn ced_extra() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    match CED_EXTRA.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_CED_EXTRA").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(256).clamp(16, 1024);
            CED_EXTRA.store(v, Relaxed);
            v
        }
        v => v.clamp(16, 1024),
    }
}

/// Skip discarded `lm_head` + `all_gather` + blocking `eval` at the end of `stable` prefix prefill (`skip_stable_logits`
/// switch, `DSV41_SKIP_STABLE_LOGITS=1`, default off).
pub static SKIP_STABLE_LOGITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn skip_stable_logits() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match SKIP_STABLE_LOGITS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_SKIP_STABLE_LOGITS").map(|v| v != "0").unwrap_or(false);
            SKIP_STABLE_LOGITS.store(on as u8, Relaxed);
            on
        }
    }
}

/// Optional override for group draft length when exactly 4 slots run DSpark stages (`group_len_4` switch,
/// `DSV41_GROUP_LEN_4`, 0 = use `group_len_many`, 3 = 12 rows in 1 NAX pass).
pub static GROUP_LEN_4: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

fn group_len_4() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    match GROUP_LEN_4.load(Relaxed) {
        -1 => {
            let v = std::env::var("DSV41_GROUP_LEN_4").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0).clamp(0, 5);
            GROUP_LEN_4.store(v, Relaxed);
            v
        }
        v => v.clamp(0, 5),
    }
}

/// Fused single-pass residual resampling kernel launch: `p_mat` [nr, C], `q_mat` [nr, C], `inv_t` [nr], `lse` [nr],
/// `keys` [nr, 3] -> `pair` [nr, 2] f32 (`[best_score, float(best_token)]`).
fn ratio_residual_fused(p_mat: &Array, q_mat: &Array, inv_t: &[f32], lse: &Array, keys: &[Option<u64>], lo: i32) -> Result<Array, Exception> {
    use mlx_rs::Dtype;
    let nr = p_mat.shape()[0];
    let mut k = Vec::with_capacity(keys.len() * 3);
    for key in keys {
        let v = key.unwrap_or(0);
        k.extend_from_slice(&[v as u32, (v >> 32) as u32, key.is_some() as u32]);
    }
    let inv_a = Array::from_slice(inv_t, &[nr]);
    let ka = Array::from_slice(&k, &[nr, 3]);
    let p_c = p_mat.contiguous()?;
    let q_c = q_mat.contiguous()?;
    let out = RATIO_RES_KERNEL.with(|cell| {
        let k = cell.get_or_init(|| {
            crate::fastk::MetalKernel::new(
                "dsv41_ratio_residual",
                &["p_mat", "q_mat", "inv_t", "lse", "keys"],
                &["out"],
                include_str!("kernels/ratio_residual.metal"),
                "",
            )
            .map_err(|e| e.what().to_string())
        });
        match k {
            Ok(kernel) => kernel.apply(
                &[&p_c, &q_c, &inv_a, lse, &ka],
                &crate::fastk::Launch {
                    outputs: &[(&[nr, 2], Dtype::Float32)],
                    grid: [1024, nr, 1],
                    threadgroup: [1024, 1, 1],
                    ints: &[("LO", lo)],
                    dtypes: &[],
                    bools: &[],
                },
            ),
            Err(e) => Err(Exception::custom(e.clone())),
        }
    })?;
    out.into_iter().next().ok_or_else(|| Exception::custom("ratio_residual kernel made no output"))
}

/// Fused single-pass `verify_ratio_start` kernel launch: reads raw `logits` [R, C] f32 once, outputs `[R, 4]` f32
/// (`[best_v, float(best_tok), lse_loc, p_at_d]`).
#[allow(clippy::too_many_arguments)]
fn ratio_prep_fused(
    logits: &Array,
    inv_t: &[f32],
    keys: &[Option<u64>],
    need_best: &[bool],
    p_idx: &[i32],
    p_own: &[f32],
    lo: i32,
) -> Result<Array, Exception> {
    use mlx_rs::Dtype;
    let r_total = logits.shape()[0];
    let mut k = Vec::with_capacity(keys.len() * 4);
    for (i, key) in keys.iter().enumerate() {
        let v = key.unwrap_or(0);
        k.extend_from_slice(&[v as u32, (v >> 32) as u32, key.is_some() as u32, need_best[i] as u32]);
    }
    let inv_a = Array::from_slice(inv_t, &[r_total]);
    let ka = Array::from_slice(&k, &[r_total, 4]);
    let pi_a = Array::from_slice(p_idx, &[r_total]);
    let po_a = Array::from_slice(p_own, &[r_total]);
    let out = RATIO_PREP_KERNEL.with(|cell| {
        let k = cell.get_or_init(|| {
            crate::fastk::MetalKernel::new(
                "dsv41_ratio_prep",
                &["logits", "inv_t", "keys", "p_idx", "p_own"],
                &["out"],
                include_str!("kernels/ratio_prep.metal"),
                "",
            )
            .map_err(|e| e.what().to_string())
        });
        match k {
            Ok(kernel) => kernel.apply(
                &[logits, &inv_a, &ka, &pi_a, &po_a],
                &crate::fastk::Launch {
                    outputs: &[(&[r_total, 4], Dtype::Float32)],
                    grid: [1024, r_total, 1],
                    threadgroup: [1024, 1, 1],
                    ints: &[("LO", lo)],
                    dtypes: &[],
                    bools: &[],
                },
            ),
            Err(e) => Err(Exception::custom(e.clone())),
        }
    })?;
    out.into_iter().next().ok_or_else(|| Exception::custom("ratio_prep kernel made no output"))
}

/// Fused single-pass Markov step reduction: reads contiguous `logits [n * B, C]` f32 at step `step_k` and
/// `bias [n, C]` bf16 once, outputs `(triple [n, 3] f32, sc_out [n, sc_len] f32 or [1])`.
#[allow(clippy::too_many_arguments)]
fn markov_step_reduce_fused(
    logits: &Array,
    bias: &Array,
    inv_t: &Array,
    keys: &[Option<u64>],
    b: i32,
    step_k: i32,
    lo: i32,
    save_sc: bool,
    sc_lo: i32,
    sc_len: i32,
) -> Result<(Array, Array), Exception> {
    use mlx_rs::Dtype;
    let n = bias.shape()[0];
    let mut k = Vec::with_capacity(keys.len() * 3);
    for key in keys {
        let v = key.unwrap_or(0);
        k.extend_from_slice(&[v as u32, (v >> 32) as u32, key.is_some() as u32]);
    }
    let ka = Array::from_slice(&k, &[n, 3]);
    let bias_bf = bias.as_dtype(Dtype::Bfloat16)?.contiguous()?;
    let sc_shape_buf = [n, sc_len];
    let dummy_shape = [1i32];
    let sc_shape: &[i32] = if save_sc { &sc_shape_buf } else { &dummy_shape };
    let mut out = MARKOV_STEP_KERNEL.with(|cell| {
        let k = cell.get_or_init(|| {
            crate::fastk::MetalKernel::new(
                "dsv41_markov_step_reduce",
                &["logits", "bias", "inv_t", "keys"],
                &["triple", "sc_out"],
                include_str!("kernels/markov_step_reduce.metal"),
                "",
            )
            .map_err(|e| e.what().to_string())
        });
        match k {
            Ok(kernel) => kernel.apply(
                &[logits, &bias_bf, inv_t, &ka],
                &crate::fastk::Launch {
                    outputs: &[(&[n, 3], Dtype::Float32), (sc_shape, Dtype::Float32)],
                    grid: [1024, n, 1],
                    threadgroup: [1024, 1, 1],
                    ints: &[("B", b), ("K", step_k), ("LO", lo), ("SC_LO", sc_lo), ("SC_LEN", sc_len)],
                    dtypes: &[],
                    bools: &[("SAVE_SC", save_sc)],
                },
            ),
            Err(e) => Err(Exception::custom(e.clone())),
        }
    })?;
    let sc_out = out.pop().ok_or_else(|| Exception::custom("markov_step_reduce missing sc_out"))?;
    let triple = out.pop().ok_or_else(|| Exception::custom("markov_step_reduce missing triple"))?;
    Ok((triple, sc_out))
}

/// Whether `draft_many_len` / `draft_inner` keep the Markov head vocab-sharded instead of gathering full logits
/// (`DSV41_MARKOV_SHARDED=0|1|2` or runtime switch `markov_sharded`: 0 = whole, 1 = sharded for group rounds [default],
/// 2 = sharded for both group and lone rounds).
pub static MARKOV_SHARDED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub fn markov_sharded() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match MARKOV_SHARDED.load(Relaxed) {
        v @ 0..=2 => v,
        _ => {
            let v = std::env::var("DSV41_MARKOV_SHARDED").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).min(2);
            MARKOV_SHARDED.store(v, Relaxed);
            v
        }
    }
}

/// Whether `dspark_group_round` skips its leading `rank0_says` gather when every rank already agrees via synchronized
/// `gp.fixed || never_skip` (`DSV41_SKIP_DRAFT_SYNC=0` disables; default on).
pub static SKIP_DRAFT_SYNC: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn skip_draft_sync() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match SKIP_DRAFT_SYNC.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_SKIP_DRAFT_SYNC").map(|v| v != "0").unwrap_or(true);
            SKIP_DRAFT_SYNC.store(on as u8, Relaxed);
            on
        }
    }
}

/// Whether decode-width steps (`step_block`, `step_rows`, and decode `engram_prefetch`) read each Engram row only on
/// its owning rank (`Share::owns` / RAM quarter) and sum FP8 codes across ranks via `Engram::rows_summed` instead of
/// reading every row on every rank (`DSV41_ENGRAM_DECODE_SHARE=0` disables; default on).
pub static ENGRAM_DECODE_SHARE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn engram_decode_share() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ENGRAM_DECODE_SHARE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_ENGRAM_DECODE_SHARE").map(|v| v != "0").unwrap_or(true);
            ENGRAM_DECODE_SHARE.store(on as u8, Relaxed);
            on
        }
    }
}

fn decode_engram_share(group: Option<&Group>) -> Option<crate::engram_store::Share> {
    if !engram_decode_share() {
        return None;
    }
    group.filter(|g| g.size() > 1).map(|g| crate::engram_store::Share { rank: g.rank() as u8, size: g.size() as u8 })
}

/// Speculative ratio testing (`spec_ratio` switch, `DSV41_SPEC_RATIO=0` disables, default on): at temperature > 0,
/// replaces Gumbel-Max coupling with maximal coupling `min(1, p(x)/q(x))` + exact residual resampling `max(0, p - q)`.
/// Provably lossless marginal distribution `p` with strictly higher or equal acceptance rate than Gumbel-Max.
pub static SPEC_RATIO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Zero-extra-stage 2-branch Tree Markov drafting on lone rounds (`tree_draft` switch, `DSV41_TREE_DRAFT=0` disables,
/// default on): reuses the already-computed 5-position DSpark logits to draft a runner-up branch `[b0, b1..]` and
/// verifies it alongside Branch A in 1 batched `step_block` only when `policy::choose_tree_rows` beats linear.
pub static TREE_DRAFT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn tree_draft() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match TREE_DRAFT.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_TREE_DRAFT").map(|v| v != "0").unwrap_or(false);
            TREE_DRAFT.store(on as u8, Relaxed);
            on
        }
    }
}

pub fn spec_ratio() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match SPEC_RATIO.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_SPEC_RATIO").map(|v| v != "0").unwrap_or(true);
            SPEC_RATIO.store(on as u8, Relaxed);
            on
        }
    }
}

/// Draft temperature scale in per mille (`draft_temp_pm` switch, `DSV41_DRAFT_TEMP_PM`, default 1000 = 1.0, active
/// only when `spec_ratio=1`): allows sharpening/softening draft `q` while ratio verification preserves exact target `p`.
pub static DRAFT_TEMP_PM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn draft_temp_scale() -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = match DRAFT_TEMP_PM.load(Relaxed) {
        0 => {
            let n = std::env::var("DSV41_DRAFT_TEMP_PM").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1000).clamp(500, 1500);
            DRAFT_TEMP_PM.store(n, Relaxed);
            n
        }
        n => n.clamp(500, 1500),
    };
    v as f32 / 1000.0
}

/// Assumed per-token acceptance probability for copy proposals in group rounds, in per mille (`copy_prob_pm` switch,
/// `DSV41_COPY_PROB_PM`, default 930 = 0.93).
pub static COPY_PROB_PM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn copy_prob() -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = match COPY_PROB_PM.load(Relaxed) {
        0 => {
            let n = std::env::var("DSV41_COPY_PROB_PM").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(930).clamp(500, 995);
            COPY_PROB_PM.store(n, Relaxed);
            n
        }
        n => n.clamp(500, 995),
    };
    v as f32 / 1000.0
}

fn uniform_u01(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64 + 0.5) * (1.0 / 9007199254740992.0)
}

fn host_logsumexp(vals: impl Iterator<Item = f32>) -> f32 {
    let mut items = Vec::with_capacity(8);
    let mut mx = f32::NEG_INFINITY;
    for v in vals {
        if v > mx {
            mx = v;
        }
        items.push(v);
    }
    if !mx.is_finite() {
        return mx;
    }
    let sum: f64 = items.into_iter().map(|v| ((v - mx) as f64).exp()).sum();
    mx + (sum.ln() as f32)
}

/// Sub-phase host timing inside `dspark_group_round`, ns summed: [0] leading `rank0_says` draft sync,
/// [1] `rank0_says_all` verify-width sync, [2] `step_block` graph build/issue, [3] `sample_end` wait.
pub static GROUP_DETAIL_NS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Wall time of DSpark rounds' parts, ns summed: the draft (to its tokens on the host), the verify (to its best tokens
/// on the host), the rollback and the main rows' commit.
pub static ROUND_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// The same parts of group rounds (`RankModel::dspark_group_round`), ns summed.
pub static GROUP_ROUND_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Group rounds counted: (rounds, sessions summed, rows verified summed), for the server's step lines.
pub static GROUP_ROUND_COUNT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// How a request samples (`RankModel::sample_of`): temperature 0 is greedy; otherwise the token at position q is the
/// best of logits / T plus Gumbel noise keyed by (seed, q) over the whole vocabulary, which is exact sampling from the
/// softmax at T and gives a drafter the very noise the sampler will use (mlx-serve's keyed sampling and keyed drafts).
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u64,
}

impl Sampling {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, seed: 0 }
    }

    /// The noise key of the token at position `q`: the seed and the position mixed (splitmix64).
    fn key(&self, q: i32) -> u64 {
        let mut z = self.seed ^ (q as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Rank 0's `v` on every rank of `group` (a one-value gather), or `v` alone.
/// Positions a slot drafts in a group round's stage pass (mlx-serve's `MLX_SERVE_DSV41_GROUP_DRAFT_LEN=3,2`, the
/// production setting since u73): A for a pass of two or three slots, B for four or more; a lone slot drafts the whole
/// block. Fewer rows a pass touch fewer of the stages' experts (a pass of 5-8 slots drafting the whole block cost
/// 6.8-10.8 ms against 2.4 for one slot, window 89), and a group buys one or two drafts a slot anyway. Keyed noise is
/// indexed by position, so the text is the same. `DSV41_GROUP_DRAFT_LEN=A,B` (or one number for both).
/// A group round's draft positions a session, for 2-3 sessions and for 4 or more (`DSV41_GROUP_DRAFT_LEN=a,b`, default
/// 3,2; the server's `group_len_few` / `group_len_many` switches; 0: not read yet).
pub static GROUP_LEN: [std::sync::atomic::AtomicI32; 2] = [std::sync::atomic::AtomicI32::new(0), std::sync::atomic::AtomicI32::new(0)];

fn group_draft_len(n: usize, block: i32) -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    if GROUP_LEN[0].load(Relaxed) == 0 || GROUP_LEN[1].load(Relaxed) == 0 {
        let v: Vec<i32> = std::env::var("DSV41_GROUP_DRAFT_LEN").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        let (a, b) = match v.as_slice() {
            [] => (3, 2),
            [x] => (*x, *x),
            [x, y, ..] => (*x, *y),
        };
        let _ = GROUP_LEN[0].compare_exchange(0, a.max(1), Relaxed, Relaxed);
        let _ = GROUP_LEN[1].compare_exchange(0, b.max(1), Relaxed, Relaxed);
    }
    let (a, b) = (GROUP_LEN[0].load(Relaxed), GROUP_LEN[1].load(Relaxed));
    let l4 = group_len_4();
    (if n <= 1 { block } else if n <= 3 { a } else if n == 4 && l4 > 0 { l4 } else { b }).clamp(1, block)
}

/// `rank0_says` for several values in one gather (a group round's draft decision and each slot's verify rows).
fn rank0_says_all(group: Option<&Group>, v: &[i32]) -> Result<Vec<i32>, Exception> {
    let Some(g) = group.filter(|g| g.size() > 1) else { return Ok(v.to_vec()) };
    if v.is_empty() {
        return Ok(Vec::new());
    }
    let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let all = g.all_gather(&Array::from_slice(&f, &[1, v.len() as i32]))?;
    all.eval()?;
    Ok(all.as_slice::<f32>()[..v.len()].iter().map(|&x| x as i32).collect())
}

fn rank0_says(group: Option<&Group>, v: i32) -> Result<i32, Exception> {
    let Some(g) = group.filter(|g| g.size() > 1) else { return Ok(v) };
    let all = g.all_gather(&Array::from_slice(&[v as f32], &[1]))?;
    all.eval()?;
    Ok(all.as_slice::<f32>()[0] as i32)
}

/// A session's state before a verify block (`Batch::snapshot`), for `Batch::rollback`.
pub struct VerifySnap {
    position: i32,
    history: Vec<[i64; 3]>,
    carries: Vec<Option<Array>>,
}

/// Several sessions decoding together on stacked state (`RankModel::step_batch`): each layer's window rings in one
/// array and, in pooling layers, the compressor rows waiting for their group in another (`attn::LayerStack`), so a step
/// writes a layer's new rows with one scatter instead of rebuilding every session's ring. A session's window rows and
/// carry live here between `enter` and `leave`; its compressed rows and index keys stay its own.
pub struct Batch {
    pub layers: Vec<crate::attn::LayerStack>,
    pub slots: i32,
    /// With DSpark loaded: each stage's ring of committed main rows ([slots x cap, head_dim] bf16, position p at row
    /// p mod cap of its slot, cap as the trunk's rings).
    pub stage_rings: Vec<Array>,
}

/// Use Split-K NAX (`dec_wo_b_nax`) for DSpark `main_proj` (81.1 MB) and stage `wkv` (`main_proj_nax` switch,
/// `DSV41_MAIN_PROJ_NAX=0|1`, default 0).
pub static MAIN_PROJ_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn main_proj_nax() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MAIN_PROJ_NAX.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MAIN_PROJ_NAX").map(|v| v != "0").unwrap_or(false);
            MAIN_PROJ_NAX.store(on as u8, Relaxed);
            on
        }
    }
}

/// Minimum rows per prompt group for GPU/TB5 `all_sum` overlap (`prompt_groups_min` switch,
/// `DSV41_PROMPT_GROUPS_MIN`, default 2048; setting 512 enables 2-group overlap on 1K-4K cached turns).
pub static PROMPT_GROUPS_MIN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn prompt_groups_min() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    match PROMPT_GROUPS_MIN.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_PROMPT_GROUPS_MIN").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(2048).clamp(256, 8192);
            PROMPT_GROUPS_MIN.store(v, Relaxed);
            v as usize
        }
        v => v.clamp(256, 8192) as usize,
    }
}

/// `Batch::commit_main_many` & `commit_main` & `commit_prepare_at` helper:
/// runs `ds.main_proj` once (using NAX `project_dec` when `main_proj_nax()` is on) + `main_norm`.
fn dspark_main_hidden(ds: &Dspark, rows: &Array) -> Result<Array, Exception> {
    let proj = if main_proj_nax() { ds.main_proj.project_dec(rows)? } else { ds.main_proj.project(rows)? };
    crate::hc::rms_norm(&proj, &ds.main_norm, 1e-20)
}

impl Batch {
    pub fn new(model: &RankModel, slots: i32) -> Result<Self, Exception> {
        let mut layers = Vec::with_capacity(model.blocks.len());
        for block in &model.blocks {
            let (base, pooling) = match block {
                Block::Window(b) => (&b.attn, None),
                Block::Sparse(b) => (&b.attn.base, b.attn.compressor.as_ref().filter(|c| c.ratio > 1)),
            };
            let (cap, d) = (base.window + 16, base.head_dim);
            let ring = Array::zeros::<f32>(&[slots * cap, d])?.as_dtype(mlx_rs::Dtype::Bfloat16)?;
            let carry = match pooling {
                Some(c) => Some(Array::zeros::<f32>(&[slots * c.ratio, 2 * d])?),
                None => None,
            };
            ring.eval()?;
            if let Some(c) = &carry {
                c.eval()?;
            }
            layers.push(crate::attn::LayerStack { cap, ring, carry, last_comp: None });
        }
        let mut stage_rings = Vec::new();
        if let Some(ds) = &model.dspark {
            for st in &ds.stages {
                let r = Array::zeros::<f32>(&[slots * (st.attn.window + 16), st.attn.head_dim])?.as_dtype(mlx_rs::Dtype::Bfloat16)?;
                r.eval()?;
                stage_rings.push(r);
            }
        }
        Ok(Self { layers, slots, stage_rings })
    }

    /// DSpark's stage rings for committed positions `pos0..` of slot `slot` from their main rows `mh` [n, targets x dim]
    /// (mlx-serve's `commitMain`): `main_norm(main_proj(mh))` through each stage's key/value path. Only a window's
    /// worth of the last rows is kept.
    /// `commit_main` for several slots at once (a group round's kept rows, `(slot, first position, main rows)`): every
    /// slot's rows through the main projection together, and a stage's key/value rows in one call and one scatter into
    /// its ring, where slot by slot took three scatters a slot.
    pub fn commit_main_many(&mut self, model: &RankModel, items: &[(i32, i32, Array)]) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let Some(ds) = &model.dspark else { return Ok(()) };
        if items.is_empty() || ds.stages.is_empty() {
            return Ok(());
        }
        // Hoist `ds.main_proj` (81.1 MB) out of the 3-stage loop: compute once for the widest stage window.
        let max_win = ds.stages.iter().map(|st| st.attn.window).max().unwrap_or(0);
        let mut all_rows = Vec::with_capacity(items.len());
        let mut item_spans: Vec<(i32, i32, i32, i32)> = Vec::with_capacity(items.len()); // (slot, first_pos, off, keep)
        let mut off = 0i32;
        for (slot, pos0, mh) in items {
            let n = mh.shape()[0];
            let keep = n.min(max_win);
            let (r, first) = if keep < n { (mh.index((n - keep.., ..)), pos0 + n - keep) } else { (mh.clone(), *pos0) };
            all_rows.push(r);
            item_spans.push((*slot, first, off, keep));
            off += keep;
        }
        let joined = if all_rows.len() == 1 { all_rows.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&all_rows, 0)? };
        let x_all = dspark_main_hidden(ds, &joined)?;
        let same_win = ds.stages.iter().all(|st| st.attn.window == max_win);
        for (si, st) in ds.stages.iter().enumerate() {
            let cap = st.attn.window + 16;
            let (x_st, positions, at) = if same_win {
                let mut positions = Vec::with_capacity(off as usize);
                let mut at = Vec::with_capacity(off as usize);
                for &(slot, first, _, keep) in &item_spans {
                    for p in first..first + keep {
                        positions.push(p);
                        at.push(slot * cap + p % cap);
                    }
                }
                (x_all.clone(), positions, at)
            } else {
                let (mut parts, mut positions, mut at) = (Vec::new(), Vec::new(), Vec::new());
                for &(slot, first, base, keep) in &item_spans {
                    let k = keep.min(st.attn.window);
                    let f = first + (keep - k);
                    parts.push(x_all.index((base + (keep - k)..base + keep, ..)));
                    for p in f..f + k {
                        positions.push(p);
                        at.push(slot * cap + p % cap);
                    }
                }
                let xs = if parts.len() == 1 { parts.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&parts, 0)? };
                (xs, positions, at)
            };
            let kv = st.attn.kv_rows(&x_st, &positions)?;
            self.stage_rings[si] = crate::ffi::scatter_rows(&self.stage_rings[si], &at, &kv.as_dtype(mlx_rs::Dtype::Bfloat16)?)?;
        }
        Ok(())
    }

    /// `commit_main`'s ring rows for EVERY row of a verify block, made before the verdict is known: each stage's
    /// projection, norm and `kv_rows` are a row at a time, so they can queue right behind the verify and run in the
    /// GPU's wait for the host's verdict; `commit_prepared` then only scatters the kept rows. One entry a stage:
    /// (the block's kv rows [n, ...] bf16, the block's first position).
    pub fn commit_prepare(&self, model: &RankModel, pos0: i32, mh: &Array) -> Result<Vec<Array>, Exception> {
        let positions: Vec<i32> = (pos0..pos0 + mh.shape()[0]).collect();
        self.commit_prepare_at(model, &positions, mh)
    }

    /// `commit_prepare` for rows at their own positions (a group round's flat rows, slot after slot).
    pub fn commit_prepare_at(&self, model: &RankModel, positions: &[i32], mh: &Array) -> Result<Vec<Array>, Exception> {
        let Some(ds) = &model.dspark else { return Ok(Vec::new()) };
        let x = dspark_main_hidden(ds, mh)?;
        ds.stages.iter().map(|st| st.attn.kv_rows(&x, positions)?.as_dtype(mlx_rs::Dtype::Bfloat16)).collect()
    }

    /// `commit_prepared` for several slots in one scatter a stage: (slot, first position, the slot's first row among
    /// the prepared rows, rows kept).
    pub fn commit_prepared_many(&mut self, model: &RankModel, prepared: &[Array], items: &[(i32, i32, i32, i32)]) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let Some(ds) = &model.dspark else { return Ok(()) };
        if items.is_empty() {
            return Ok(());
        }
        for (si, st) in ds.stages.iter().enumerate() {
            let cap = st.attn.window + 16;
            let (mut parts, mut at) = (Vec::new(), Vec::new());
            for &(slot, pos0, off, keep) in items {
                let k = keep.min(st.attn.window);
                parts.push(prepared[si].index((off + keep - k..off + keep, ..)));
                at.extend((pos0 + keep - k..pos0 + keep).map(|p| slot * cap + p % cap));
            }
            let rows = if parts.len() == 1 { parts.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&parts, 0)? };
            self.stage_rings[si] = crate::ffi::scatter_rows(&self.stage_rings[si], &at, &rows)?;
        }
        Ok(())
    }

    /// The first `keep` rows of `commit_prepare`'s rows into slot `slot`'s stage rings (as `commit_main` of those rows:
    /// a stage keeps at most its window).
    pub fn commit_prepared(&mut self, model: &RankModel, slot: i32, pos0: i32, prepared: &[Array], keep: i32) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let Some(ds) = &model.dspark else { return Ok(()) };
        for (si, st) in ds.stages.iter().enumerate() {
            let cap = st.attn.window + 16;
            let k = keep.min(st.attn.window);
            let first = pos0 + keep - k;
            let rows = prepared[si].index((keep - k..keep, ..));
            let at: Vec<i32> = (first..first + k).map(|p| slot * cap + p % cap).collect();
            self.stage_rings[si] = crate::ffi::scatter_rows(&self.stage_rings[si], &at, &rows)?;
        }
        Ok(())
    }

    pub fn commit_main(&mut self, model: &RankModel, slot: i32, pos0: i32, mh: &Array) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let Some(ds) = &model.dspark else { return Ok(()) };
        if ds.stages.is_empty() {
            return Ok(());
        }
        let n = mh.shape()[0];
        let max_win = ds.stages.iter().map(|st| st.attn.window).max().unwrap_or(0);
        let keep_all = n.min(max_win);
        let (rows_all, first_all) = if keep_all < n { (mh.index((n - keep_all.., ..)), pos0 + n - keep_all) } else { (mh.clone(), pos0) };
        let x_all = dspark_main_hidden(ds, &rows_all)?;
        for (si, st) in ds.stages.iter().enumerate() {
            let cap = st.attn.window + 16;
            let keep = keep_all.min(st.attn.window);
            let (x, first) = if keep < keep_all {
                (x_all.index((keep_all - keep.., ..)), first_all + (keep_all - keep))
            } else {
                (x_all.clone(), first_all)
            };
            let positions: Vec<i32> = (first..first + keep).collect();
            let kv = st.attn.kv_rows(&x, &positions)?;
            let at: Vec<i32> = positions.iter().map(|&p| slot * cap + p % cap).collect();
            self.stage_rings[si] = crate::ffi::scatter_rows(&self.stage_rings[si], &at, &kv.as_dtype(mlx_rs::Dtype::Bfloat16)?)?;
        }
        Ok(())
    }

    /// Moves session `s`'s window rows and compressor carry into slot `slot` (after its prompt).
    pub fn enter(&mut self, model: &RankModel, slot: i32, s: &mut Session) -> Result<(), Exception> {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        if let Some((p0, mh)) = s.main_rows.take() {
            self.commit_main(model, slot, p0, &mh)?;
        }
        let pos = s.position;
        for (layer, block) in model.blocks.iter().enumerate() {
            let st = &mut self.layers[layer];
            let (kv, window, ratio) = match block {
                Block::Window(b) => (s.windows[layer].kv.take(), b.attn.window, 0),
                Block::Sparse(b) => (s.sparse[layer].window.kv.take(), b.attn.base.window, b.attn.compressor.as_ref().map_or(0, |c| c.ratio)),
            };
            if let Some(kv) = kv {
                let len = kv.shape()[0].min(window).min(pos);
                if len > 0 {
                    let kv = kv.index((kv.shape()[0] - len.., ..));
                    let at: Vec<i32> = (pos - len..pos).map(|p| slot * st.cap + p % st.cap).collect();
                    st.ring = crate::ffi::scatter_rows(&st.ring, &at, &kv.as_dtype(Dtype::Bfloat16)?)?;
                }
            }
            if let Block::Sparse(_) = block {
                let ss = &mut s.sparse[layer];
                if ratio > 1 {
                    let rem = pos % ratio;
                    if let (Some((kv, gate)), true) = (ss.carry.0.take(), rem > 0) {
                        let rows = mlx_rs::ops::concatenate_axis(&[kv.index((kv.shape()[0] - rem.., ..)), gate.index((gate.shape()[0] - rem.., ..))], 1)?;
                        let at: Vec<i32> = (0..rem).map(|j| slot * ratio + j).collect();
                        let carry = st.carry.as_mut().ok_or_else(|| Exception::custom("a pooling layer's stack has no carry"))?;
                        *carry = crate::ffi::scatter_rows(carry, &at, &rows.as_dtype(Dtype::Float32)?)?;
                    }
                }
                ss.kv16 = if !ss.kv.is_pure_l1()
                    || (crate::attn::no_kv16() && ss.kv.view().is_none_or(|kv| kv.dtype() == Dtype::Bfloat16))
                {
                    crate::attn::Rows::default()
                } else {
                    crate::attn::Rows::of(match ss.kv.view() {
                        Some(kv) if kv.shape()[0] > 0 => Some(kv.as_dtype(Dtype::Bfloat16)?),
                        _ => None,
                    })
                };
            }
        }
        Ok(())
    }

    /// A session's state before a verify block (`Batch::snapshot`), for `Batch::rollback`.
    pub fn snapshot(&self, s: &Session) -> VerifySnap {
        VerifySnap {
            position: s.position,
            history: s.history.clone(),
            carries: self.layers.iter().map(|l| l.carry.clone()).collect(),
        }
    }

    /// Copies slot `src`'s window ring and compressor carry into `dst` (used by lone 2-branch tree verification
    /// with a guaranteed-empty scratch slot, and to commit a winning runner-up branch back into `slot`).
    pub fn copy_slot_from(&mut self, src: i32, dst: i32) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        if src == dst {
            return Ok(());
        }
        for l in &mut self.layers {
            let cap = l.cap;
            let rows = l.ring.index((src * cap..(src + 1) * cap, ..));
            let at: Vec<i32> = (dst * cap..(dst + 1) * cap).collect();
            l.ring = crate::ffi::scatter_rows(&l.ring, &at, &rows)?;
            if let Some(c) = l.carry.as_mut() {
                let r = c.shape()[0] / self.slots;
                let crows = c.index((src * r..(src + 1) * r, ..));
                let cat: Vec<i32> = (dst * r..(dst + 1) * r).collect();
                *c = crate::ffi::scatter_rows(c, &cat, &crows)?;
            }
        }
        Ok(())
    }

    /// Keeps the first `keep` of the `tokens` session `s` just read as one block from `snap` on (`step_block`): the rest
    /// rolls back. The ring needs nothing (its 16 spare slots hold the window past any block of up to 16 rows); each
    /// pooling layer's compressed rows and index keys are cut to what the kept rows complete and its open group re-cut
    /// from the carry before the block and the block's own rows; the Engram history is replayed over the kept tokens.
    pub fn rollback(&mut self, model: &RankModel, slot: i32, s: &mut Session, snap: &VerifySnap, tokens: &[i32], keep: usize) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let pos0 = snap.position;
        let end = pos0 + keep as i32;
        for (layer, block) in model.blocks.iter().enumerate() {
            let Block::Sparse(b) = block else { continue };
            let Some(c) = b.attn.compressor.as_ref() else { continue };
            let r = c.ratio;
            let ss = &mut s.sparse[layer];
            let n_rows = end / r;
            // a rollback only moves the rows' end (`attn::Rows`)
            ss.kv.cut(n_rows);
            ss.kv16.cut(n_rows);
            ss.index_keys.cut(n_rows);
            if r > 1 {
                let left = end % r;
                if left > 0 {
                    let g0 = end - left;
                    let st = &mut self.layers[layer];
                    let mut parts = Vec::new();
                    // rows of the open group before the block come from the carry as it stood, the rest from the block
                    if g0 < pos0 {
                        let before = snap.carries[layer].as_ref().ok_or_else(|| Exception::custom("no carry before the block"))?;
                        let idx: Vec<i32> = (g0..pos0).map(|q| slot * r + q % r).collect();
                        parts.push(before.take_axis(Array::from_slice(&idx, &[idx.len() as i32]), 0)?);
                    }
                    let from = g0.max(pos0);
                    if end > from {
                        let (comp, rows) = st.last_comp.clone().ok_or_else(|| Exception::custom("a rollback needs the block's compressor rows"))?;
                        let mine = rows.iter().find(|x| x.slot == slot).copied().ok_or_else(|| Exception::custom("the block did not hold this slot"))?;
                        let a = (mine.r0 as i32) + (from - pos0);
                        parts.push(comp.index((a..a + (end - from), ..)));
                    }
                    let rows_left = if parts.len() == 1 { parts.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&parts, 0)? };
                    let idx: Vec<i32> = (0..left).map(|j| slot * r + j).collect();
                    let carry = st.carry.as_mut().ok_or_else(|| Exception::custom("a pooling layer's stack has no carry"))?;
                    *carry = crate::ffi::scatter_rows(carry, &idx, &rows_left)?;
                }
            }
        }
        // the Engram history over the kept tokens only
        let mut history = snap.history.clone();
        for (k, (_, table, _)) in model.engrams.iter().enumerate() {
            let _ = model.hasher.rows(*table, &tokens[..keep], &mut history[k]);
        }
        s.history = history;
        s.position = end;
        Ok(())
    }

    /// `--verify-check`'s state comparison: for each pooling layer, how session `a` (slot `sa`) and `b` (slot `sb`) at the
    /// same position differ in compressed rows, bf16 copies, index keys and the open group's carried rows.
    pub fn compare(&self, model: &RankModel, sa: i32, a: &Session, sb: i32, b: &Session) -> Result<Vec<String>, Exception> {
        let mut out = Vec::new();
        let d = |x: &Option<Array>, y: &Option<Array>| -> Result<String, Exception> {
            Ok(match (x, y) {
                (Some(x), Some(y)) if x.shape() == y.shape() => {
                    let per = x.as_dtype(mlx_rs::Dtype::Float32)?.subtract(y.as_dtype(mlx_rs::Dtype::Float32)?)?.abs()?.max_axis(-1, false)?;
                    per.eval()?;
                    let v = per.as_slice::<f32>();
                    let bad: Vec<usize> = (0..v.len()).filter(|&i| v[i] > 0.0).collect();
                    format!("{:?} rows differing {} {:?} max {:.2e}", x.shape(), bad.len(), &bad[..bad.len().min(6)], v.iter().cloned().fold(0.0f32, f32::max))
                }
                (Some(x), Some(y)) => format!("shapes {:?} vs {:?}", x.shape(), y.shape()),
                (None, None) => "none".into(),
                _ => "one missing".into(),
            })
        };
        for (layer, block) in model.blocks.iter().enumerate() {
            let Block::Sparse(bk) = block else { continue };
            let Some(c) = bk.attn.compressor.as_ref() else { continue };
            let (x, y) = (&a.sparse[layer], &b.sparse[layer]);
            let mut line = format!("layer {layer}: kv {} | kv16 {} | keys {}", d(&x.kv.view(), &y.kv.view())?, d(&x.kv16.view(), &y.kv16.view())?, d(&x.index_keys.view(), &y.index_keys.view())?);
            let r = c.ratio;
            let rem = a.position % r;
            if r > 1 && rem > 0 {
                let carry = self.layers[layer].carry.as_ref().expect("carry");
                let ia: Vec<i32> = (0..rem).map(|j| sa * r + j).collect();
                let ib: Vec<i32> = (0..rem).map(|j| sb * r + j).collect();
                let ca = carry.take_axis(Array::from_slice(&ia, &[rem]), 0)?;
                let cb = carry.take_axis(Array::from_slice(&ib, &[rem]), 0)?;
                line.push_str(&format!(" | carry {}", d(&Some(ca), &Some(cb))?));
            }
            out.push(line);
        }
        out.push(format!("positions {} {}, history same {}", a.position, b.position, a.history == b.history));
        Ok(out)
    }

    /// The rings of slots `sa` and `sb` at positions `pos - w .. pos` (w each ring's window, rows past `pos` are a
    /// block's spare rows): every layer's window ring and every stage's ring of main rows, as the number of rows that
    /// differ and the largest difference (`--keep-check`).
    pub fn compare_rings(&self, model: &RankModel, sa: i32, sb: i32, pos: i32) -> Result<Vec<String>, Exception> {
        let rows_of = |ring: &Array, cap: i32, slot: i32, w: i32| -> Result<Array, Exception> {
            let idx: Vec<i32> = ((pos - w).max(0)..pos).map(|p| slot * cap + p % cap).collect();
            ring.take_axis(Array::from_slice(&idx, &[idx.len() as i32]), 0)?.as_dtype(mlx_rs::Dtype::Float32)
        };
        let diff = |a: &Array, b: &Array| -> Result<(usize, f32), Exception> {
            let per = a.subtract(b)?.abs()?.max_axis(-1, false)?;
            per.eval()?;
            let v = per.as_slice::<f32>();
            Ok((v.iter().filter(|&&x| x > 0.0).count(), v.iter().cloned().fold(0.0f32, f32::max)))
        };
        let (mut bad_layers, mut worst) = (Vec::new(), 0.0f32);
        for (layer, block) in model.blocks.iter().enumerate() {
            let w = match block {
                Block::Window(b) => b.attn.window,
                Block::Sparse(b) => b.attn.base.window,
            };
            let st = &self.layers[layer];
            let (n, m) = diff(&rows_of(&st.ring, st.cap, sa, w)?, &rows_of(&st.ring, st.cap, sb, w)?)?;
            if n > 0 {
                bad_layers.push(layer);
                worst = worst.max(m);
            }
        }
        let mut out = vec![format!("window rings: {} layers differ {:?} (largest {:.2e})", bad_layers.len(), &bad_layers[..bad_layers.len().min(8)], worst)];
        if let Some(ds) = &model.dspark {
            for (si, st) in ds.stages.iter().enumerate() {
                let cap = st.attn.window + 16;
                let (n, m) = diff(&rows_of(&self.stage_rings[si], cap, sa, st.attn.window)?, &rows_of(&self.stage_rings[si], cap, sb, st.attn.window)?)?;
                out.push(format!("stage {si} ring of main rows: {n} rows differ (largest {m:.2e})"));
            }
        }
        Ok(out)
    }

    /// Moves session `s`'s state out of slot `slot` back into its own (to read a prompt or decode alone again).
    pub fn leave(&mut self, model: &RankModel, slot: i32, s: &mut Session) -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let pos = s.position;
        for (layer, block) in model.blocks.iter().enumerate() {
            let st = &self.layers[layer];
            let (window, ratio) = match block {
                Block::Window(b) => (b.attn.window, 0),
                Block::Sparse(b) => (b.attn.base.window, b.attn.compressor.as_ref().map_or(0, |c| c.ratio)),
            };
            let len = pos.min(window);
            let kv = if len > 0 {
                let at: Vec<i32> = (pos - len..pos).map(|p| slot * st.cap + p % st.cap).collect();
                Some(st.ring.take_axis(Array::from_slice(&at, &[len]), 0)?)
            } else {
                None
            };
            match block {
                Block::Window(_) => s.windows[layer].kv = kv,
                Block::Sparse(_) => {
                    let ss = &mut s.sparse[layer];
                    ss.window.kv = kv;
                    ss.kv16 = crate::attn::Rows::default();
                    if ratio > 1 {
                        let rem = pos % ratio;
                        ss.carry.0 = if rem > 0 {
                            let at: Vec<i32> = (0..rem).map(|j| slot * ratio + j).collect();
                            let rows = st.carry.as_ref().ok_or_else(|| Exception::custom("a pooling layer's stack has no carry"))?.take_axis(Array::from_slice(&at, &[rem]), 0)?;
                            let d = rows.shape()[1] / 2;
                            Some((rows.index((.., ..d)), rows.index((.., d..))))
                        } else {
                            None
                        };
                    }
                }
            }
        }
        Ok(())
    }
}

/// One row group of a prompt chunk run layer by layer beside the others (`RankModel::extend_lazy`, mlx-serve's
/// `MLX_SERVE_DSV41_WIDE_HALVES` + `WIDE_PHASE`): its rows `lo..hi` of the chunk, their stream, mix and hand-down.
struct PromptGroup {
    lo: i32,
    hi: i32,
    h: Array,
    pre: Array,
    shared: Shared,
}

/// The groups a prompt chunk of `rows` runs in: mlx-serve runs a tensor split's wide chunk in 3 (production's
/// `WIDE_HALVES=3`) so that one group's cross-rank sum crosses while the next group computes. `DSV41_PROMPT_GROUPS=N`
/// sets it (1: off; also alone, where the groups must give the chunk's own results); groups of at least 2,048 rows.
fn prompt_groups(rows: usize, in_group: bool) -> usize {
    let n = match std::env::var("DSV41_PROMPT_GROUPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n,
        // warm reads on four Macs (windows 33-37, 2026-11-28): 8,192 tokens whole 1.52-1.62 s, 2 groups 1.03-1.10 s,
        // 3 groups 1.07-1.33 s; 20,076 tokens whole 3.40-3.45 s, 3 or 4 groups 3.01-3.02 s (first reads in a fresh
        // process hid this). Alone the groups give the whole chunk's stream (layer checksums equal) and gain nothing.
        None if in_group => {
            if rows >= 12_288 {
                3
            } else {
                2
            }
        }
        None => 1,
    };
    let min_g = prompt_groups_min();
    n.clamp(1, 4).min(rows / min_g).max(1)
}

fn split_groups(h: &Array, pre: &Array, shared: &Shared, n: usize) -> Result<Vec<PromptGroup>, Exception> {
    use mlx_rs::ops::indexing::IndexOp;
    let t = h.shape()[0];
    let mut out = Vec::with_capacity(n);
    for g in 0..n as i32 {
        let (lo, hi) = (g * t / n as i32, (g + 1) * t / n as i32);
        let chosen = shared.chosen.as_ref().map(|(v, c)| (v[(lo * c) as usize..(hi * c) as usize].to_vec(), *c));
        out.push(PromptGroup {
            lo,
            hi,
            h: h.index((lo..hi, .., ..)),
            pre: pre.index((lo..hi, ..)),
            shared: Shared {
                kv: shared.kv.clone(),
                tiered_kv: shared.tiered_kv.clone(),
                gathered: None,
                index_keys: shared.index_keys.clone(),
                chosen,
                picks: shared.picks.as_ref().map(|(p, c)| (p.index((lo..hi, ..)), *c)),
                cand: shared.cand.as_ref().map(|c| c.index((lo..hi, ..))),
                kv16: None,
                cand_ids: None,
            },
        });
    }
    Ok(out)
}

/// The groups joined again: the chunk's stream and mix, and a hand-down whose rows are the last group's (it saw every
/// row) and whose per-row tables are every group's.
fn merge_groups(gs: Vec<PromptGroup>) -> Result<(Array, Array, Shared), Exception> {
    use mlx_rs::ops::concatenate_axis;
    let hs: Vec<Array> = gs.iter().map(|g| g.h.clone()).collect();
    let ps: Vec<Array> = gs.iter().map(|g| g.pre.clone()).collect();
    let (h, pre) = (concatenate_axis(&hs, 0)?, concatenate_axis(&ps, 0)?);
    let picks = if gs.iter().all(|g| g.shared.picks.is_some()) {
        let w = gs.iter().map(|g| g.shared.picks.as_ref().expect("picks").0.shape()[1]).max().unwrap_or(0);
        let mut parts = Vec::with_capacity(gs.len());
        for g in &gs {
            let p = &g.shared.picks.as_ref().expect("picks").0;
            let pw = p.shape()[1];
            parts.push(if pw == w { p.clone() } else { concatenate_axis(&[Array::from_slice(&vec![-1i32; ((w - pw) * p.shape()[0]) as usize], &[p.shape()[0], w - pw]), p.clone()], 1)? });
        }
        Some((concatenate_axis(&parts, 0)?, gs.last().expect("a group").shared.picks.as_ref().expect("picks").1))
    } else {
        None
    };
    let cand = if gs.iter().all(|g| g.shared.cand.is_some()) {
        let parts: Vec<Array> = gs.iter().map(|g| g.shared.cand.clone().expect("cand")).collect();
        Some(concatenate_axis(&parts, 0)?)
    } else {
        None
    };
    let last = gs.into_iter().last().expect("a group");
    Ok((h, pre, Shared { kv: last.shared.kv, tiered_kv: last.shared.tiered_kv, gathered: None, index_keys: last.shared.index_keys, chosen: None, picks, cand, kv16: None, cand_ids: None }))
}

/// Drafts: [whole draft_with ns, of it the final wait ns, drafts].
pub static DRAFT_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Host time spent issuing `step_many_logits` (until the logits are built, before any wait), in ns, summed.
pub static STEP_ISSUE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static BATCH_TRACE: std::cell::RefCell<Option<Vec<Array>>> = const { std::cell::RefCell::new(None) };
    static TRACE_SUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets a hard process-level MLX memory cap before model load so a process OOMs cleanly instead of starving
/// macOS `watchdogd` (`DSV41_MLX_MEM_LIMIT_GB`, default: `max_recommended_working_set_size - 16 GiB`, ~220 GiB on 256 GB Macs).
pub fn apply_early_memory_guard() -> String {
    let max_rec = unsafe { mlx_sys::mlx_metal_device_info() }.max_recommended_working_set_size;
    let safe_default = if max_rec > (64usize << 30) { max_rec - (16usize << 30) } else { max_rec };
    let target = std::env::var("DSV41_MLX_MEM_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|gb| gb << 30)
        .unwrap_or(safe_default);
    if target == 0 {
        return "early mem guard skipped (no working-set size)".into();
    }
    let mut prev = 0usize;
    unsafe { mlx_sys::mlx_set_memory_limit(&mut prev, target) };
    format!("MLX memory limit {} MB (was {} MB)", target >> 20, prev >> 20)
}

/// MLX's Metal residency set (`mlx_set_wired_limit`), as the production server's `MLX_SERVE_WIRED`: `max` (the
/// default, capped 16 GiB below `max_rec` so macOS + `watchdogd` always retain >= 32 GiB headroom); `fit` wires
/// the live set after a cache clear, with 64 MiB to spare (later transients stay unwired); `off` is MLX's default.
pub fn apply_wired_policy() -> String {
    let mode = std::env::var("DSV41_WIRED").unwrap_or_else(|_| "max".into());
    let max_rec = unsafe { mlx_sys::mlx_metal_device_info() }.max_recommended_working_set_size;
    let safe_max = if max_rec > (64usize << 30) { max_rec - (16usize << 30) } else { max_rec };
    let mut prev = 0usize;
    match mode.as_str() {
        "off" | "0" => {
            unsafe { mlx_sys::mlx_set_wired_limit(&mut prev, 0) };
            "mode=off".into()
        }
        "fit" => {
            let margin = 256usize << 20;
            let mut active = 0usize;
            unsafe {
                mlx_sys::mlx_clear_cache();
                mlx_sys::mlx_get_active_memory(&mut active);
            }
            if active == 0 || safe_max <= margin {
                return "mode=fit declined (no live set or no working-set size)".into();
            }
            let target = (active + (64 << 20)).min(safe_max - margin);
            // shrink, then grow: the set walks the live buffers again
            unsafe {
                mlx_sys::mlx_set_wired_limit(&mut prev, 0);
                mlx_sys::mlx_set_wired_limit(&mut prev, target);
            }
            if let Some(gb) = std::env::var("DSV41_MLX_CACHE_LIMIT_GB").ok().and_then(|v| v.parse::<usize>().ok()) {
                let mut old = 0usize;
                unsafe { mlx_sys::mlx_set_cache_limit(&mut old, gb << 30) };
            }
            format!("mode=fit limit={} MB (safe cap {} MB)", target >> 20, safe_max >> 20)
        }
        _ => {
            if safe_max == 0 {
                return "mode=max declined (no working-set size)".into();
            }
            unsafe { mlx_sys::mlx_set_wired_limit(&mut prev, safe_max) };
            // `DSV41_MLX_CACHE_LIMIT_GB=n`: MLX parks at most n GB of freed buffers
            if let Some(gb) = std::env::var("DSV41_MLX_CACHE_LIMIT_GB").ok().and_then(|v| v.parse::<usize>().ok()) {
                let mut old = 0usize;
                unsafe { mlx_sys::mlx_set_cache_limit(&mut old, gb << 30) };
            }
            let mut mem_limit = 0usize;
            unsafe { mlx_sys::mlx_get_memory_limit(&mut mem_limit) };
            let cache_note = std::env::var("DSV41_MLX_CACHE_LIMIT_GB").map(|v| format!(", parked buffers at most {v} GB")).unwrap_or_default();
            format!("mode=max limit={} MB (MLX memory limit {} MB{cache_note})", safe_max >> 20, mem_limit >> 20)
        }
    }
}

/// Lab (`DSV41_HOLD_GPU=1`): while a prompt-width call waits, the GPU runs a chain of throwaway matmuls on the
/// default stream instead of standing idle (a waiting lookup, and `DSV41_HOLD_AT`'s hold).
static HOLD_GPU: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("DSV41_HOLD_GPU").is_ok());

/// Keeps the GPU busy, one small evaluation at a time, until `done()`.
fn gpu_busy_until(done: impl Fn() -> bool) -> Result<(), Exception> {
    let n = 2048usize;
    let w = Array::from_slice(&vec![1.0f32 / n as f32; n * n], &[n as i32, n as i32]).as_dtype(mlx_rs::Dtype::Bfloat16)?;
    let mut x = w.clone();
    while !done() {
        x = x.matmul(&w)?;
        x.eval()?;
    }
    Ok(())
}

/// Lab: `DSV41_HOLD_AT=L DSV41_HOLD_MS=d` stops a prompt-width call's host d ms at the start of layer L (the GPU
/// finishes what it was given and waits, or runs `gpu_busy_until` under `DSV41_HOLD_GPU=1`).
fn lab_hold(layer: usize) -> Result<(), Exception> {
    static AT: std::sync::LazyLock<Option<(usize, u64)>> = std::sync::LazyLock::new(|| {
        let at = std::env::var("DSV41_HOLD_AT").ok()?.parse().ok()?;
        let ms = std::env::var("DSV41_HOLD_MS").ok()?.parse().ok()?;
        Some((at, ms))
    });
    if let Some((at, ms)) = *AT {
        if at == layer {
            let until = std::time::Instant::now() + std::time::Duration::from_millis(ms);
            if *HOLD_GPU {
                gpu_busy_until(|| std::time::Instant::now() >= until)?;
            } else {
                std::thread::sleep(until.saturating_duration_since(std::time::Instant::now()));
            }
        }
    }
    Ok(())
}

impl RankModel {
    /// The embedding and output head (lab checks such as `--head-split-check`).
    pub fn ends(&self) -> &Ends {
        &self.ends
    }

    /// Loads layers `0..layers` (40 for the whole trunk) with rank `rank` of `size`'s shard of every expert bank and
    /// evaluates the weights, so they are resident before the first request.
    pub fn open(model_dir: &str, engram_consts: &str, rank: i32, size: i32, layers: usize) -> Result<Self, Exception> {
        let hasher = Hasher::load(engram_consts)?;
        let mut ckpt = Checkpoint::open(model_dir)?;
        let mut ends = ckpt.ends()?;
        if size > 1 && std::env::var("DSV41_HEAD_WHOLE").is_err() {
            ends.shard_head(rank, size)?;
        }
        eval([&ends.embed, &ends.norm_weight, &ends.head_f32])?;
        let mut blocks = Vec::with_capacity(layers);
        let mut engrams = Vec::new();
        for layer in 0..layers {
            if let Some(table) = hasher.layer_ids.iter().position(|&l| l as usize == layer) {
                engrams.push((layer, table, ckpt.engram_for(layer, size)?));
            }
            let block = if layer < 2 {
                let mut b = ckpt.window_block(layer)?;
                b.ffn.moe = b.ffn.moe.shard(rank, size)?;
                if size > 1 && heads_split() {
                    b.attn = b.attn.shard(rank, size)?;
                }
                resident(&b.ffn.moe)?;
                Block::Window(b)
            } else {
                let mut b = ckpt.sparse_block(layer)?;
                b.ffn.moe = b.ffn.moe.shard(rank, size)?;
                if size > 1 && heads_split() {
                    b.attn.base = b.attn.base.shard(rank, size)?;
                }
                resident(&b.ffn.moe)?;
                Block::Sparse(b)
            };
            blocks.push(block);
            // the checkpoint's own handles of the whole banks go with the reader
            ckpt = Checkpoint::open(model_dir)?;
            unsafe { mlx_sys::mlx_clear_cache() };
        }
        // `DSV41_FUSED`: decode-width calls (up to 16 rows; alone or in a tensor group) take the fused launches, with one
        // evaluation a step instead of one a layer. "1": everything ported (mlx-serve's bf16 flavour of the input
        // projections); "ref": without the input projections' launches (the reference's roundings).
        let mode = std::env::var("DSV41_FUSED").unwrap_or_default();
        let mut fused = Vec::new();
        // mlx-serve's flavour for the prompt-width calls too (`attn::core_wide`; `DSV41_PROMPT_STOCK=1` keeps the
        // reference's prompt path)
        crate::attn::set_server_flavour(mode == "1");
        if !mode.is_empty() && mode != "ref" {
            // the exact MXFP8 copy of each layer's wo_a share, for the fused output launch
            let mut exact = 0;
            for block in blocks.iter_mut() {
                let a = match block {
                    Block::Window(b) => &mut b.attn,
                    Block::Sparse(b) => &mut b.attn.base,
                };
                exact += a.with_wo_a8()? as usize;
            }
            eprintln!("[rank {rank}/{size}] wo_a exact in MXFP8 in {exact} of {} layers", blocks.len());
        }
        if !mode.is_empty() {
            let release_stock = mode != "ref" && std::env::var("DSV41_KEEP_STOCK_EXPERTS").is_err();
            let mut freed = 0usize;
            // Release each layer's duplicate stock gate/up weights immediately after building its fused bank
            // (avoiding a +75-90 GB transient RAM spike on TP2 when all 40 layers are held in both formats at once).
            for (li, block) in blocks.iter_mut().enumerate() {
                let (mut f, proj) = match &*block {
                    Block::Window(b) => (b.fused()?, b.projections()?),
                    Block::Sparse(b) => (b.fused()?, b.projections()?),
                };
                f.attn = Some(crate::attn_fused::FusedAttn::new()?);
                if mode != "ref" {
                    f.proj = Some(proj);
                    // mlx-serve's flavour feeds the expert launches the normed input and the activation as they are,
                    // where the publisher reference rounds both to FP8 (`DSV41_MOE_QUANT=1` keeps the roundings)
                    f.moe.skip_quant = std::env::var("DSV41_MOE_QUANT").is_err();
                }
                fused.push(f);
                if release_stock {
                    let moe = match block {
                        Block::Window(b) => &mut b.ffn.moe,
                        Block::Sparse(b) => &mut b.ffn.moe,
                    };
                    freed += moe.release_stock_gate_up()?;
                    if (li + 1) % 4 == 0 {
                        unsafe { mlx_sys::mlx_clear_cache() };
                    }
                }
            }
            if release_stock {
                unsafe { mlx_sys::mlx_clear_cache() };
                eprintln!("[rank {rank}/{size}] the experts' stock gate/up weights released per-layer ({:.1} GB): the fused banks hold them", freed as f64 / 1e9);
            }
        }
        // DSpark's stages (`DSV41_DSPARK=1`, on the fused launches; `DSV41_DSPARK_TARGETS=a,b,c` takes other target
        // layers, for a lab run on fewer layers)
        let dspark = if std::env::var("DSV41_DSPARK").map(|v| v == "1").unwrap_or(false) && mode == "1" {
            let targets: Vec<usize> = match std::env::var("DSV41_DSPARK_TARGETS") {
                Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
                Err(_) => vec![37, 38, 39],
            };
            if targets.len() != 3 || targets.iter().any(|&t| t >= blocks.len()) {
                eprintln!("[rank {rank}/{size}] DSpark needs its three target layers {targets:?} among the {} loaded: off", blocks.len());
                None
            } else {
                let mut ck = Checkpoint::open(model_dir)?;
                let (mut stages, mut sf) = (Vec::new(), Vec::new());
                for si in 0..3 {
                    let mut b = ck.window_block_at(&format!("language_model.mtp.{si}"), 3)?;
                    b.ffn.moe = b.ffn.moe.shard(rank, size)?;
                    if size > 1 && heads_split() {
                        b.attn = b.attn.shard(rank, size)?;
                    }
                    resident(&b.ffn.moe)?;
                    b.attn.with_wo_a8()?;
                    let (mut f, proj) = (b.fused()?, b.projections()?);
                    f.attn = Some(crate::attn_fused::FusedAttn::new()?);
                    f.proj = Some(proj);
                    f.moe.skip_quant = std::env::var("DSV41_MOE_QUANT").is_err();
                    if std::env::var("DSV41_KEEP_STOCK_EXPERTS").is_err() {
                        b.ffn.moe.release_stock_gate_up()?;
                    }
                    stages.push(b);
                    sf.push(f);
                }
                let main_proj = ck.packed("language_model.mtp.0.main_proj", false)?;
                let main_norm = ck.tensor("language_model.mtp.0.main_norm.weight")?;
                let norm = ck.tensor("language_model.mtp.2.norm.weight")?;
                let markov_embed = ck.tensor("language_model.mtp.2.markov_head.embed.weight")?.contiguous()?;
                let whole = ck.tensor("language_model.mtp.2.markov_head.head.weight")?;
                let local = ends.head16.as_ref().map(|(_, w)| w.shape()[0]).unwrap_or(ends.head_f32.shape()[0]);
                let markov_head = if local < whole.shape()[0] {
                    use mlx_rs::ops::indexing::IndexOp;
                    whole.index((ends.vocab_lo..ends.vocab_lo + local, ..)).contiguous()?
                } else {
                    whole.contiguous()?
                };
                let conf = ck.tensor("language_model.mtp.2.confidence_head.proj.weight")?.as_dtype(mlx_rs::Dtype::Float32)?.reshape(&[-1, 1])?;
                let markov_whole = if local < whole.shape()[0] && std::env::var("DSV41_DSPARK_GATHER_STEPS").is_err() {
                    let w = whole.contiguous()?;
                    w.eval()?;
                    Some(w)
                } else {
                    None
                };
                eval([&main_proj.weight, &main_proj.scales, &main_norm, &norm, &markov_embed, &markov_head, &conf])?;
                eprintln!("[rank {rank}/{size}] DSpark: 3 stages, targets {targets:?}, Markov head {:?}", markov_head.shape());
                Some(Dspark { stages, fused: sf, main_proj, main_norm, norm, markov_embed, markov_head, markov_whole, conf, targets, block: 5, noise: 128799 })
            }
        } else {
            None
        };
        let model = Self { ends, blocks, engrams, hasher, fused, dspark };
        if crate::engram_store::ram_on() && size >= 4 {
            model.load_engram_ram(rank, size)?;
            if ENGRAM_DECODE_SHARE.load(std::sync::atomic::Ordering::Relaxed) == 2 && std::env::var("DSV41_ENGRAM_DECODE_SHARE").is_err() {
                ENGRAM_DECODE_SHARE.store(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(model)
    }

    /// Preloads this rank's contiguous quarter of every Engram table into RAM (one sequential read per table,
    /// parallel across tables) so shared Engram lookups (`read_share`) never touch SSD, mutexes, or hash maps.
    pub fn load_engram_ram(&self, rank: i32, size: i32) -> Result<(), Exception> {
        if size < 4 && std::env::var("DSV41_ENGRAM_RAM_FORCE").is_err() {
            return Err(Exception::custom("engram_ram requires >= 4 ranks (or DSV41_ENGRAM_RAM_FORCE=1)"));
        }
        let share = crate::engram_store::Share { rank: rank as u8, size: size as u8 };
        let t0 = std::time::Instant::now();
        let bytes: usize = std::thread::scope(|sc| -> Result<usize, Exception> {
            let mut handles = Vec::new();
            for (_, _, e) in &self.engrams {
                if let Some(r) = e.reader.as_ref() {
                    handles.push(sc.spawn(move || r.load_ram_shard(share)));
                }
            }
            let mut total = 0usize;
            for h in handles {
                let (b, _) = h.join().map_err(|_| Exception::custom("Engram RAM preload thread panicked"))??;
                total += b;
            }
            Ok(total)
        })?;
        eprintln!("[rank {rank}/{size}] engram RAM shard ready: {:.2} GiB in {:.2}s", bytes as f64 / (1024.0 * 1024.0 * 1024.0), t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// DSpark's draft for the block at `pos..pos + 5` of the session in slot `slot`, whose committed token at `pos` is
    /// `t1` (mlx-serve's `draftGraph`, greedy): `[t1, noise x 4]` through the three stages, the collapse, the last
    /// stage's norm and the trunk's head, then the Markov chain (each position's logits plus the bigram bias of the
    /// token chosen before it). Returns the 5 drafted tokens and each position's confidence logit.
    pub fn draft(&self, batch: &Batch, slot: i32, pos: i32, t1: i32, group: Option<&Group>) -> Result<(Vec<i32>, Vec<f32>), Exception> {
        self.draft_with(batch, slot, pos, t1, &Sampling::greedy(), group)
    }

    /// `draft` for a sampled request: each position's row is (logits + bias) / T plus the keyed noise the sampler will
    /// draw that position's token with, so a draft guesses the sampler's own draw (mlx-serve's keyed drafts).
    pub fn draft_with(&self, batch: &Batch, slot: i32, pos: i32, t1: i32, sampling: &Sampling, group: Option<&Group>) -> Result<(Vec<i32>, Vec<f32>), Exception> {
        let (toks, confs, _) = self.draft_with_ex(batch, slot, pos, t1, sampling, false, group)?;
        Ok((toks, confs))
    }

    fn draft_with_ex(&self, batch: &Batch, slot: i32, pos: i32, t1: i32, sampling: &Sampling, want_log_q: bool, group: Option<&Group>) -> Result<(Vec<i32>, Vec<f32>, Option<Array>), Exception> {
        let (toks, confs, lq, _) = self.draft_with_tree_ex(batch, slot, pos, t1, sampling, want_log_q, false, group)?;
        Ok((toks, confs, lq))
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_with_tree_ex(&self, batch: &Batch, slot: i32, pos: i32, t1: i32, sampling: &Sampling, want_log_q: bool, want_tree: bool, group: Option<&Group>) -> Result<(Vec<i32>, Vec<f32>, Option<Array>, Option<TreeAltDraft>), Exception> {
        let t0 = std::time::Instant::now();
        let out = self.draft_inner_ex(batch, slot, pos, t1, sampling, want_log_q, want_tree, group);
        DRAFT_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DRAFT_NS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        out
    }

    /// The drafts of several slots in one stage pass (mlx-serve's group drafts): every slot's block (its last token, then
    /// noise) through the stages together (`forward_drafts`), then the Markov chain a step at a time for all slots at
    /// once (one gather a step on a tensor group where slot by slot took one a slot). Slot k gets what `draft_inner`
    /// gives it alone, to the batched launches' rounding.
    pub fn draft_many(&self, batch: &Batch, slots: &[i32], pos: &[i32], lasts: &[i32], samplings: &[Sampling], group: Option<&Group>) -> Result<Vec<(Vec<i32>, Vec<f32>)>, Exception> {
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        let len = group_draft_len(slots.len(), ds.block);
        self.draft_many_len(batch, slots, pos, lasts, samplings, len, group)
    }

    /// `draft_many` drafting `len` positions a slot (the round's whole group decides it: `group_draft_len`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_many_len(&self, batch: &Batch, slots: &[i32], pos: &[i32], lasts: &[i32], samplings: &[Sampling], len: i32, group: Option<&Group>) -> Result<Vec<(Vec<i32>, Vec<f32>)>, Exception> {
        Ok(self.draft_many_len_ex(batch, slots, pos, lasts, samplings, len, false, group)?.into_iter().map(|(t, c, _)| (t, c)).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_many_len_ex(&self, batch: &Batch, slots: &[i32], pos: &[i32], lasts: &[i32], samplings: &[Sampling], len: i32, want_log_q: bool, group: Option<&Group>) -> Result<Vec<(Vec<i32>, Vec<f32>, Option<Array>)>, Exception> {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        let (b, n) = (len, slots.len() as i32);
        if n == 0 {
            return Ok(Vec::new());
        }
        if pos.len() as i32 != n || lasts.len() as i32 != n || samplings.len() as i32 != n {
            return Err(Exception::custom("draft_many: a position, a last token and a sampling for each slot"));
        }
        // a stage pass takes at most 16 rows: more slots go in passes of that many (6 slots x block 5 = 30 rows in one
        // pass did not match each slot drafted alone: confidences off by up to 8.8, `--draft-many-check`; 12 rows did)
        let per = (16 / b).max(1) as usize;
        if slots.len() > per {
            let mut out = Vec::with_capacity(slots.len());
            for c in (0..slots.len()).step_by(per) {
                let e = (c + per).min(slots.len());
                out.extend(self.draft_many_len_ex(batch, &slots[c..e], &pos[c..e], &lasts[c..e], &samplings[c..e], len, want_log_q, group)?);
            }
            return Ok(out);
        }
        let t0 = std::time::Instant::now();
        let ids: Vec<i32> = lasts.iter().flat_map(|&t| std::iter::once(t).chain(std::iter::repeat(ds.noise).take((b - 1) as usize))).collect();
        let (h0, pre0) = self.ends.begin(&ids)?;
        crate::quant::set_fast(true);
        crate::in_proj::set_group_scope(true);
        let run = || -> Result<(Array, Array), Exception> {
            let (mut h, mut pre) = (h0.clone(), pre0.clone());
            for (si, st) in ds.stages.iter().enumerate() {
                let cap = st.attn.window + 16;
                (h, pre) = st.forward_drafts(&ds.fused[si], &h, &pre, &batch.stage_rings[si], slots, cap, pos, group)?;
                mlx_rs::transforms::async_eval([&h, &pre])?;
            }
            Ok((h, pre))
        };
        let step = run();
        crate::in_proj::set_group_scope(false);
        crate::quant::set_fast(false);
        let (h, pre) = step?;
        let hout = crate::hc::hc_pre(&h, &pre)?;
        // the head at decode width, 16 rows or fewer a launch (whole slots): this rank's columns, by the launch a slot
        // alone takes (wider, `logits_with` takes the whole-vocabulary path). Reuse `hout` to avoid duplicate `hc_pre`.
        let per = (16 / b).max(1);
        let mut parts = Vec::new();
        let mut k0 = 0;
        let use_fp8_draft = spec_ratio() && crate::ends::draft_head_fp8();
        while k0 < n {
            let k1 = (k0 + per).min(n);
            let (r0, r1) = (k0 * b, k1 * b);
            let sub = hout.index((r0..r1, ..));
            parts.push(if use_fp8_draft {
                self.ends.logits_from_collapsed_draft(&sub, &ds.norm)?
            } else {
                self.ends.logits_from_collapsed(&sub, &ds.norm)?
            });
            k0 = k1;
        }
        let mut logits = if parts.len() == 1 { parts.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&parts, 0)? };
        let local_cols = logits.shape()[1];
        let mut split = group.filter(|_| self.ends.vocab_shards > 1);
        let mut head = &ds.markov_head;
        let mut lo = self.ends.vocab_lo;
        let mut gathered = false;
        let use_whole = markov_sharded() == 0;
        if let (Some(g), Some(whole)) = (split.filter(|_| use_whole), &ds.markov_whole) {
            // every rank's columns of all the blocks' logits gathered once, then the chain runs whole on each rank
            let (rows, per) = (logits.shape()[0], logits.shape()[1]);
            let all = g.all_gather(&logits)?; // [ranks x rows, per]
            let ranks = all.shape()[0] / rows;
            logits = all.reshape(&[ranks, rows, per])?.transpose_axes(&[1, 0, 2])?.reshape(&[rows, ranks * per])?;
            head = whole;
            lo = 0;
            split = None;
            gathered = true;
        }
        let cols = logits.shape()[1];
        let any_sampled = samplings.iter().any(|s| s.temperature > 0.0);
        let keep_log_q = want_log_q && any_sampled;
        let dscale = if keep_log_q { draft_temp_scale() } else { 1.0 };
        let use_fused = markov_fused() && crate::noise::fused();
        // keyed noise for the sampled slots (zeros for the greedy ones) and each slot's 1 / T
        let noise = if !use_fused && any_sampled && crate::noise::fused() {
            // every slot's positions in one launch (zeros for the greedy slots)
            let keys: Vec<Option<u64>> = (0..n as usize).flat_map(|k| { let (s, p) = (samplings[k], pos[k]); (1..=b).map(move |j| (s.temperature > 0.0).then(|| s.key(p + j))) }).collect();
            Some(self.noise_rows(&keys, gathered)?.reshape(&[n, b, cols])?)
        } else if !use_fused && any_sampled {
            let mut parts = Vec::with_capacity(n as usize);
            for k in 0..n as usize {
                if samplings[k].temperature > 0.0 {
                    let positions: Vec<i32> = (1..=b).map(|j| pos[k] + j).collect();
                    parts.push(self.keyed_noise(&samplings[k], &positions, gathered)?);
                } else {
                    parts.push(Array::zeros::<f32>(&[b, cols])?);
                }
            }
            Some(mlx_rs::ops::concatenate_axis(&parts, 0)?.reshape(&[n, b, cols])?)
        } else {
            None
        };
        let inv: Vec<f32> = samplings.iter().map(|s| if s.temperature > 0.0 { 1.0 / (s.temperature * dscale) } else { 1.0 }).collect();
        let inv_t = Array::from_slice(&inv, &[n, 1]);
        let inv_1d = Array::from_slice(&inv, &[n]);
        let logits_c = if use_fused { logits.as_dtype(Dtype::Float32)?.contiguous()? } else { logits.clone() };
        let sc_lo = if gathered && local_cols < cols { self.ends.vocab_lo } else { 0 };
        let logits3 = logits.reshape(&[n, b, cols])?;
        let hout3 = hout.reshape(&[n, b, -1])?;
        let mut cur = Array::from_slice(lasts, &[n]);
        let (mut toks, mut confs) = (Vec::with_capacity(b as usize), Vec::with_capacity(b as usize));
        let mut log_qs: Vec<Array> = if keep_log_q { Vec::with_capacity(b as usize) } else { Vec::new() };
        for k in 0..b {
            let e = ds.markov_embed.take_axis(&cur, 0)?; // [n, rank]
            let c = mlx_rs::ops::concatenate_axis(&[hout3.index((.., k, ..)).as_dtype(Dtype::Float32)?, e.as_dtype(Dtype::Float32)?], -1)?.matmul(&ds.conf)?;
            let mut lse_glob: Option<Array> = None;
            if use_fused {
                let bias_bf = e.matmul(head.t())?;
                let step_keys: Vec<Option<u64>> = (0..n as usize).map(|s| (samplings[s].temperature > 0.0).then(|| samplings[s].key(pos[s] + k + 1))).collect();
                let (triple, sc_local) = markov_step_reduce_fused(&logits_c, &bias_bf, &inv_1d, &step_keys, b, k, lo, keep_log_q, sc_lo, local_cols)?;
                cur = match split {
                    Some(g) => {
                        let all = g.all_gather(&triple)?; // [ranks x n, 3]
                        let ranks = all.shape()[0] / n;
                        let all = all.reshape(&[ranks, n, 3])?;
                        let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., .., 0)), 0, true)?; // [1, n]
                        if keep_log_q {
                            lse_glob = Some(all.index((.., .., 2)).logsumexp_axis(0, false)?.reshape(&[n, 1])?);
                        }
                        all.index((.., .., 1)).take_along_axis(&r, 0)?.reshape(&[n])?.as_dtype(Dtype::Int32)?
                    }
                    None => {
                        if keep_log_q {
                            lse_glob = Some(triple.index((.., 2..3)));
                        }
                        triple.index((.., 1)).as_dtype(Dtype::Int32)?
                    }
                };
                if keep_log_q {
                    let lse = lse_glob.expect("lse");
                    log_qs.push(sc_local.subtract(&lse)?.reshape(&[n, 1, local_cols])?);
                }
            } else {
                let bias = e.matmul(head.t())?.as_dtype(Dtype::Float32)?;
                let raw = logits3.index((.., k, ..)).add(&bias)?; // [n, cols]
                let (scaled, row) = if let Some(nz) = &noise {
                    let sc = raw.multiply(&inv_t)?;
                    let rw = sc.add(nz.index((.., k, ..)))?;
                    (Some(sc), rw)
                } else {
                    (None, raw)
                };
                let best = row.max_axis(-1, true)?; // [n, 1]
                let at = mlx_rs::ops::indexing::argmax_axis(&row, -1, true)?.as_dtype(Dtype::Int32)?.add(Array::from_slice(&[lo], &[1]))?;
                cur = match split {
                    Some(g) => {
                        if let (true, Some(sc)) = (keep_log_q, scaled.as_ref()) {
                            let lse_loc = sc.logsumexp_axis(-1, true)?; // [n, 1]
                            let triple = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?, lse_loc], 1)?; // [n, 3]
                            let all = g.all_gather(&triple)?; // [ranks x n, 3]
                            let ranks = all.shape()[0] / n;
                            let all = all.reshape(&[ranks, n, 3])?;
                            let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., .., 0)), 0, true)?; // [1, n]
                            lse_glob = Some(all.index((.., .., 2)).logsumexp_axis(0, false)?.reshape(&[n, 1])?);
                            all.index((.., .., 1)).take_along_axis(&r, 0)?.reshape(&[n])?.as_dtype(Dtype::Int32)?
                        } else {
                            let pair = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?], 1)?; // [n, 2]
                            let all = g.all_gather(&pair)?; // [ranks x n, 2], the vocabulary in rank order
                            let ranks = all.shape()[0] / n;
                            let all = all.reshape(&[ranks, n, 2])?;
                            let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., .., 0)), 0, true)?; // [1, n]
                            all.index((.., .., 1)).take_along_axis(&r, 0)?.reshape(&[n])?.as_dtype(Dtype::Int32)?
                        }
                    }
                    None => at.reshape(&[n])?,
                };
                if let (true, Some(sc)) = (keep_log_q, scaled.as_ref()) {
                    let lse = match lse_glob {
                        Some(l) => l,
                        None => sc.logsumexp_axis(-1, true)?,
                    };
                    let sc_local = if gathered && local_cols < cols {
                        sc.index((.., self.ends.vocab_lo..self.ends.vocab_lo + local_cols))
                    } else {
                        sc.clone()
                    };
                    log_qs.push(sc_local.subtract(&lse)?.reshape(&[n, 1, local_cols])?);
                }
            }
            toks.push(cur.reshape(&[n, 1])?);
            confs.push(c.reshape(&[n, 1])?);
        }
        let toks = mlx_rs::ops::concatenate_axis(&toks, 1)?; // [n, b]
        let confs = mlx_rs::ops::concatenate_axis(&confs, 1)?;
        let log_q_all = if keep_log_q {
            let a = mlx_rs::ops::concatenate_axis(&log_qs, 1)?; // [n, b, local_cols]
            if pend_trim() {
                eval([&toks, &confs])?;
                mlx_rs::transforms::async_eval([&a])?;
            } else {
                eval([&toks, &confs, &a])?;
            }
            Some(a)
        } else {
            eval([&toks, &confs])?;
            None
        };
        let (tv, cv) = (toks.as_slice::<i32>(), confs.as_slice::<f32>());
        let bu = b as usize;
        let mut out = Vec::with_capacity(n as usize);
        for s in 0..n as usize {
            let lq = match &log_q_all {
                Some(a) if samplings[s].temperature > 0.0 => Some(a.index((s as i32..s as i32 + 1, .., ..)).reshape(&[b, local_cols])?),
                _ => None,
            };
            out.push((tv[s * bu..(s + 1) * bu].to_vec(), cv[s * bu..(s + 1) * bu].to_vec(), lq));
        }
        DRAFT_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DRAFT_NS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_inner_ex(&self, batch: &Batch, slot: i32, pos: i32, t1: i32, sampling: &Sampling, want_log_q: bool, want_tree: bool, group: Option<&Group>) -> Result<(Vec<i32>, Vec<f32>, Option<Array>, Option<TreeAltDraft>), Exception> {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        let b = ds.block;
        let ids: Vec<i32> = std::iter::once(t1).chain(std::iter::repeat(ds.noise).take((b - 1) as usize)).collect();
        let (mut h, mut pre) = self.ends.begin(&ids)?;
        crate::quant::set_fast(true);
        let run = || -> Result<(Array, Array), Exception> {
            let (mut h, mut pre) = (h.clone(), pre.clone());
            for (si, st) in ds.stages.iter().enumerate() {
                let cap = st.attn.window + 16;
                (h, pre) = st.forward_draft(&ds.fused[si], &h, &pre, &batch.stage_rings[si], slot, cap, pos, group)?;
            }
            Ok((h, pre))
        };
        let step = run();
        crate::quant::set_fast(false);
        (h, pre) = step?;
        let hout = crate::hc::hc_pre(&h, &pre)?;
        let use_fp8_draft = spec_ratio() && crate::ends::draft_head_fp8();
        let mut logits = if use_fp8_draft {
            self.ends.logits_from_collapsed_draft(&hout, &ds.norm)?
        } else {
            self.ends.logits_from_collapsed(&hout, &ds.norm)?
        };
        let local_cols = logits.shape()[1];
        let mut split = group.filter(|_| self.ends.vocab_shards > 1);
        let mut head = &ds.markov_head;
        let mut lo = self.ends.vocab_lo;
        let mut gathered = false;
        let use_whole = markov_sharded() < 2;
        if let (Some(g), Some(whole)) = (split.filter(|_| use_whole), &ds.markov_whole) {
            // every rank's columns of the block's logits gathered once (the vocabulary in rank order), then the chain
            // runs whole on each rank: one exchange where a gather a step took five, one after the other
            let (n, per) = (logits.shape()[0], logits.shape()[1]);
            let all = g.all_gather(&logits)?; // [ranks x n, per]
            let ranks = all.shape()[0] / n;
            logits = all.reshape(&[ranks, n, per])?.transpose_axes(&[1, 0, 2])?.reshape(&[n, ranks * per])?;
            head = whole;
            lo = 0;
            split = None;
            gathered = true;
        }
        let cols = logits.shape()[1];
        let sampled = sampling.temperature > 0.0;
        let keep_log_q = want_log_q && sampled;
        let dscale = if keep_log_q { draft_temp_scale() } else { 1.0 };
        let use_fused = markov_fused() && crate::noise::fused();
        let do_tree = want_tree && split.is_none() && !use_fused && b >= 2;
        let noise = if !use_fused && sampled {
            let positions: Vec<i32> = (1..=b).map(|k| pos + k).collect();
            Some(self.keyed_noise(sampling, &positions, gathered)?)
        } else {
            None
        };
        let inv_t = Array::from_slice(&[if sampled { 1.0 / (sampling.temperature * dscale) } else { 1.0 }], &[1]);
        let logits_c = if use_fused { logits.as_dtype(Dtype::Float32)?.contiguous()? } else { logits.clone() };
        let sc_lo = if gathered && local_cols < cols { self.ends.vocab_lo } else { 0 };
        let mut cur = Array::from_slice(&[t1], &[1]);
        let (mut toks, mut confs) = (Vec::with_capacity(b as usize), Vec::with_capacity(b as usize));
        let mut log_qs: Vec<Array> = if keep_log_q { Vec::with_capacity(b as usize) } else { Vec::new() };
        let mut alt_toks: Vec<Array> = Vec::new();
        let mut alt_confs: Vec<Array> = Vec::new();
        let mut alt_log_qs: Vec<Array> = Vec::new();
        let mut root_q_ab: Option<(Array, Array)> = None;
        let mut cur_tree: Option<Array> = None; // [2]: [cur_a, cur_b] for k >= 1
        for k in 0..b {
            if let Some(ref cur2) = cur_tree {
                // Zero-extra-stage 2-branch Markov step (batch=2 reuses the exact same 66 MB `markov_head` DRAM read).
                let e = ds.markov_embed.take_axis(cur2, 0)?; // [2, rank]
                let hk = mlx_rs::ops::broadcast_to(hout.index((k..k + 1, ..)).as_dtype(Dtype::Float32)?, &[2, hout.shape()[1]])?;
                let c2 = mlx_rs::ops::concatenate_axis(&[hk, e.as_dtype(Dtype::Float32)?], -1)?.matmul(&ds.conf)?; // [2, 1]
                let bias = e.matmul(head.t())?.as_dtype(Dtype::Float32)?; // [2, cols]
                let raw = logits.index((k..k + 1, ..)).add(&bias)?; // [2, cols]
                let (scaled, row) = if let Some(nz) = &noise {
                    let sc = raw.multiply(&inv_t)?;
                    let rw = sc.add(nz.index((k..k + 1, ..)))?;
                    (Some(sc), rw)
                } else {
                    (None, raw)
                };
                let at2 = mlx_rs::ops::indexing::argmax_axis(&row, -1, false)?.as_dtype(Dtype::Int32)?; // [2]
                if let (true, Some(sc)) = (keep_log_q, scaled.as_ref()) {
                    let lse = sc.logsumexp_axis(-1, true)?; // [2, 1]
                    let sc_local = if gathered && local_cols < cols {
                        sc.index((.., self.ends.vocab_lo..self.ends.vocab_lo + local_cols))
                    } else {
                        sc.clone()
                    };
                    let lq2 = sc_local.subtract(&lse)?; // [2, local_cols]
                    log_qs.push(lq2.index((0..1, ..)));
                    alt_log_qs.push(lq2.index((1..2, ..)));
                }
                toks.push(at2.index(0..1));
                confs.push(c2.index((0..1, ..)));
                alt_toks.push(at2.index(1..2));
                alt_confs.push(c2.index((1..2, ..)));
                cur_tree = Some(at2);
                continue;
            }
            let e = ds.markov_embed.take_axis(&cur, 0)?; // [1, rank]
            let c = mlx_rs::ops::concatenate_axis(&[hout.index((k..k + 1, ..)).as_dtype(Dtype::Float32)?, e.as_dtype(Dtype::Float32)?], -1)?.matmul(&ds.conf)?;
            let mut lse_glob: Option<Array> = None;
            if use_fused {
                let bias_bf = e.matmul(head.t())?;
                let step_keys = [sampled.then(|| sampling.key(pos + k + 1))];
                let (triple, sc_local) = markov_step_reduce_fused(&logits_c, &bias_bf, &inv_t, &step_keys, b, k, lo, keep_log_q, sc_lo, local_cols)?;
                cur = match split {
                    Some(g) => {
                        let all = g.all_gather(&triple)?; // [ranks, 3]
                        let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., 0..1)), 0, false)?;
                        if keep_log_q {
                            lse_glob = Some(all.index((.., 2..3)).logsumexp_axis(0, false)?.reshape(&[1, 1])?);
                        }
                        all.index((.., 1..2)).take_axis(&r, 0)?.reshape(&[1])?.as_dtype(Dtype::Int32)?
                    }
                    None => {
                        if keep_log_q {
                            lse_glob = Some(triple.index((.., 2..3)));
                        }
                        triple.index((.., 1)).as_dtype(Dtype::Int32)?
                    }
                };
                if keep_log_q {
                    let lse = lse_glob.expect("lse");
                    log_qs.push(sc_local.subtract(&lse)?); // [1, local_cols]
                }
            } else {
                let bias = e.matmul(head.t())?.as_dtype(Dtype::Float32)?;
                let raw = logits.index((k..k + 1, ..)).add(&bias)?;
                let (scaled, row) = if let Some(nz) = &noise {
                    let sc = raw.multiply(&inv_t)?;
                    let rw = sc.add(nz.index((k..k + 1, ..)))?;
                    (Some(sc), rw)
                } else {
                    (None, raw)
                };
                let best = row.max_axis(-1, true)?;
                let at = mlx_rs::ops::indexing::argmax_axis(&row, -1, true)?.as_dtype(Dtype::Int32)?.add(Array::from_slice(&[lo], &[1]))?;
                cur = match split {
                    Some(g) => {
                        if let (true, Some(sc)) = (keep_log_q, scaled.as_ref()) {
                            let lse_loc = sc.logsumexp_axis(-1, true)?; // [1, 1]
                            let triple = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?, lse_loc], 1)?; // [1, 3]
                            let all = g.all_gather(&triple)?; // [ranks, 3]
                            let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., 0..1)), 0, false)?;
                            lse_glob = Some(all.index((.., 2..3)).logsumexp_axis(0, false)?.reshape(&[1, 1])?);
                            all.index((.., 1..2)).take_axis(&r, 0)?.reshape(&[1])?.as_dtype(Dtype::Int32)?
                        } else {
                            let pair = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?], 1)?; // [1, 2]
                            let all = g.all_gather(&pair)?; // [ranks, 2], the vocabulary in rank order
                            let r = mlx_rs::ops::indexing::argmax_axis(&all.index((.., 0..1)), 0, false)?;
                            all.index((.., 1..2)).take_axis(&r, 0)?.reshape(&[1])?.as_dtype(Dtype::Int32)?
                        }
                    }
                    None => at.reshape(&[1])?,
                };
                if let (true, Some(sc)) = (keep_log_q, scaled.as_ref()) {
                    let lse = match lse_glob {
                        Some(l) => l,
                        None => sc.logsumexp_axis(-1, true)?,
                    };
                    let sc_local = if gathered && local_cols < cols {
                        sc.index((.., self.ends.vocab_lo..self.ends.vocab_lo + local_cols))
                    } else {
                        sc.clone()
                    };
                    log_qs.push(sc_local.subtract(&lse)?); // [1, local_cols]
                }
                if do_tree && k == 0 {
                    // Find highest-probability runner-up `b0 != a0` on `raw0` (or `scaled` if sampled) and branch k=1..b.
                    let score_ref = scaled.as_ref().unwrap_or(&row);
                    let a0_idx = cur.reshape(&[1, 1])?;
                    let masked = score_ref.put_along_axis(&a0_idx, &Array::from_slice(&[f32::NEG_INFINITY], &[1, 1]), -1)?;
                    let b0_idx = mlx_rs::ops::indexing::argmax_axis(&masked, -1, true)?.as_dtype(Dtype::Int32)?; // [1, 1]
                    let lse0 = score_ref.logsumexp_axis(-1, true)?;
                    let q_a0 = score_ref.take_along_axis(&a0_idx, -1)?.subtract(&lse0)?.exp()?;
                    let q_b0 = score_ref.take_along_axis(&b0_idx, -1)?.subtract(&lse0)?.exp()?;
                    root_q_ab = Some((q_a0.reshape(&[1])?, q_b0.reshape(&[1])?));
                    let b0 = b0_idx.reshape(&[1])?;
                    alt_toks.push(b0.clone());
                    cur_tree = Some(mlx_rs::ops::concatenate_axis(&[cur.clone(), b0], 0)?); // [2]
                }
            }
            toks.push(cur.clone());
            confs.push(c);
        }
        let toks = mlx_rs::ops::concatenate_axis(&toks, 0)?;
        let confs = mlx_rs::ops::concatenate_axis(&confs, 0)?.reshape(&[-1])?;
        let log_q = if keep_log_q { Some(mlx_rs::ops::concatenate_axis(&log_qs, 0)?) } else { None };
        let alt_eval = if let Some((qa, qb)) = root_q_ab {
            let atoks = mlx_rs::ops::concatenate_axis(&alt_toks, 0)?; // [b]
            let aconfs = mlx_rs::ops::concatenate_axis(&alt_confs, 0)?.reshape(&[-1])?; // [b-1]
            let alq = if keep_log_q && !alt_log_qs.is_empty() {
                Some(mlx_rs::ops::concatenate_axis(&alt_log_qs, 0)?) // [b-1, local_cols]
            } else {
                None
            };
            Some((atoks, aconfs, qa, qb, alq))
        } else {
            None
        };
        graph_count::count(&[&toks, &confs]);
        let tb = std::time::Instant::now();
        if let Some((ref atoks, ref aconfs, ref qa, ref qb, ref alq)) = alt_eval {
            if let Some(ref lq) = log_q {
                if pend_trim() {
                    eval([&toks, &confs, atoks, aconfs, qa, qb])?;
                    if let Some(alq_arr) = alq {
                        mlx_rs::transforms::async_eval([lq, alq_arr])?;
                    } else {
                        mlx_rs::transforms::async_eval([lq])?;
                    }
                } else if let Some(alq_arr) = alq {
                    eval([&toks, &confs, atoks, aconfs, qa, qb, lq, alq_arr])?;
                } else {
                    eval([&toks, &confs, atoks, aconfs, qa, qb, lq])?;
                }
            } else {
                eval([&toks, &confs, atoks, aconfs, qa, qb])?;
            }
        } else if let Some(ref lq) = log_q {
            if pend_trim() {
                eval([&toks, &confs])?;
                mlx_rs::transforms::async_eval([lq])?;
            } else {
                eval([&toks, &confs, lq])?;
            }
        } else {
            eval([&toks, &confs])?;
        }
        DRAFT_NS[1].fetch_add(tb.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let alt = alt_eval.map(|(atoks, aconfs, qa, qb, alq)| TreeAltDraft {
            tokens: atoks.as_slice::<i32>().to_vec(),
            cont_confs: aconfs.as_slice::<f32>().to_vec(),
            q_a0: qa.as_slice::<f32>()[0],
            q_b0: qb.as_slice::<f32>()[0],
            log_q_cont: alq,
        });
        Ok((toks.as_slice::<i32>().to_vec(), confs.as_slice::<f32>().to_vec(), log_q, alt))
    }

    /// Compiles what DSpark rounds launch before they are timed: a verify of every width from 1 to 6 rows on the session
    /// in slot `slot` (each rolled back to nothing kept, so the session is as it was) and one draft. The fused launches
    /// compile a variant for each row count the first time it runs; a policy that picks the width round by round
    /// otherwise pays those compiles inside its rounds and learns the stalls as the verify's price.
    pub fn warm_rounds(&self, batch: &mut Batch, slot: i32, s: &mut Session, t1: i32, group: Option<&Group>) -> Result<(), Exception> {
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        for r in 1..=(ds.block as usize + 1) {
            let snap = batch.snapshot(s);
            let block = vec![t1; r];
            let (logits, _) = self.step_block(batch, &[slot], std::slice::from_mut(s), &[block.clone()], &ds.targets, group)?;
            let _ = self.best_of(&logits, group)?;
            batch.rollback(self, slot, s, &snap, &block, 0)?;
        }
        let _ = self.draft(batch, slot, s.position, t1, group)?;
        Ok(())
    }

    /// One greedy DSpark round for the session in slot `slot` whose committed token at its position is `t1`
    /// (mlx-serve's `dsparkRoundWith`): the draft, the trunk over `[t1, drafts]` as one block, the longest prefix of
    /// drafts the trunk's own best tokens agree with, the rest rolled back, the kept rows' main rows committed.
    /// Returns the committed tokens (the accepted drafts and the trunk's token after them) and how many were accepted.
    pub fn dspark_round(&self, batch: &mut Batch, slot: i32, s: &mut Session, t1: i32, pol: &mut RoundPolicy, group: Option<&Group>) -> Result<(Vec<i32>, usize), Exception> {
        self.dspark_round_with(batch, slot, s, t1, pol, &Sampling::greedy(), group)
    }

    /// `dspark_round` for a sampled request: keyed drafts, and the verify's tokens sampled with the same keys, so a
    /// draft is accepted when it is the token the sampler draws (one-hot acceptance; the output is the sampler's).
    #[allow(clippy::too_many_arguments)]
    /// DSpark rounds for several slots at once (mlx-serve's `dspark_group.zig`): one stage pass drafts every slot's
    /// block (`draft_many`), the group's verify rows are bought together (`policy::choose_group_rows`, priced by the
    /// group's verify cost `gp.cost` at that many sessions), one block step verifies them, and each slot accepts under its
    /// own sampling, keeps its accepted prefix and rolls the rest back. One drafting decision for the group
    /// (`gp.drafting`); rank 0's decisions travel in one gathered vector. Returns each slot's committed tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_group_round(&self, batch: &mut Batch, slots: &[i32], sessions: &mut [Session], lasts: &[i32], samplings: &[Sampling], gp: &mut RoundPolicy, group: Option<&Group>) -> Result<Vec<Vec<i32>>, Exception> {
        self.dspark_group_round_with_copies(batch, slots, sessions, lasts, samplings, gp, group, None, None, None)
    }

    /// `dspark_group_round` with optional per-slot prompt-lookup copy proposals (`copies[k]` non-empty means slot `k`
    /// proposes those tokens instead of joining `draft_many`; optional `copy_probs[k]` gives slot `k`'s calibrated
    /// per-token survival probability; optional `verified_out` receives each slot's actually verified draft count).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dspark_group_round_with_copies(
        &self,
        batch: &mut Batch,
        slots: &[i32],
        sessions: &mut [Session],
        lasts: &[i32],
        samplings: &[Sampling],
        gp: &mut RoundPolicy,
        group: Option<&Group>,
        copies: Option<&[Vec<i32>]>,
        copy_probs: Option<&[f32]>,
        mut verified_out: Option<&mut Vec<usize>>,
    ) -> Result<Vec<Vec<i32>>, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        use std::sync::atomic::Ordering::Relaxed;
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        let n = slots.len();
        if n == 0 || n > crate::policy::MAX_GROUP_ROWS || sessions.len() != n || lasts.len() != n || samplings.len() != n {
            return Err(Exception::custom("dspark_group_round: 1 to 16 slots, each with a session, a last token and a sampling"));
        }
        if let Some(c) = copies {
            if c.len() != n {
                return Err(Exception::custom("dspark_group_round: copies must match slots length"));
            }
        }
        let is_copy = |k: usize| copies.and_then(|c| c.get(k)).is_some_and(|v| !v.is_empty());
        let stage_idx: Vec<usize> = (0..n).filter(|&k| !is_copy(k)).collect();
        let has_copy = stage_idx.len() < n;
        let t0 = std::time::Instant::now();
        crate::policy::rests_from_env();
        let never_skip = crate::policy::NEVER_SKIP.load(Relaxed);
        timeline::mark("group draft");
        let t_s0 = std::time::Instant::now();
        let draft = if stage_idx.is_empty() {
            false
        } else if skip_draft_sync() && (gp.fixed || never_skip) {
            true
        } else {
            rank0_says(group, (gp.fixed || never_skip || gp.drafting.should_draft()) as i32)? != 0
        };
        GROUP_DETAIL_NS[0].fetch_add(t_s0.elapsed().as_nanos() as u64, Relaxed);
        let pos: Vec<i32> = sessions.iter().map(|s| s.position).collect();
        let share = decode_engram_share(group);
        let want_ratio = spec_ratio();
        let pre_ids = if (draft || has_copy) && engram_prefetch() { self.next_row_ids(&sessions.iter().collect::<Vec<_>>(), lasts) } else { Vec::new() };
        let stage_drafts: Vec<(Vec<i32>, Vec<f32>, Option<Array>)> = std::thread::scope(|sc| -> Result<_, Exception> {
            // the sessions' next rows' Engram rows into the row store while the drafter runs (`engram_prefetch`)
            let reads: Vec<_> = self.engrams.iter().zip(&pre_ids).map(|((_, _, e), r)| {
                let src = e.source();
                sc.spawn(move || match share {
                    Some(sh) => src.read_share(r, sh),
                    None => src.read(r),
                })
            }).collect();
            let d = if draft && !stage_idx.is_empty() {
                let dlen = group_draft_len(stage_idx.len(), ds.block);
                if stage_idx.len() == n {
                    self.draft_many_len_ex(batch, slots, &pos, lasts, samplings, dlen, want_ratio, group)?
                } else {
                    let s_slots: Vec<i32> = stage_idx.iter().map(|&k| slots[k]).collect();
                    let s_pos: Vec<i32> = stage_idx.iter().map(|&k| pos[k]).collect();
                    let s_lasts: Vec<i32> = stage_idx.iter().map(|&k| lasts[k]).collect();
                    let s_samp: Vec<Sampling> = stage_idx.iter().map(|&k| samplings[k]).collect();
                    self.draft_many_len_ex(batch, &s_slots, &s_pos, &s_lasts, &s_samp, dlen, want_ratio, group)?
                }
            } else {
                vec![(Vec::new(), Vec::new(), None); stage_idx.len()]
            };
            for h in reads {
                h.join().map_err(|_| Exception::custom("an Engram prefetch thread panicked"))??;
            }
            Ok(d)
        })?;
        let mut stage_it = stage_drafts.into_iter();
        let drafts: Vec<(Vec<i32>, Vec<f32>, Option<Array>)> = (0..n)
            .map(|k| {
                if is_copy(k) {
                    (copies.expect("copies")[k].clone(), Vec::new(), None)
                } else {
                    stage_it.next().unwrap_or((Vec::new(), Vec::new(), None))
                }
            })
            .collect();
        let t1 = std::time::Instant::now();
        if draft && !stage_idx.is_empty() {
            let ms = (t1 - t0).as_secs_f32() * 1e3;
            gp.draft_ms = if gp.drafted == 0 { ms } else { gp.draft_ms + 0.1 * (ms - gp.draft_ms) };
            gp.drafted += 1;
        }
        // the group's likeliest drafts, as many as pay at the group's verify price (rank 0's choice)
        let mut probs_all: Vec<Vec<f32>> = Vec::new();
        let takes: Vec<usize> = if !draft && !has_copy {
            vec![0; n]
        } else if gp.fixed {
            let room = crate::policy::row_cap().saturating_sub(n);
            let mut left = room;
            drafts.iter().map(|d| { let t = d.0.len().min(left); left -= t; t }).collect()
        } else {
            // Feed copy proposals (using calibrated per-slot prob if supplied, else global `copy_prob()`) alongside
            // DSpark confidences into `choose_group_rows` so the unified policy buys the best expected tokens/ms.
            let default_cprob = copy_prob();
            let probs: Vec<Vec<f32>> = (0..n)
                .map(|k| {
                    if is_copy(k) {
                        let p = copy_probs.and_then(|cp| cp.get(k).copied()).filter(|&v| v > 0.0).unwrap_or(default_cprob).clamp(0.25, 0.99);
                        vec![p; drafts[k].0.len()]
                    } else {
                        drafts[k].1.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
                    }
                })
                .collect();
            let refs: Vec<&[f32]> = probs.iter().map(|v| v.as_slice()).collect();
            let v2 = crate::policy::policy_v2();
            let base_draft_ms = if draft && !stage_idx.is_empty() { gp.draft_ms } else { 0.0 };
            let (picks, _) = crate::policy::choose_group_rows(&refs, |rows| base_draft_ms + if v2 { gp.cost.ms_v2(n, rows) } else { gp.cost.ms(n, rows) });
            let picks: Vec<i32> = picks.iter().map(|&p| p as i32).collect();
            probs_all = probs;
            let t_sp = std::time::Instant::now();
            let agreed = rank0_says_all(group, &picks)?.iter().map(|&p| p.max(0) as usize).collect();
            GROUP_DETAIL_NS[1].fetch_add(t_sp.elapsed().as_nanos() as u64, Relaxed);
            agreed
        };
        if let Some(vo) = verified_out.as_mut() {
            vo.clear();
            vo.extend((0..n).map(|k| takes[k].min(drafts[k].0.len())));
        }
        let blocks: Vec<Vec<i32>> = (0..n)
            .map(|k| {
                let mut b = vec![lasts[k]];
                b.extend_from_slice(&drafts[k].0[..takes[k].min(drafts[k].0.len())]);
                b
            })
            .collect();
        let snaps: Vec<VerifySnap> = sessions.iter().map(|s| batch.snapshot(s)).collect();
        timeline::mark("group verify");
        // `group_verify_each` (a lab switch): each session's block verified alone, row-exact as a lone round's, to
        // tell what the batched verify's rounding does to the drafter's rings (their main rows) from the policy
        // (each call leaves only its own session's compressor rows in `last_comp`: kept a session, put back for its
        // rollback)
        let mut comps: Vec<Vec<_>> = Vec::new();
        let t_vi = std::time::Instant::now();
        let (logits, mh) = if crate::policy::VERIFY_EACH.load(Relaxed) && n > 1 {
            let (mut ls, mut ms) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for k in 0..n {
                let (l, m) = self.step_block(batch, &slots[k..k + 1], &mut sessions[k..k + 1], &blocks[k..k + 1], &ds.targets, group)?;
                comps.push(batch.layers.iter().map(|l| l.last_comp.clone()).collect());
                ls.push(l);
                if let Some(m) = m {
                    ms.push(m);
                }
            }
            let mh = if ms.len() == n { Some(mlx_rs::ops::concatenate_axis(&ms, 0)?) } else { None };
            (mlx_rs::ops::concatenate_axis(&ls, 0)?, mh)
        } else {
            self.step_block(batch, slots, sessions, &blocks, &ds.targets, group)?
        };
        GROUP_DETAIL_NS[2].fetch_add(t_vi.elapsed().as_nanos() as u64, Relaxed);
        // every row at once: row j of slot k is the prediction for position pos[k] + j + 1
        let draft_log_qs: Vec<Option<&Array>> = drafts.iter().map(|d| d.2.as_ref()).collect();
        let use_ratio = want_ratio && draft_log_qs.iter().enumerate().any(|(k, q)| q.is_some() && blocks[k].len() > 1);
        let rows: Vec<(Sampling, i32)> = if use_ratio {
            Vec::new()
        } else {
            (0..n).flat_map(|k| { let (sk, pk) = (samplings[k], pos[k]); (0..blocks[k].len() as i32).map(move |j| (sk, pk + j + 1)) }).collect()
        };
        let early_ratio = if use_ratio && sample_first() {
            Some(self.verify_ratio_start(&logits, &blocks, samplings, &pos, &draft_log_qs, group)?)
        } else {
            None
        };
        let early = if !use_ratio && sample_first() { Some(self.sample_rows_start(&logits, &rows, group)?) } else { None };
        // every block row's ring rows queued behind the verify (see `commit_prepare`), the kept ones scattered below
        let prepared = match &mh {
            Some(m) if !commit_late() => {
                let at: Vec<i32> = (0..n).flat_map(|k| { let p = pos[k]; (0..blocks[k].len() as i32).map(move |j| p + j) }).collect();
                let p = batch.commit_prepare_at(self, &at, m)?;
                mlx_rs::transforms::async_eval(p.iter())?;
                Some(p)
            }
            _ => None,
        };
        let t_sw = std::time::Instant::now();
        let verdicts: Vec<(Vec<i32>, usize)> = if use_ratio {
            let p = match early_ratio {
                Some(p) => p,
                None => self.verify_ratio_start(&logits, &blocks, samplings, &pos, &draft_log_qs, group)?,
            };
            self.verify_ratio_end(p, &blocks, samplings, &pos, &draft_log_qs, group)?
        } else {
            let best = match early {
                Some(p) => self.sample_end(p)?,
                None => self.sample_rows(&logits, &rows, group)?,
            };
            let mut v = Vec::with_capacity(n);
            let mut o = 0usize;
            for k in 0..n {
                let len = blocks[k].len();
                let bk = &best[o..o + len];
                let dk = &blocks[k][1..];
                let mut a = 0;
                while a < dk.len() && dk[a] == bk[a] {
                    a += 1;
                }
                v.push((bk[..a + 1].to_vec(), a));
                o += len;
            }
            v
        };
        GROUP_DETAIL_NS[3].fetch_add(t_sw.elapsed().as_nanos() as u64, Relaxed);
        timeline::mark("group commit");
        let t2 = std::time::Instant::now();
        let verify_ms = (t2 - t1).as_secs_f32() * 1e3;
        let total: usize = blocks.iter().map(|b| b.len()).sum();
        gp.cost.sample(n, total, verify_ms);
        let mut out = Vec::with_capacity(n);
        let (mut off, mut accepted) = (0usize, 0usize);
        let mut commits = Vec::with_capacity(n);
        let mut kept_rows = Vec::with_capacity(n);
        for (k, (emitted, a)) in verdicts.into_iter().enumerate() {
            let len = blocks[k].len();
            let keep = a + 1;
            if keep < len {
                if let Some(c) = comps.get(k) {
                    for (l, lc) in batch.layers.iter_mut().zip(c) {
                        l.last_comp = lc.clone();
                    }
                }
                batch.rollback(self, slots[k], &mut sessions[k], &snaps[k], &blocks[k], keep)?;
            }
            if let Some(mh) = &mh {
                if prepared.is_none() {
                    commits.push((slots[k], pos[k], mh.index((off as i32..(off + keep) as i32, ..))));
                }
            }
            kept_rows.push((slots[k], pos[k], off as i32, keep as i32));
            out.push(emitted);
            if !is_copy(k) {
                gp.verified += (len - 1) as u64;
                gp.accepted += a as u64;
                accepted += a;
                // by block position: verified, accepted, predicted (the chained probability the policy priced it at)
                let mut chain = 1.0f64;
                for j in 0..(len - 1).min(4) {
                    let pj = probs_all.get(k).and_then(|p| p.get(j)).copied().unwrap_or(0.0) as f64;
                    chain *= pj;
                    gp.predicted += chain;
                    crate::policy::GROUP_POS[j][0].fetch_add(1, Relaxed);
                    crate::policy::GROUP_POS[j][1].fetch_add((j < a) as u64, Relaxed);
                    crate::policy::GROUP_POS[j][2].fetch_add((chain * 1e6) as u64, Relaxed);
                }
            }
            off += len;
        }
        // every slot's kept main rows into the drafter's rings at once
        match &prepared {
            Some(p) => batch.commit_prepared_many(self, p, &kept_rows)?,
            None => batch.commit_main_many(self, &commits)?,
        }
        if draft && !gp.fixed && !has_copy {
            // what the accepted drafts saved (plain group steps: one gives every slot a token) against what the round
            // spent beyond one plain group step
            let plain = gp.cost.plain_ms(n);
            gp.drafting.record(accepted as f32 * plain / n as f32, gp.draft_ms + (verify_ms - plain).max(0.0));
        }
        // the round's state writes go to the GPU now (as a lone slot's round does)
        let mut pend: Vec<&Array> = batch.stage_rings.iter().collect();
        let trim = pend_trim();
        for l in &batch.layers {
            if !trim {
                pend.push(&l.ring);
            }
            if let Some(c) = &l.carry {
                pend.push(c);
            }
        }
        for s in sessions.iter() {
            pend.extend(s.pending());
        }
        mlx_rs::transforms::async_eval(pend)?;
        let t3 = std::time::Instant::now();
        for (i, d) in [t1 - t0, t2 - t1, t3 - t2].iter().enumerate() {
            GROUP_ROUND_NS[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        GROUP_ROUND_COUNT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GROUP_ROUND_COUNT[1].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        GROUP_ROUND_COUNT[2].fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(out)
    }

    pub fn dspark_round_with(&self, batch: &mut Batch, slot: i32, s: &mut Session, t1: i32, pol: &mut RoundPolicy, sampling: &Sampling, group: Option<&Group>) -> Result<(Vec<i32>, usize), Exception> {
        self.lone_round(batch, slot, None, s, t1, pol, sampling, group, None, None)
    }

    /// Lone DSpark round with an optional guaranteed-empty `scratch_slot` for zero-extra-stage 2-branch tree verification.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_round_with_scratch(&self, batch: &mut Batch, slot: i32, scratch_slot: Option<i32>, s: &mut Session, t1: i32, pol: &mut RoundPolicy, sampling: &Sampling, group: Option<&Group>) -> Result<(Vec<i32>, usize), Exception> {
        self.lone_round(batch, slot, scratch_slot, s, t1, pol, sampling, group, None, None)
    }

    /// Lone DSpark round with optional `scratch_slot` and Rank-0 hybrid copy-suffix extender.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_round_with_extend(&self, batch: &mut Batch, slot: i32, scratch_slot: Option<i32>, s: &mut Session, t1: i32, pol: &mut RoundPolicy, sampling: &Sampling, group: Option<&Group>, copy_extender: Option<CopyExtendFn<'_>>) -> Result<(Vec<i32>, usize), Exception> {
        self.lone_round(batch, slot, scratch_slot, s, t1, pol, sampling, group, None, copy_extender)
    }

    /// Copy proposals use the same target sampler, rollback and DSpark ring commits as a normal round.
    pub(crate) fn copy_round_with(&self, batch: &mut Batch, slot: i32, s: &mut Session, t1: i32, pol: &mut RoundPolicy, sampling: &Sampling, group: Option<&Group>, drafts: &[i32]) -> Result<(Vec<i32>, usize), Exception> {
        if drafts.is_empty() || drafts.len() >= crate::policy::MAX_GROUP_ROWS {
            return Err(Exception::custom("copy round: invalid draft count"));
        }
        self.lone_round(batch, slot, None, s, t1, pol, sampling, group, Some(drafts), None)
    }

    #[allow(clippy::too_many_arguments)]
    fn lone_round(&self, batch: &mut Batch, slot: i32, scratch_slot: Option<i32>, s: &mut Session, t1: i32, pol: &mut RoundPolicy, sampling: &Sampling, group: Option<&Group>, copy: Option<&[i32]>, copy_extender: Option<CopyExtendFn<'_>>) -> Result<(Vec<i32>, usize), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let ds = self.dspark.as_ref().ok_or_else(|| Exception::custom("DSpark is not loaded (DSV41_DSPARK=1)"))?;
        let t0 = std::time::Instant::now();
        // whether this round drafts (a round that does not is a plain step that still commits its main row)
        static NEVER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let never = *NEVER.get_or_init(|| std::env::var("DSV41_DSPARK_NEVER").is_ok());
        // Every rank must run the same round: the policy reads each rank's own clock, so rank 0's decisions are the
        // round's (mlx-serve: "rank 0's plan decides"), each sent in one small gather.
        // Rank 0 already sent the copy proposal to each rank in the serving operation.
        let draft = copy.is_none() && rank0_says(group, (!never && (pol.fixed || pol.drafting.should_draft())) as i32)? != 0;
        lone_tick(0, t0);
        timeline::mark("dspark draft");
        let share = decode_engram_share(group);
        let want_ratio = spec_ratio() && copy.is_none() && sampling.temperature > 0.0;
        // 2-branch speculative tree is opt-in and greedy-only (`T == 0`): under `T > 0` maximal-coupling residual
        // sampling, `max(0, p(b0) - q(b0))` suppresses runner-up modes whenever `q(b0)` is large.
        let want_tree = draft && !pol.fixed && !want_ratio && sampling.temperature == 0.0 && scratch_slot.is_some() && tree_draft();
        let pre_ids = if draft && engram_prefetch() { self.next_row_ids(&[&*s], &[t1]) } else { Vec::new() };
        let (stage_drafts, conf, draft_log_q, tree_alt) = std::thread::scope(|sc| -> Result<_, Exception> {
            let reads: Vec<_> = self.engrams.iter().zip(&pre_ids).map(|((_, _, e), r)| {
                let src = e.source();
                sc.spawn(move || match share {
                    Some(sh) => src.read_share(r, sh),
                    None => src.read(r),
                })
            }).collect();
            let d = if draft {
                self.draft_with_tree_ex(batch, slot, s.position, t1, sampling, want_ratio, want_tree, group)?
            } else {
                (Vec::new(), Vec::new(), None, None)
            };
            for h in reads {
                h.join().map_err(|_| Exception::custom("an Engram prefetch thread panicked"))??;
            }
            Ok(d)
        })?;
        timeline::mark("dspark verify");
        let t1_ = std::time::Instant::now();
        if draft {
            let ms = (t1_ - t0).as_secs_f32() * 1e3;
            pol.draft_ms = if pol.drafted == 0 { ms } else { pol.draft_ms + 0.1 * (ms - pol.draft_ms) };
            pol.drafted += 1;
        }
        // the drafts worth their verify rows: each accepted (given the ones before were) at the sigmoid of its
        // calibrated confidence logit, priced by the measured verify cost
        let p: Vec<f32> = conf.iter().map(|c| 1.0 / (1.0 + (-c).exp())).collect();
        let mut p_eff: Vec<f32> = p.clone();
        let mut extended_drafts: Option<Vec<i32>> = None;
        let mut ext_proposed = 0usize;
        let drafts_base = copy.unwrap_or(&stage_drafts);
        let (take, take_b) = if copy.is_some() {
            (drafts_base.len(), 0usize)
        } else if !draft {
            (0usize, 0usize)
        } else if pol.fixed {
            (drafts_base.len(), 0usize)
        } else if let (Some(alt), Some(_)) = (tree_alt.as_ref(), scratch_slot) {
            let p_a0 = p.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let p_b0 = (1.0 - p_a0) * (alt.q_b0 / (1.0 - alt.q_a0 + 1e-6)).clamp(0.0, 0.85);
            let p_b_cont: Vec<f32> = alt.cont_confs.iter().map(|c| 1.0 / (1.0 + (-c).exp())).collect();
            let v2 = crate::policy::policy_v2();
            let row_ms = pol.cost.row_learned_ms();
            let lin_cost = |rows: usize| pol.draft_ms + if v2 { pol.cost.ms_v2(1, rows) } else { pol.cost.ms(1, rows) };
            // Branch B's duplicate root `t1` shares the exact same MoE experts with Branch A's `t1` via `moe_dedup`,
            // so its marginal cost is ~0.35 of a distinct draft row while the `tb` unique branch rows cost full rows.
            let tr_cost = |rows_a: usize, rows_b: usize| {
                let eff_rows = (rows_a + rows_b.saturating_sub(1)).min(crate::policy::MAX_GROUP_ROWS);
                pol.draft_ms + (if v2 { pol.cost.ms_v2(1, eff_rows) } else { pol.cost.ms(1, eff_rows) }) + 0.35 * row_ms
            };
            let (ta, tb) = crate::policy::choose_tree_rows(&p, p_b0, &p_b_cont, lin_cost, tr_cost);
            let tr = std::time::Instant::now();
            let agreed = rank0_says_all(group, &[ta as i32, tb as i32])?;
            lone_tick(2, tr);
            (agreed[0].max(0) as usize, agreed[1].max(0) as usize)
        } else if dspark_copy_extend() && sampling.temperature == 0.0 && !want_ratio {
            // Hybrid DSpark -> Copy Suffix Extension: on greedy lone rounds, rank 0 checks whether the virtual tail
            // `[...history, stage_drafts]` matches the session's prompt/output or SharedCopyPool when DSpark's 5-token
            // survival probability is >= 0.35. The combined probability vector `[p0..p4, p_ext..]` is priced by
            // `choose_group_rows`, and `[take, ext_0..ext_9]` piggybacks on the single existing `rank0_says_all` sync.
            const MAX_EXT: usize = 10;
            let v2 = crate::policy::policy_v2();
            let is_rank0 = group.map_or(true, |g| g.rank() == 0);
            let mut msg = [0i32; 1 + MAX_EXT];
            if is_rank0 {
                let base_len = stage_drafts.len();
                let room = crate::policy::row_cap().saturating_sub(1 + base_len).min(MAX_EXT);
                let p_chain: f32 = p.iter().copied().product();
                let ext = if room > 0 && base_len == ds.block as usize && p_chain >= 0.35 {
                    copy_extender.and_then(|f| f(&stage_drafts, room))
                } else {
                    None
                };
                if let Some((ext_toks, p_ext)) = ext.filter(|(v, _)| !v.is_empty()) {
                    let k_ext = ext_toks.len().min(room);
                    p_eff.reserve(k_ext);
                    for _ in 0..k_ext {
                        p_eff.push(p_ext.clamp(0.25, 0.99));
                    }
                    let (picks, _) = crate::policy::choose_group_rows(&[&p_eff], |rows| {
                        pol.draft_ms + if v2 { pol.cost.ms_v2(1, rows) } else { pol.cost.ms(1, rows) }
                    });
                    let chosen = picks[0] as usize;
                    msg[0] = chosen as i32;
                    if chosen > base_len {
                        let used = (chosen - base_len).min(k_ext);
                        msg[1..1 + used].copy_from_slice(&ext_toks[..used]);
                    }
                } else {
                    let (picks, _) = crate::policy::choose_group_rows(&[&p], |rows| {
                        pol.draft_ms + if v2 { pol.cost.ms_v2(1, rows) } else { pol.cost.ms(1, rows) }
                    });
                    msg[0] = picks[0] as i32;
                }
            }
            let tr = std::time::Instant::now();
            let agreed = rank0_says_all(group, &msg)?;
            lone_tick(2, tr);
            let base_len = stage_drafts.len();
            let chosen = (agreed[0].max(0) as usize).min(base_len + MAX_EXT);
            if chosen > base_len {
                let extra = chosen - base_len;
                let mut combined = Vec::with_capacity(chosen);
                combined.extend_from_slice(&stage_drafts);
                combined.extend_from_slice(&agreed[1..1 + extra]);
                extended_drafts = Some(combined);
                ext_proposed = extra;
            }
            (chosen, 0usize)
        } else {
            // a round's time is its draft and its verify: pricing the verify alone made one draft look best, and the
            // drafting check then found drafting did not pay (window 24). Under policy_v2, price verify rows from
            // the measured (1, rows) table (`ms_v2`) so NAX row-threshold discounts are captured accurately.
            let v2 = crate::policy::policy_v2();
            let (picks, _) = crate::policy::choose_group_rows(&[&p], |rows| {
                pol.draft_ms + if v2 { pol.cost.ms_v2(1, rows) } else { pol.cost.ms(1, rows) }
            });
            let tr = std::time::Instant::now();
            let v = rank0_says(group, picks[0] as i32)? as usize;
            lone_tick(2, tr);
            (v, 0usize)
        };
        let drafts = match extended_drafts.as_deref() {
            Some(ext) => &ext[..take],
            None => &drafts_base[..take],
        };
        let mut chain = 1.0f64;
        for &pk in p_eff.iter().take(take) {
            chain *= pk as f64;
            pol.predicted += chain;
        }
        let mut block = vec![t1];
        block.extend_from_slice(drafts);

        // 2-branch speculative tree verification (uses a guaranteed-empty scratch slot for 100% bit-exact Window +
        // Sparse CSA2 execution across all compressor ratios in ONE batched `step_block` call).
        if let (Some(scratch), Some(alt), true) = (scratch_slot, tree_alt.as_ref(), take_b > 0 && take > 0) {
            let mut block_b = vec![t1];
            let alt_take = take_b.min(alt.tokens.len());
            block_b.extend_from_slice(&alt.tokens[..alt_take]);
            let b0 = alt.tokens[0];
            let na = block.len();
            let nb = block_b.len();
            let pos0 = s.position;
            let tb = std::time::Instant::now();
            batch.copy_slot_from(slot, scratch)?;
            let s_b = s.clone();
            let snap_a = batch.snapshot(s);
            let snap_b = batch.snapshot(&s_b);
            let mut pair = [std::mem::replace(s, self.session()), s_b];
            let (logits, mh) = self.step_block(batch, &[slot, scratch], &mut pair, &[block.clone(), block_b.clone()], &ds.targets, group)?;
            let use_ratio = want_ratio && draft_log_q.is_some();
            // For verification we only need Branch A's `na` rows (`0..na`) and Branch B's continuation rows (`na+1..na+nb`).
            let verify_logits = if nb > 1 {
                mlx_rs::ops::concatenate_axis(&[logits.index((0..na as i32, ..)), logits.index(((na + 1) as i32..(na + nb) as i32, ..))], 0)?
            } else {
                logits.index((0..na as i32, ..))
            };
            let block_b_tail = block_b[1..].to_vec(); // [b0, b1, ...]
            let v_blocks = [block.clone(), block_b_tail];
            let v_samplings = [*sampling, *sampling];
            let v_pos = [pos0, pos0 + 1];
            let v_qs = [draft_log_q.as_ref(), alt.log_q_cont.as_ref()];
            let positions: Vec<i32> = if use_ratio {
                Vec::new()
            } else {
                (1..=na as i32).map(|k| pos0 + k).chain((1..nb as i32).map(|k| pos0 + 1 + k)).collect()
            };
            let early_ratio = if use_ratio && sample_first() {
                Some(self.verify_ratio_start(&verify_logits, &v_blocks, &v_samplings, &v_pos, &v_qs, group)?)
            } else {
                None
            };
            let early = if !use_ratio && sample_first() {
                Some(self.sample_start(&verify_logits, sampling, &positions, group)?)
            } else {
                None
            };
            lone_tick(3, tb);
            let tw = std::time::Instant::now();
            let (emitted, a, b_won) = if use_ratio {
                let p = match early_ratio {
                    Some(p) => p,
                    None => self.verify_ratio_start(&verify_logits, &v_blocks, &v_samplings, &v_pos, &v_qs, group)?,
                };
                let mut vs = self.verify_ratio_end(p, &v_blocks, &v_samplings, &v_pos, &v_qs, group)?;
                let (em_b_tail, acc_b_tail) = vs.pop().expect("branch b");
                let (em_a, acc_a) = vs.pop().expect("branch a");
                if acc_a == 0 && em_a.first().copied() == Some(b0) {
                    let mut em = Vec::with_capacity(1 + em_b_tail.len());
                    em.push(b0);
                    em.extend_from_slice(&em_b_tail);
                    (em, 1 + acc_b_tail, true)
                } else {
                    (em_a, acc_a, false)
                }
            } else {
                let best = match early {
                    Some(p) => self.sample_end(p)?,
                    None => self.sample_of(&verify_logits, sampling, &positions, group)?,
                };
                let best_a = &best[..na];
                let best_b_tail = &best[na..];
                if best_a[0] == drafts[0] {
                    let mut a = 1;
                    while a < drafts.len() && drafts[a] == best_a[a] {
                        a += 1;
                    }
                    (best_a[..a + 1].to_vec(), a, false)
                } else if best_a[0] == b0 {
                    let b_cont = &block_b[2..];
                    let mut ab = 0;
                    while ab < b_cont.len() && b_cont[ab] == best_b_tail[ab] {
                        ab += 1;
                    }
                    let mut em = Vec::with_capacity(2 + ab);
                    em.push(b0);
                    em.extend_from_slice(&best_b_tail[..ab + 1]);
                    (em, 1 + ab, true)
                } else {
                    (vec![best_a[0]], 0, false)
                }
            };
            lone_tick(4, tw);
            timeline::mark("dspark commit");
            let t2 = std::time::Instant::now();
            let keep = a + 1;
            let verify_ms = (t2 - t1_).as_secs_f32() * 1e3;
            let eff_rows = (na + nb.saturating_sub(1)).min(crate::policy::MAX_GROUP_ROWS);
            pol.cost.sample(1, eff_rows, verify_ms);
            pol.tree_branched += 1;
            if b_won {
                pol.tree_hits += 1;
                pol.tree_rescued += a as u64;
            }
            if draft && !pol.fixed {
                let plain = pol.cost.plain_ms(1);
                pol.drafting.record(a as f32 * plain, pol.draft_ms + (verify_ms - plain).max(0.0));
            }
            pol.verified += (take + alt_take) as u64;
            pol.accepted += a as u64;
            if b_won {
                let [_, mut sb] = pair;
                if keep < nb {
                    batch.rollback(self, scratch, &mut sb, &snap_b, &block_b, keep)?;
                }
                batch.copy_slot_from(scratch, slot)?;
                *s = sb;
                if let Some(mh) = mh {
                    batch.commit_main(self, slot, pos0, &mh.index((na as i32..(na + keep) as i32, ..)))?;
                }
            } else {
                let [mut sa, _] = pair;
                if keep < na {
                    batch.rollback(self, slot, &mut sa, &snap_a, &block, keep)?;
                }
                *s = sa;
                if let Some(mh) = mh {
                    batch.commit_main(self, slot, pos0, &mh.index((..keep as i32, ..)))?;
                }
            }
            static LAZY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if !*LAZY.get_or_init(|| std::env::var("DSV41_ROUND_LAZY").is_ok()) {
                let mut pend: Vec<&Array> = batch.stage_rings.iter().collect();
                for l in &batch.layers {
                    pend.push(&l.ring);
                    if let Some(c) = &l.carry {
                        pend.push(c);
                    }
                }
                pend.extend(s.pending());
                mlx_rs::transforms::async_eval(pend)?;
            }
            let t3 = std::time::Instant::now();
            for (i, d) in [t1_ - t0, t2 - t1_, t3 - t2].iter().enumerate() {
                ROUND_NS[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok((emitted, a));
        }

        let tb = std::time::Instant::now();
        let snap = batch.snapshot(s);
        let pos0 = s.position;
        let (logits, mh) = self.step_block(batch, &[slot], std::slice::from_mut(s), &[block.clone()], &ds.targets, group)?;
        let use_ratio = want_ratio && draft_log_q.is_some() && !drafts.is_empty();
        let positions: Vec<i32> = if use_ratio { Vec::new() } else { (1..=block.len() as i32).map(|k| pos0 + k).collect() };
        let one_blocks = [block.clone()];
        let one_samplings = [*sampling];
        let one_pos = [pos0];
        let one_qs = [draft_log_q.as_ref()];
        // `sample_first`: the verdict's launches go to the GPU ahead of the commit's projections
        let early_ratio = if use_ratio && sample_first() {
            Some(self.verify_ratio_start(&logits, &one_blocks, &one_samplings, &one_pos, &one_qs, group)?)
        } else {
            None
        };
        let early = if !use_ratio && sample_first() { Some(self.sample_start(&logits, sampling, &positions, group)?) } else { None };
        // every block row's ring rows queued behind the verify (`DSV41_COMMIT_LATE=1`: made after the verdict, as
        // before); the verdict then only scatters the kept ones
        let prepared = match &mh {
            Some(m) if !commit_late() => {
                let p = batch.commit_prepare(self, pos0, m)?;
                mlx_rs::transforms::async_eval(p.iter())?;
                Some(p)
            }
            _ => None,
        };
        lone_tick(3, tb);
        let tw = std::time::Instant::now();
        let (emitted, a) = if use_ratio {
            let p = match early_ratio {
                Some(p) => p,
                None => self.verify_ratio_start(&logits, &one_blocks, &one_samplings, &one_pos, &one_qs, group)?,
            };
            self.verify_ratio_end(p, &one_blocks, &one_samplings, &one_pos, &one_qs, group)?.pop().expect("one slot")
        } else {
            let best = match early {
                Some(p) => self.sample_end(p)?,
                None => self.sample_of(&logits, sampling, &positions, group)?,
            };
            let mut a = 0;
            while a < drafts.len() && drafts[a] == best[a] {
                a += 1;
            }
            (best[..a + 1].to_vec(), a)
        };
        lone_tick(4, tw);
        timeline::mark("dspark commit");
        let t2 = std::time::Instant::now();
        let keep = a + 1;
        let verify_ms = (t2 - t1_).as_secs_f32() * 1e3;
        pol.cost.sample(1, block.len(), verify_ms);
        if draft && !pol.fixed {
            // what the accepted drafts saved (plain steps) against what the round spent beyond a plain step
            let plain = pol.cost.plain_ms(1);
            pol.drafting.record(a as f32 * plain, pol.draft_ms + (verify_ms - plain).max(0.0));
        }
        if copy.is_none() {
            pol.verified += take as u64;
            pol.accepted += a as u64;
            if ext_proposed > 0 {
                pol.copy_ext_rounds += 1;
                pol.copy_ext_proposed += ext_proposed as u64;
                pol.copy_ext_accepted += a.saturating_sub(stage_drafts.len()) as u64;
            }
        }
        if keep < block.len() {
            batch.rollback(self, slot, s, &snap, &block, keep)?;
        }
        match (&prepared, mh) {
            (Some(p), _) => batch.commit_prepared(self, slot, pos0, p, keep as i32)?,
            (None, Some(mh)) => batch.commit_main(self, slot, pos0, &mh.index((..keep as i32, ..)))?,
            (None, None) => {}
        }
        // the round's state writes go to the GPU now: left lazy, they ran inside the next draft's wait (a draft took
        // 4.24 ms in rounds against 3.54 ms alone on four Macs, window 49); queued here they overlap the host's next
        // policy and graph. `DSV41_ROUND_LAZY=1` leaves them lazy.
        static LAZY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*LAZY.get_or_init(|| std::env::var("DSV41_ROUND_LAZY").is_ok()) {
            let mut pend: Vec<&Array> = batch.stage_rings.iter().collect();
            for l in &batch.layers {
                pend.push(&l.ring);
                if let Some(c) = &l.carry {
                    pend.push(c);
                }
            }
            pend.extend(s.pending());
            mlx_rs::transforms::async_eval(pend)?;
        }
        static DTIME: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DTIME.get_or_init(|| std::env::var("DSV41_DSPARK_TIME").is_ok()) {
            // the commit's arrays, so the next round's draft does not absorb them
            for r in &batch.stage_rings {
                r.eval()?;
            }
        }
        let t3 = std::time::Instant::now();
        for (i, d) in [t1_ - t0, t2 - t1_, t3 - t2].iter().enumerate() {
            ROUND_NS[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok((emitted, a))
    }

    /// The Engram row ids, table by table, of each session's next row (`next[i]` after `sessions[i]`'s history), the
    /// histories left as they are: the ids the verify's first row of each session asks for.
    fn next_row_ids(&self, sessions: &[&Session], next: &[i32]) -> Vec<Vec<i64>> {
        self.engrams
            .iter()
            .enumerate()
            .map(|(k, (_, table, _))| {
                let mut v = Vec::new();
                for (s, &t) in sessions.iter().zip(next) {
                    let mut h = s.history[k].clone();
                    v.extend(self.hasher.rows(*table, &[t], &mut h));
                }
                v
            })
            .collect()
    }

    /// The Engram readers' counts so far, summed over the tables: (distinct rows asked for, rows from the drive, drive
    /// microseconds).
    pub fn engram_reads(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.engrams.iter().filter_map(|(_, _, e)| e.reader.as_ref()).fold((0, 0, 0), |a, r| (a.0 + r.stats.distinct.load(Relaxed), a.1 + r.stats.from_drive.load(Relaxed), a.2 + r.stats.drive_us.load(Relaxed)))
    }

    pub fn num_blocks(&self) -> u32 {
        self.blocks.len() as u32
    }

    pub fn session(&self) -> Session {
        Session {
            windows: self.blocks.iter().map(|_| WindowState::default()).collect(),
            sparse: self.blocks.iter().map(|_| SparseState::default()).collect(),
            history: self.engrams.iter().map(|_| [-1i64; 3]).collect(),
            main_rows: None,
            position: 0,
            all_logits: false,
        }
    }

    /// Reads `ids` after what the session holds and returns the logits [ids, vocabulary] (float32).
    pub fn extend(&self, s: &mut Session, ids: &[i32], group: Option<&Group>) -> Result<Array, Exception> {
        self.extend_given_vision(s, ids, group, None, None)
    }

    /// Reads `ids` with optional precomputed BF16 vision embeddings `[N_img, 5120]` injected at `IMAGE_TOKEN_ID` positions.
    pub fn extend_with_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        group: Option<&Group>,
        vision: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.extend_given_vision(s, ids, group, None, vision)
    }

    /// A prompt read in calls of `chunk` tokens (0, or a prompt no longer than that: one call), as the production
    /// server reads one in 8,192-token chunks: each call after the first finds its Engram rows (this rank's share)
    /// already read, on a thread that ran beside the call before it (`DSV41_PROMPT_AHEAD=0`: each call reads its
    /// own). One call read 32K / 64K / 128K tokens in 7.1 / 13.7 / 54.1 s on four Macs, the production server
    /// 3.9 / 7.0 / 14.6 s (window 69, 2026-11-28). Returns the last call's logits.
    pub fn extend_chunked(&self, s: &mut Session, ids: &[i32], group: Option<&Group>, chunk: usize) -> Result<Array, Exception> {
        self.extend_chunked_vision(s, ids, group, chunk, None)
    }

    /// Like `extend_chunked`, slicing and injecting optional vision embeddings `[N_img, 5120]` across chunks.
    pub fn extend_chunked_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        group: Option<&Group>,
        chunk: usize,
        vision: Option<&Array>,
    ) -> Result<Array, Exception> {
        let widths = prompt_call_widths(ids.len(), chunk);
        if widths.len() <= 1 {
            return self.extend_with_vision(s, ids, group, vision);
        }
        Ok(self.extend_calls_ahead_vision(s, ids, &widths, group, false, None, None, vision)?.0)
    }

    /// `extend_chunked`'s calls over `ids` with these widths (`prompt_call_widths` of the whole read, or a run of them):
    /// every call but the last defers its decoder tail, and the last too when `last_defers` (a part of a longer read
    /// whose last call is still to come); the Engram rows of each call after the first read behind the call before.
    /// The same widths and deferral give the same session whether the calls run in one go or in parts.
    pub fn extend_calls(&self, s: &mut Session, ids: &[i32], widths: &[usize], group: Option<&Group>, last_defers: bool) -> Result<Array, Exception> {
        Ok(self.extend_calls_ahead_vision(s, ids, widths, group, last_defers, None, None, None)?.0)
    }

    /// `extend_calls` with the Engram read-ahead carried across parts of a long read: `first_given` are the first call's
    /// rows already read (by the part before), and `next_first` the next part's first call, whose rows are read behind
    /// this part's last call and handed back (the same rows that call would read itself).
    #[allow(clippy::too_many_arguments)]
    pub fn extend_calls_ahead(
        &self,
        s: &mut Session,
        ids: &[i32],
        widths: &[usize],
        group: Option<&Group>,
        last_defers: bool,
        first_given: Option<Vec<crate::engram::RawRows>>,
        next_first: Option<&[i32]>,
    ) -> Result<(Array, Option<Vec<crate::engram::RawRows>>), Exception> {
        self.extend_calls_ahead_vision(s, ids, widths, group, last_defers, first_given, next_first, None)
    }

    /// Like `extend_calls_ahead`, slicing and injecting optional precomputed vision embeddings `[N_img, 5120]`
    /// into each chunk that contains `IMAGE_TOKEN_ID` placeholders.
    #[allow(clippy::too_many_arguments)]
    pub fn extend_calls_ahead_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        widths: &[usize],
        group: Option<&Group>,
        last_defers: bool,
        mut first_given: Option<Vec<crate::engram::RawRows>>,
        next_first: Option<&[i32]>,
        vision: Option<&Array>,
    ) -> Result<(Array, Option<Vec<crate::engram::RawRows>>), Exception> {
        if widths.iter().sum::<usize>() != ids.len() || widths.is_empty() || widths.contains(&0) {
            return Err(Exception::custom("extend_calls: the widths do not cover the tokens"));
        }
        if let Some(v) = vision {
            let total_img = ids.iter().filter(|&&id| id == crate::vision::IMAGE_TOKEN_ID).count();
            if v.ndim() != 2 || v.shape()[0] as usize != total_img {
                return Err(Exception::custom(format!(
                    "extend_calls_ahead_vision: vision shape {:?} does not match {total_img} IMAGE_TOKEN_ID tokens",
                    v.shape()
                )));
            }
        }
        let mut parts: Vec<&[i32]> = Vec::with_capacity(widths.len());
        let mut off = 0;
        for &w in widths {
            parts.push(&ids[off..off + w]);
            off += w;
        }
        let share = group
            .filter(|g| g.size() > 1 && std::env::var("DSV41_ENGRAM_UNSHARED").is_err())
            .map(|g| crate::engram_store::Share { rank: g.rank() as u8, size: g.size() as u8 });
        // every call's row ids, from the n-gram history as that call will find it (each call moves the session's own)
        let mut hist = s.history.clone();
        let mut row_ids: Vec<Vec<Vec<i64>>> =
            parts.iter().map(|p| self.engrams.iter().enumerate().map(|(k, (_, table, _))| self.hasher.rows(*table, p, &mut hist[k])).collect()).collect();
        // the next part's first call, from the history as this part leaves it
        let next_ids: Option<Vec<Vec<i64>>> = next_first.map(|p| self.engrams.iter().enumerate().map(|(k, (_, table, _))| self.hasher.rows(*table, p, &mut hist[k])).collect());
        if let Some(n) = next_ids {
            row_ids.push(n);
        }
        let ahead = std::env::var("DSV41_PROMPT_AHEAD").map(|v| v != "0").unwrap_or(true) && !self.engrams.is_empty();
        let sources: Vec<crate::engram::Source<'_>> = self.engrams.iter().map(|(_, _, e)| e.source()).collect();
        let carry_next = next_first.is_some() && !self.engrams.is_empty();
        std::thread::scope(|sc| -> Result<(Array, Option<Vec<crate::engram::RawRows>>), Exception> {
            let srcs = &sources;
            let mut next: Option<std::thread::ScopedJoinHandle<'_, Result<Vec<crate::engram::RawRows>, Exception>>> = None;
            let mut logits = None;
            let mut vis_off = 0i32;
            // `DSV41_CHUNK_TIME=1`: each call's time on stderr; the GPU timeline's phases carry the call's number
            let timed = std::env::var("DSV41_CHUNK_TIME").is_ok();
            let prefix = timeline::prefix();
            // Engram reads, summed over the tables: (distinct rows, rows from the drive, drive microseconds)
            let reads = || -> (u64, u64, u64) {
                use std::sync::atomic::Ordering::Relaxed;
                self.engrams.iter().filter_map(|(_, _, e)| e.reader.as_ref()).fold((0, 0, 0), |a, r| (a.0 + r.stats.distinct.load(Relaxed), a.1 + r.stats.from_drive.load(Relaxed), a.2 + r.stats.drive_us.load(Relaxed)))
            };
            for (i, p) in parts.iter().enumerate() {
                let tc = std::time::Instant::now();
                let at = s.position;
                let r0 = reads();
                timeline::set_prefix(&format!("{prefix}c{i:02} "));
                // the first call's rows read here when read-ahead is on (timed as this call's wait; its layer 0 waited
                // for them anyway), every later call's by the read-ahead thread during the call before
                let given = match next.take() {
                    Some(h) => Some(h.join().map_err(|_| Exception::custom("an Engram read-ahead thread panicked"))??),
                    None if i == 0 && first_given.is_some() => first_given.take(),
                    None if ahead && i == 0 => Some(
                        srcs.iter()
                            .zip(&row_ids[0])
                            .map(|(src, ids)| match share {
                                Some(sh) => src.read_share(ids, sh),
                                None => src.read(ids),
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    ),
                    None => None,
                };
                let waited = tc.elapsed();
                // the next call's rows behind this call (and behind the last call, the next part's first call's)
                if (ahead && i + 1 < parts.len()) || (carry_next && i + 1 == parts.len()) {
                    let r = &row_ids[i + 1];
                    next = Some(sc.spawn(move || {
                        srcs.iter()
                            .zip(r)
                            .map(|(src, ids)| match share {
                                Some(sh) => src.read_share(ids, sh),
                                None => src.read(ids),
                            })
                            .collect()
                    }));
                }
                let chunk_vis = match vision {
                    Some(v) => {
                        let k = p.iter().filter(|&&id| id == crate::vision::IMAGE_TOKEN_ID).count() as i32;
                        if k > 0 {
                            let sl = v.index((vis_off..vis_off + k, ..));
                            vis_off += k;
                            Some(sl)
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                // every call but the last defers its decoder tail (`DSV41_CED_DEFER=0`: each call runs its own)
                static DEFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let defer = (i + 1 < parts.len() || last_defers) && *DEFER.get_or_init(|| std::env::var("DSV41_CED_DEFER").map(|v| v != "0").unwrap_or(true));
                CED_DEFER_TAIL.with(|c| c.set(defer));
                let out = self.extend_given_vision(s, p, group, given, chunk_vis.as_ref());
                CED_DEFER_TAIL.with(|c| c.set(false));
                logits = Some(out?);
                if timed {
                    let r1 = reads();
                    eprintln!("[chunk] {i}: {} tokens at {at}: {:.0} ms, {:.0} ms of it waiting for Engram rows; reads while it ran: {} distinct rows, {} from the drive ({:.0} ms of drive reads)",
                        p.len(), tc.elapsed().as_secs_f64() * 1e3, waited.as_secs_f64() * 1e3, r1.0 - r0.0, r1.1 - r0.1, (r1.2 - r0.2) as f64 / 1e3);
                }
                // `DSV41_PREFILL_CLEAR_EVERY=n`: MLX's parked buffers released after every nth call (the serving
                // endpoint's MLX_SERVE_PREFILL_CLEAR_EVERY; its calls of one prompt reuse the buffers of the call before)
                static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let every = *EVERY.get_or_init(|| std::env::var("DSV41_PREFILL_CLEAR_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
                if every > 0 && (i + 1) % every == 0 && i + 1 < parts.len() {
                    unsafe { mlx_sys::mlx_clear_cache() };
                }
            }
            timeline::set_prefix(&prefix);
            // `DSV41_CLEAR_AFTER_READ=1`: MLX's parked buffers released at the end of a prompt read of several calls
            // (the serving endpoint releases them at every prompt's end): decode steps then find no prompt-sized
            // buffers parked
            static AFTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *AFTER.get_or_init(|| std::env::var("DSV41_CLEAR_AFTER_READ").map(|v| v != "0").unwrap_or(false)) {
                let (a, c, _) = mlx_memory();
                unsafe { mlx_sys::mlx_clear_cache() };
                if timed {
                    eprintln!("[mlx-cache] after a read of {} calls: active {a:.1} GB, {c:.1} GB parked, released", parts.len());
                }
            }
            let carried = match next.take() {
                Some(h) => Some(h.join().map_err(|_| Exception::custom("an Engram read-ahead thread panicked"))??),
                None => None,
            };
            Ok((logits.ok_or_else(|| Exception::custom("extend_chunked: no tokens"))?, carried))
        })
    }

    /// `extend_chunked` skipping the final `lm_head` + `all_gather` + blocking `eval` when the caller discards logits
    /// (e.g., `stable` prefix prefill before `opening` when `skip_stable_logits()` is enabled).
    pub fn extend_chunked_no_logits(&self, s: &mut Session, ids: &[i32], group: Option<&Group>, chunk: usize) -> Result<Array, Exception> {
        self.extend_chunked_no_logits_vision(s, ids, group, chunk, None)
    }

    /// Like `extend_chunked_no_logits`, with optional vision embeddings `[N_img, 5120]`.
    pub fn extend_chunked_no_logits_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        group: Option<&Group>,
        chunk: usize,
        vision: Option<&Array>,
    ) -> Result<Array, Exception> {
        if !skip_stable_logits() {
            return self.extend_chunked_vision(s, ids, group, chunk, vision);
        }
        SKIP_LOGITS_TL.with(|c| c.set(true));
        let out = self.extend_chunked_vision(s, ids, group, chunk, vision);
        SKIP_LOGITS_TL.with(|c| c.set(false));
        out
    }

    /// `extend` with the call's Engram rows already read (`extend_chunked`), or None to read them in the call.
    fn extend_given_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        group: Option<&Group>,
        given: Option<Vec<crate::engram::RawRows>>,
        vision: Option<&Array>,
    ) -> Result<Array, Exception> {
        let mut logits = self.extend_lazy_given_vision(s, ids, group, None, given, vision)?;
        if SKIP_LOGITS_TL.with(|c| c.get()) {
            return Ok(logits);
        }
        // a split head's logits are this rank's columns whenever the head ran at decode width: a decode call, and a
        // prompt-width call's last row (gathering them was missed for the latter, and every rank then took the best
        // token of its own quarter of the vocabulary into the first decode step)
        let local = self.ends.vocab_shards > 1 && logits.shape()[1] * self.ends.vocab_shards == self.ends.head_f32.shape()[0];
        if let (Some(g), true) = (group, local) {
            // decode width with the vocabulary split: every rank's columns, in rank order, are the whole row
            let (t, per, n) = (logits.shape()[0], logits.shape()[1], self.ends.vocab_shards);
            logits = g.all_gather(&logits)?.reshape(&[n, t, per])?.transpose_axes(&[1, 0, 2])?.reshape(&[t, n * per])?;
        }
        if ids.len() <= 16 {
            graph_count::count(&[&logits]);
        }
        let t0 = std::time::Instant::now();
        logits.eval()?;
        if ids.len() <= 16 { tick(3, t0); }
        Ok(logits)
    }

    /// `extend` without the final evaluation; `dep` (any array) is added to the step's input times zero, so a chain
    /// of steps can be timed under one evaluation with every step's whole output on it (fused decode steps only
    /// stay lazy; other paths evaluate a layer at a time as before).
    pub fn extend_lazy(&self, s: &mut Session, ids: &[i32], group: Option<&Group>, dep: Option<&Array>) -> Result<Array, Exception> {
        self.extend_lazy_given_vision(s, ids, group, dep, None, None)
    }

    fn extend_lazy_given_vision(
        &self,
        s: &mut Session,
        ids: &[i32],
        group: Option<&Group>,
        dep: Option<&Array>,
        given: Option<Vec<crate::engram::RawRows>>,
        vision: Option<&Array>,
    ) -> Result<Array, Exception> {
        // a prompt-width call shares its index rows across the group (`attn::SplitGuard`; `DSV41_IDX_ROW_SPLIT=0` off)
        let _split = crate::attn::SplitGuard::set(if ids.len() > 16 { group } else { None });
        // rows read ahead, a table each (the prompt path only)
        let given: Vec<Option<crate::engram::RawRows>> = given.map(|v| v.into_iter().map(Some).collect()).unwrap_or_default();
        let decode = ids.len() <= 16;
        // rows read ahead: every table's exchange of the ranks' codes and its decode built and started NOW, before
        // layer 0, so the exchange (on the CPU stream) runs beside the first layers' GPU work instead of being queued
        // inside the Engram layer's graph (mlx-serve starts its codes exchange as soon as it is built);
        // `DSV41_ENGRAM_EARLY_SUM=0`: built at the layer, as before
        static EARLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let early = !decode && *EARLY.get_or_init(|| std::env::var("DSV41_ENGRAM_EARLY_SUM").map(|v| v != "0").unwrap_or(true));
        let share_now = group.filter(|g| g.size() > 1 && std::env::var("DSV41_ENGRAM_UNSHARED").is_err());
        let mut summed: Vec<Option<Array>> = Vec::with_capacity(given.len());
        let mut given = given;
        if early {
            for g in given.iter_mut() {
                summed.push(match g.take() {
                    Some(raw) => {
                        let r = crate::engram::Engram::rows_summed(raw, share_now)?;
                        mlx_rs::transforms::async_eval([&r])?;
                        Some(r)
                    }
                    None => None,
                });
            }
        }
        if decode {
            timeline::mark("decode");
        }
        let t_all = std::time::Instant::now();
        let (mut h, mut pre) = self.ends.begin_with_vision(ids, vision)?;
        if let Some(d) = dep {
            let z = d.sum(None)?.multiply(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(h.dtype())?;
            h = h.add(z.reshape(&[1, 1, 1])?)?;
        }
        let mut shared = Shared::default();
        // Every table's row ids first (each table's history moves once a call). A decode step reads the rows on
        // threads of their own from here on, and the layers before a lookup go to the GPU before the step waits for
        // its rows (`async_eval`), as mlx-serve reads a step's rows beside its forward.
        let skip_engram = decode && std::env::var("DSV41_ABLATE_ENGRAM").is_ok();
        // `DSV41_ASYNC_EVERY=k`: a decode step's graph goes to the GPU every k layers (default 1, 6-10% faster than once at the end on one Mac; 0: once).
        let async_every: usize = if decode { std::env::var("DSV41_ASYNC_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1) } else { 0 };
        // prompt-width calls too: their rows (24 a token a table, mostly from the drive) are read while the layers
        // before each lookup run (`DSV41_ENGRAM_SYNC=1` reads them at the lookup)
        let early = !skip_engram && std::env::var("DSV41_ENGRAM_SYNC").is_err();
        let t0 = std::time::Instant::now();
        let row_ids: Vec<Vec<i64>> = if skip_engram {
            Vec::new()
        } else {
            self.engrams.iter().enumerate().map(|(k, (_, table, _))| self.hasher.rows(*table, ids, &mut s.history[k])).collect()
        };
        if decode { tick(0, t0); }
        // CED (mlx-serve's causal encoder-decoder prefill): from the last key source on, every layer reads ratio-1
        // compressed rows and its own window, so a prompt-width call in the server's flavour runs those layers over its
        // last `window` rows only, after that layer's compressed rows of the rows before them are made; the tail's
        // window starts at its first row, as the server's replay does (`DSV41_CED=0` runs every layer over every row).
        let ced_split = if !decode && crate::attn::server_flavour() && std::env::var("DSV41_CED").map(|v| v != "0").unwrap_or(true) {
            self.ced_split().filter(|_| ids.len() as i32 >= self.window() + ced_extra())
        } else {
            None
        };
        let mut pos = s.position;
        let mut deferred = false;
        let n_groups = if decode { 1 } else { prompt_groups(ids.len(), group.is_some_and(|g| g.size() > 1)) };
        let mut gs: Vec<PromptGroup> = Vec::new();
        let (mut main_parts, mut main_at): (Vec<Array>, i32) = (Vec::new(), 0);
        std::thread::scope(|sc| -> Result<(), Exception> {
            // A prompt-width call in a tensor group reads each row once across the ranks (each its share, then the
            // ranks' decoded parts summed: every row is non-zero in one part, so the sum is exact). On four Macs an
            // 8,192-token prompt otherwise waited about 1.2 s a table for every rank to read every row from its drive.
            let share = group.filter(|g| !decode && g.size() > 1 && std::env::var("DSV41_ENGRAM_UNSHARED").is_err()).map(|g| crate::engram_store::Share { rank: g.rank() as u8, size: g.size() as u8 });
            // The tables' reads one after another, in layer order (`DSV41_ENGRAM_SERIAL=0`: all at once): the first
            // table's rows are needed right after layer 0 (new text waited ~0.35 s for them at 8K on four Macs) while
            // the second's are not needed for another dozen layers, and both at once share the drive.
            static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let serial = !decode && *SERIAL.get_or_init(|| std::env::var("DSV41_ENGRAM_SERIAL").map(|v| v != "0").unwrap_or(true));
            let n_tables = self.engrams.len();
            let mut waits: Vec<Option<std::sync::mpsc::Receiver<()>>> = (0..n_tables).map(|_| None).collect();
            let mut signals: Vec<Option<std::sync::mpsc::Sender<()>>> = (0..n_tables).map(|_| None).collect();
            if serial {
                for k in 1..n_tables {
                    let (tx, rx) = std::sync::mpsc::channel();
                    signals[k - 1] = Some(tx);
                    waits[k] = Some(rx);
                }
            }
            // Lab: `DSV41_ENGRAM_DELAY_MS=d` (or `d0,d1` a table) holds each prompt-width table read d ms before it
            // starts (after the table before it, when chained), to give rows from the row store a drive read's timing
            // without the drive; `DSV41_ENGRAM_DELAY_SPIN=1` holds it on a busy thread instead of a sleeping one.
            static DELAY: std::sync::OnceLock<(Vec<u64>, bool)> = std::sync::OnceLock::new();
            let delays = DELAY.get_or_init(|| {
                let v: Vec<u64> = std::env::var("DSV41_ENGRAM_DELAY_MS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
                (v, std::env::var("DSV41_ENGRAM_DELAY_SPIN").is_ok())
            });
            let delay_of = |k: usize| -> u64 { if decode || delays.0.is_empty() { 0 } else { delays.0[k.min(delays.0.len() - 1)] } };
            let spin_hold = delays.1;
            let mut reads: Vec<Option<std::thread::ScopedJoinHandle<'_, Result<crate::engram::RawRows, Exception>>>> = if early && given.is_empty() {
                self.engrams
                    .iter()
                    .zip(&row_ids)
                    .zip(waits.into_iter().zip(signals))
                    .enumerate()
                    .map(|(k, (((_, _, e), r), (wait, signal)))| {
                        let src = e.source();
                        let delay_ms = delay_of(k);
                        Some(sc.spawn(move || {
                            if let Some(w) = wait {
                                let _ = w.recv();
                            }
                            if delay_ms > 0 {
                                let until = std::time::Instant::now() + std::time::Duration::from_millis(delay_ms);
                                if spin_hold {
                                    while std::time::Instant::now() < until {
                                        std::hint::spin_loop();
                                    }
                                } else {
                                    std::thread::sleep(until - std::time::Instant::now());
                                }
                            }
                            let out = match share {
                                Some(sh) => src.read_share(r, sh),
                                None => src.read(r),
                            };
                            if let Some(t) = signal {
                                let _ = t.send(());
                            }
                            out
                        }))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (layer, block) in self.blocks.iter().enumerate() {
                if !decode {
                    lab_hold(layer)?;
                }
                if !gs.is_empty() && Some(layer) == ced_split {
                    (h, pre, shared) = merge_groups(std::mem::take(&mut gs))?;
                }
                if Some(layer) == ced_split && !decode && CED_DEFER_TAIL.with(|c| c.get()) {
                    // a chunk that is not the prompt's last (mlx-serve's CED_DEFER): every row's compressed rows at the
                    // key source, and no tail: the decoder layers' window rows of a chunk's last rows are read by no later
                    // row (the next chunk's tail starts its window at its own first row) and its logits by nobody
                    if let Block::Sparse(b) = block {
                        b.ced_compress(&h, &pre, pos, &mut s.sparse[layer])?;
                    }
                    deferred = true;
                    break;
                }
                if Some(layer) == ced_split {
                    let skip = h.shape()[0] - self.window();
                    if let Block::Sparse(b) = block {
                        b.ced_compress(&h.index((..skip, .., ..)), &pre.index((..skip, ..)), pos, &mut s.sparse[layer])?;
                    }
                    h = h.index((skip.., .., ..));
                    pre = pre.index((skip.., ..));
                    pos += skip;
                }
                if let Some(k) = self.engrams.iter().position(|e| e.0 == layer).filter(|_| !skip_engram) {
                    let (_, _, engram) = &self.engrams[k];
                    let t0 = std::time::Instant::now();
                    let timed = !decode && std::env::var("DSV41_TIME_PROMPT").is_ok();
                    let early_rows = summed.get_mut(k).and_then(Option::take);
                    let ahead = given.get_mut(k).and_then(Option::take);
                    let rows = if let Some(r) = early_rows { r } else { match (ahead, reads.get_mut(k).and_then(Option::take)) {
                        (Some(raw), _) => {
                            // read ahead (`extend_chunked`): this rank's share, the ranks' parts summed as below
                            crate::engram::Engram::rows_summed(raw, group.filter(|_| share.is_some()))?
                        }
                        (None, Some(handle)) => {
                            if layer > 0 && decode {
                                graph_count::count(&[&h, &pre]);
                                mlx_rs::transforms::async_eval([&h, &pre])?;
                            }
                            if timed {
                                h.eval()?;
                            }
                            let tj = std::time::Instant::now();
                            if !decode && *HOLD_GPU {
                                gpu_busy_until(|| handle.is_finished())?;
                            }
                            let raw = handle.join().map_err(|_| Exception::custom("an Engram read thread panicked"))??;
                            let td = std::time::Instant::now();
                            // a prompt-width call's rows: the ranks' parts summed as codes, decoded on the GPU; a
                            // decode step's few rows keep the host decode
                            let r = if decode {
                                let mut r = crate::engram::Engram::rows_from(raw)?;
                                if let (Some(g), Some(_)) = (group, share) {
                                    r = g.all_sum(&r)?;
                                }
                                r
                            } else {
                                crate::engram::Engram::rows_summed(raw, group.filter(|_| share.is_some()))?
                            };
                            if timed {
                                r.eval()?;
                                eprintln!("[prompt-time] layer {layer}: waited {:.1} ms for the rows, decoded them in {:.1} ms", (td - tj).as_secs_f64() * 1e3, td.elapsed().as_secs_f64() * 1e3);
                            }
                            r
                        }
                        (None, None) => engram.rows(&row_ids[k])?,
                    } };
                    if decode { tick(4, t0); }
                    let t0 = std::time::Instant::now();
                    // decode steps take the fused launches here too (the FP8 rounding in one launch, the gate in one)
                    crate::quant::set_fast(decode && !self.fused.is_empty());
                    let tf = std::time::Instant::now();
                    if gs.is_empty() {
                        let step = engram.forward_rows(&h, rows);
                        crate::quant::set_fast(false);
                        h = step?.0;
                    } else {
                        // a chunk in row groups: each group's rows of the table
                        crate::quant::set_fast(false);
                        for g in gs.iter_mut() {
                            g.h = engram.forward_rows(&g.h, rows.index((g.lo..g.hi, ..)))?.0;
                        }
                    }
                    if !decode && std::env::var("DSV41_TIME_PROMPT").is_ok() {
                        h.eval()?;
                        eprintln!("[prompt-time] layer {layer}: projection and gate {:.1} ms", tf.elapsed().as_secs_f64() * 1e3);
                    }
                    if decode && std::env::var("DSV41_TIME_ENGRAM").is_ok() { h.eval()?; tick(1, t0); }
                }
                if let (Some(f), true) = (self.fused.get(layer), ids.len() <= 16) {
                    if timeline::layers_marked() {
                        timeline::mark(&format!("L{layer:02}"));
                    }
                    crate::quant::set_fast(true);
                    let step = match block {
                        Block::Window(b) => b.forward_fused_tp(f, &h, &pre, s.position, &mut s.windows[layer], group),
                        Block::Sparse(b) => b.forward_fused_tp(f, &h, &pre, s.position, &mut s.sparse[layer], &mut shared, group),
                    };
                    crate::quant::set_fast(false);
                    (h, pre) = step?;
                    // mlx-serve hands a decode step's layers to the GPU as they are built (its
                    // MLX_SERVE_DSV41_ASYNC_EVERY, 1 best there), so the GPU runs a layer while the host builds the
                    // next instead of waiting for the whole step's graph.
                    if async_every > 0 && (layer + 1) % async_every == 0 {
                        graph_count::count(&[&h, &pre]);
                        mlx_rs::transforms::async_eval([&h, &pre])?;
                    }
                    continue;
                }
                crate::block::set_prompt_gu(self.fused.get(layer).map(|f| f.moe.gu().clone()));
                // the server's flavour: the fused mixing launches and prompt experts (`DSV41_PROMPT_MIX_STOCK=1` keeps the
                // op chains of `forward_tp`)
                if let (Some(ds), false, true) = (&self.dspark, decode, gs.is_empty()) {
                    if let Some(t) = ds.targets.iter().position(|&x| x == layer) {
                        let m = h.as_dtype(mlx_rs::Dtype::Float32)?.mean_axis(1, false)?.as_dtype(mlx_rs::Dtype::Bfloat16)?;
                        if t == 0 {
                            main_parts.clear();
                            main_at = pos;
                        }
                        main_parts.push(m);
                    }
                }
                let prompt_fused = self.fused.get(layer).filter(|_| crate::attn::server_flavour() && std::env::var("DSV41_PROMPT_MIX_STOCK").is_err() && std::env::var("DSV41_PROMPT_MOE_STOCK").is_err() && std::env::var("DSV41_ABLATE_PROMPT").is_err());
                // mlx-serve's row groups (`prompt_groups`): every group's attention phase goes to the GPU, then every
                // group's expert phase, so each phase's cross-rank sum crosses while the next group's phase runs
                let groupable = n_groups > 1 && prompt_fused.is_some() && ced_split.map_or(true, |c| layer < c);
                if !groupable && !gs.is_empty() {
                    (h, pre, shared) = merge_groups(std::mem::take(&mut gs))?;
                }
                if let (true, Some(f)) = (groupable, prompt_fused) {
                    if gs.is_empty() {
                        gs = split_groups(&h, &pre, &shared, n_groups)?;
                    }
                    let mut phase = Vec::with_capacity(gs.len());
                    for (k, g) in gs.iter_mut().enumerate() {
                        timeline::mark(&if timeline::layers_marked() { format!("attn g{k} L{layer:02}") } else { format!("attn g{k}") });
                        let at = pos + g.lo;
                        let (y, mixes) = match block {
                            Block::Window(b) => b.prompt_attn(f, &g.h, &g.pre, at, &mut s.windows[layer], group)?,
                            Block::Sparse(b) => b.prompt_attn(f, &g.h, &g.pre, at, &mut s.sparse[layer], &mut g.shared, group)?,
                        };
                        mlx_rs::transforms::async_eval([&y])?;
                        layer_sums::push(format!("L{layer} g{k} attn"), &y)?;
                        phase.push((y, mixes));
                    }
                    for (k, (g, (y, mixes))) in gs.iter_mut().zip(phase).enumerate() {
                        timeline::mark(&if timeline::layers_marked() { format!("ffn g{k} L{layer:02}") } else { format!("ffn g{k}") });
                        let ffn = match block {
                            Block::Window(b) => b.ffn_half(),
                            Block::Sparse(b) => b.ffn_half(),
                        };
                        let (ysum, h2, fm) = crate::block::prompt_ffn_parts(ffn, f, &g.h, &y, mixes, group)?;
                        // only the experts and their sum go to the streams now; the write-back that waits for the
                        // sum stays lazy until this group's next layer builds on it (behind the other groups' work)
                        let mut keep: Vec<&Array> = vec![&ysum];
                        keep.extend(g.shared.kv.iter());
                        if let Some(ref tr) = g.shared.tiered_kv {
                            keep.extend(tr.tier_a_packed.iter());
                            keep.extend(tr.hot_tail.iter());
                        }
                        keep.extend(g.shared.index_keys.iter());
                        mlx_rs::transforms::async_eval(keep)?;
                        g.h = crate::block::prompt_write_back(&ysum, &h2, &fm)?;
                        g.pre = fm.pre;
                        layer_sums::push(format!("L{layer} g{k}"), &g.h)?;
                    }
                    continue;
                }
                if !decode {
                    let tail = ced_split.map_or(false, |c| layer >= c);
                    timeline::mark(match (tail, block) {
                        (true, _) => "prompt tail",
                        (false, Block::Window(_)) => "prompt window",
                        (false, Block::Sparse(_)) => "prompt sparse",
                    });
                }
                let (next, mix) = match (block, prompt_fused) {
                    (Block::Window(b), Some(f)) => b.forward_prompt(f, &h, &pre, pos, &mut s.windows[layer], group)?,
                    (Block::Sparse(b), Some(f)) => b.forward_prompt(f, &h, &pre, pos, &mut s.sparse[layer], &mut shared, group)?,
                    (Block::Window(b), None) => b.forward_tp(&h, &pre, pos, &mut s.windows[layer], group)?,
                    (Block::Sparse(b), None) => b.forward_tp(&h, &pre, pos, &mut s.sparse[layer], &mut shared, group)?,
                };
                let mut keep: Vec<&Array> = vec![&next, &mix];
                keep.extend(shared.kv.iter());
                if let Some(ref tr) = shared.tiered_kv {
                    keep.extend(tr.tier_a_packed.iter());
                    keep.extend(tr.hot_tail.iter());
                }
                keep.extend(shared.index_keys.iter());
                // mlx-serve commits a wide layer and builds the next under its tail (`runLayers`); `DSV41_PROMPT_SYNC=1`
                // waits for each layer as before
                static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *SYNC.get_or_init(|| std::env::var("DSV41_PROMPT_SYNC").is_ok()) {
                    eval(keep)?;
                } else {
                    mlx_rs::transforms::async_eval(keep)?;
                }
                (h, pre) = (next, mix);
                if !decode {
                    layer_sums::push(format!("L{layer}"), &h)?;
                }
            }
            if !gs.is_empty() {
                (h, pre, _) = merge_groups(std::mem::take(&mut gs))?;
            }
            Ok(())
        })?;
        s.position += ids.len() as i32;
        if deferred {
            // the key source's rows go to the GPU now; the caller keeps only the prompt's last call's logits
            mlx_rs::transforms::async_eval(s.pending())?;
            return Ok(Array::zeros::<f32>(&[1, 1])?);
        }
        if main_parts.len() == 3 {
            s.main_rows = Some((main_at, mlx_rs::ops::concatenate_axis(&main_parts, -1)?));
        }
        if SKIP_LOGITS_TL.with(|c| c.get()) {
            let mut pend = s.pending();
            if let Some((_, mh)) = &s.main_rows {
                pend.push(mh);
            }
            mlx_rs::transforms::async_eval(pend)?;
            return Ok(Array::zeros::<f32>(&[1, 1])?);
        }
        // A prompt-width call hands back the last row's logits only (generation reads nothing else): the head over
        // every row of a 1,400-token prompt was 40% of its read on one Mac. `Session::all_logits` keeps every row.
        let (h, pre) = if !decode && !s.all_logits {
            let t = h.shape()[0];
            (h.index((t - 1.., .., ..)), pre.index((t - 1.., ..)))
        } else {
            (h, pre)
        };
        let logits = self.ends.logits(&h, &pre)?;
        if decode { tick(2, t_all); }
        Ok(logits)
    }

    /// The most likely token after the last row of `logits`.
    /// Reads `ids` after what the session holds and returns the most likely next token: `greedy(extend(..))`, where
    /// a split vocabulary sends each rank's best (value, token) instead of its logits.
    pub fn next_token(&self, s: &mut Session, ids: &[i32], group: Option<&Group>) -> Result<i32, Exception> {
        let Some(g) = group.filter(|_| self.ends.vocab_shards > 1 && ids.len() <= 16) else {
            return Self::greedy(&self.extend(s, ids, group)?);
        };
        use mlx_rs::Dtype;
        let logits = self.extend_lazy(s, ids, group, None)?;
        let last = logits.index((logits.shape()[0] - 1.., ..)); // [1, vocab / size]
        let best = last.max_axis(-1, true)?;
        let at = mlx_rs::ops::indexing::argmax_axis(&last, -1, true)?.as_dtype(Dtype::Int32)?.add(Array::from_slice(&[self.ends.vocab_lo], &[1]))?;
        // a token id below 2^24 is exact in float32
        let pair = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?], 1)?; // [1, 2]
        let all = g.all_gather(&pair)?; // [size, 2], rank order = vocabulary order
        graph_count::count(&[&all]);
        let t0 = std::time::Instant::now();
        all.eval()?;
        tick(3, t0);
        let checks = crate::dist::take_checks();
        if !checks.is_empty() {
            eval(checks.iter())?;
            let counts: Vec<i32> = checks.iter().map(|c| c.item::<i32>()).collect();
            let bad = counts.iter().filter(|&&c| c > 0).count();
            CHECKED.fetch_add(counts.len() as u64, std::sync::atomic::Ordering::Relaxed);
            if bad > 0 {
                BAD.fetch_add(bad as u64, std::sync::atomic::Ordering::Relaxed);
                eprintln!("[sum-check] position {}: {bad} of {} sums differ from the fixed-order sum ({} values)", s.position, counts.len(), counts.iter().sum::<i32>());
            }
        }
        let v = all.as_slice::<f32>();
        let mut pick = 0;
        for r in 1..v.len() / 2 {
            if v[2 * r] > v[2 * pick] {
                pick = r; // strictly greater: a tie keeps the lower token, as a whole-row argmax does
            }
        }
        Ok(v[2 * pick + 1] as i32)
    }

    /// One decode step for several sessions at once (`ids[s]` the token session s reads next): every layer's weights
    /// are read once for all their rows (the input and output projections, the experts, the head), each session's
    /// own state (window ring, compressed rows, index pick, Engram history) kept apart, the weighted sums of up to
    /// eight sessions in one launch. Needs the fused launches (`DSV41_FUSED=1`). Returns each session's next token.
    pub fn step_many(&self, sessions: &mut [Session], ids: &[i32], group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let n = sessions.len();
        let logits = self.step_many_logits(sessions, ids, group)?;
        self.best_tokens(&logits, n, group)
    }

    /// `step_many` on the batch's stacked state (`Batch`; session i in slot `slots[i]`, entered with `Batch::enter`).
    pub fn step_batch(&self, batch: &mut Batch, slots: &[i32], sessions: &mut [Session], ids: &[i32], group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let n = sessions.len();
        let logits = self.step_rows(sessions, ids, group, Some(batch), slots)?;
        self.best_tokens(&logits, n, group)
    }

    /// `step_batch`'s logits rows (this rank's columns).
    pub fn step_batch_logits(&self, batch: &mut Batch, slots: &[i32], sessions: &mut [Session], ids: &[i32], group: Option<&Group>) -> Result<Array, Exception> {
        self.step_rows(sessions, ids, group, Some(batch), slots)
    }

    /// One step of several consecutive rows per session on the batch's stacked state (session i in slot `slots[i]`,
    /// reading `tokens[i]` from its position on: one decode row, or a verify block): this rank's logits for every row in
    /// session order, and with `targets` (trunk layers) each row's mean over the stream's copies entering each of them
    /// ([rows, targets x dim] bf16, what DSpark's stages read). The sessions advance by their rows.
    pub fn step_block(&self, batch: &mut Batch, slots: &[i32], sessions: &mut [Session], tokens: &[Vec<i32>], targets: &[usize], group: Option<&Group>) -> Result<(Array, Option<Array>), Exception> {
        let n_s = sessions.len();
        if n_s == 0 || tokens.len() != n_s || slots.len() != n_s || self.fused.len() != self.blocks.len() {
            return Err(Exception::custom("step_block takes a token list and a slot for each session, on the fused launches"));
        }
        let mut sess = Vec::with_capacity(n_s);
        let (mut flat, mut pos_rows) = (Vec::new(), Vec::new());
        for (i, s) in sessions.iter().enumerate() {
            sess.push(crate::attn::SessionRows { slot: slots[i], r0: flat.len(), n: tokens[i].len(), pos: s.position });
            pos_rows.extend((0..tokens[i].len() as i32).map(|j| s.position + j));
            flat.extend_from_slice(&tokens[i]);
        }
        if flat.len() > 32 {
            return Err(Exception::custom("step_block takes at most 32 rows (the expert launch's)"));
        }
        let (mut h, mut pre) = self.ends.begin(&flat)?;
        let row_ids: Vec<Vec<i64>> = self
            .engrams
            .iter()
            .enumerate()
            .map(|(k, (_, table, _))| {
                let mut v = Vec::new();
                for (i, s) in sessions.iter_mut().enumerate() {
                    v.extend(self.hasher.rows(*table, &tokens[i], &mut s.history[k]));
                }
                v
            })
            .collect();
        let mut shared: Vec<Shared> = (0..n_s).map(|_| Shared::default()).collect();
        let mut mh: Vec<Array> = Vec::new();
        let share = decode_engram_share(group);
        let fused_ram = share.filter(|_| crate::engram_store::ram_on() && !self.engrams.is_empty());
        std::thread::scope(|sc| -> Result<(), Exception> {
            // In RAM-sharded mode, read all Engram tables in ONE background thread overlapped with layer 0, then
            // fuse all tables into ONE cross-rank `all_sum` + ONE GPU dequantize launch at the first Engram layer.
            let mut fused_handle = fused_ram.map(|sh| {
                let sources: Vec<_> = self.engrams.iter().map(|(_, _, e)| e.source()).collect();
                let rids = &row_ids;
                sc.spawn(move || -> Result<Vec<crate::engram::RawRows>, Exception> {
                    sources.iter().zip(rids).map(|(src, r)| src.read_share(r, sh)).collect()
                })
            });
            let mut fused_decoded: Option<Vec<Option<Array>>> = None;
            let mut reads: Vec<Option<std::thread::ScopedJoinHandle<'_, Result<crate::engram::RawRows, Exception>>>> = if fused_ram.is_none() {
                self.engrams
                    .iter()
                    .zip(&row_ids)
                    .map(|((_, _, e), r)| {
                        let src = e.source();
                        Some(sc.spawn(move || match share {
                            Some(sh) => src.read_share(r, sh),
                            None => src.read(r),
                        }))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let sync = layer_sync();
            if sync {
                mlx_rs::transforms::eval([&h, &pre])?;
            }
            for (layer, block) in self.blocks.iter().enumerate() {
                let t_layer = std::time::Instant::now();
                if let Some(k) = self.engrams.iter().position(|e| e.0 == layer) {
                    let (_, _, engram) = &self.engrams[k];
                    let rows = if fused_ram.is_some() {
                        if fused_decoded.is_none() {
                            if layer > 0 {
                                mlx_rs::transforms::async_eval([&h, &pre])?;
                            }
                            let handle = fused_handle.take().ok_or_else(|| Exception::custom("fused Engram read missing"))?;
                            let tj = std::time::Instant::now();
                            let raws = handle.join().map_err(|_| Exception::custom("an Engram read thread panicked"))??;
                            tick(4, tj);
                            fused_decoded = Some(crate::engram::Engram::rows_summed_many(raws, group)?.into_iter().map(Some).collect());
                        }
                        fused_decoded.as_mut().expect("decoded")[k].take().ok_or_else(|| Exception::custom("an Engram table read twice"))?
                    } else {
                        if layer > 0 {
                            mlx_rs::transforms::async_eval([&h, &pre])?;
                        }
                        let handle = reads[k].take().ok_or_else(|| Exception::custom("an Engram table read twice"))?;
                        // the wait for this table's rows (a verify block's draft tokens bring n-grams the store may not hold)
                        let tj = std::time::Instant::now();
                        let raw = handle.join().map_err(|_| Exception::custom("an Engram read thread panicked"))??;
                        tick(4, tj);
                        if share.is_some() {
                            crate::engram::Engram::rows_summed(raw, group)?
                        } else {
                            crate::engram::Engram::rows_from(raw)?
                        }
                    };
                    crate::quant::set_fast(true);
                    let step = engram.forward_rows(&h, rows);
                    crate::quant::set_fast(false);
                    h = step?.0;
                }
                if targets.contains(&layer) {
                    mh.push(h.as_dtype(mlx_rs::Dtype::Float32)?.mean_axis(1, false)?.as_dtype(mlx_rs::Dtype::Bfloat16)?);
                }
                let f = &self.fused[layer];
                crate::quant::set_fast(true);
                crate::in_proj::set_group_scope(n_s >= 2);
                let tracing = BATCH_TRACE.with(|t| t.borrow().is_some());
                TRACE_SUB.with(|s| s.set(tracing && layer == 0));
                if tracing && layer == 0 {
                    Self::trace_sub(&h)?;
                    Self::trace_sub(&pre)?;
                }
                let step = match block {
                    Block::Window(b) => b.forward_stacked_rows(f, &h, &pre, &pos_rows, &sess, &mut batch.layers[layer], group),
                    Block::Sparse(b) => {
                        let mut sts: Vec<&mut SparseState> = sessions.iter_mut().map(|s| &mut s.sparse[layer]).collect();
                        b.forward_stacked_rows(f, &h, &pre, &pos_rows, &sess, &mut batch.layers[layer], &mut sts, &mut shared, group)
                    }
                };
                crate::in_proj::set_group_scope(false);
                crate::quant::set_fast(false);
                TRACE_SUB.with(|s| s.set(false));
                (h, pre) = step?;
                // `trace_begin`: the first row's stream after each layer (`--stacked-diff`)
                BATCH_TRACE.with(|t| -> Result<(), Exception> {
                    if let Some(v) = t.borrow_mut().as_mut() {
                        use mlx_rs::ops::indexing::IndexOp;
                        v.push(h.index((0..1, .., ..)).reshape(&[1, -1])?.as_dtype(mlx_rs::Dtype::Float32)?);
                    }
                    Ok(())
                })?;
                if sync {
                    mlx_rs::transforms::eval([&h, &pre])?;
                    LAYER_NS[layer.min(63)].fetch_add(t_layer.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                } else {
                    mlx_rs::transforms::async_eval([&h, &pre])?;
                }
            }
            Ok(())
        })?;
        for (i, s) in sessions.iter_mut().enumerate() {
            s.position += tokens[i].len() as i32;
        }
        let logits = self.ends.logits(&h, &pre)?;
        let mh = if mh.is_empty() { None } else { Some(mlx_rs::ops::concatenate_axis(&mh, -1)?) };
        Ok((logits, mh))
    }

    /// Keyed Gumbel noise for the tokens at `positions` over this rank's vocabulary columns ([n, its columns]; with
    /// `whole`, every column).
    pub fn keyed_noise(&self, sampling: &Sampling, positions: &[i32], whole: bool) -> Result<Array, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let vocab = self.ends.embed.shape()[0];
        if crate::noise::fused() {
            let keys: Vec<Option<u64>> = positions.iter().map(|&q| Some(sampling.key(q))).collect();
            return self.noise_rows(&keys, whole);
        }
        let rows: Vec<Array> = positions.iter().map(|&q| crate::ffi::gumbel_row(sampling.key(q), vocab)).collect::<Result<_, _>>()?;
        let all = if rows.len() == 1 { rows.into_iter().next().expect("one row") } else { mlx_rs::ops::concatenate_axis(&rows, 0)? };
        let local = self.ends.head16.as_ref().map(|(_, w)| w.shape()[0]).unwrap_or(vocab);
        if whole || local == vocab {
            return Ok(all);
        }
        Ok(all.index((.., self.ends.vocab_lo..self.ends.vocab_lo + local)))
    }

    /// Keyed noise for rows of several requests in one launch (`crate::noise`): row k keyed by `keys[k]` (a
    /// request's `Sampling::key` of the position it predicts), zeros for None; this rank's columns, or every column.
    pub fn noise_rows(&self, keys: &[Option<u64>], whole: bool) -> Result<Array, Exception> {
        let vocab = self.ends.embed.shape()[0];
        let local = self.ends.head16.as_ref().map(|(_, w)| w.shape()[0]).unwrap_or(vocab);
        if whole || local == vocab {
            crate::noise::rows(keys, 0, vocab)
        } else {
            crate::noise::rows(keys, self.ends.vocab_lo, local)
        }
    }

    /// The tokens sampled from this rank's logits rows [n, its columns] for the tokens at `positions` (row k's logits
    /// are the prediction for position `positions[k]`): `best_of` at temperature 0, else keyed Gumbel sampling.
    /// `sample_of`'s launches, evaluated asynchronously; `sample_end` reads the tokens. The same arithmetic.
    pub fn sample_start(&self, logits: &Array, sampling: &Sampling, positions: &[i32], group: Option<&Group>) -> Result<SamplePending, Exception> {
        let whole = logits.shape()[1] == self.ends.embed.shape()[0];
        let scored = if sampling.temperature > 0.0 {
            let noise = self.keyed_noise(sampling, positions, whole)?;
            logits.as_dtype(mlx_rs::Dtype::Float32)?.multiply(Array::from_slice(&[1.0 / sampling.temperature], &[1]))?.add(&noise)?
        } else {
            logits.clone()
        };
        self.pending_of(&scored, whole, logits.shape()[0] as usize, group)
    }

    /// The best tokens' launches for `scored` rows, evaluated asynchronously.
    fn pending_of(&self, scored: &Array, whole: bool, n: usize, group: Option<&Group>) -> Result<SamplePending, Exception> {
        let p = if whole {
            SamplePending::Whole(mlx_rs::ops::indexing::argmax_axis(scored, -1, false)?.as_dtype(mlx_rs::Dtype::Int32)?)
        } else {
            SamplePending::Gathered(self.best_pairs(scored, group)?, n)
        };
        match &p {
            SamplePending::Whole(a) | SamplePending::Gathered(a, _) => mlx_rs::transforms::async_eval([a])?,
        }
        Ok(p)
    }

    /// The tokens of a `sample_start` or `sample_rows_start`.
    pub fn sample_end(&self, p: SamplePending) -> Result<Vec<i32>, Exception> {
        match p {
            SamplePending::Whole(at) => {
                at.eval()?;
                Ok(at.as_slice::<i32>().to_vec())
            }
            SamplePending::Gathered(all, n) => Self::read_best(&all, n),
        }
    }

    pub fn sample_of(&self, logits: &Array, sampling: &Sampling, positions: &[i32], group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        // logits over the whole vocabulary (a prompt's, gathered in a tensor group so every rank feeds the same token)
        // take whole-vocabulary noise and need no gather; a decode step's are this rank's columns
        let whole = logits.shape()[1] == self.ends.embed.shape()[0];
        if sampling.temperature <= 0.0 && !whole {
            return self.best_of(logits, group);
        }
        let scored = if sampling.temperature > 0.0 {
            let noise = self.keyed_noise(sampling, positions, whole)?;
            logits.as_dtype(mlx_rs::Dtype::Float32)?.multiply(Array::from_slice(&[1.0 / sampling.temperature], &[1]))?.add(&noise)?
        } else {
            logits.clone()
        };
        if whole {
            let at = mlx_rs::ops::indexing::argmax_axis(&scored, -1, false)?.as_dtype(mlx_rs::Dtype::Int32)?;
            at.eval()?;
            return Ok(at.as_slice::<i32>().to_vec());
        }
        self.best_of(&scored, group)
    }

    /// `sample_rows`' launches, evaluated asynchronously (`sample_end` reads the tokens). The same arithmetic.
    pub fn sample_rows_start(&self, logits: &Array, rows: &[(Sampling, i32)], group: Option<&Group>) -> Result<SamplePending, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        if rows.len() == 1 {
            return self.sample_start(logits, &rows[0].0, &[rows[0].1], group);
        }
        let whole = logits.shape()[1] == self.ends.embed.shape()[0];
        let scored = if rows.iter().all(|(s, _)| s.temperature <= 0.0) {
            logits.clone()
        } else {
            let f = logits.as_dtype(mlx_rs::Dtype::Float32)?;
            if crate::noise::fused() {
                let inv: Vec<f32> = rows.iter().map(|(s, _)| if s.temperature > 0.0 { 1.0 / s.temperature } else { 1.0 }).collect();
                let keys: Vec<Option<u64>> = rows.iter().map(|(s, q)| (s.temperature > 0.0).then(|| s.key(*q))).collect();
                f.multiply(Array::from_slice(&inv, &[rows.len() as i32, 1]))?.add(&self.noise_rows(&keys, whole)?)?
            } else {
                let mut parts = Vec::with_capacity(rows.len());
                for (k, (s, q)) in rows.iter().enumerate() {
                    let row = f.index((k as i32..k as i32 + 1, ..));
                    parts.push(if s.temperature > 0.0 { row.multiply(Array::from_slice(&[1.0 / s.temperature], &[1]))?.add(&self.keyed_noise(s, &[*q], whole)?)? } else { row });
                }
                mlx_rs::ops::concatenate_axis(&parts, 0)?
            }
        };
        self.pending_of(&scored, whole, logits.shape()[0] as usize, group)
    }

    /// `sample_of` with each row's own sampling: row k of `logits` is sampled with `rows[k]` = (its request's
    /// sampling, the position of the token it predicts). One gather for all rows.
    pub fn sample_rows(&self, logits: &Array, rows: &[(Sampling, i32)], group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        if rows.len() == 1 {
            return self.sample_of(logits, &rows[0].0, &[rows[0].1], group);
        }
        let whole = logits.shape()[1] == self.ends.embed.shape()[0];
        if rows.iter().all(|(s, _)| s.temperature <= 0.0) && !whole {
            return self.best_of(logits, group);
        }
        let f = logits.as_dtype(mlx_rs::Dtype::Float32)?;
        let scored = if crate::noise::fused() {
            // every row's 1 / T and its noise (zeros for a greedy row) in one launch
            let inv: Vec<f32> = rows.iter().map(|(s, _)| if s.temperature > 0.0 { 1.0 / s.temperature } else { 1.0 }).collect();
            let keys: Vec<Option<u64>> = rows.iter().map(|(s, q)| (s.temperature > 0.0).then(|| s.key(*q))).collect();
            f.multiply(Array::from_slice(&inv, &[rows.len() as i32, 1]))?.add(&self.noise_rows(&keys, whole)?)?
        } else {
            let mut parts = Vec::with_capacity(rows.len());
            for (k, (s, q)) in rows.iter().enumerate() {
                let row = f.index((k as i32..k as i32 + 1, ..));
                parts.push(if s.temperature > 0.0 { row.multiply(Array::from_slice(&[1.0 / s.temperature], &[1]))?.add(&self.keyed_noise(s, &[*q], whole)?)? } else { row });
            }
            mlx_rs::ops::concatenate_axis(&parts, 0)?
        };
        if whole {
            let at = mlx_rs::ops::indexing::argmax_axis(&scored, -1, false)?.as_dtype(mlx_rs::Dtype::Int32)?;
            at.eval()?;
            return Ok(at.as_slice::<i32>().to_vec());
        }
        self.best_of(&scored, group)
    }

    /// Each row's best token from this rank's logits rows (`best_tokens`, public for a verify's acceptance).
    pub fn best_of(&self, logits: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        self.best_tokens(logits, logits.shape()[0] as usize, group)
    }

    /// Each row's best token over the whole vocabulary from this rank's logits rows [n, its columns].
    fn best_tokens(&self, logits: &Array, n: usize, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let all = self.best_pairs(logits, group)?;
        Self::read_best(&all, n)
    }

    /// `best_tokens`' graph: each row's best (value, token) over this rank's columns, gathered (the vocabulary order is
    /// the rank order), [ranks x n, 2].
    fn best_pairs(&self, logits: &Array, group: Option<&Group>) -> Result<Array, Exception> {
        use mlx_rs::Dtype;
        let best = logits.max_axis(-1, true)?;
        let at = mlx_rs::ops::indexing::argmax_axis(logits, -1, true)?.as_dtype(Dtype::Int32)?.add(Array::from_slice(&[self.ends.vocab_lo], &[1]))?;
        let pair = mlx_rs::ops::concatenate_axis(&[best, at.as_dtype(Dtype::Float32)?], 1)?; // [n, 2]
        Ok(match group {
            Some(g) if self.ends.vocab_shards > 1 => g.all_gather(&pair)?,
            _ => pair,
        })
    }

    /// `best_tokens`' readback of `best_pairs`.
    fn read_best(all: &Array, n: usize) -> Result<Vec<i32>, Exception> {
        all.eval()?;
        let v = all.as_slice::<f32>();
        let ranks = v.len() / (2 * n);
        let next = (0..n)
            .map(|i| {
                let mut b = 0;
                for r in 1..ranks {
                    if v[(r * n + i) * 2] > v[(b * n + i) * 2] {
                        b = r;
                    }
                }
                v[(b * n + i) * 2 + 1] as i32
            })
            .collect();
        Ok(next)
    }

    /// Launches the single fused gather needed for speculative ratio verification across all slots:
    /// `[best_gumbel, best_tok, lse_loc, p_scaled_at_draft, log_q_at_draft]` per row.
    #[allow(clippy::too_many_arguments)]
    fn verify_ratio_start(
        &self,
        logits: &Array,
        blocks: &[Vec<i32>],
        samplings: &[Sampling],
        pos: &[i32],
        draft_log_qs: &[Option<&Array>],
        group: Option<&Group>,
    ) -> Result<RatioPending, Exception> {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        let r_total: usize = blocks.iter().map(|b| b.len()).sum();
        let whole = logits.shape()[1] == self.ends.embed.shape()[0];
        let local_cols = logits.shape()[1];
        let lo = if whole { 0 } else { self.ends.vocab_lo };
        let mut inv_t = Vec::with_capacity(r_total);
        let mut keys = Vec::with_capacity(r_total);
        let mut p_idx = Vec::with_capacity(r_total);
        let mut p_own = Vec::with_capacity(r_total);
        let mut q_vals: Vec<Array> = Vec::with_capacity(blocks.len());
        for (k, blk) in blocks.iter().enumerate() {
            let len = blk.len();
            let m = len - 1;
            let sk = samplings[k];
            let pk = pos[k];
            let has_q = draft_log_qs[k].is_some() && sk.temperature > 0.0;
            for j in 0..len {
                inv_t.push(if sk.temperature > 0.0 { 1.0 / sk.temperature } else { 1.0 });
                let is_ratio_draft = j < m && has_q;
                // Only generate Gumbel noise for rows whose Gumbel-Max draw can be emitted (bonus/copy/non-ratio rows).
                keys.push((sk.temperature > 0.0 && !is_ratio_draft).then(|| sk.key(pk + j as i32 + 1)));
                if is_ratio_draft {
                    let d = blk[j + 1];
                    if d >= lo && d < lo + local_cols {
                        p_idx.push(d - lo);
                        p_own.push(1.0f32);
                    } else {
                        p_idx.push(0);
                        p_own.push(0.0f32);
                    }
                } else {
                    p_idx.push(0);
                    p_own.push(0.0f32);
                }
            }
            if m > 0 && has_q {
                let qlq = draft_log_qs[k].expect("q").index((0..m as i32, ..));
                let mut qi = Vec::with_capacity(m);
                let mut qo = Vec::with_capacity(m);
                for j in 0..m {
                    let d = blk[j + 1];
                    if d >= lo && d < lo + local_cols {
                        qi.push(d - lo);
                        qo.push(1.0f32);
                    } else {
                        qi.push(0);
                        qo.push(0.0f32);
                    }
                }
                let qv = qlq
                    .take_along_axis(&Array::from_slice(&qi, &[m as i32, 1]), 1)?
                    .multiply(&Array::from_slice(&qo, &[m as i32, 1]))?;
                q_vals.push(mlx_rs::ops::concatenate_axis(&[qv, Array::zeros::<f32>(&[1, 1])?], 0)?);
            } else {
                q_vals.push(Array::zeros::<f32>(&[len as i32, 1])?);
            }
        }
        let q_at_d = if q_vals.len() == 1 { q_vals.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&q_vals, 0)? };
        if ratio_fused_mode() >= 2 && crate::noise::fused() {
            let mut need_best_flags = Vec::with_capacity(r_total);
            for (k, blk) in blocks.iter().enumerate() {
                let len = blk.len();
                let m = len - 1;
                let has_q = draft_log_qs[k].is_some() && samplings[k].temperature > 0.0;
                for j in 0..len {
                    need_best_flags.push(!(j < m && has_q));
                }
            }
            let logits_f32 = logits.as_dtype(Dtype::Float32)?.contiguous()?;
            let pack4 = ratio_prep_fused(&logits_f32, &inv_t, &keys, &need_best_flags, &p_idx, &p_own, lo)?;
            let pack = mlx_rs::ops::concatenate_axis(&[pack4, q_at_d], 1)?; // [R, 5]
            let all = match group {
                Some(g) if !whole && self.ends.vocab_shards > 1 => g.all_gather(&pack)?,
                _ => pack,
            };
            mlx_rs::transforms::async_eval([&all])?;
            return Ok(RatioPending { all, p_rows: logits_f32, inv_t, raw_logits: true, r_total, whole, lo });
        }
        let p_scaled = logits.as_dtype(Dtype::Float32)?.multiply(&Array::from_slice(&inv_t, &[r_total as i32, 1]))?;
        let lse_loc = p_scaled.logsumexp_axis(-1, true)?;
        let p_at_d = p_scaled
            .take_along_axis(&Array::from_slice(&p_idx, &[r_total as i32, 1]), 1)?
            .multiply(&Array::from_slice(&p_own, &[r_total as i32, 1]))?;
        // Track which rows actually need Gumbel-Max / greedy `best_tok` (bonus/copy/greedy rows; not ratio-draft rows).
        let need_best: Vec<i32> = if pend_trim() {
            let mut nb = Vec::with_capacity(blocks.len());
            let mut row_i = 0i32;
            for (k, blk) in blocks.iter().enumerate() {
                let len = blk.len();
                let m = len - 1;
                let has_q = draft_log_qs[k].is_some() && samplings[k].temperature > 0.0;
                for j in 0..len {
                    if !(j < m && has_q) {
                        nb.push(row_i);
                    }
                    row_i += 1;
                }
            }
            nb
        } else {
            Vec::new()
        };
        let (best, at) = if !need_best.is_empty() && need_best.len() < r_total {
            let m_best = need_best.len() as i32;
            let sub_keys: Vec<Option<u64>> = need_best.iter().map(|&r| keys[r as usize]).collect();
            let sub_p = p_scaled.take_axis(Array::from_slice(&need_best, &[m_best]), 0)?;
            let sub_noise = self.noise_rows(&sub_keys, whole)?;
            let sub_scored = sub_p.add(&sub_noise)?;
            let sub_best = sub_scored.max_axis(-1, true)?;
            let sub_at = mlx_rs::ops::indexing::argmax_axis(&sub_scored, -1, true)?
                .as_dtype(Dtype::Int32)?
                .add(Array::from_slice(&[lo], &[1]))?
                .as_dtype(Dtype::Float32)?;
            let z = Array::zeros::<f32>(&[r_total as i32, 1])?;
            let best = crate::ffi::scatter_rows(&z, &need_best, &sub_best)?;
            let at = crate::ffi::scatter_rows(&z, &need_best, &sub_at)?;
            (best, at)
        } else {
            let noise = self.noise_rows(&keys, whole)?;
            let scored = p_scaled.add(&noise)?;
            let best = scored.max_axis(-1, true)?;
            let at = mlx_rs::ops::indexing::argmax_axis(&scored, -1, true)?
                .as_dtype(Dtype::Int32)?
                .add(Array::from_slice(&[lo], &[1]))?
                .as_dtype(Dtype::Float32)?;
            (best, at)
        };
        let pack = mlx_rs::ops::concatenate_axis(&[best, at, lse_loc, p_at_d, q_at_d], 1)?; // [R, 5]
        let all = match group {
            Some(g) if !whole && self.ends.vocab_shards > 1 => g.all_gather(&pack)?,
            _ => pack,
        };
        mlx_rs::transforms::async_eval([&all])?;
        Ok(RatioPending { all, p_rows: p_scaled, inv_t, raw_logits: false, r_total, whole, lo })
    }

    /// Evaluates maximal-coupling ratio acceptance `u <= min(1, p(x_d)/q(x_d))` on every rank identically, and runs
    /// exact distributed residual resampling `max(0, p - q)` only for slots that rejected a draft.
    #[allow(clippy::too_many_arguments)]
    fn verify_ratio_end(
        &self,
        pending: RatioPending,
        blocks: &[Vec<i32>],
        samplings: &[Sampling],
        pos: &[i32],
        draft_log_qs: &[Option<&Array>],
        group: Option<&Group>,
    ) -> Result<Vec<(Vec<i32>, usize)>, Exception> {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        pending.all.eval()?;
        let v = pending.all.as_slice::<f32>();
        let r_total = pending.r_total;
        let ranks = v.len() / (5 * r_total);
        let mut best_tok = vec![0i32; r_total];
        let mut lse_p = vec![0.0f32; r_total];
        let mut log_p_d = vec![0.0f32; r_total];
        let mut log_q_d = vec![0.0f32; r_total];
        for r in 0..r_total {
            let mut b = 0usize;
            for rk in 1..ranks {
                if v[(rk * r_total + r) * 5] > v[(b * r_total + r) * 5] {
                    b = rk;
                }
            }
            best_tok[r] = v[(b * r_total + r) * 5 + 1] as i32;
            let lse = host_logsumexp((0..ranks).map(|rk| v[(rk * r_total + r) * 5 + 2]));
            lse_p[r] = lse;
            let p_sum: f32 = (0..ranks).map(|rk| v[(rk * r_total + r) * 5 + 3]).sum();
            let q_sum: f32 = (0..ranks).map(|rk| v[(rk * r_total + r) * 5 + 4]).sum();
            log_p_d[r] = p_sum - lse;
            log_q_d[r] = q_sum;
        }
        let n = blocks.len();
        let mut out: Vec<(Vec<i32>, usize)> = vec![(Vec::new(), 0); n];
        let mut rejected: Vec<(usize, usize, usize)> = Vec::new(); // (slot k, global row r, draft pos j)
        let mut off = 0usize;
        for (k, blk) in blocks.iter().enumerate() {
            let len = blk.len();
            let m = len - 1;
            let has_q = draft_log_qs[k].is_some() && samplings[k].temperature > 0.0 && m > 0;
            if !has_q {
                let mut a = 0usize;
                while a < m && blk[1 + a] == best_tok[off + a] {
                    a += 1;
                }
                out[k] = (best_tok[off..off + a + 1].to_vec(), a);
            } else {
                let mut rej = None;
                for j in 0..m {
                    let r = off + j;
                    let lr = (log_p_d[r] - log_q_d[r]) as f64;
                    let accept = if lr >= 0.0 {
                        true
                    } else {
                        let u = uniform_u01(samplings[k].key(pos[k] + j as i32 + 1) ^ 0xA5A5_5A5A_1234_5678);
                        u <= lr.exp()
                    };
                    if !accept {
                        rej = Some((k, r, j));
                        break;
                    }
                }
                if let Some(rj) = rej {
                    rejected.push(rj);
                } else {
                    let mut toks = blk[1..1 + m].to_vec();
                    toks.push(best_tok[off + m]);
                    out[k] = (toks, m);
                }
            }
            off += len;
        }
        if !rejected.is_empty() {
            let nr = rejected.len();
            let mut p_rejs = Vec::with_capacity(nr);
            let mut q_rejs = Vec::with_capacity(nr);
            let mut inv_rejs = Vec::with_capacity(nr);
            let mut lse_rejs = Vec::with_capacity(nr);
            let mut res_keys = Vec::with_capacity(nr);
            for &(k, r, j) in &rejected {
                p_rejs.push(pending.p_rows.index((r as i32..r as i32 + 1, ..)));
                q_rejs.push(draft_log_qs[k].expect("q").index((j as i32..j as i32 + 1, ..)));
                inv_rejs.push(if pending.raw_logits { pending.inv_t[r] } else { 1.0f32 });
                lse_rejs.push(lse_p[r]);
                res_keys.push(Some(samplings[k].key(pos[k] + j as i32 + 1) ^ 0x5A5A_A5A5_8765_4321));
            }
            let p_mat = if nr == 1 { p_rejs.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&p_rejs, 0)? };
            let q_mat = if nr == 1 { q_rejs.pop().expect("one") } else { mlx_rs::ops::concatenate_axis(&q_rejs, 0)? };
            let pair = if ratio_fused_mode() >= 1 && crate::noise::fused() {
                let lse_vec = Array::from_slice(&lse_rejs, &[nr as i32]);
                ratio_residual_fused(&p_mat, &q_mat, &inv_rejs, &lse_vec, &res_keys, pending.lo)?
            } else {
                let p_sc = if pending.raw_logits { p_mat.multiply(&Array::from_slice(&inv_rejs, &[nr as i32, 1]))? } else { p_mat };
                let lse_arr = Array::from_slice(&lse_rejs, &[nr as i32, 1]);
                let p_prob = p_sc.subtract(&lse_arr)?.exp()?;
                let q_prob = q_mat.exp()?;
                let zero = Array::from_slice(&[0.0f32], &[1]);
                let tiny = Array::from_slice(&[1e-30f32], &[1]);
                let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1]);
                let diff = mlx_rs::ops::maximum(&p_prob.subtract(&q_prob)?, &zero)?;
                let g_res = self.noise_rows(&res_keys, pending.whole)?;
                let res_scored = mlx_rs::ops::r#where(
                    &diff.gt(&zero)?,
                    &mlx_rs::ops::maximum(&diff, &tiny)?.log()?.add(&g_res)?,
                    &neg_inf,
                )?;
                let best = res_scored.max_axis(-1, true)?;
                let at = mlx_rs::ops::indexing::argmax_axis(&res_scored, -1, true)?
                    .as_dtype(Dtype::Int32)?
                    .add(Array::from_slice(&[pending.lo], &[1]))?
                    .as_dtype(Dtype::Float32)?;
                mlx_rs::ops::concatenate_axis(&[best, at], 1)? // [nr, 2]
            };
            let all = match group {
                Some(g) if !pending.whole && self.ends.vocab_shards > 1 => g.all_gather(&pair)?,
                _ => pair,
            };
            all.eval()?;
            let rv = all.as_slice::<f32>();
            let rranks = rv.len() / (2 * nr);
            for (i, &(k, r, j)) in rejected.iter().enumerate() {
                let mut b = 0usize;
                for rk in 1..rranks {
                    if rv[(rk * nr + i) * 2] > rv[(b * nr + i) * 2] {
                        b = rk;
                    }
                }
                let best_val = rv[(b * nr + i) * 2];
                let fallback = if pend_trim() || pending.raw_logits { blocks[k][1 + j] } else { best_tok[r] };
                let tok = if best_val.is_finite() { rv[(b * nr + i) * 2 + 1] as i32 } else { fallback };
                let mut toks = blocks[k][1..1 + j].to_vec();
                toks.push(tok);
                out[k] = (toks, j);
            }
        }
        Ok(out)
    }

    /// `step_many_logits` with every layer's stream of row 0 kept (f32, [1, n x dim]): the trace `--logit-check` compares.
    /// Starts keeping row 0's stream after every layer of the next batched step (`trace_take` returns it).
    pub fn trace_begin() {
        BATCH_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
    }

    pub fn trace_take() -> Vec<Array> {
        BATCH_TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default()
    }

    /// While a `--stacked-diff` trace runs layer 0 (`TRACE_SUB`): `x`'s first row joins the trace (a stage's output).
    pub fn trace_sub(x: &Array) -> Result<(), Exception> {
        if !TRACE_SUB.with(|f| f.get()) {
            return Ok(());
        }
        BATCH_TRACE.with(|t| -> Result<(), Exception> {
            if let Some(v) = t.borrow_mut().as_mut() {
                use mlx_rs::ops::indexing::IndexOp;
                v.push(x.index((0..1,)).reshape(&[1, -1])?.as_dtype(mlx_rs::Dtype::Float32)?);
            }
            Ok(())
        })
    }

    pub fn step_many_traced(&self, sessions: &mut [Session], ids: &[i32], group: Option<&Group>) -> Result<(Array, Vec<Array>), Exception> {
        BATCH_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let l = self.step_many_logits(sessions, ids, group);
        let trace = BATCH_TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default();
        Ok((l?, trace))
    }

    /// `step_many`'s rows of this rank's logits ([sessions, its vocabulary columns]), the sessions advanced a token.
    pub fn step_many_logits(&self, sessions: &mut [Session], ids: &[i32], group: Option<&Group>) -> Result<Array, Exception> {
        self.step_rows(sessions, ids, group, None, &[])
    }

    fn step_rows(&self, sessions: &mut [Session], ids: &[i32], group: Option<&Group>, mut batch: Option<&mut Batch>, slots: &[i32]) -> Result<Array, Exception> {
        let issue = std::time::Instant::now();
        let n = sessions.len();
        if n == 0 || n != ids.len() || n > 16 || self.fused.len() != self.blocks.len() {
            return Err(Exception::custom("step_many takes 1 to 16 sessions, a token each, on the fused launches"));
        }
        let pos: Vec<i32> = sessions.iter().map(|s| s.position).collect();
        let (mut h, mut pre) = self.ends.begin(ids)?;
        let row_ids: Vec<Vec<i64>> = self
            .engrams
            .iter()
            .enumerate()
            .map(|(k, (_, table, _))| {
                let mut v = Vec::new();
                for (i, s) in sessions.iter_mut().enumerate() {
                    v.extend(self.hasher.rows(*table, &ids[i..i + 1], &mut s.history[k]));
                }
                v
            })
            .collect();
        let mut shared: Vec<Shared> = (0..n).map(|_| Shared::default()).collect();
        let share = decode_engram_share(group);
        let fused_ram = share.filter(|_| crate::engram_store::ram_on() && !self.engrams.is_empty());
        std::thread::scope(|sc| -> Result<(), Exception> {
            let mut fused_handle = fused_ram.map(|sh| {
                let sources: Vec<_> = self.engrams.iter().map(|(_, _, e)| e.source()).collect();
                let rids = &row_ids;
                sc.spawn(move || -> Result<Vec<crate::engram::RawRows>, Exception> {
                    sources.iter().zip(rids).map(|(src, r)| src.read_share(r, sh)).collect()
                })
            });
            let mut fused_decoded: Option<Vec<Option<Array>>> = None;
            let mut reads: Vec<Option<std::thread::ScopedJoinHandle<'_, Result<crate::engram::RawRows, Exception>>>> = if fused_ram.is_none() {
                self.engrams
                    .iter()
                    .zip(&row_ids)
                    .map(|((_, _, e), r)| {
                        let src = e.source();
                        Some(sc.spawn(move || match share {
                            Some(sh) => src.read_share(r, sh),
                            None => src.read(r),
                        }))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (layer, block) in self.blocks.iter().enumerate() {
                if let Some(k) = self.engrams.iter().position(|e| e.0 == layer) {
                    let (_, _, engram) = &self.engrams[k];
                    let rows = if fused_ram.is_some() {
                        if fused_decoded.is_none() {
                            if layer > 0 {
                                graph_count::count(&[&h, &pre]);
                                let t = std::time::Instant::now();
                                mlx_rs::transforms::async_eval([&h, &pre])?;
                                crate::attn::host_add(6, t);
                            }
                            let handle = fused_handle.take().ok_or_else(|| Exception::custom("fused Engram read missing"))?;
                            let t = std::time::Instant::now();
                            let raws = handle.join().map_err(|_| Exception::custom("an Engram read thread panicked"))??;
                            fused_decoded = Some(crate::engram::Engram::rows_summed_many(raws, group)?.into_iter().map(Some).collect());
                            crate::attn::host_add(7, t);
                        }
                        fused_decoded.as_mut().expect("decoded")[k].take().ok_or_else(|| Exception::custom("an Engram table read twice"))?
                    } else {
                        if layer > 0 {
                            graph_count::count(&[&h, &pre]);
                            let t = std::time::Instant::now();
                            mlx_rs::transforms::async_eval([&h, &pre])?;
                            crate::attn::host_add(6, t);
                        }
                        let handle = reads[k].take().ok_or_else(|| Exception::custom("an Engram table read twice"))?;
                        let t = std::time::Instant::now();
                        let raw = handle.join().map_err(|_| Exception::custom("an Engram read thread panicked"))??;
                        let rows = if share.is_some() {
                            crate::engram::Engram::rows_summed(raw, group)?
                        } else {
                            crate::engram::Engram::rows_from(raw)?
                        };
                        crate::attn::host_add(7, t);
                        rows
                    };
                    crate::quant::set_fast(true);
                    let step = engram.forward_rows(&h, rows);
                    crate::quant::set_fast(false);
                    h = step?.0;
                }
                let f = &self.fused[layer];
                crate::quant::set_fast(true);
                let step = match (block, batch.as_deref_mut()) {
                    (Block::Window(b), Some(bt)) => b.forward_stacked(f, &h, &pre, &pos, slots, &mut bt.layers[layer], group),
                    (Block::Sparse(b), Some(bt)) => {
                        let mut sts: Vec<&mut SparseState> = sessions.iter_mut().map(|s| &mut s.sparse[layer]).collect();
                        b.forward_stacked(f, &h, &pre, &pos, slots, &mut bt.layers[layer], &mut sts, &mut shared, group)
                    }
                    (Block::Window(b), None) => {
                        let mut sts: Vec<&mut WindowState> = sessions.iter_mut().map(|s| &mut s.windows[layer]).collect();
                        b.forward_batch(f, &h, &pre, &pos, &mut sts, group)
                    }
                    (Block::Sparse(b), None) => {
                        let mut sts: Vec<&mut SparseState> = sessions.iter_mut().map(|s| &mut s.sparse[layer]).collect();
                        b.forward_batch(f, &h, &pre, &pos, &mut sts, &mut shared, group)
                    }
                };
                crate::quant::set_fast(false);
                (h, pre) = step?;
                BATCH_TRACE.with(|t| -> Result<(), Exception> {
                    if let Some(v) = t.borrow_mut().as_mut() {
                        use mlx_rs::ops::indexing::IndexOp;
                        v.push(h.reshape(&[n as i32, -1])?.index((0..1, ..)).as_dtype(mlx_rs::Dtype::Float32)?);
                    }
                    Ok(())
                })?;
                graph_count::count(&[&h, &pre]);
                let t = std::time::Instant::now();
                mlx_rs::transforms::async_eval([&h, &pre])?;
                crate::attn::host_add(6, t);
            }
            Ok(())
        })?;
        for s in sessions.iter_mut() {
            s.position += 1;
        }
        let l = self.ends.logits(&h, &pre);
        STEP_ISSUE_NS.fetch_add(issue.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        l
    }

    /// The last layer with a compressor (the decoder's first layer under CED), where every layer from it on pools at
    /// ratio 1; None where the layout has no such split.
    fn ced_split(&self) -> Option<usize> {
        let last = self.blocks.iter().rposition(|b| matches!(b, Block::Sparse(s) if s.attn.compressor.is_some()))?;
        let ratio1 = self.blocks[last..].iter().all(|b| matches!(b, Block::Sparse(s) if s.attn.ratio == 1));
        let engram_before = self.engrams.iter().all(|e| e.0 < last);
        (last > 0 && ratio1 && engram_before).then_some(last)
    }

    /// The sliding window of the trunk's layers.
    pub fn window(&self) -> i32 {
        match &self.blocks[0] {
            Block::Window(b) => b.attn.window,
            Block::Sparse(b) => b.attn.base.window,
        }
    }

    /// LCM of all key-source compression ratios (2 on DeepSeek-V4.1-Flash: L2/L8/L14 use ratio 2, L20 uses ratio 1).
    /// Slicing at a multiple of this alignment guarantees every pooling compressor's `carry` is empty.
    pub fn kv_ratio_lcm(&self) -> i32 {
        fn gcd(mut a: i32, mut b: i32) -> i32 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a.max(1)
        }
        let mut lcm = 1i32;
        for block in &self.blocks {
            if let Block::Sparse(b) = block {
                if let Some(c) = &b.attn.compressor {
                    let r = c.ratio.max(1);
                    lcm = (lcm / gcd(lcm, r)) * r;
                }
            }
        }
        lcm
    }

    pub fn num_engrams(&self) -> usize {
        self.engrams.len()
    }

    pub fn history_for_tokens(&self, prev_tokens: &[i32]) -> [i64; 3] {
        self.hasher.history_for(prev_tokens)
    }

    /// Slices a cloned `Session` at `cut_pos` for partial-prefix SWA Bounded Replay, preserving global CSA2
    /// compressed KV + index keys up to `cut_pos / ratio` and reconstructing exact Engram history from `prev_tokens`.
    pub fn slice_for_swa_replay(&self, s: &mut Session, cut_pos: i32, prev_tokens: &[i32]) -> Result<(), Exception> {
        let layer_ratios: Vec<Option<(i32, bool)>> = self
            .blocks
            .iter()
            .map(|block| match block {
                Block::Window(_) => None,
                Block::Sparse(b) => b.attn.compressor.as_ref().map(|c| (c.ratio, b.attn.indexer.is_some())),
            })
            .collect();
        let history = self.hasher.history_for(prev_tokens);
        s.slice_global_kv(cut_pos, &layer_ratios, history)
    }

    pub fn greedy(logits: &Array) -> Result<i32, Exception> {
        let last = logits.index(logits.shape()[0] - 1);
        Ok(mlx_rs::ops::indexing::argmax(&last, None)?.as_dtype(mlx_rs::Dtype::Int32)?.item::<i32>())
    }
}

fn resident(moe: &crate::moe::MoeLayer) -> Result<(), Exception> {
    let mut all: Vec<&Array> = vec![&moe.gate_wt, &moe.gate_bias];
    for p in moe.routed.iter().chain(moe.shared.iter()) {
        all.push(&p.weight);
        all.push(&p.scales);
    }
    eval(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_ratio_preserves_target_distribution_and_beats_gumbel() {
        // Target p and miscalibrated/permuted draft q over 4 tokens.
        let p = [0.40f64, 0.30, 0.20, 0.10];
        let q = [0.20f64, 0.40, 0.10, 0.30];
        let log_p: Vec<f64> = p.iter().map(|x| x.ln()).collect();
        let log_q: Vec<f64> = q.iter().map(|x| x.ln()).collect();
        let res: Vec<f64> = (0..4).map(|i| (p[i] - q[i]).max(0.0)).collect();
        let log_res: Vec<f64> = res.iter().map(|&x| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY }).collect();

        let gumbel = |key: u64, col: usize| -> f64 {
            let mut z = key ^ (col as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 41) as f64 + 0.5) / 8388608.0;
            -(-u.ln()).ln()
        };
        let argmax = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;

        let n = 100_000usize;
        let mut counts_ratio = [0usize; 4];
        let mut acc_ratio = 0usize;
        let mut acc_gumbel = 0usize;
        let s = Sampling { temperature: 1.0, seed: 42 };
        for step in 1..=n as i32 {
            let k = s.key(step);
            let scores_q: Vec<f64> = (0..4).map(|c| log_q[c] + gumbel(k, c)).collect();
            let scores_p: Vec<f64> = (0..4).map(|c| log_p[c] + gumbel(k, c)).collect();
            let xd = argmax(&scores_q);
            let xt = argmax(&scores_p);
            if xd == xt {
                acc_gumbel += 1;
            }
            let lr = log_p[xd] - log_q[xd];
            let accepted = if lr >= 0.0 { true } else { uniform_u01(k ^ 0xA5A5_5A5A_1234_5678) <= lr.exp() };
            let emitted = if accepted {
                acc_ratio += 1;
                xd
            } else {
                let kr = k ^ 0x5A5A_A5A5_8765_4321;
                let sr: Vec<f64> = (0..4).map(|c| if log_res[c].is_finite() { log_res[c] + gumbel(kr, c) } else { f64::NEG_INFINITY }).collect();
                argmax(&sr)
            };
            counts_ratio[emitted] += 1;
        }
        // Marginal distribution must match p within 0.006 (5 sigma at N=100k).
        for i in 0..4 {
            let emp = counts_ratio[i] as f64 / n as f64;
            assert!((emp - p[i]).abs() < 0.006, "token {i}: got {emp:.4}, want {:.4}", p[i]);
        }
        let r_rate = acc_ratio as f64 / n as f64;
        let g_rate = acc_gumbel as f64 / n as f64;
        // Theoretical maximal coupling = sum min(p,q) = 0.70, Gumbel-Max = 0.6667.
        assert!((r_rate - 0.70).abs() < 0.006, "ratio acc {r_rate:.4} should match 0.70");
        assert!(r_rate > g_rate + 0.02, "ratio acc {r_rate:.4} must exceed Gumbel-Max {g_rate:.4}");
    }

    #[test]
    fn ratio_residual_fused_matches_unfused_ops() {
        use mlx_rs::Dtype;
        let (nr, cols, lo) = (4i32, 32320i32, 32320i32);
        let mut s = 0xDEAD_BEEF_CAFE_1234u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let pv: Vec<f32> = (0..(nr * cols) as usize).map(|_| ((next() % 10000) as f32 / 1000.0) - 5.0).collect();
        let qv: Vec<f32> = (0..(nr * cols) as usize).map(|_| ((next() % 10000) as f32 / 1000.0) - 5.0).collect();
        let p_mat = Array::from_slice(&pv, &[nr, cols]);
        let q_raw = Array::from_slice(&qv, &[nr, cols]);
        let lse_p = p_mat.logsumexp_axis(-1, true).unwrap();
        let lse_q = q_raw.logsumexp_axis(-1, true).unwrap();
        let q_mat = q_raw.subtract(&lse_q).unwrap();
        let keys: Vec<Option<u64>> = (0..nr as u64).map(|i| Some(0x1234_5678_9ABC_DEF0u64 ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        // Unfused reference
        let p_prob = p_mat.subtract(&lse_p).unwrap().exp().unwrap();
        let q_prob = q_mat.exp().unwrap();
        let zero = Array::from_slice(&[0.0f32], &[1]);
        let tiny = Array::from_slice(&[1e-30f32], &[1]);
        let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1]);
        let diff = mlx_rs::ops::maximum(&p_prob.subtract(&q_prob).unwrap(), &zero).unwrap();
        let g_res = crate::noise::rows(&keys, lo, cols).unwrap();
        let res_scored = mlx_rs::ops::r#where(
            &diff.gt(&zero).unwrap(),
            &mlx_rs::ops::maximum(&diff, &tiny).unwrap().log().unwrap().add(&g_res).unwrap(),
            &neg_inf,
        )
        .unwrap();
        let best = res_scored.max_axis(-1, true).unwrap();
        let at = mlx_rs::ops::indexing::argmax_axis(&res_scored, -1, true).unwrap().as_dtype(Dtype::Int32).unwrap().add(Array::from_slice(&[lo], &[1])).unwrap().as_dtype(Dtype::Float32).unwrap();
        let ref_pair = mlx_rs::ops::concatenate_axis(&[best, at], 1).unwrap();
        // Fused kernel (both pre-scaled inv=1.0 and raw logits with inv != 1.0)
        let lse_1d = lse_p.reshape(&[nr]).unwrap();
        let inv_ones = vec![1.0f32; nr as usize];
        let got_pair = ratio_residual_fused(&p_mat, &q_mat, &inv_ones, &lse_1d, &keys, lo).unwrap();
        let inv_raw = vec![0.8f32, 1.25, 1.0, 0.5];
        let raw_mat = p_mat.divide(&Array::from_slice(&inv_raw, &[nr, 1])).unwrap();
        let got_raw = ratio_residual_fused(&raw_mat, &q_mat, &inv_raw, &lse_1d, &keys, lo).unwrap();
        ref_pair.eval().unwrap();
        got_pair.eval().unwrap();
        got_raw.eval().unwrap();
        let rv = ref_pair.as_slice::<f32>();
        let gv = got_pair.as_slice::<f32>();
        let gr = got_raw.as_slice::<f32>();
        for r in 0..nr as usize {
            assert_eq!(rv[2 * r + 1] as i32, gv[2 * r + 1] as i32, "row {r} token mismatch");
            assert!((rv[2 * r] - gv[2 * r]).abs() < 1e-5, "row {r} score diff: {} vs {}", rv[2 * r], gv[2 * r]);
            assert_eq!(rv[2 * r + 1] as i32, gr[2 * r + 1] as i32, "raw row {r} token mismatch");
            assert!((rv[2 * r] - gr[2 * r]).abs() < 1e-4, "raw row {r} score diff: {} vs {}", rv[2 * r], gr[2 * r]);
        }
    }

    #[test]
    fn ratio_prep_fused_matches_ops() {
        use mlx_rs::Dtype;
        let (r_total, cols, lo) = (8i32, 32320i32, 64640i32);
        let mut s = 0x1357_2468_ACE0_BDF1u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let lv: Vec<f32> = (0..(r_total * cols) as usize).map(|_| ((next() % 10000) as f32 / 1000.0) - 5.0).collect();
        let logits = Array::from_slice(&lv, &[r_total, cols]);
        let inv_t = vec![1.0f32, 1.0, 1.25, 1.25, 0.8, 0.8, 1.0, 1.0];
        let need_best = vec![false, true, false, true, false, true, true, true];
        let keys: Vec<Option<u64>> = (0..r_total as usize)
            .map(|r| (need_best[r] && r != 7).then(|| 0xCAFE_BABEu64 ^ (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        let p_idx = vec![123i32, 0, 32319, 0, 1024, 0, 0, 0];
        let p_own = vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        // Reference ops
        let p_scaled = logits.multiply(&Array::from_slice(&inv_t, &[r_total, 1])).unwrap();
        let lse_ref = p_scaled.logsumexp_axis(-1, true).unwrap();
        let p_at_d_ref = p_scaled
            .take_along_axis(&Array::from_slice(&p_idx, &[r_total, 1]), 1)
            .unwrap()
            .multiply(&Array::from_slice(&p_own, &[r_total, 1]))
            .unwrap();
        let noise = crate::noise::rows(&keys, lo, cols).unwrap();
        let scored = p_scaled.add(&noise).unwrap();
        let best_ref = scored.max_axis(-1, true).unwrap();
        let at_ref = mlx_rs::ops::indexing::argmax_axis(&scored, -1, true)
            .unwrap()
            .as_dtype(Dtype::Int32)
            .unwrap()
            .add(Array::from_slice(&[lo], &[1]))
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();

        let got = ratio_prep_fused(&logits, &inv_t, &keys, &need_best, &p_idx, &p_own, lo).unwrap();
        eval([&lse_ref, &p_at_d_ref, &best_ref, &at_ref, &got]).unwrap();
        let (lr, pr, br, ar, gv) = (
            lse_ref.as_slice::<f32>(),
            p_at_d_ref.as_slice::<f32>(),
            best_ref.as_slice::<f32>(),
            at_ref.as_slice::<f32>(),
            got.as_slice::<f32>(),
        );
        for r in 0..r_total as usize {
            if need_best[r] {
                assert_eq!(ar[r] as i32, gv[4 * r + 1] as i32, "row {r} best tok mismatch");
                assert!((br[r] - gv[4 * r]).abs() < 1e-5, "row {r} best val mismatch: {} vs {}", br[r], gv[4 * r]);
            }
            assert!((lr[r] - gv[4 * r + 2]).abs() < 1e-4, "row {r} lse mismatch: {} vs {}", lr[r], gv[4 * r + 2]);
            assert!((pr[r] - gv[4 * r + 3]).abs() < 1e-6, "row {r} p_at_d mismatch: {} vs {}", pr[r], gv[4 * r + 3]);
        }
    }

    #[test]
    fn markov_step_reduce_matches_ops() {
        use mlx_rs::Dtype;
        let (n, b, cols, lo) = (5i32, 4i32, 32320i32, 32320i32);
        let mut s = 0x9876_5432_10FE_DCBAu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let lv: Vec<f32> = (0..(n * b * cols) as usize).map(|_| ((next() % 10000) as f32 / 1000.0) - 5.0).collect();
        let bv: Vec<f32> = (0..(n * cols) as usize).map(|_| ((next() % 4000) as f32 / 1000.0) - 2.0).collect();
        let logits = Array::from_slice(&lv, &[n * b, cols]);
        let bias_bf = Array::from_slice(&bv, &[n, cols]).as_dtype(Dtype::Bfloat16).unwrap();
        let inv = vec![1.0f32, 1.25, 0.8, 1.0, 0.9];
        let inv_1d = Array::from_slice(&inv, &[n]);
        let inv_2d = Array::from_slice(&inv, &[n, 1]);
        let keys: Vec<Option<u64>> = vec![
            Some(0x1111_2222_3333_4444),
            Some(0x5555_6666_7777_8888),
            None,
            Some(0x9999_AAAA_BBBB_CCCC),
            Some(0xDDDD_EEEE_FFFF_0000),
        ];
        for step_k in [0i32, 2, 3] {
            let logits3 = logits.reshape(&[n, b, cols]).unwrap();
            let raw = logits3.index((.., step_k, ..)).add(&bias_bf.as_dtype(Dtype::Float32).unwrap()).unwrap();
            let sc_ref = raw.multiply(&inv_2d).unwrap();
            let nz = crate::noise::rows(&keys, lo, cols).unwrap();
            let rw = sc_ref.add(&nz).unwrap();
            let best_ref = rw.max_axis(-1, true).unwrap();
            let at_ref = mlx_rs::ops::indexing::argmax_axis(&rw, -1, true)
                .unwrap()
                .as_dtype(Dtype::Int32)
                .unwrap()
                .add(Array::from_slice(&[lo], &[1]))
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap();
            let lse_ref = sc_ref.logsumexp_axis(-1, true).unwrap();

            let (triple, sc_got) = markov_step_reduce_fused(&logits, &bias_bf, &inv_1d, &keys, b, step_k, lo, true, 0, cols).unwrap();
            eval([&best_ref, &at_ref, &lse_ref, &sc_ref, &triple, &sc_got]).unwrap();
            let (br, ar, lr, tv) = (
                best_ref.as_slice::<f32>(),
                at_ref.as_slice::<f32>(),
                lse_ref.as_slice::<f32>(),
                triple.as_slice::<f32>(),
            );
            for r in 0..n as usize {
                assert_eq!(ar[r] as i32, tv[3 * r + 1] as i32, "k={step_k} row {r} tok mismatch");
                assert!((br[r] - tv[3 * r]).abs() < 1e-5, "k={step_k} row {r} best mismatch: {} vs {}", br[r], tv[3 * r]);
                assert!((lr[r] - tv[3 * r + 2]).abs() < 1e-4, "k={step_k} row {r} lse mismatch: {} vs {}", lr[r], tv[3 * r + 2]);
            }
            let diff = sc_ref.subtract(&sc_got).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert!(diff.item::<f32>() < 1e-6, "k={step_k} sc_out diff {}", diff.item::<f32>());
        }
    }

    #[test]
    fn session_slice_global_kv_preserves_parent_and_aligns_mixed_ratios() {
        use crate::attn::{Carry, Rows, SparseState, WindowState};
        use mlx_rs::Dtype;
        let nb = 40usize;
        let pos = 2048i32;
        let mut windows = vec![WindowState::default(); nb];
        let mut sparse = vec![SparseState::default(); nb];
        let win_arr = Array::from_slice(&vec![1.0f32; 128 * 16], &[128, 16]).as_dtype(Dtype::Bfloat16).unwrap();
        let kv_r2 = Array::from_slice(&(0..1024 * 16).map(|i| (i % 100) as f32).collect::<Vec<_>>(), &[1024, 16])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let idx_r2 = Array::from_slice(&(0..1024 * 8).map(|i| (i % 50) as f32).collect::<Vec<_>>(), &[1024, 8])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let kv_r1 = Array::from_slice(&(0..2048 * 16).map(|i| (i % 200) as f32).collect::<Vec<_>>(), &[2048, 16])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let idx_r1 = Array::from_slice(&(0..2048 * 8).map(|i| (i % 75) as f32).collect::<Vec<_>>(), &[2048, 8])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let carry = Array::from_slice(&vec![2.0f32; 16], &[1, 16]);
        let main_a = Array::from_slice(&vec![3.0f32; 128 * 32], &[128, 32]).as_dtype(Dtype::Bfloat16).unwrap();
        eval([&win_arr, &kv_r2, &idx_r2, &kv_r1, &idx_r1, &carry, &main_a]).unwrap();

        windows[0].kv = Some(win_arr.clone());
        windows[1].kv = Some(win_arr.clone());
        for l in 2..nb {
            sparse[l].window.kv = Some(win_arr.clone());
        }
        for l in [2usize, 8, 14] {
            sparse[l].kv = Rows::of(Some(kv_r2.clone()));
            sparse[l].index_keys = Rows::of(Some(idx_r2.clone()));
            sparse[l].carry = Carry(Some((carry.clone(), carry.clone())));
        }
        sparse[20].kv = Rows::of(Some(kv_r1.clone()));
        sparse[20].index_keys = Rows::of(Some(idx_r1.clone()));

        let parent = Session {
            windows,
            sparse,
            history: vec![[11, 22, 33], [11, 22, 33]],
            main_rows: Some((1920, main_a)),
            position: pos,
            all_logits: false,
        };
        let mut ratios: Vec<Option<(i32, bool)>> = vec![None; nb];
        ratios[2] = Some((2, true));
        ratios[8] = Some((2, true));
        ratios[14] = Some((2, true));
        ratios[20] = Some((1, true));

        // Invalid cut positions are rejected cleanly.
        assert!(parent.clone().slice_global_kv(0, &ratios, [1, 2, 3]).is_err());
        assert!(parent.clone().slice_global_kv(pos, &ratios, [1, 2, 3]).is_err());
        assert!(parent.clone().slice_global_kv(1537, &ratios, [1, 2, 3]).is_err(), "odd cut_pos must fail ratio-2 alignment");

        // Valid cut at 1536: ratio-2 layers -> 768 rows, ratio-1 layer (L20) -> 1536 rows.
        let mut child = parent.clone();
        child.slice_global_kv(1536, &ratios, [7, 8, 9]).unwrap();
        assert_eq!(child.position, 1536);
        assert_eq!(child.history, vec![[7, 8, 9], [7, 8, 9]]);
        assert!(child.main_rows.is_none());
        assert!(child.windows.iter().all(|w| w.kv.is_none()));
        assert!(child.sparse.iter().all(|sp| sp.window.kv.is_none() && sp.carry.0.is_none() && sp.kv16.used() == 0));
        for l in [2usize, 8, 14] {
            assert_eq!(child.sparse[l].kv.used(), 768);
            assert_eq!(child.sparse[l].index_keys.used(), 768);
        }
        assert_eq!(child.sparse[20].kv.used(), 1536);
        assert_eq!(child.sparse[20].index_keys.used(), 1536);

        // Mutating child via Rows::put must NOT corrupt the cloned parent's buffers (MLX COW safety).
        let new_r = Array::from_slice(&vec![999.0f32; 4 * 16], &[4, 16]).as_dtype(Dtype::Bfloat16).unwrap();
        child.sparse[2].kv.put(768, &new_r).unwrap();
        child.sparse[20].kv.put(1536, &new_r).unwrap();
        let p2 = parent.sparse[2].kv.view().unwrap();
        let p20 = parent.sparse[20].kv.view().unwrap();
        let c2 = child.sparse[2].kv.view().unwrap();
        eval([&p2, &p20, &c2]).unwrap();
        assert_eq!(p2.shape(), &[1024, 16]);
        assert_eq!(p20.shape(), &[2048, 16]);
        assert_eq!(c2.shape(), &[772, 16]);
        let diff_p2 = p2.as_dtype(Dtype::Float32).unwrap().subtract(&kv_r2.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
        let diff_p20 = p20.as_dtype(Dtype::Float32).unwrap().subtract(&kv_r1.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
        eval([&diff_p2, &diff_p20]).unwrap();
        assert_eq!(diff_p2.item::<f32>(), 0.0, "parent L2 KV must remain untouched after child slice+put");
        assert_eq!(diff_p20.item::<f32>(), 0.0, "parent L20 KV must remain untouched after child slice+put");
    }
}
