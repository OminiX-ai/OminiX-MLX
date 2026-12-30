//! Apple Silicon MLX Unified-Memory `EdgeDecode` <-> `LMKDN` KV-Cache Delivery Network Bridge.
//!
//! Implements [`lmkdn::UnifiedMemoryBackend`] backed directly by evaluated, contiguous
//! `mlx_rs::Array` (`Dtype::Bfloat16`) unified-memory buffers for DeepSeek-V4.1-Flash MLA+C2+SWA:
//! - Long-range `LongKv` layers `[2, 8, 14, 20]` (C2 2x downsampled `[2, 8, 14]` + C1 `[20]`, dim `512`)
//! - Sparse Top-K `IndexerKey` layers `[2, 8, 14, 20]` (dim `128`)
//! - Optional 40-layer `SwaWindow` (`0..40`, window `<= 128`, dim `512`) and C2 `CarryState`
//! - Canonical 256-token blocks addressed via [`lmkdn::PrefixChainHasher`] with
//!   `DSV41_PROFILE_ID = "dsv41-mla-c2-v1"` and 4-way canonical striping (`TP1`/`TP2`/`TP4`)
//!
//! Supports BOTH:
//! 1. **EdgeDecode Import (Primary Path)**: Accept `LMKDN001` frames inline (base64) or pulled
//!    via [`lmkdn::TcpKvTransport`] from an Origin Prefill / [`lmkdn::TcpKvServer`] peer,
//!    decode `NVFP4_GS16` + optional `Bitplane Stage-2` + `MXFP4_GS32` / `Int2Asymmetric` Indexer
//!    directly into MLX unified-memory `Array` slots via [`lmkdn::UnifiedSliceBridge`], register
//!    them in the canonical prefix directory, and compute the exact [`lmkdn::SwaRecomputeHint`]
//!    span so MLX recomputes ONLY the elided SWA-128 tail tokens.
//! 2. **Origin / Peer Export Path**: Zero-copy borrow `&[u16]` BF16 slices directly from resident
//!    MLX unified-memory `Array`s (no D2H staging copy) and encode into `LMKDN001` wire frames
//!    for inline base64 return or pipelined TCP push to L2/L3 Origin Shield or peer Mac Studios.

use lmkdn::KvObjectStore;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use lmkdn::adapters::{
    canonical_stripes_for_rank, TailSwaSynthesizer, UnifiedBridgeStats, UnifiedMemoryBackend,
    UnifiedSliceBridge, UnifiedSlotView, UnifiedTensorSlice,
};
use lmkdn::addressing::{ChunkId, KvDirectoryEntry, KvDirectorySnapshot, PrefixChainHasher};
use lmkdn::codec::{KdnChunkFrame, PACKED_MXFP4_GROUP_BYTES, PACKED_NVFP4_GROUP_BYTES};
use lmkdn::dsv41::{
    extract_swa_recompute_tokens, Dsv41CodecOptions, Dsv41HostChunk, Dsv41LayerTensor,
    DSV41_DEFAULT_BLOCK_TOKENS, DSV41_PROFILE_ID, DSV41_SWA_DIM, DSV41_SWA_LAYER_COUNT,
    DSV41_SWA_WINDOW_TOKENS,
};
use lmkdn::error::{KdnError, Result as KdnResult};
use lmkdn::profile::{KvTensorRole, TransferPolicy, WireDType};
use lmkdn::tcp_transport::{PipelinePushReport, TcpKvTransport};
use lmkdn::transport::{KvDeviceBridge, KvTransport, SwaRecomputeHint};
use mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::model::Session;
use crate::vision::{decode_base64, encode_base64};

/// Monotonic generator for auto-assigned `ctx_id` values when clients omit `ctx_id` on import.
static NEXT_KDN_CTX_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Evaluates raw BF16 bytes into a contiguous MLX `Array` in Apple Silicon unified memory,
/// or wraps an already-evaluated contiguous `Dtype::Bfloat16` `Array` for zero-copy `&[u16]` views.
#[derive(Clone)]
pub struct MlxUnifiedTensor {
    pub role: KvTensorRole,
    pub layer_idx: u16,
    pub rows: usize,
    pub dim: usize,
    pub array: Array,
}

impl MlxUnifiedTensor {
    /// Allocates a BF16 `[rows, dim]` tensor directly in Apple Silicon MLX unified memory from
    /// IEEE BF16 `u16` bits and evaluates it so its backing unified-memory pointer is immutable.
    pub fn from_bf16_slice(
        role: KvTensorRole,
        layer_idx: u16,
        rows: usize,
        dim: usize,
        bf16_data: &[u16],
    ) -> KdnResult<Self> {
        let expected = rows
            .checked_mul(dim)
            .ok_or_else(|| KdnError::InvalidArgument("MlxUnifiedTensor shape overflow".into()))?;
        if bf16_data.len() != expected {
            return Err(KdnError::InvalidArgument(format!(
                "MlxUnifiedTensor {:?} layer {}: bf16 len {} != rows({rows})*dim({dim})={expected}",
                role,
                layer_idx,
                bf16_data.len()
            )));
        }
        let array = if expected == 0 {
            mlx_rs::ops::zeros_dtype(&[rows as i32, dim as i32], Dtype::Bfloat16)
                .map_err(|e| KdnError::Codec(format!("mlx zeros_dtype: {e}")))?
        } else {
            unsafe {
                Array::from_raw_data(
                    bf16_data.as_ptr() as *const c_void,
                    &[rows as i32, dim as i32],
                    Dtype::Bfloat16,
                )
            }
        };
        array
            .eval()
            .map_err(|e| KdnError::Codec(format!("mlx eval unified tensor: {e}")))?;
        Ok(Self {
            role,
            layer_idx,
            rows,
            dim,
            array,
        })
    }

    /// Wraps an already-evaluated, contiguous `Dtype::Bfloat16` `[rows, dim]` MLX `Array`.
    pub fn from_evaluated_bf16(
        role: KvTensorRole,
        layer_idx: u16,
        rows: usize,
        dim: usize,
        array: Array,
    ) -> KdnResult<Self> {
        if array.dtype() != Dtype::Bfloat16 {
            return Err(KdnError::InvalidArgument(format!(
                "MlxUnifiedTensor expected Bfloat16, got {:?}",
                array.dtype()
            )));
        }
        let sh = array.shape();
        if sh.len() != 2 || sh[0] as usize != rows || sh[1] as usize != dim {
            return Err(KdnError::InvalidArgument(format!(
                "MlxUnifiedTensor shape mismatch: got {sh:?}, expected [{rows}, {dim}]"
            )));
        }
        let array = if array.is_contiguous() {
            array
        } else {
            let c = array
                .contiguous()
                .map_err(|e| KdnError::Codec(format!("mlx contiguous: {e}")))?;
            c.eval()
                .map_err(|e| KdnError::Codec(format!("mlx eval: {e}")))?;
            c
        };
        Ok(Self {
            role,
            layer_idx,
            rows,
            dim,
            array,
        })
    }

    /// Zero-copy `&[u16]` BF16 view directly over Apple Silicon unified memory (no D2H staging copy).
    pub fn as_bf16_slice(&self) -> KdnResult<&[u16]> {
        let nelems = self
            .rows
            .checked_mul(self.dim)
            .ok_or_else(|| KdnError::Codec("MlxUnifiedTensor size overflow".into()))?;
        if nelems == 0 {
            return Ok(&[]);
        }
        if self.array.dtype() != Dtype::Bfloat16 || !self.array.is_contiguous() {
            return Err(KdnError::Codec(
                "MlxUnifiedTensor backing MLX array is not contiguous Bfloat16".into(),
            ));
        }
        if self.array.size() != nelems {
            return Err(KdnError::Codec(format!(
                "MlxUnifiedTensor size {} != expected {nelems}",
                self.array.size()
            )));
        }
        let ptr = unsafe { mlx_sys::mlx_array_data_bfloat16(self.array.as_ptr()) as *const u16 };
        if ptr.is_null() {
            return Err(KdnError::Codec(
                "MlxUnifiedTensor null MLX bfloat16 data pointer".into(),
            ));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, nelems) })
    }

    /// Converts back to a host-owned [`Dsv41LayerTensor`] (useful in parity tests and diagnostics).
    pub fn to_host_tensor(&self) -> KdnResult<Dsv41LayerTensor> {
        Dsv41LayerTensor::new(
            self.role,
            self.layer_idx,
            self.rows,
            self.dim,
            self.as_bf16_slice()?.to_vec(),
        )
    }
}

/// Complete DeepSeek-V4.1 canonical KV slot held in real MLX unified-memory `Array`s.
#[derive(Clone)]
pub struct MlxUnifiedSlot {
    pub chunk_id: ChunkId,
    pub token_start: usize,
    pub token_count: usize,
    pub long_kv: Vec<MlxUnifiedTensor>,
    pub indexer_keys: Vec<MlxUnifiedTensor>,
    pub swa_window: Vec<MlxUnifiedTensor>,
    pub carry_states: Vec<MlxUnifiedTensor>,
    pub swa_elided: bool,
}

impl MlxUnifiedSlot {
    /// Allocates a real MLX unified-memory slot directly from a decoded [`Dsv41HostChunk`].
    pub fn from_host_chunk(decoded: &Dsv41HostChunk, swa_elided: bool) -> KdnResult<Self> {
        decoded.validate()?;
        let map_to_mlx = |v: &[Dsv41LayerTensor]| -> KdnResult<Vec<MlxUnifiedTensor>> {
            v.iter()
                .map(|t| {
                    MlxUnifiedTensor::from_bf16_slice(
                        t.role,
                        t.layer_idx,
                        t.rows,
                        t.dim,
                        &t.bf16_data,
                    )
                })
                .collect()
        };
        let swa_window = map_to_mlx(&decoded.swa_window)?;
        let effective_elided = swa_elided || swa_window.is_empty();
        Ok(Self {
            chunk_id: decoded.chunk_id,
            token_start: decoded.token_start,
            token_count: decoded.token_count,
            long_kv: map_to_mlx(&decoded.long_kv)?,
            indexer_keys: map_to_mlx(&decoded.indexer_keys)?,
            swa_window,
            carry_states: map_to_mlx(&decoded.carry_states)?,
            swa_elided: effective_elided,
        })
    }

    /// Materializes a [`Dsv41HostChunk`] from this MLX unified-memory slot.
    pub fn to_host_chunk(&self, model_id: &str) -> KdnResult<Dsv41HostChunk> {
        let map_t = |v: &[MlxUnifiedTensor]| -> KdnResult<Vec<Dsv41LayerTensor>> {
            v.iter().map(MlxUnifiedTensor::to_host_tensor).collect()
        };
        Ok(Dsv41HostChunk {
            chunk_id: self.chunk_id,
            model_id: model_id.to_string(),
            token_start: self.token_start,
            token_count: self.token_count,
            long_kv: map_t(&self.long_kv)?,
            indexer_keys: map_t(&self.indexer_keys)?,
            swa_window: map_t(&self.swa_window)?,
            carry_states: map_t(&self.carry_states)?,
        })
    }

    pub fn raw_bf16_bytes(&self) -> usize {
        let sum_v = |v: &[MlxUnifiedTensor]| -> usize {
            v.iter().map(|t| t.rows * t.dim * 2).sum()
        };
        sum_v(&self.long_kv)
            + sum_v(&self.indexer_keys)
            + sum_v(&self.swa_window)
            + sum_v(&self.carry_states)
    }

    pub fn long_kv_layer(&self, layer_idx: u16) -> Option<&MlxUnifiedTensor> {
        self.long_kv.iter().find(|t| t.layer_idx == layer_idx)
    }

    pub fn indexer_layer(&self, layer_idx: u16) -> Option<&MlxUnifiedTensor> {
        self.indexer_keys.iter().find(|t| t.layer_idx == layer_idx)
    }

    pub fn swa_layer(&self, layer_idx: u16) -> Option<&MlxUnifiedTensor> {
        self.swa_window.iter().find(|t| t.layer_idx == layer_idx)
    }
}

/// Real Apple Silicon MLX implementation of [`lmkdn::UnifiedMemoryBackend`].
///
/// Stores decoded/staged KV chunks directly in evaluated contiguous `mlx_rs::Array` unified-memory
/// buffers (`Send` inside `Mutex` -> safe `Send + Sync`), exposes zero-copy `&[u16]` views via
/// [`Self::with_slot_view`], and records TP-rank-owned canonical 4-way stripes (`TP1`/`TP2`/`TP4`).
pub struct MlxUnifiedKvBackend {
    model_id: String,
    block_tokens: usize,
    tp_rank: usize,
    tp_world: usize,
    slots: Mutex<HashMap<usize, MlxUnifiedSlot>>,
    owned_stripes: RwLock<HashMap<ChunkId, Vec<(u32, Vec<u8>)>>>,
    swa_recompute_fn: RwLock<Option<TailSwaSynthesizer>>,
    received_swa_hints: Mutex<Vec<(usize, SwaRecomputeHint)>>,
}

impl MlxUnifiedKvBackend {
    pub fn new(
        model_id: impl Into<String>,
        block_tokens: usize,
        tp_rank: usize,
        tp_world: usize,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            block_tokens: block_tokens.max(1),
            tp_rank,
            tp_world: tp_world.max(1),
            slots: Mutex::new(HashMap::new()),
            owned_stripes: RwLock::new(HashMap::new()),
            swa_recompute_fn: RwLock::new(None),
            received_swa_hints: Mutex::new(Vec::new()),
        }
    }

    pub fn set_swa_synthesizer(&self, f: Option<TailSwaSynthesizer>) {
        *self.swa_recompute_fn.write().unwrap() = f;
    }

    /// Stages a real MLX unified-memory slot (e.g. extracted from a live [`Session`]) directly
    /// into `slot_id` without copying tensor payloads.
    pub fn stage_slot(&self, slot_id: usize, slot: MlxUnifiedSlot) -> KdnResult<()> {
        self.replace_slot(slot_id, slot).map(drop)
    }

    fn replace_slot(
        &self,
        slot_id: usize,
        slot: MlxUnifiedSlot,
    ) -> KdnResult<Option<MlxUnifiedSlot>> {
        if slot.token_count == 0 {
            return Err(KdnError::InvalidArgument(
                "MlxUnifiedSlot token_count must be > 0".into(),
            ));
        }
        Ok(self.slots.lock().unwrap().insert(slot_id, slot))
    }

    /// Cheap reference-counted clone of the MLX unified-memory `Array`s in `slot_id` (zero copy).
    pub fn clone_slot(&self, slot_id: usize) -> Option<MlxUnifiedSlot> {
        self.slots.lock().unwrap().get(&slot_id).cloned()
    }

    /// Returns a host copy of `slot_id` (primarily for cross-architecture parity checks).
    pub fn get_slot_host_chunk(&self, slot_id: usize) -> KdnResult<Option<Dsv41HostChunk>> {
        let g = self.slots.lock().unwrap();
        match g.get(&slot_id) {
            Some(s) => Ok(Some(s.to_host_chunk(&self.model_id)?)),
            None => Ok(None),
        }
    }

    /// Canonical payload stripes persisted for `(tp_rank, tp_world)` on chunk import.
    pub fn owned_stripes_of(&self, chunk_id: &ChunkId) -> Option<Vec<(u32, Vec<u8>)>> {
        self.owned_stripes.read().unwrap().get(chunk_id).cloned()
    }

    pub fn received_swa_hints(&self) -> Vec<(usize, SwaRecomputeHint)> {
        self.received_swa_hints.lock().unwrap().clone()
    }
}

impl UnifiedMemoryBackend for MlxUnifiedKvBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    fn tp_world(&self) -> usize {
        self.tp_world
    }

    fn with_slot_view<R>(
        &self,
        slot_id: usize,
        f: &mut dyn FnMut(&UnifiedSlotView<'_>) -> KdnResult<R>,
    ) -> KdnResult<R> {
        let g = self.slots.lock().unwrap();
        let slot = g
            .get(&slot_id)
            .ok_or_else(|| KdnError::NotFound(format!("mlx unified slot {slot_id}")))?;

        fn map_slices(v: &[MlxUnifiedTensor]) -> KdnResult<Vec<UnifiedTensorSlice<'_>>> {
            v.iter()
                .map(|t| {
                    Ok(UnifiedTensorSlice {
                        role: t.role,
                        layer_idx: t.layer_idx,
                        rows: t.rows,
                        dim: t.dim,
                        bf16_slice: t.as_bf16_slice()?,
                    })
                })
                .collect()
        }

        let view = UnifiedSlotView {
            token_start: slot.token_start,
            token_count: slot.token_count,
            long_kv: map_slices(&slot.long_kv)?,
            indexer_keys: map_slices(&slot.indexer_keys)?,
            swa_window: map_slices(&slot.swa_window)?,
            carry_states: map_slices(&slot.carry_states)?,
        };
        f(&view)
    }

    fn write_decoded_slot(
        &self,
        slot_id: usize,
        decoded: &Dsv41HostChunk,
        swa_hint: Option<&SwaRecomputeHint>,
    ) -> KdnResult<()> {
        decoded.validate()?;

        let map_to_mlx = |v: &[Dsv41LayerTensor]| -> KdnResult<Vec<MlxUnifiedTensor>> {
            v.iter()
                .map(|t| {
                    MlxUnifiedTensor::from_bf16_slice(
                        t.role,
                        t.layer_idx,
                        t.rows,
                        t.dim,
                        &t.bf16_data,
                    )
                })
                .collect()
        };

        let long_kv = map_to_mlx(&decoded.long_kv)?;
        let indexer_keys = map_to_mlx(&decoded.indexer_keys)?;
        let carry_states = map_to_mlx(&decoded.carry_states)?;
        let mut swa_window = map_to_mlx(&decoded.swa_window)?;
        let swa_elided = swa_window.is_empty();

        if swa_elided {
            if let Some(hint) = swa_hint {
                if hint.swa_tail_tokens > DSV41_SWA_WINDOW_TOKENS {
                    return Err(KdnError::InvalidArgument(format!(
                        "SwaRecomputeHint swa_tail_tokens {} > {DSV41_SWA_WINDOW_TOKENS}",
                        hint.swa_tail_tokens
                    )));
                }
                self.received_swa_hints
                    .lock()
                    .unwrap()
                    .push((slot_id, hint.clone()));
                if let Some(cb) = self.swa_recompute_fn.read().unwrap().clone() {
                    let recomputed = cb(hint)?;
                    if recomputed.len() > DSV41_SWA_LAYER_COUNT as usize {
                        return Err(KdnError::InvalidArgument(
                            "too many recomputed SWA layers".into(),
                        ));
                    }
                    for l in &recomputed {
                        if l.dim != DSV41_SWA_DIM {
                            return Err(KdnError::InvalidArgument(format!(
                                "invalid recomputed SWA dim {} != {DSV41_SWA_DIM}",
                                l.dim
                            )));
                        }
                    }
                    swa_window = map_to_mlx(&recomputed)?;
                }
            }
        }

        let slot = MlxUnifiedSlot {
            chunk_id: decoded.chunk_id,
            token_start: decoded.token_start,
            token_count: decoded.token_count,
            long_kv,
            indexer_keys,
            swa_window,
            carry_states,
            swa_elided,
        };
        self.slots.lock().unwrap().insert(slot_id, slot);
        Ok(())
    }

    fn record_owned_stripes(&self, chunk_id: ChunkId, frame: &KdnChunkFrame) -> KdnResult<()> {
        let indices = canonical_stripes_for_rank(frame.stripe_spec, self.tp_rank, self.tp_world)?;
        let mut owned = Vec::with_capacity(indices.len());
        for s_idx in indices {
            owned.push((s_idx, frame.payload_stripe(s_idx)?.to_vec()));
        }
        self.owned_stripes.write().unwrap().insert(chunk_id, owned);
        Ok(())
    }
}

// =============================================================================
// Policy Parsing & Canonical Wire Telemetry Helpers (100% parity with Ascend w3)
// =============================================================================

/// Parses policy strings accepted by `/v1/oasp/kv/export` (matching `w3` Ascend & `w1` OminiX-API).
pub fn parse_transfer_policy(s: Option<&str>) -> Result<TransferPolicy, String> {
    let Some(raw) = s.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(TransferPolicy::AsymmetricWan);
    };
    match raw.to_ascii_lowercase().as_str() {
        "full_lossless" | "full-lossless" | "full" | "lossless" => Ok(TransferPolicy::FullLossless),
        "elide_swa_tail_lossless"
        | "elide-swa-tail-lossless"
        | "elide_swa"
        | "elide-swa"
        | "lan" => Ok(TransferPolicy::ElideSwaTailLossless),
        "asymmetric_wan" | "asymmetric-wan" | "wan" => Ok(TransferPolicy::AsymmetricWan),
        other => Err(format!(
            "unknown KDN transfer policy '{other}' (expected 'full_lossless', 'elide_swa_tail_lossless', or 'asymmetric_wan')"
        )),
    }
}

/// Derives `Dsv41CodecOptions` from policy + optional Stage-2 bitplane override.
pub fn codec_options_for(
    policy: TransferPolicy,
    bitplane_override: Option<bool>,
) -> Dsv41CodecOptions {
    let mut opts = Dsv41CodecOptions::for_policy(policy);
    if let Some(bp) = bitplane_override {
        opts.long_kv_bitplane = bp;
        if policy != TransferPolicy::AsymmetricWan {
            opts.indexer_bitplane = bp;
        }
    }
    opts
}

/// Computes exact `(raw_bf16_bytes, stage1_wire_bytes, bitplane_saved_bytes)` for a `KdnChunkFrame`.
fn frame_compression_accounting(frame: &KdnChunkFrame) -> (usize, usize, usize) {
    let mut raw_bf16_bytes = 0usize;
    let mut stage1_wire_bytes = 0usize;
    let mut bitplane_saved_bytes = 0usize;
    for entry in &frame.tensors {
        let nelems: usize = entry.shape.iter().copied().product();
        raw_bf16_bytes += nelems * 2;
        match entry.wire_dtype {
            WireDType::NvFp4Gs16 => {
                stage1_wire_bytes += entry.payload_len;
            }
            WireDType::NvFp4Gs16Bitplane => {
                let s1 = (nelems / 16) * PACKED_NVFP4_GROUP_BYTES;
                stage1_wire_bytes += s1;
                bitplane_saved_bytes += s1.saturating_sub(entry.payload_len);
            }
            WireDType::MxFp4Gs32 => {
                stage1_wire_bytes += entry.payload_len;
            }
            WireDType::MxFp4Gs32Bitplane => {
                let s1 = (nelems / 32) * PACKED_MXFP4_GROUP_BYTES;
                stage1_wire_bytes += s1;
                bitplane_saved_bytes += s1.saturating_sub(entry.payload_len);
            }
            WireDType::Int2Asymmetric | WireDType::Bf16 | _ => {
                stage1_wire_bytes += entry.payload_len;
            }
        }
    }
    (raw_bf16_bytes, stage1_wire_bytes, bitplane_saved_bytes)
}

// =============================================================================
// High-Level MLX KDN Bridge & Canonical Request/Response Contracts
// =============================================================================

#[derive(Clone, Debug)]
struct KdnChunkMeta {
    chunk_id: ChunkId,
    prefix_tokens: usize,
    wire_bytes: u64,
    tier: String,
    pinned: bool,
    last_hit_unix_ms: u64,
}

#[derive(Clone, Debug)]
pub struct KdnContextRecord {
    pub ctx_id: String,
    pub chunk_ids: Vec<ChunkId>,
    pub prompt_tokens: Option<Vec<i32>>,
    pub prefix_tokens: usize,
    pub swa_elided: bool,
    pub swa_recompute_hint: Option<SwaRecomputeHint>,
    pub last_used_ms: u64,
}

#[derive(Default)]
struct KdnRegistryState {
    chunks: HashMap<ChunkId, KdnChunkMeta>,
    ctxs: HashMap<String, KdnContextRecord>,
}

/// Request payload for `POST /v1/oasp/kv/import` (100% parity with Ascend `w3` & `OminiX-API v2`).
#[derive(Clone, Debug)]
pub struct KdnImportRequest {
    pub ctx_id: String,
    pub prompt_tokens: Option<Vec<i32>>,
    pub chunks_base64: Vec<String>,
    pub source_tcp_addr: Option<String>,
    pub chunk_ids: Vec<ChunkId>,
    pub pin: bool,
}

/// Response payload for `POST /v1/oasp/kv/import`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KdnImportResponse {
    pub ok: bool,
    pub ctx_id: String,
    pub node_id: String,
    pub kdn_profile_id: String,
    pub hydrated_blocks: usize,
    pub hydrated_chunks: usize,
    pub deduplicated_chunks: usize,
    pub hydrated_tokens: usize,
    pub swa_elided: bool,
    pub swa_recompute_tokens: usize,
    pub swa_recompute_hint: Option<SwaRecomputeHint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_recompute_token_ids: Option<Vec<i32>>,
    pub wire_bytes_imported: usize,
    pub elapsed_ms: u64,
    pub chunk_ids: Vec<String>,
}

/// Request payload for `POST /v1/oasp/kv/export` (100% parity with Ascend `w3` & `OminiX-API v2`).
#[derive(Clone, Debug)]
pub struct KdnExportRequest {
    pub ctx_id: Option<String>,
    pub prompt_tokens: Option<Vec<i32>>,
    pub chunk_ids: Option<Vec<ChunkId>>,
    pub policy: TransferPolicy,
    pub bitplane: Option<bool>,
    pub target_tcp_addr: Option<String>,
    pub target_node_id: Option<String>,
    pub return_base64: bool,
}

/// Per-chunk metadata + optional inline base64 `LMKDN001` frame in `KdnExportResponse`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KdnExportChunkOut {
    pub chunk_id: String,
    pub token_start: usize,
    pub token_count: usize,
    pub raw_bf16_bytes: usize,
    pub stage1_wire_bytes: usize,
    pub wire_frame_bytes: usize,
    pub bitplane_saved_bytes: usize,
    pub swa_elided: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_base64: Option<String>,
}

/// Response payload for `POST /v1/oasp/kv/export`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KdnExportResponse {
    pub ok: bool,
    pub node_id: String,
    pub model_id: String,
    pub kdn_profile_id: String,
    pub policy: TransferPolicy,
    pub exported_chunks: usize,
    pub exported_tokens: usize,
    pub raw_bf16_bytes: usize,
    pub wire_frame_bytes: usize,
    pub compression_ratio: f64,
    pub bitplane_saved_bytes: usize,
    pub swa_elided: bool,
    pub swa_recompute_hint: Option<SwaRecomputeHint>,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tcp_push: Option<PipelinePushReport>,
    pub chunks: Vec<KdnExportChunkOut>,
}

/// Result of importing frames into [`MlxKdnBridge`], including the decoded MLX unified-memory
/// slots and base64 wire frames so `dsv41-serve` can install/broadcast the live `Session`.
pub struct ImportedKdnBatch {
    pub response: KdnImportResponse,
    pub ordered_slots: Vec<MlxUnifiedSlot>,
    pub ordered_frames_b64: Vec<String>,
    pub contiguous_from_zero: bool,
}

/// High-level coordinator pairing [`UnifiedSliceBridge<MlxUnifiedKvBackend>`] with canonical
/// `PrefixChainHasher` directory metadata, `ctx_id` registry, and TCP/HTTP import/export flows.
pub struct MlxKdnBridge {
    node_id: String,
    replica_id: String,
    model_id: String,
    profile_id: String,
    epoch: u64,
    backend: Arc<MlxUnifiedKvBackend>,
    bridge: Arc<UnifiedSliceBridge<MlxUnifiedKvBackend>>,
    export_lock: Mutex<()>,
    registry: RwLock<KdnRegistryState>,
    frame_store: RwLock<Option<Arc<dyn KvObjectStore>>>,
}

impl MlxKdnBridge {
    pub fn new(
        node_id: impl Into<String>,
        replica_id: impl Into<String>,
        model_id: impl Into<String>,
        epoch: u64,
        max_blocks: usize,
        tp_rank: usize,
        tp_world: usize,
    ) -> KdnResult<Self> {
        let node_id = node_id.into();
        let replica_id = replica_id.into();
        let model_id = model_id.into();
        let backend = Arc::new(MlxUnifiedKvBackend::new(
            &model_id,
            DSV41_DEFAULT_BLOCK_TOKENS,
            tp_rank,
            tp_world,
        ));
        let bridge = Arc::new(UnifiedSliceBridge::new(
            &node_id,
            max_blocks.max(16),
            Arc::clone(&backend),
        )?);
        Ok(Self {
            node_id,
            replica_id,
            model_id,
            profile_id: DSV41_PROFILE_ID.to_string(),
            epoch,
            backend,
            bridge,
            export_lock: Mutex::new(()),
            registry: RwLock::new(KdnRegistryState::default()),
            frame_store: RwLock::new(None),
        })
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    pub fn replica_id(&self) -> &str {
        &self.replica_id
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// Attach the shared `TcpKvServer` wire-frame store so `POST /v1/oasp/kv/import`
    /// can materialize live TP4 sessions directly from `LMKDN-TCP-V1` pushed chunks (zero HTTP base64).
    pub fn attach_frame_store(&self, store: Arc<dyn KvObjectStore>) {
        *self.frame_store.write().unwrap() = Some(store);
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn backend(&self) -> &Arc<MlxUnifiedKvBackend> {
        &self.backend
    }

    pub fn slice_bridge(&self) -> &Arc<UnifiedSliceBridge<MlxUnifiedKvBackend>> {
        &self.bridge
    }

    pub fn stats(&self) -> UnifiedBridgeStats {
        self.bridge.stats()
    }

    /// Canonical rolling [`PrefixChainHasher`] pinned to `(model_id, "dsv41-mla-c2-v1", 256)`.
    pub fn prefix_hasher(&self) -> PrefixChainHasher {
        PrefixChainHasher::new(&self.model_id, &self.profile_id, DSV41_DEFAULT_BLOCK_TOKENS)
            .expect("valid DSV41 block size")
    }

    /// Returns true if all `chunk_ids` are currently resident in MLX unified memory.
    pub fn has_all_chunks(&self, chunk_ids: &[ChunkId]) -> bool {
        !chunk_ids.is_empty() && chunk_ids.iter().all(|cid| self.bridge.slot_of(cid).is_some())
    }

    pub fn get_context(&self, ctx_id: &str) -> Option<KdnContextRecord> {
        self.registry.read().unwrap().ctxs.get(ctx_id).cloned()
    }

    /// Stages all complete canonical 256-token blocks of a live MLX [`Session`] directly into
    /// [`MlxUnifiedKvBackend`] and registers them in [`UnifiedSliceBridge`] + the KDN directory.
    pub fn stage_session(
        &self,
        session: &Session,
        cache_key_tokens: &[i32],
        ctx_id: Option<&str>,
        include_swa_on_last: bool,
    ) -> Result<Vec<ChunkId>, String> {
        let pos = session.position.max(0) as usize;
        let usable = pos.min(cache_key_tokens.len());
        // Reject before changing the cache. Otherwise a long export can evict
        // its own prefix and still publish a context naming every block.
        let required = usable / DSV41_DEFAULT_BLOCK_TOKENS;
        let capacity = self.bridge.stats().block_manager.total_blocks;
        if required > capacity {
            return Err(format!(
                "KDN prefix needs {required} blocks, capacity is {capacity} (DSV41_KDN_MAX_BLOCKS)"
            ));
        }
        let hasher = self.prefix_hasher();
        let cids = hasher.hash_all_full_blocks(&cache_key_tokens[..usable]);
        if cids.is_empty() {
            return Err(format!(
                "session has {usable} tokens (< canonical block size {DSV41_DEFAULT_BLOCK_TOKENS})"
            ));
        }

        let now_ms = now_unix_ms();
        let mut placed = HashMap::with_capacity(cids.len());
        let mut moves_left = cids.len();
        for (idx, &cid) in cids.iter().enumerate() {
            let token_start = idx * DSV41_DEFAULT_BLOCK_TOKENS;
            let token_count = DSV41_DEFAULT_BLOCK_TOKENS;
            let is_last = idx + 1 == cids.len();
            let mut unified_slot = session
                .extract_kdn_slot(cid, token_start, token_count, include_swa_on_last && is_last)
                .map_err(|e| format!("extract MLX session chunk {}: {e}", cid.short_hex()))?;
            let raw_bytes = unified_slot.raw_bf16_bytes() as u64;
            // A shared-prefix hit does not move its slot to the back of the
            // eviction queue. If a later miss displaces such a hit, reinsert
            // the evaluated arrays without re-reading or copying the KV.
            loop {
                let id = unified_slot.chunk_id;
                let slot_id = self.bridge.allocate_and_seal_slot(id)
                    .map_err(|e| format!("allocate MLX KDN slot {}: {e}", id.short_hex()))?;
                let replaced = self.backend.replace_slot(slot_id, unified_slot)
                    .map_err(|e| format!("stage MLX unified slot {}: {e}", id.short_hex()))?;
                let Some(previous) = placed.insert(slot_id, id) else { break };
                if previous == id {
                    break;
                }
                // Bound recovery if another writer changes the arena concurrently.
                moves_left = moves_left.checked_sub(1)
                    .ok_or_else(|| "KDN prefix evicted during staging".to_string())?;
                unified_slot = replaced.filter(|s| s.chunk_id == previous)
                    .ok_or_else(|| "KDN slot changed during staging".to_string())?;
            }

            self.registry.write().unwrap().chunks.insert(
                cid,
                KdnChunkMeta {
                    chunk_id: cid,
                    prefix_tokens: token_start + token_count,
                    wire_bytes: raw_bytes,
                    tier: "l1_unified".to_string(),
                    pinned: false,
                    last_hit_unix_ms: now_ms,
                },
            );
        }

        if !self.has_all_chunks(&cids) {
            return Err("KDN prefix no longer resident after staging".into());
        }
        if let Some(cid_str) = ctx_id {
            let prefix_tokens = cids.len() * DSV41_DEFAULT_BLOCK_TOKENS;
            self.registry.write().unwrap().ctxs.insert(
                cid_str.to_string(),
                KdnContextRecord {
                    ctx_id: cid_str.to_string(),
                    chunk_ids: cids.clone(),
                    prompt_tokens: Some(cache_key_tokens[..usable].to_vec()),
                    prefix_tokens,
                    swa_elided: !include_swa_on_last,
                    swa_recompute_hint: (!include_swa_on_last)
                        .then(|| SwaRecomputeHint::for_prefix(prefix_tokens, DSV41_SWA_WINDOW_TOKENS)),
                    last_used_ms: now_ms,
                },
            );
        }

        Ok(cids)
    }

    /// Stages a pre-built [`MlxUnifiedSlot`] directly (useful for standalone tests & warmers).
    pub fn stage_unified_slot(
        &self,
        slot: MlxUnifiedSlot,
        wire_bytes: u64,
        pinned: bool,
    ) -> KdnResult<usize> {
        let cid = slot.chunk_id;
        let token_start = slot.token_start;
        let token_count = slot.token_count;
        let slot_id = self.bridge.allocate_and_seal_slot(cid)?;
        self.backend.stage_slot(slot_id, slot)?;
        self.registry.write().unwrap().chunks.insert(
            cid,
            KdnChunkMeta {
                chunk_id: cid,
                prefix_tokens: token_start + token_count,
                wire_bytes,
                tier: "l1_unified".to_string(),
                pinned,
                last_hit_unix_ms: now_unix_ms(),
            },
        );
        Ok(slot_id)
    }

    /// Returns a canonical [`lmkdn::KvDirectorySnapshot`] of all resident canonical chunks.
    pub fn directory_snapshot(&self) -> KvDirectorySnapshot {
        let now_ms = now_unix_ms();
        let reg = self.registry.read().unwrap();
        let mut entries: Vec<KvDirectoryEntry> = reg
            .chunks
            .values()
            .filter(|m| self.bridge.slot_of(&m.chunk_id).is_some())
            .map(|m| KvDirectoryEntry {
                chunk_id: m.chunk_id,
                model_id: self.model_id.clone(),
                profile_id: self.profile_id.clone(),
                prefix_tokens: m.prefix_tokens,
                wire_bytes: m.wire_bytes,
                tier: m.tier.clone(),
                pinned: m.pinned,
                last_hit_unix_ms: m.last_hit_unix_ms,
            })
            .collect();
        entries.sort_by(|a, b| {
            b.prefix_tokens
                .cmp(&a.prefix_tokens)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        KvDirectorySnapshot {
            node_id: self.node_id.clone(),
            replica_id: self.replica_id.clone(),
            epoch: self.epoch,
            generated_unix_ms: now_ms,
            entries,
        }
    }

    /// Primary EdgeDecode Import Path:
    /// Hydrates incoming `LMKDN001` frames (inline base64 or pulled via [`TcpKvTransport`] from
    /// `source_tcp_addr` + `chunk_ids`) directly into MLX unified-memory `Array` slots via
    /// [`UnifiedSliceBridge::import_chunk`], records canonical stripes, updates the directory,
    /// and returns the exact [`SwaRecomputeHint`] + ordered MLX slots for live `Session` hydration.
    pub fn import_frames(&self, req: &KdnImportRequest) -> Result<ImportedKdnBatch, String> {
        let t0 = Instant::now();

        // 1) Collect raw `LMKDN001` frames from inline base64 and/or remote `TcpKvServer` pull.
        let mut frames: Vec<(KdnChunkFrame, usize, String)> = Vec::new();
        for (idx, b64) in req.chunks_base64.iter().enumerate() {
            let raw = decode_base64(b64)
                .map_err(|e| format!("decode base64 chunk[{idx}]: {e}"))?;
            let wire_len = raw.len();
            let frame = KdnChunkFrame::from_bytes(&raw)
                .map_err(|e| format!("parse LMKDN001 chunk[{idx}]: {e}"))?;
            frames.push((frame, wire_len, b64.clone()));
        }

        if let Some(ref src_addr_str) = req.source_tcp_addr {
            let addr: SocketAddr = src_addr_str
                .parse()
                .map_err(|e| format!("invalid source_tcp_addr '{src_addr_str}': {e}"))?;
            let xport = TcpKvTransport::with_defaults();
            xport.register_peer(src_addr_str, addr);
            for &cid in &req.chunk_ids {
                let Some(frame) = xport
                    .pull_chunk(src_addr_str, &cid)
                    .map_err(|e| format!("pull chunk {} from {src_addr_str}: {e}", cid.short_hex()))?
                else {
                    return Err(format!(
                        "source_tcp_addr {src_addr_str} does not have chunk {}",
                        cid.to_hex()
                    ));
                };
                let raw = frame
                    .to_bytes()
                    .map_err(|e| format!("serialize pulled frame {}: {e}", cid.short_hex()))?;
                let wire_len = raw.len();
                let b64 = encode_base64(&raw);
                frames.push((frame, wire_len, b64));
            }
        }

        // Local wire-frame store resolution (chunks already pushed over binary `LMKDN-TCP-V1` with probe_missing dedup)
        if frames.is_empty() && req.source_tcp_addr.is_none() && !req.chunk_ids.is_empty() {
            let store_opt = self.frame_store.read().unwrap().clone();
            let Some(store) = store_opt else {
                return Err("chunk_ids provided without source_tcp_addr and no local LMKDN-TCP frame_store attached".into());
            };
            for &cid in &req.chunk_ids {
                let frame = store
                    .get(&cid)
                    .map_err(|e| format!("frame_store get {}: {e}", cid.short_hex()))?
                    .ok_or_else(|| format!("chunk {} not found in local LMKDN-TCP frame_store", cid.to_hex()))?;
                let raw = frame
                    .to_bytes()
                    .map_err(|e| format!("serialize stored frame {}: {e}", cid.short_hex()))?;
                let wire_len = raw.len();
                let b64 = encode_base64(&raw);
                frames.push((frame, wire_len, b64));
            }
        }

        // Also mirror HTTP-imported frames into local frame_store so subsequent TCP `probe_missing` deduplicates them
        if !req.chunks_base64.is_empty() {
            if let Some(store) = self.frame_store.read().unwrap().clone() {
                for (frame, _, _) in &frames {
                    let _ = store.put(frame);
                }
            }
        }

        if frames.is_empty() {
            return Err(
                "Provide 'chunks_base64' / 'chunks', 'chunk_ids' (pre-pushed via LMKDN-TCP), or ('source_tcp_addr' + 'chunk_ids')".into(),
            );
        }

        // Order chunks ascending by `token_start` for deterministic prefix assembly & SWA hint calc.
        frames.sort_by_key(|(f, _, _)| f.token_start);

        let total_prefix_tokens = frames
            .iter()
            .map(|(f, _, _)| f.token_start.saturating_add(f.token_count))
            .max()
            .unwrap_or(0);
        let swa_elided = frames.last().is_some_and(|(f, _, _)| f.swa_elided);
        let swa_recompute_hint = if swa_elided && total_prefix_tokens > 0 {
            Some(SwaRecomputeHint::for_prefix(
                total_prefix_tokens,
                DSV41_SWA_WINDOW_TOKENS,
            ))
        } else {
            None
        };

        let now_ms = now_unix_ms();
        let mut hydrated_chunks = 0usize;
        let mut deduplicated_chunks = 0usize;
        let mut wire_bytes_imported = 0usize;
        let mut ordered_slots: Vec<MlxUnifiedSlot> = Vec::with_capacity(frames.len());
        let mut ordered_frames_b64: Vec<String> = Vec::with_capacity(frames.len());
        let mut chunk_ids_hex: Vec<String> = Vec::with_capacity(frames.len());
        let mut chunk_ids_raw: Vec<ChunkId> = Vec::with_capacity(frames.len());

        for (frame, wire_len, b64) in &frames {
            if frame.profile_id != self.profile_id {
                return Err(format!(
                    "chunk {} profile_id '{}' != expected '{}'",
                    frame.chunk_id.short_hex(),
                    frame.profile_id,
                    self.profile_id
                ));
            }
            let already_resident = self.bridge.slot_of(&frame.chunk_id).is_some();
            if already_resident {
                deduplicated_chunks += 1;
                if let Some(meta) = self.registry.write().unwrap().chunks.get_mut(&frame.chunk_id) {
                    meta.last_hit_unix_ms = now_ms;
                    if req.pin {
                        meta.pinned = true;
                    }
                }
            } else {
                let hint_for_frame = if frame.swa_elided {
                    swa_recompute_hint.as_ref()
                } else {
                    None
                };
                self.bridge
                    .import_chunk(frame, hint_for_frame)
                    .map_err(|e| format!("import chunk {} into MLX unified memory: {e}", frame.chunk_id.short_hex()))?;
                hydrated_chunks += 1;
                wire_bytes_imported += *wire_len;

                self.registry.write().unwrap().chunks.insert(
                    frame.chunk_id,
                    KdnChunkMeta {
                        chunk_id: frame.chunk_id,
                        prefix_tokens: frame.token_start.saturating_add(frame.token_count),
                        wire_bytes: *wire_len as u64,
                        tier: "l1_unified".to_string(),
                        pinned: req.pin,
                        last_hit_unix_ms: now_ms,
                    },
                );
            }

            let slot_id = self
                .bridge
                .slot_of(&frame.chunk_id)
                .ok_or_else(|| format!("missing slot after import for {}", frame.chunk_id.short_hex()))?;
            let slot = self
                .backend
                .clone_slot(slot_id)
                .ok_or_else(|| format!("missing MLX unified slot {slot_id}"))?;
            ordered_slots.push(slot);
            ordered_frames_b64.push(b64.clone());
            chunk_ids_hex.push(frame.chunk_id.to_hex());
            chunk_ids_raw.push(frame.chunk_id);
        }

        let mut contiguous_from_zero = !ordered_slots.is_empty();
        let mut cursor = 0usize;
        for s in &ordered_slots {
            if s.token_start != cursor {
                contiguous_from_zero = false;
                break;
            }
            cursor += s.token_count;
        }

        let swa_recompute_tokens = swa_recompute_hint
            .as_ref()
            .map(|h| h.swa_tail_tokens)
            .unwrap_or(0);
        let swa_recompute_token_ids = match (&req.prompt_tokens, &swa_recompute_hint) {
            (Some(toks), Some(hint)) => {
                extract_swa_recompute_tokens(toks, hint).ok().map(|s| s.to_vec())
            }
            _ => None,
        };

        self.registry.write().unwrap().ctxs.insert(
            req.ctx_id.clone(),
            KdnContextRecord {
                ctx_id: req.ctx_id.clone(),
                chunk_ids: chunk_ids_raw,
                prompt_tokens: req.prompt_tokens.clone(),
                prefix_tokens: total_prefix_tokens,
                swa_elided,
                swa_recompute_hint: swa_recompute_hint.clone(),
                last_used_ms: now_ms,
            },
        );

        let response = KdnImportResponse {
            ok: true,
            ctx_id: req.ctx_id.clone(),
            node_id: self.node_id.clone(),
            kdn_profile_id: self.profile_id.clone(),
            hydrated_blocks: hydrated_chunks,
            hydrated_chunks,
            deduplicated_chunks,
            hydrated_tokens: total_prefix_tokens,
            swa_elided,
            swa_recompute_tokens,
            swa_recompute_hint,
            swa_recompute_token_ids,
            wire_bytes_imported,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            chunk_ids: chunk_ids_hex,
        };

        Ok(ImportedKdnBatch {
            response,
            ordered_slots,
            ordered_frames_b64,
            contiguous_from_zero,
        })
    }

    /// Resolves the target `ChunkId` list for an export request from `chunk_ids`, `ctx_id`, or `prompt_tokens`.
    pub fn resolve_export_chunk_ids(&self, req: &KdnExportRequest) -> Result<Vec<ChunkId>, String> {
        if let Some(ref cids) = req.chunk_ids {
            if !cids.is_empty() {
                return Ok(cids.clone());
            }
        }
        if let Some(ref cid_str) = req.ctx_id {
            if let Some(ctx) = self.get_context(cid_str) {
                if !ctx.chunk_ids.is_empty() {
                    return Ok(ctx.chunk_ids);
                }
            }
        }
        if let Some(ref toks) = req.prompt_tokens {
            let cids = self.prefix_hasher().hash_all_full_blocks(toks);
            if !cids.is_empty() {
                return Ok(cids);
            }
            return Err(format!(
                "prompt_tokens len {} < canonical block size {DSV41_DEFAULT_BLOCK_TOKENS}",
                toks.len()
            ));
        }
        Err("Provide 'ctx_id', 'prompt_tokens', or 'chunk_ids'".into())
    }

    /// Origin / Peer Export Path:
    /// Encodes resident MLX unified-memory canonical blocks via [`UnifiedSliceBridge::export_chunk`]
    /// into `LMKDN001` frames, returning inline base64 and/or streaming via [`TcpKvTransport`] to
    /// `target_tcp_addr`.
    pub fn export_chunks(&self, req: &KdnExportRequest) -> Result<KdnExportResponse, String> {
        let t0 = Instant::now();
        let target_cids = self.resolve_export_chunk_ids(req)?;
        let opts = codec_options_for(req.policy, req.bitplane);
        let swa_elided = matches!(
            opts.policy,
            TransferPolicy::ElideSwaTailLossless | TransferPolicy::AsymmetricWan
        );

        let mut frames: Vec<KdnChunkFrame> = Vec::with_capacity(target_cids.len());
        let mut chunks_out: Vec<KdnExportChunkOut> = Vec::with_capacity(target_cids.len());
        let mut total_raw_bf16 = 0usize;
        let mut total_wire_frame = 0usize;
        let mut total_bitplane_saved = 0usize;

        {
            let _guard = self.export_lock.lock().unwrap();
            self.bridge.set_codec_override(Some(opts));
            let res: Result<(), String> = (|| {
                for &cid in &target_cids {
                    let frame = self
                        .bridge
                        .export_chunk(cid, opts.policy)
                        .map_err(|e| format!("export chunk {}: {e}", cid.short_hex()))?;
                    let wire_bytes = frame
                        .to_bytes()
                        .map_err(|e| format!("serialize frame {}: {e}", cid.short_hex()))?;
                    let wire_frame_bytes = wire_bytes.len();
                    let (raw_bf16_bytes, stage1_wire_bytes, bitplane_saved_bytes) =
                        frame_compression_accounting(&frame);

                    total_raw_bf16 += raw_bf16_bytes;
                    total_wire_frame += wire_frame_bytes;
                    total_bitplane_saved += bitplane_saved_bytes;

                    let frame_base64 = req.return_base64.then(|| encode_base64(&wire_bytes));
                    chunks_out.push(KdnExportChunkOut {
                        chunk_id: cid.to_hex(),
                        token_start: frame.token_start,
                        token_count: frame.token_count,
                        raw_bf16_bytes,
                        stage1_wire_bytes,
                        wire_frame_bytes,
                        bitplane_saved_bytes,
                        swa_elided: frame.swa_elided,
                        frame_base64,
                    });
                    frames.push(frame);
                }
                Ok(())
            })();
            self.bridge.set_codec_override(None);
            res?;
        }

        let exported_tokens = frames
            .iter()
            .map(|f| f.token_start.saturating_add(f.token_count))
            .max()
            .unwrap_or(frames.len() * DSV41_DEFAULT_BLOCK_TOKENS);
        let swa_recompute_hint = if swa_elided && exported_tokens > 0 {
            Some(SwaRecomputeHint::for_prefix(
                exported_tokens,
                DSV41_SWA_WINDOW_TOKENS,
            ))
        } else {
            None
        };

        let tcp_push = if let Some(ref target_addr_str) = req.target_tcp_addr {
            let addr: SocketAddr = target_addr_str
                .parse()
                .map_err(|e| format!("invalid target_tcp_addr '{target_addr_str}': {e}"))?;
            let peer_id = req
                .target_node_id
                .clone()
                .unwrap_or_else(|| target_addr_str.clone());
            let xport = TcpKvTransport::with_defaults();
            xport.register_peer(&peer_id, addr);
            let cids: Vec<ChunkId> = frames.iter().map(|f| f.chunk_id).collect();
            let report = xport
                .push_chunked_prefill(&peer_id, &cids, true, swa_recompute_hint.clone(), |idx, _| {
                    Ok(frames[idx].clone())
                })
                .map_err(|e| format!("TcpKvTransport push to {target_addr_str} failed: {e}"))?;
            Some(report)
        } else {
            None
        };

        let compression_ratio = if total_wire_frame > 0 {
            total_raw_bf16 as f64 / total_wire_frame as f64
        } else {
            1.0
        };

        Ok(KdnExportResponse {
            ok: true,
            node_id: self.node_id.clone(),
            model_id: self.model_id.clone(),
            kdn_profile_id: self.profile_id.clone(),
            policy: opts.policy,
            exported_chunks: chunks_out.len(),
            exported_tokens,
            raw_bf16_bytes: total_raw_bf16,
            wire_frame_bytes: total_wire_frame,
            compression_ratio,
            bitplane_saved_bytes: total_bitplane_saved,
            swa_elided,
            swa_recompute_hint,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            tcp_push,
            chunks: chunks_out,
        })
    }
}

impl KvDeviceBridge for MlxKdnBridge {
    fn node_id(&self) -> &str {
        &self.node_id
    }

    fn export_chunk(&self, chunk_id: ChunkId, policy: TransferPolicy) -> KdnResult<KdnChunkFrame> {
        self.bridge.export_chunk(chunk_id, policy)
    }

    fn import_chunk(
        &self,
        frame: &KdnChunkFrame,
        swa_hint: Option<&SwaRecomputeHint>,
    ) -> KdnResult<()> {
        let wire_bytes = frame.to_bytes()?.len() as u64;
        self.bridge.import_chunk(frame, swa_hint)?;
        self.registry.write().unwrap().chunks.insert(
            frame.chunk_id,
            KdnChunkMeta {
                chunk_id: frame.chunk_id,
                prefix_tokens: frame.token_start.saturating_add(frame.token_count),
                wire_bytes,
                tier: "l1_unified".to_string(),
                pinned: false,
                last_hit_unix_ms: now_unix_ms(),
            },
        );
        Ok(())
    }
}

// =============================================================================
// Shared Canonical HTTP Payload Builders & Request Parsers (used by dsv41-serve & tests)
// =============================================================================

/// Builds the canonical `GET /health` payload advertising `"kdn_profile_id": "dsv41-mla-c2-v1"`.
pub fn build_health_payload(
    model_name: &str,
    node_id: &str,
    vision_enabled: bool,
    max_model_len: Option<u64>,
    max_output_tokens: Option<u64>,
    kdn_tcp_addr: Option<&str>,
) -> Value {
    let input_modalities = if vision_enabled {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut v = json!({
        "status": "ok",
        "engine": "ominix-mlx-rust",
        "oasp_native": true,
        "node_id": node_id,
        "model": model_name,
        "vision": vision_enabled,
        "input_modalities": input_modalities,
        "output_modalities": ["text"],
        "kdn_profile_id": DSV41_PROFILE_ID,
    });
    if let Some(obj) = v.as_object_mut() {
        if let Some(ctx) = max_model_len {
            obj.insert("context_window".into(), json!(ctx));
            obj.insert("max_model_len".into(), json!(ctx));
        }
        if let Some(out) = max_output_tokens.or(max_model_len) {
            obj.insert("max_output_tokens".into(), json!(out));
        }
        if let Some(addr) = kdn_tcp_addr {
            obj.insert("kdn_tcp_addr".into(), json!(addr));
        }
    }
    v
}

/// Builds the canonical `GET /v1/oasp/kv/directory` payload: directly deserializable as
/// [`lmkdn::KvDirectorySnapshot`] while also exposing top-level `kdn_profile_id`, `count`,
/// and optional peer telemetry `stats`.
pub fn build_kdn_directory_payload(
    snap: &KvDirectorySnapshot,
    kdn_profile_id: &str,
    extra_stats: Option<Value>,
) -> Value {
    let mut v = serde_json::to_value(snap).unwrap_or_else(|_| json!({}));
    if let Some(obj) = v.as_object_mut() {
        obj.insert("kdn_profile_id".to_string(), json!(kdn_profile_id));
        obj.insert("count".to_string(), json!(snap.entries.len()));
        if let Some(stats) = extra_stats {
            obj.insert("stats".to_string(), stats);
        }
    }
    v
}

/// Parses JSON request body for `POST /v1/oasp/kv/import` (matching Ascend `w3` & `OminiX-API v2`).
pub fn parse_kdn_import_body(body: &Value) -> Result<KdnImportRequest, String> {
    let ctx_id = body
        .get("ctx_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            let seq = NEXT_KDN_CTX_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("kdn_{}_{}", now_unix_ms(), seq)
        });

    let prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect::<Vec<i32>>()
        })
        .filter(|v| !v.is_empty());

    let mut chunks_base64: Vec<String> = Vec::new();
    if let Some(arr) = body.get("chunks_base64").and_then(Value::as_array) {
        for item in arr {
            let Some(s) = item.as_str() else {
                return Err("chunks_base64 elements must be base64 strings".into());
            };
            chunks_base64.push(s.to_string());
        }
    }
    if let Some(arr) = body.get("chunks").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                chunks_base64.push(s.to_string());
            } else if let Some(s) = item.get("frame_base64").and_then(Value::as_str) {
                chunks_base64.push(s.to_string());
            } else {
                return Err("chunks elements must be base64 strings or { frame_base64 }".into());
            }
        }
    }

    let source_tcp_addr = body
        .get("source_tcp_addr")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let mut chunk_ids: Vec<ChunkId> = Vec::new();
    if let Some(arr) = body.get("chunk_ids").and_then(Value::as_array) {
        for item in arr {
            let Some(hex) = item.as_str() else {
                return Err("chunk_ids elements must be 64-char hex strings".into());
            };
            let cid = ChunkId::from_hex(hex)
                .map_err(|e| format!("invalid chunk_id '{hex}': {e}"))?;
            chunk_ids.push(cid);
        }
    }

    if chunks_base64.is_empty() && chunk_ids.is_empty() {
        return Err(
            "Provide 'chunks_base64' / 'chunks' or 'chunk_ids' (with optional 'source_tcp_addr')".into(),
        );
    }

    let pin = body
        .get("pin")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| body.get("pin_ttl_ms").and_then(Value::as_u64).is_some());

    Ok(KdnImportRequest {
        ctx_id,
        prompt_tokens,
        chunks_base64,
        source_tcp_addr,
        chunk_ids,
        pin,
    })
}

/// Parses JSON request body for `POST /v1/oasp/kv/export` (matching Ascend `w3` & `OminiX-API v2`).
pub fn parse_kdn_export_body(body: &Value) -> Result<KdnExportRequest, String> {
    let ctx_id = body
        .get("ctx_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let prompt_tokens: Option<Vec<i32>> = body
        .get("prompt_tokens")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect::<Vec<i32>>()
        })
        .filter(|v| !v.is_empty());

    let chunk_ids: Option<Vec<ChunkId>> = match body.get("chunk_ids").and_then(Value::as_array) {
        Some(arr) if !arr.is_empty() => {
            let mut parsed = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(hex) = item.as_str() else {
                    return Err("chunk_ids elements must be 64-char hex strings".into());
                };
                let cid = ChunkId::from_hex(hex)
                    .map_err(|e| format!("invalid chunk_id '{hex}': {e}"))?;
                parsed.push(cid);
            }
            Some(parsed)
        }
        _ => None,
    };

    if ctx_id.is_none() && prompt_tokens.is_none() && chunk_ids.is_none() {
        return Err("Provide 'ctx_id', 'prompt_tokens', or 'chunk_ids'".into());
    }

    let policy = parse_transfer_policy(body.get("policy").and_then(Value::as_str))?;
    let bitplane = body.get("bitplane").and_then(Value::as_bool);
    let target_tcp_addr = body
        .get("target_tcp_addr")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let target_node_id = body
        .get("target_node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let return_base64 = body
        .get("return_base64")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| target_tcp_addr.is_none());

    Ok(KdnExportRequest {
        ctx_id,
        prompt_tokens,
        chunk_ids,
        policy,
        bitplane,
        target_tcp_addr,
        target_node_id,
        return_base64,
    })
}

/// Dispatches a canonical KDN HTTP route (`/health`, `/v1/oasp/kv/directory`,
/// `/v1/oasp/kv/import`, `/v1/oasp/kv/export`) directly against [`MlxKdnBridge`].
/// Returns `(http_status_code, json_body)`.
pub fn dispatch_kdn_route(
    bridge: &MlxKdnBridge,
    method: &str,
    path: &str,
    body: &[u8],
    extra_directory_stats: Option<Value>,
) -> (u16, Value) {
    match (method, path) {
        ("GET", "/health") => (
            200,
            build_health_payload(bridge.model_id(), bridge.node_id(), false, None, None, None),
        ),
        ("GET", "/v1/oasp/kv/directory") => {
            let snap = bridge.directory_snapshot();
            (
                200,
                build_kdn_directory_payload(&snap, bridge.profile_id(), extra_directory_stats),
            )
        }
        ("POST", "/v1/oasp/kv/import") => {
            let parsed_body: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => {
                    return (
                        400,
                        json!({"ok": false, "error": {"message": format!("invalid JSON body: {e}")}}),
                    )
                }
            };
            let req = match parse_kdn_import_body(&parsed_body) {
                Ok(r) => r,
                Err(e) => return (400, json!({"ok": false, "error": {"message": e}})),
            };
            match bridge.import_frames(&req) {
                Ok(batch) => (
                    200,
                    serde_json::to_value(&batch.response).unwrap_or_else(|_| json!({"ok": true})),
                ),
                Err(e) => (400, json!({"ok": false, "error": {"message": e}})),
            }
        }
        ("POST", "/v1/oasp/kv/export") => {
            let parsed_body: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => {
                    return (
                        400,
                        json!({"ok": false, "error": {"message": format!("invalid JSON body: {e}")}}),
                    )
                }
            };
            let req = match parse_kdn_export_body(&parsed_body) {
                Ok(r) => r,
                Err(e) => return (400, json!({"ok": false, "error": {"message": e}})),
            };
            match bridge.export_chunks(&req) {
                Ok(resp) => (
                    200,
                    serde_json::to_value(&resp).unwrap_or_else(|_| json!({"ok": true})),
                ),
                Err(e) => (400, json!({"ok": false, "error": {"message": e}})),
            }
        }
        _ => (404, json!({"ok": false, "error": {"message": "no such route"}})),
    }
}

/// Lightweight HTTP/1.1 server exposing the exact `dsv41-serve` KDN routes over a real TCP socket
/// (ephemeral port safe — used for integration testing and standalone KDN sidecar verification).
pub struct KdnHttpTestServer {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl KdnHttpTestServer {
    pub fn spawn(bind_addr: SocketAddr, bridge: Arc<MlxKdnBridge>) -> std::io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let local_addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_acc = Arc::clone(&stop);

        let accept_thread = thread::Builder::new()
            .name("mlx-kdn-http".into())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if stop_acc.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(mut stream) = incoming else { continue };
                    if stop_acc.load(Ordering::Acquire) {
                        break;
                    }
                    let br = Arc::clone(&bridge);
                    let _ = thread::spawn(move || {
                        let _ = handle_raw_kdn_http(&mut stream, &br);
                    });
                }
            })?;

        Ok(Self {
            local_addr,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
}

impl Drop for KdnHttpTestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let wake = if self.local_addr.ip().is_unspecified() {
            SocketAddr::from(([127, 0, 0, 1], self.local_addr.port()))
        } else {
            self.local_addr
        };
        let _ = TcpStream::connect_timeout(&wake, Duration::from_millis(200));
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
    }
}

fn handle_raw_kdn_http(stream: &mut TcpStream, bridge: &MlxKdnBridge) -> std::io::Result<()> {
    stream.set_nodelay(true).ok();
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("");

    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, json_body) = dispatch_kdn_route(bridge, method, path, &body, None);
    let payload = json_body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(resp.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmkdn::codec::{f32_to_bf16, quantize_mxfp4_gs32_bf16, quantize_nvfp4_gs16_bf16};
    use lmkdn::dsv41::{
        dsv41_long_layer_rows, DSV41_INDEXER_DIM, DSV41_LONG_KV_DIM, DSV41_LONG_SOURCE_LAYERS,
    };

    fn make_exact_grid_host_chunk(
        chunk_id: ChunkId,
        model_id: &str,
        token_start: usize,
        token_count: usize,
        seed: usize,
    ) -> Dsv41HostChunk {
        let mut long_kv = Vec::new();
        let mut indexer_keys = Vec::new();
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            let rows = dsv41_long_layer_rows(layer, token_count).unwrap();
            let raw_l: Vec<u16> = (0..rows * DSV41_LONG_KV_DIM)
                .map(|i| {
                    let v = (((i * 31 + seed * 17 + layer as usize * 13) % 199) as f32 - 99.0) * 0.025;
                    f32_to_bf16(v)
                })
                .collect();
            let grid_l = quantize_nvfp4_gs16_bf16(&raw_l).unwrap();
            long_kv.push(
                Dsv41LayerTensor::new(KvTensorRole::LongKv, layer, rows, DSV41_LONG_KV_DIM, grid_l)
                    .unwrap(),
            );

            let raw_i: Vec<u16> = (0..rows * DSV41_INDEXER_DIM)
                .map(|i| {
                    let v = (((i * 19 + seed * 23 + layer as usize * 7) % 131) as f32 - 65.0) * 0.03;
                    f32_to_bf16(v)
                })
                .collect();
            let grid_i = quantize_mxfp4_gs32_bf16(&raw_i).unwrap();
            indexer_keys.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::IndexerKey,
                    layer,
                    rows,
                    DSV41_INDEXER_DIM,
                    grid_i,
                )
                .unwrap(),
            );
        }
        Dsv41HostChunk {
            chunk_id,
            model_id: model_id.to_string(),
            token_start,
            token_count,
            long_kv,
            indexer_keys,
            swa_window: Vec::new(),
            carry_states: Vec::new(),
        }
    }

    #[test]
    fn mlx_unified_slot_and_session_roundtrip_is_zero_bit_exact() {
        let model_id = "DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp";
        let hasher = PrefixChainHasher::new(model_id, DSV41_PROFILE_ID, 256).unwrap();
        let tokens: Vec<i32> = (0..512).map(|i| 1000 + i).collect();
        let cids = hasher.hash_all_full_blocks(&tokens);
        assert_eq!(cids.len(), 2);

        let bridge = MlxKdnBridge::new("mlx-ms001", "pair-a", model_id, 42, 16, 0, 4).unwrap();
        let mut orig_chunks = Vec::new();
        let mut slots = Vec::new();
        for (idx, &cid) in cids.iter().enumerate() {
            let hc = make_exact_grid_host_chunk(cid, model_id, idx * 256, 256, idx + 1);
            let opts = Dsv41CodecOptions::lossless_bitplane(true);
            let (frame, _) = lmkdn::dsv41::encode_dsv41_chunk_with_report(&hc, opts).unwrap();
            let hint = SwaRecomputeHint::for_prefix(512, DSV41_SWA_WINDOW_TOKENS);
            bridge.slice_bridge().import_chunk(&frame, Some(&hint)).unwrap();
            let sid = bridge.slice_bridge().slot_of(&cid).unwrap();
            slots.push(bridge.backend().clone_slot(sid).unwrap());
            orig_chunks.push(hc);
        }

        // Assemble a real MLX Session from imported unified-memory slots and re-extract chunks!
        let session = Session::from_kdn_slots(&slots, 40, 2, [-1, -1, -1]).unwrap();
        assert_eq!(session.position, 512);

        let bridge2 = MlxKdnBridge::new("mlx-ms003", "pair-b", model_id, 99, 16, 1, 2).unwrap();
        let staged = bridge2.stage_session(&session, &tokens, Some("ctx_mlx_1"), false).unwrap();
        assert_eq!(staged, cids);

        for (idx, &cid) in cids.iter().enumerate() {
            let sid = bridge2.slice_bridge().slot_of(&cid).unwrap();
            let got = bridge2.backend().get_slot_host_chunk(sid).unwrap().unwrap();
            assert_eq!(got.long_kv, orig_chunks[idx].long_kv, "LongKv block {idx} must be 0-bit exact");
            assert_eq!(
                got.indexer_keys, orig_chunks[idx].indexer_keys,
                "IndexerKey block {idx} must be 0-bit exact"
            );
        }
    }

    #[test]
    fn fp4_staged_slots_retain_only_their_rows() {
        // The MLX counters and the cached FP4 switch are process-wide. Run this
        // test alone so it also works in a parallel test suite with FP4 off.
        const CHILD: &str = "DSV41_TEST_STAGED_SLOT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env("OMINIX_ACTIVE_FP4_KV", "1")
                .env("OMINIX_ACTIVE_HOT_TAIL_ROWS", "512")
                .env("OMINIX_ACTIVE_BLOCK_ROWS", "64")
                .env_remove("DSV41_ACTIVE_NVME_KV_DIR")
                .env_remove("OMINIX_ACTIVE_NVME_KV_DIR")
                .env_remove("GLM53_ACTIVE_NVME_KV_DIR")
                .env_remove("GLM54_ACTIVE_NVME_KV_DIR")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }

        let active = || {
            let mut bytes = 0;
            unsafe {
                assert_eq!(mlx_sys::mlx_synchronize(mlx_rs::Stream::gpu().as_ptr()), 0);
                assert_eq!(mlx_sys::mlx_get_active_memory(&mut bytes), 0);
            }
            bytes
        };
        let model = "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp";
        let bridge = MlxKdnBridge::new("local", "test", model, 1, 32, 0, 4).unwrap();
        let tokens: Vec<i32> = (0..4096).map(|n| n + 1000).collect();
        let ids = bridge.prefix_hasher().hash_all_full_blocks(&tokens);
        let chunks: Vec<_> = ids.iter().enumerate().map(|(i, &cid)| {
            make_exact_grid_host_chunk(cid, model, i * 256, 256, i + 1)
        }).collect();
        let slots: Vec<_> = chunks.iter()
            .map(|chunk| MlxUnifiedSlot::from_host_chunk(chunk, true).unwrap()).collect();
        let session = Session::from_kdn_slots(&slots, 40, 2, [-1, -1, -1]).unwrap();
        mlx_rs::transforms::eval(session.pending()).unwrap();
        drop(slots);
        let before = active();
        for _ in 0..2 {
            assert_eq!(bridge.stage_session(&session, &tokens, None, false).unwrap(), ids);
        }
        let added = active().saturating_sub(before);
        drop(session);

        let mut payload = 0;
        for chunk in chunks {
            let sid = bridge.slice_bridge().slot_of(&chunk.chunk_id).unwrap();
            let slot = bridge.backend().clone_slot(sid).unwrap();
            payload += slot.raw_bf16_bytes();
            assert!(slot.to_host_chunk(model).unwrap() == chunk);
        }
        // Include the uncompressed tail, packed prefix, and paired index keys.
        // A slice of a full materialization retains ~160 MiB for a 12.5 MiB payload.
        assert_eq!(payload, 16 * 819_200);
        assert!(
            added <= payload + (1 << 20),
            "added {added} bytes for {payload} payload bytes"
        );
    }

    #[test]
    fn full_bridge_keeps_shared_prefix_and_rejects_oversize_without_eviction() {
        const BLOCK: usize = DSV41_DEFAULT_BLOCK_TOKENS;
        let model = "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp";
        let bridge = MlxKdnBridge::new("local", "test", model, 1, 16, 0, 4).unwrap();
        let mut tokens: Vec<i32> = (0..(17 * BLOCK) as i32).collect();
        let ids = bridge.prefix_hasher().hash_all_full_blocks(&tokens);
        let chunks: Vec<_> = ids.iter().enumerate().map(|(i, &cid)| {
            make_exact_grid_host_chunk(cid, model, i * BLOCK, BLOCK, i + 1)
        }).collect();
        let slots: Vec<_> = chunks.iter()
            .map(|chunk| MlxUnifiedSlot::from_host_chunk(chunk, true).unwrap()).collect();
        let session = Session::from_kdn_slots(&slots, 40, 2, [-1, -1, -1]).unwrap();
        let first = bridge.stage_session(&session, &tokens[..16 * BLOCK], None, false).unwrap();
        assert!(bridge.has_all_chunks(&first));

        // A new last block can recycle the first shared slot when the arena is full.
        tokens[16 * BLOCK - 1] += 1;
        let branch = bridge.stage_session(&session, &tokens[..16 * BLOCK], Some("b"), false).unwrap();
        assert_eq!(&branch[..15], &first[..15]);
        assert_ne!(branch[15], first[15]);
        assert!(bridge.has_all_chunks(&branch));
        assert!(bridge.slice_bridge().slot_of(&first[15]).is_none());
        for (i, &cid) in branch.iter().enumerate() {
            let sid = bridge.slice_bridge().slot_of(&cid).unwrap();
            let got = bridge.backend().get_slot_host_chunk(sid).unwrap().unwrap();
            assert_eq!(got.chunk_id, cid);
            assert_eq!(got.token_start, i * BLOCK);
            assert!(got.long_kv == chunks[i].long_kv && got.indexer_keys == chunks[i].indexer_keys);
        }

        let err = bridge.stage_session(&session, &tokens, Some("oversize"), false).unwrap_err();
        assert!(err.contains("17") && err.contains("16"));
        assert!(bridge.get_context("oversize").is_none());
        assert!(bridge.has_all_chunks(&branch));
        assert_eq!(bridge.get_context("b").unwrap().chunk_ids, branch);
    }
}
