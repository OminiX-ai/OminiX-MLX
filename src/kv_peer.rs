//! ADR 0006: Unified Cross-Pair RAM + NVMe KV Cache Pool (`kv_peer`).
//!
//! Exploits DeepSeek-V4.1-Flash's TP-invariant MLA KV (~3.1-4.0 KiB/tok), the 4 idle cross-pair
//! Thunderbolt 5 links in `2x TP=2` (`ms001<->ms003`, `ms002<->ms004`), and idle host CPUs
//! (ADR 0004) to share one deduplicated `L1.5` host-RAM + `L2` NVMe KV pool across independent
//! TP groups with zero Metal GPU stall on the source pair.
//!
//! Environment variables (100% opt-in; zero overhead when unset):
//! - `DSV41_KV_PEER_LISTEN`: bind address for this rank's CPU-served KV stripe listener
//!   (e.g., `169.254.147.153:59600` or `0.0.0.0:59600`).
//! - `DSV41_KV_PEER_ADDRS`: comma-separated peer rank stripe endpoints to fetch from
//!   (e.g., on Pair B rank 0 `ms003`: `169.254.147.153:59600`; rank 1 `ms004`: `169.254.209.26:59600`).
//! - `DSV41_KV_PEER_RANK0`: optional Rank 0 peer address for `OP_QUERY_PREFIX` prefix discovery
//!   (defaults to the first entry of `DSV41_KV_PEER_ADDRS`).
//! - `DSV41_KV_PEER_SNAPSHOT`: `1` (default when `DSV41_KV_PEER_LISTEN` is set) enables non-blocking
//!   turn-boundary `L1 -> L1.5` stripe snapshotting into the shared `PeerKvPool`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::kv_disk::{
    self, decode_striped_meta, encode_striped_meta, parse_snapshot_any, prefix_bucket_key,
    read_raw_file, sha256_bytes, slice_canonical_chunk, stripe_len_bytes, ParsedSnapshot,
    StripedMeta,
};

const PEER_MAGIC: &[u8; 8] = b"DSV41KP1";

const OP_QUERY_PREFIX: u8 = 1;
const OP_GET_STRIPE: u8 = 2;
const OP_LIST_PREFIXES: u8 = 3;

pub const STATUS_HIT_L15_RAM: u8 = 0;
pub const STATUS_HIT_L2_NVME: u8 = 1;
pub const STATUS_MISS: u8 = 2;
pub const STATUS_EPOCH_MISMATCH: u8 = 3;
pub const STATUS_ERR: u8 = 4;

pub const TIER_L15_RAM: u8 = 1;
pub const TIER_L2_NVME: u8 = 2;

const CONNECT_TIMEOUT: Duration = Duration::from_millis(250);
const QUERY_IO_TIMEOUT: Duration = Duration::from_millis(250);
const TRANSFER_IO_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_FRAME_META: usize = 32 * 1024 * 1024;
const MAX_FRAME_PAYLOAD: u64 = 1024 * 1024 * 1024; // 1 GiB safety cap per stripe transfer

/// Runtime toggle for cross-pair KV peer lookup (`kv_peer`, default enabled whenever `DSV41_KV_PEER_ADDRS` is set).
pub static KV_PEER_ENABLED: AtomicU8 = AtomicU8::new(2);

pub fn peer_fetch_enabled() -> bool {
    match KV_PEER_ENABLED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = !configured_peer_addrs().is_empty();
            KV_PEER_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

pub fn peer_snapshot_enabled() -> bool {
    match std::env::var("DSV41_KV_PEER_SNAPSHOT") {
        Ok(v) => v != "0",
        Err(_) => configured_listen_addr().is_some(),
    }
}

pub fn configured_listen_addr() -> Option<String> {
    std::env::var("DSV41_KV_PEER_LISTEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn configured_peer_addrs() -> Vec<String> {
    std::env::var("DSV41_KV_PEER_ADDRS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn configured_peer_rank0() -> Option<String> {
    std::env::var("DSV41_KV_PEER_RANK0")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| configured_peer_addrs().into_iter().next())
}

/// Atomic telemetry counters for cross-pair KV transfers (exposed via `/v1/oasp/state`).
pub struct PeerStats {
    pub ram_hits: AtomicU64,
    pub disk_hits: AtomicU64,
    pub misses: AtomicU64,
    pub bytes_rx: AtomicU64,
    pub ns_rx: AtomicU64,
    pub bytes_tx: AtomicU64,
    pub serves_ram: AtomicU64,
    pub serves_disk: AtomicU64,
}

pub static PEER_STATS: PeerStats = PeerStats {
    ram_hits: AtomicU64::new(0),
    disk_hits: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    bytes_rx: AtomicU64::new(0),
    ns_rx: AtomicU64::new(0),
    bytes_tx: AtomicU64::new(0),
    serves_ram: AtomicU64::new(0),
    serves_disk: AtomicU64::new(0),
};

/// Immutable L1.5 host-RAM stripe entry served lock-free by `KvPeerServer` CPU threads.
pub struct PeerRamEntry {
    pub hash: String,
    pub meta: StripedMeta,
    /// Full prompt tokens on Rank 0 for O(1) prefix-bucket matching; empty on worker ranks.
    pub tokens: Vec<i32>,
    /// Canonical chunk count (`canonical_world == world` for v2 stripes; e.g. 4 for v3 canonical).
    pub canonical_world: u32,
    /// Which chunks in `0..canonical_world` are concatenated inside `payload_u32`.
    pub chunk_indices: Vec<u32>,
    /// 4-byte-aligned byte length of ONE chunk in `0..canonical_world`.
    pub chunk_len: u64,
    pub payload_u32: Vec<u32>,
    pub used_seq: AtomicU64,
}

impl PeerRamEntry {
    pub fn payload_bytes(&self) -> u64 {
        (self.payload_u32.len() as u64) * 4
    }
}

#[derive(Clone, Debug)]
pub struct PeerDiskMeta {
    pub hash: String,
    pub tokens: Vec<i32>,
    pub file_bytes: u64,
    pub used_seq: u64,
}

#[derive(Clone, Debug)]
pub struct PrefixQueryHit {
    pub hash: String,
    pub matched_len: usize,
    pub tier: u8,
    pub total_payload: u64,
    pub server_epoch: u64,
}

#[derive(Clone, Debug)]
pub struct DirectoryEntry {
    pub hash: String,
    pub tier: u8,
    pub token_len: usize,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct FetchedStripe {
    pub tier: u8,
    pub server_epoch: u64,
    pub canonical_world: u32,
    pub chunk_len: u64,
    pub chunk_indices: Vec<u32>,
    pub meta: StripedMeta,
    pub payload_u32: Vec<u32>,
    pub wire_bytes: u64,
    pub elapsed_ns: u64,
}

struct PeerRamState {
    entries: HashMap<String, Arc<PeerRamEntry>>,
    buckets: HashMap<u64, Vec<String>>,
    total_bytes: u64,
    clock: u64,
}

struct PeerDiskState {
    entries: HashMap<String, PeerDiskMeta>,
    buckets: HashMap<u64, Vec<String>>,
    clock: u64,
}

/// Thread-safe, lock-free-serving shared pool bridging `Engine` L1.5/L2 state with `KvPeerServer`.
pub struct PeerKvPool {
    epoch: u64,
    disk_dir: PathBuf,
    max_ram_bytes: AtomicU64,
    ram: RwLock<PeerRamState>,
    disk: RwLock<PeerDiskState>,
}

impl PeerKvPool {
    pub fn new(disk_dir: PathBuf, max_ram_bytes: u64) -> Arc<Self> {
        let epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1)
            .wrapping_mul(1_000_000)
            .wrapping_add(std::process::id() as u64);
        Self::with_epoch(disk_dir, max_ram_bytes, epoch)
    }

    pub fn with_epoch(disk_dir: PathBuf, max_ram_bytes: u64, epoch: u64) -> Arc<Self> {
        Arc::new(Self {
            epoch,
            disk_dir,
            max_ram_bytes: AtomicU64::new(max_ram_bytes.max(1 << 20)),
            ram: RwLock::new(PeerRamState {
                entries: HashMap::new(),
                buckets: HashMap::new(),
                total_bytes: 0,
                clock: 0,
            }),
            disk: RwLock::new(PeerDiskState {
                entries: HashMap::new(),
                buckets: HashMap::new(),
                clock: 0,
            }),
        })
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn disk_dir(&self) -> &PathBuf {
        &self.disk_dir
    }

    pub fn set_max_ram_bytes(&self, bytes: u64) {
        self.max_ram_bytes.store(bytes.max(1 << 20), Ordering::Relaxed);
    }

    /// Inserts an immutable L1.5 stripe into the shared peer pool and enforces LRU byte budget.
    pub fn insert_ram(&self, entry: PeerRamEntry) {
        let mut guard = self.ram.write().unwrap();
        guard.clock += 1;
        let seq = guard.clock;
        entry.used_seq.store(seq, Ordering::Relaxed);
        let hash = entry.hash.clone();
        let bytes = entry.payload_bytes();
        let bk = if !entry.tokens.is_empty() {
            Some(prefix_bucket_key(&entry.tokens))
        } else {
            None
        };
        if let Some(old) = guard.entries.insert(hash.clone(), Arc::new(entry)) {
            guard.total_bytes = guard.total_bytes.saturating_sub(old.payload_bytes());
        } else if let Some(b) = bk {
            guard.buckets.entry(b).or_default().push(hash.clone());
        }
        guard.total_bytes = guard.total_bytes.saturating_add(bytes);

        let budget = self.max_ram_bytes.load(Ordering::Relaxed);
        if guard.total_bytes > budget && guard.entries.len() > 1 {
            let mut order: Vec<(u64, String)> = guard
                .entries
                .iter()
                .filter(|(k, _)| *k != &hash)
                .map(|(k, e)| (e.used_seq.load(Ordering::Relaxed), k.clone()))
                .collect();
            order.sort_by_key(|(u, _)| *u);
            for (_, victim) in order {
                if guard.total_bytes <= budget {
                    break;
                }
                if let Some(old) = guard.entries.remove(&victim) {
                    guard.total_bytes = guard.total_bytes.saturating_sub(old.payload_bytes());
                    if !old.tokens.is_empty() {
                        let obk = prefix_bucket_key(&old.tokens);
                        if let Some(v) = guard.buckets.get_mut(&obk) {
                            v.retain(|h| h != &victim);
                            if v.is_empty() {
                                guard.buckets.remove(&obk);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn remove_ram(&self, hash: &str) {
        let mut guard = self.ram.write().unwrap();
        if let Some(old) = guard.entries.remove(hash) {
            guard.total_bytes = guard.total_bytes.saturating_sub(old.payload_bytes());
            if !old.tokens.is_empty() {
                let bk = prefix_bucket_key(&old.tokens);
                if let Some(v) = guard.buckets.get_mut(&bk) {
                    v.retain(|h| h != hash);
                    if v.is_empty() {
                        guard.buckets.remove(&bk);
                    }
                }
            }
        }
    }

    pub fn get_ram(&self, hash: &str) -> Option<Arc<PeerRamEntry>> {
        let guard = self.ram.read().unwrap();
        let entry = guard.entries.get(hash).cloned();
        if let Some(ref e) = entry {
            e.used_seq.fetch_add(1, Ordering::Relaxed);
        }
        entry
    }

    pub fn ram_len(&self) -> usize {
        self.ram.read().unwrap().entries.len()
    }

    pub fn ram_bytes(&self) -> u64 {
        self.ram.read().unwrap().total_bytes
    }

    pub fn register_disk(&self, hash: String, tokens: Vec<i32>, file_bytes: u64) {
        let mut guard = self.disk.write().unwrap();
        guard.clock += 1;
        let seq = guard.clock;
        let bk = if !tokens.is_empty() {
            Some(prefix_bucket_key(&tokens))
        } else {
            None
        };
        let existed = guard
            .entries
            .insert(
                hash.clone(),
                PeerDiskMeta { hash: hash.clone(), tokens, file_bytes, used_seq: seq },
            )
            .is_some();
        if !existed {
            if let Some(b) = bk {
                guard.buckets.entry(b).or_default().push(hash);
            }
        }
    }

    pub fn unregister_disk(&self, hash: &str) {
        let mut guard = self.disk.write().unwrap();
        if let Some(old) = guard.entries.remove(hash) {
            if !old.tokens.is_empty() {
                let bk = prefix_bucket_key(&old.tokens);
                if let Some(v) = guard.buckets.get_mut(&bk) {
                    v.retain(|h| h != hash);
                    if v.is_empty() {
                        guard.buckets.remove(&bk);
                    }
                }
            }
        }
    }

    pub fn disk_len(&self) -> usize {
        self.disk.read().unwrap().entries.len()
    }

    /// O(1) prefix-bucket lookup across BOTH L1.5 RAM and L2 NVMe (prefers L1.5 RAM on equal length).
    pub fn find_best_prefix(&self, prompt: &[i32], min_len: usize) -> Option<PrefixQueryHit> {
        if prompt.is_empty() {
            return None;
        }
        let bk = prefix_bucket_key(prompt);
        let mut best: Option<PrefixQueryHit> = None;

        {
            let guard = self.ram.read().unwrap();
            if let Some(cands) = guard.buckets.get(&bk) {
                for h in cands {
                    if let Some(e) = guard.entries.get(h) {
                        let n = e.tokens.len();
                        if n >= min_len && n <= prompt.len() && prompt[..n] == e.tokens[..] {
                            if best.as_ref().map_or(true, |b| n > b.matched_len) {
                                best = Some(PrefixQueryHit {
                                    hash: e.hash.clone(),
                                    matched_len: n,
                                    tier: TIER_L15_RAM,
                                    total_payload: e.meta.total_payload,
                                    server_epoch: self.epoch,
                                });
                            }
                        }
                    }
                }
            }
        }

        {
            let guard = self.disk.read().unwrap();
            if let Some(cands) = guard.buckets.get(&bk) {
                for h in cands {
                    if let Some(e) = guard.entries.get(h) {
                        let n = e.tokens.len();
                        if n >= min_len && n <= prompt.len() && prompt[..n] == e.tokens[..] {
                            // Only replace an L1.5 hit if L2 is strictly longer.
                            if best.as_ref().map_or(true, |b| n > b.matched_len) {
                                best = Some(PrefixQueryHit {
                                    hash: e.hash.clone(),
                                    matched_len: n,
                                    tier: TIER_L2_NVME,
                                    total_payload: e.file_bytes,
                                    server_epoch: self.epoch,
                                });
                            }
                        }
                    }
                }
            }
        }

        best
    }

    /// Compact snapshot of all locally hosted prefixes (deduplicating L1.5 + L2, preferring L1.5).
    pub fn list_directory(&self) -> Vec<DirectoryEntry> {
        let mut map: HashMap<String, DirectoryEntry> = HashMap::new();
        {
            let dg = self.disk.read().unwrap();
            for e in dg.entries.values() {
                map.insert(
                    e.hash.clone(),
                    DirectoryEntry {
                        hash: e.hash.clone(),
                        tier: TIER_L2_NVME,
                        token_len: e.tokens.len(),
                        bytes: e.file_bytes,
                    },
                );
            }
        }
        {
            let rg = self.ram.read().unwrap();
            for e in rg.entries.values() {
                map.insert(
                    e.hash.clone(),
                    DirectoryEntry {
                        hash: e.hash.clone(),
                        tier: TIER_L15_RAM,
                        token_len: if e.tokens.is_empty() { e.meta.position.max(0) as usize } else { e.tokens.len() },
                        bytes: e.payload_bytes(),
                    },
                );
            }
        }
        let mut out: Vec<DirectoryEntry> = map.into_values().collect();
        out.sort_by(|a, b| b.token_len.cmp(&a.token_len).then_with(|| a.hash.cmp(&b.hash)));
        out
    }

    pub fn stats_json(&self) -> Value {
        let ram_hits = PEER_STATS.ram_hits.load(Ordering::Relaxed);
        let disk_hits = PEER_STATS.disk_hits.load(Ordering::Relaxed);
        let misses = PEER_STATS.misses.load(Ordering::Relaxed);
        let bytes_rx = PEER_STATS.bytes_rx.load(Ordering::Relaxed);
        let ns_rx = PEER_STATS.ns_rx.load(Ordering::Relaxed);
        let bytes_tx = PEER_STATS.bytes_tx.load(Ordering::Relaxed);
        let avg_gb_s = if ns_rx > 0 {
            (bytes_rx as f64) / (ns_rx as f64)
        } else {
            0.0
        };
        json!({
            "enabled": peer_fetch_enabled() || configured_listen_addr().is_some(),
            "epoch": self.epoch,
            "ram_entries": self.ram_len(),
            "ram_bytes": self.ram_bytes(),
            "disk_entries": self.disk_len(),
            "ram_hits": ram_hits,
            "disk_hits": disk_hits,
            "misses": misses,
            "bytes_rx": bytes_rx,
            "bytes_tx": bytes_tx,
            "serves_ram": PEER_STATS.serves_ram.load(Ordering::Relaxed),
            "serves_disk": PEER_STATS.serves_disk.load(Ordering::Relaxed),
            "avg_rx_gb_s": (avg_gb_s * 100.0).round() / 100.0,
        })
    }
}

/// Abstract cross-pair KV fetch transport (ADR 0006 Decision 5: Stage 1 TB5 TCP -> Stage 2 one-sided RDMA_READ).
pub trait KvPeerTransport: Send + Sync {
    fn query_prefix(
        &self,
        peer_addr: &str,
        prompt: &[i32],
        min_len: usize,
    ) -> Result<Option<PrefixQueryHit>, String>;

    fn fetch_stripe(
        &self,
        peer_addr: &str,
        hash: &str,
        want_chunks: &[u32],
        expected_epoch: u64,
    ) -> Result<Option<FetchedStripe>, String>;
}

/// Stage 1 transport: framed binary TCP over idle Thunderbolt 5 link-local interfaces (`169.254.x.x`).
#[derive(Default, Clone, Copy)]
pub struct TcpKvPeerTransport;

/// Fast 256-bit integrity digest over 4-byte-aligned KV payload bytes (~30-50 GB/s in release mode,
/// <4 ms for 168 MB vs ~420 ms for scalar software SHA-256). Set `DSV41_KV_PEER_SHA256=1` for SHA-256.
fn payload_digest_256(bytes: &[u8]) -> [u8; 32] {
    static USE_SHA256: AtomicU8 = AtomicU8::new(2);
    let crypto = match USE_SHA256.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_PEER_SHA256").map(|v| v == "1").unwrap_or(false);
            USE_SHA256.store(on as u8, Ordering::Relaxed);
            on
        }
    };
    if crypto {
        return sha256_bytes(bytes);
    }
    // 4 independent 64-bit mixing lanes (256 bits total) — auto-vectorizes cleanly on Apple M5 NEON.
    const P0: u64 = 0x9e3779b185ebca87;
    const P1: u64 = 0xc2b2ae3d27d4eb4f;
    const P2: u64 = 0x165667b19e3779f9;
    const P3: u64 = 0x85ebca77c2b2ae63;
    let mut h0 = P0 ^ (bytes.len() as u64);
    let mut h1 = P1;
    let mut h2 = P2;
    let mut h3 = P3;
    let mut chunks = bytes.chunks_exact(32);
    for c in &mut chunks {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        h0 = h0.wrapping_add(w0.wrapping_mul(P1)).rotate_left(31).wrapping_mul(P0);
        h1 = h1.wrapping_add(w1.wrapping_mul(P2)).rotate_left(29).wrapping_mul(P1);
        h2 = h2.wrapping_add(w2.wrapping_mul(P3)).rotate_left(27).wrapping_mul(P2);
        h3 = h3.wrapping_add(w3.wrapping_mul(P0)).rotate_left(25).wrapping_mul(P3);
    }
    for &b in chunks.remainder() {
        h0 = (h0 ^ (b as u64)).wrapping_mul(P0).rotate_left(13);
    }
    // Final avalanche cross-lane mix.
    h0 ^= h2.rotate_left(17);
    h1 ^= h3.rotate_left(23);
    h2 ^= h0.rotate_left(31);
    h3 ^= h1.rotate_left(37);
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&h0.to_le_bytes());
    out[8..16].copy_from_slice(&h1.to_le_bytes());
    out[16..24].copy_from_slice(&h2.to_le_bytes());
    out[24..32].copy_from_slice(&h3.to_le_bytes());
    out
}

fn tune_socket(stream: &TcpStream, io_timeout: Duration) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));
    #[cfg(unix)]
    unsafe {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        #[cfg(target_os = "macos")]
        const SOL_SOCKET: i32 = 0xffff;
        #[cfg(target_os = "macos")]
        const SO_SNDBUF: i32 = 0x1001;
        #[cfg(target_os = "macos")]
        const SO_RCVBUF: i32 = 0x1002;
        #[cfg(target_os = "linux")]
        const SOL_SOCKET: i32 = 1;
        #[cfg(target_os = "linux")]
        const SO_SNDBUF: i32 = 7;
        #[cfg(target_os = "linux")]
        const SO_RCVBUF: i32 = 8;
        extern "C" {
            fn setsockopt(
                socket: i32,
                level: i32,
                name: i32,
                value: *const std::ffi::c_void,
                option_len: u32,
            ) -> i32;
        }
        // Try 4 MiB -> 2 MiB -> 1 MiB (macOS rejects 8 MiB under default maxsockbuf=8 MiB due to mbuf overhead).
        for sz in [4 * 1024 * 1024i32, 2 * 1024 * 1024i32, 1024 * 1024i32] {
            let ptr = &sz as *const i32 as *const std::ffi::c_void;
            if setsockopt(fd, SOL_SOCKET, SO_SNDBUF, ptr, 4) == 0 {
                break;
            }
        }
        for sz in [4 * 1024 * 1024i32, 2 * 1024 * 1024i32, 1024 * 1024i32] {
            let ptr = &sz as *const i32 as *const std::ffi::c_void;
            if setsockopt(fd, SOL_SOCKET, SO_RCVBUF, ptr, 4) == 0 {
                break;
            }
        }
    }
}

fn connect_fast(addr: &str, io_timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<SocketAddr> = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr}: {e}"))?
        .collect();
    let mut last_err = String::from("no addresses resolved");
    for sa in addrs {
        match TcpStream::connect_timeout(&sa, CONNECT_TIMEOUT) {
            Ok(s) => {
                tune_socket(&s, io_timeout);
                return Ok(s);
            }
            Err(e) => last_err = format!("connect {sa}: {e}"),
        }
    }
    Err(last_err)
}

fn read_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16(r: &mut impl Read) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

impl KvPeerTransport for TcpKvPeerTransport {
    fn query_prefix(
        &self,
        peer_addr: &str,
        prompt: &[i32],
        min_len: usize,
    ) -> Result<Option<PrefixQueryHit>, String> {
        let mut s = connect_fast(peer_addr, QUERY_IO_TIMEOUT)?;
        let mut req = Vec::with_capacity(17 + prompt.len() * 4);
        req.extend_from_slice(PEER_MAGIC);
        req.push(OP_QUERY_PREFIX);
        req.extend_from_slice(&(min_len as u32).to_le_bytes());
        req.extend_from_slice(&(prompt.len() as u32).to_le_bytes());
        for &tok in prompt {
            req.extend_from_slice(&tok.to_le_bytes());
        }
        s.write_all(&req).map_err(|e| format!("write query: {e}"))?;

        let mut magic = [0u8; 8];
        s.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != PEER_MAGIC {
            return Err("kv_peer: bad response magic".into());
        }
        let status = read_u8(&mut s).map_err(|e| format!("read status: {e}"))?;
        if status == STATUS_MISS {
            return Ok(None);
        }
        if status != STATUS_HIT_L15_RAM && status != STATUS_HIT_L2_NVME {
            return Err(format!("kv_peer: query error status {status}"));
        }
        let server_epoch = read_u64(&mut s).map_err(|e| format!("read epoch: {e}"))?;
        let matched_len = read_u32(&mut s).map_err(|e| format!("read len: {e}"))? as usize;
        let total_payload = read_u64(&mut s).map_err(|e| format!("read bytes: {e}"))?;
        let hlen = read_u16(&mut s).map_err(|e| format!("read hlen: {e}"))? as usize;
        let mut hbuf = vec![0u8; hlen];
        s.read_exact(&mut hbuf).map_err(|e| format!("read hash: {e}"))?;
        let hash = String::from_utf8(hbuf).map_err(|e| format!("utf8 hash: {e}"))?;
        let tier = if status == STATUS_HIT_L15_RAM { TIER_L15_RAM } else { TIER_L2_NVME };
        Ok(Some(PrefixQueryHit { hash, matched_len, tier, total_payload, server_epoch }))
    }

    fn fetch_stripe(
        &self,
        peer_addr: &str,
        hash: &str,
        want_chunks: &[u32],
        expected_epoch: u64,
    ) -> Result<Option<FetchedStripe>, String> {
        let t0 = Instant::now();
        let mut s = connect_fast(peer_addr, TRANSFER_IO_TIMEOUT)?;
        let hbytes = hash.as_bytes();
        let mut req = Vec::with_capacity(23 + want_chunks.len() * 4 + hbytes.len());
        req.extend_from_slice(PEER_MAGIC);
        req.push(OP_GET_STRIPE);
        req.extend_from_slice(&expected_epoch.to_le_bytes());
        req.extend_from_slice(&(want_chunks.len() as u32).to_le_bytes());
        for &cid in want_chunks {
            req.extend_from_slice(&cid.to_le_bytes());
        }
        req.extend_from_slice(&(hbytes.len() as u16).to_le_bytes());
        req.extend_from_slice(hbytes);
        s.write_all(&req).map_err(|e| format!("write get_stripe: {e}"))?;

        let mut magic = [0u8; 8];
        s.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != PEER_MAGIC {
            return Err("kv_peer: bad stripe magic".into());
        }
        let status = read_u8(&mut s).map_err(|e| format!("read status: {e}"))?;
        if status == STATUS_MISS {
            PEER_STATS.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        if status == STATUS_EPOCH_MISMATCH {
            PEER_STATS.misses.fetch_add(1, Ordering::Relaxed);
            return Err("kv_peer: epoch mismatch (fenced)".into());
        }
        if status != STATUS_HIT_L15_RAM && status != STATUS_HIT_L2_NVME {
            PEER_STATS.misses.fetch_add(1, Ordering::Relaxed);
            return Err(format!("kv_peer: remote error status {status}"));
        }
        let server_epoch = read_u64(&mut s).map_err(|e| format!("read epoch: {e}"))?;
        let canonical_world = read_u32(&mut s).map_err(|e| format!("read cw: {e}"))?;
        let chunk_len = read_u64(&mut s).map_err(|e| format!("read chunk_len: {e}"))?;
        let n_chunks = read_u32(&mut s).map_err(|e| format!("read n_chunks: {e}"))? as usize;
        if n_chunks > 1024 {
            return Err("kv_peer: unreasonable chunk count".into());
        }
        let mut chunk_indices = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            chunk_indices.push(read_u32(&mut s).map_err(|e| format!("read cid: {e}"))?);
        }
        let meta_len = read_u32(&mut s).map_err(|e| format!("read meta_len: {e}"))? as usize;
        if meta_len > MAX_FRAME_META {
            return Err("kv_peer: meta frame too large".into());
        }
        let mut meta_bytes = vec![0u8; meta_len];
        s.read_exact(&mut meta_bytes).map_err(|e| format!("read meta: {e}"))?;
        let meta = decode_striped_meta(&meta_bytes).map_err(|e| format!("decode meta: {e}"))?;

        let mut expected_sha = [0u8; 32];
        s.read_exact(&mut expected_sha).map_err(|e| format!("read sha256: {e}"))?;
        let payload_len = read_u64(&mut s).map_err(|e| format!("read payload_len: {e}"))?;
        if payload_len > MAX_FRAME_PAYLOAD || payload_len % 4 != 0 {
            return Err(format!("kv_peer: invalid payload_len {payload_len}"));
        }
        let n_u32 = (payload_len as usize) / 4;
        let mut payload_u32 = vec![0u32; n_u32];
        if payload_len > 0 {
            let dst: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(payload_u32.as_mut_ptr() as *mut u8, payload_len as usize)
            };
            s.read_exact(dst).map_err(|e| format!("read payload: {e}"))?;
            let got_sha = payload_digest_256(dst);
            if got_sha != expected_sha {
                return Err(format!("kv_peer: integrity checksum mismatch for {hash}"));
            }
        }

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let wire_bytes = payload_len + (meta_len as u64);
        let tier = if status == STATUS_HIT_L15_RAM {
            PEER_STATS.ram_hits.fetch_add(1, Ordering::Relaxed);
            TIER_L15_RAM
        } else {
            PEER_STATS.disk_hits.fetch_add(1, Ordering::Relaxed);
            TIER_L2_NVME
        };
        PEER_STATS.bytes_rx.fetch_add(wire_bytes, Ordering::Relaxed);
        PEER_STATS.ns_rx.fetch_add(elapsed_ns, Ordering::Relaxed);

        Ok(Some(FetchedStripe {
            tier,
            server_epoch,
            canonical_world,
            chunk_len,
            chunk_indices,
            meta,
            payload_u32,
            wire_bytes,
            elapsed_ns,
        }))
    }
}

/// Fetches the peer's compact prefix directory over TB5 TCP (`OP_LIST_PREFIXES`).
pub fn list_peer_prefixes(peer_addr: &str) -> Result<(u64, Vec<DirectoryEntry>), String> {
    let mut s = connect_fast(peer_addr, QUERY_IO_TIMEOUT)?;
    let mut req = [0u8; 9];
    req[..8].copy_from_slice(PEER_MAGIC);
    req[8] = OP_LIST_PREFIXES;
    s.write_all(&req).map_err(|e| format!("write list: {e}"))?;

    let mut magic = [0u8; 8];
    s.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    if &magic != PEER_MAGIC {
        return Err("kv_peer: bad list magic".into());
    }
    let status = read_u8(&mut s).map_err(|e| format!("read status: {e}"))?;
    if status != 0 {
        return Err(format!("kv_peer: list error {status}"));
    }
    let epoch = read_u64(&mut s).map_err(|e| format!("read epoch: {e}"))?;
    let count = read_u32(&mut s).map_err(|e| format!("read count: {e}"))? as usize;
    let mut out = Vec::with_capacity(count.min(65536));
    for _ in 0..count {
        let tier = read_u8(&mut s).map_err(|e| format!("read tier: {e}"))?;
        let token_len = read_u32(&mut s).map_err(|e| format!("read tlen: {e}"))? as usize;
        let bytes = read_u64(&mut s).map_err(|e| format!("read bytes: {e}"))?;
        let hlen = read_u16(&mut s).map_err(|e| format!("read hlen: {e}"))? as usize;
        let mut hbuf = vec![0u8; hlen];
        s.read_exact(&mut hbuf).map_err(|e| format!("read hash: {e}"))?;
        let hash = String::from_utf8(hbuf).map_err(|e| format!("utf8: {e}"))?;
        out.push(DirectoryEntry { hash, tier, token_len, bytes });
    }
    Ok((epoch, out))
}

/// Queries the first responsive peer Rank 0 for a prefix matching `prompt` longer than `min_len`.
pub fn query_peer_best_prefix(prompt: &[i32], min_len: usize) -> Option<PrefixQueryHit> {
    if !peer_fetch_enabled() {
        return None;
    }
    let peer = configured_peer_rank0()?;
    match TcpKvPeerTransport.query_prefix(&peer, prompt, min_len) {
        Ok(hit) => hit,
        Err(e) => {
            eprintln!("[kv-peer] query_prefix({peer}) failed: {e}");
            None
        }
    }
}

/// Fetches a stripe (or specific `want_chunks` for `TP=4 <-> TP=2` conversion) from configured peer(s).
pub fn fetch_from_peers(
    peers: &[String],
    hash: &str,
    want_chunks: &[u32],
    expected_epoch: u64,
) -> Result<Option<FetchedStripe>, String> {
    let transport = TcpKvPeerTransport;
    let mut last_err = None;
    for addr in peers {
        match transport.fetch_stripe(addr, hash, want_chunks, expected_epoch) {
            Ok(Some(hit)) => return Ok(Some(hit)),
            Ok(None) => continue,
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(e) = last_err {
        Err(e)
    } else {
        Ok(None)
    }
}

/// Handle to a running background `KvPeerServer` (CPU-only listener; stops cleanly on Drop/shutdown).
pub struct KvPeerServer {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    pool: Arc<PeerKvPool>,
}

impl KvPeerServer {
    pub fn spawn(bind_addr: &str, pool: Arc<PeerKvPool>) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr).map_err(|e| format!("kv_peer bind {bind_addr}: {e}"))?;
        let local_addr = listener.local_addr().map_err(|e| format!("local_addr: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking: {e}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let pool_bg = pool.clone();

        std::thread::Builder::new()
            .name("dsv41-kv-peer".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let p = pool_bg.clone();
                            let _ = std::thread::Builder::new()
                                .name("dsv41-kv-peer-conn".into())
                                .spawn(move || {
                                    let _ = stream.set_nonblocking(false);
                                    tune_socket(&stream, TRANSFER_IO_TIMEOUT);
                                    let _ = handle_peer_conn(stream, &p);
                                });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn kv_peer thread: {e}"))?;

        Ok(Self { local_addr, stop, pool })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn pool(&self) -> &Arc<PeerKvPool> {
        &self.pool
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for KvPeerServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn write_status_only(stream: &mut TcpStream, status: u8) -> std::io::Result<()> {
    let mut hdr = [0u8; 9];
    hdr[..8].copy_from_slice(PEER_MAGIC);
    hdr[8] = status;
    stream.write_all(&hdr)
}

fn slice_requested_chunks(
    want_chunks: &[u32],
    have_chunks: &[u32],
    have_u32: &[u32],
    chunk_len: u64,
) -> Option<(Vec<u32>, Vec<u32>)> {
    if want_chunks.is_empty() {
        return Some((have_chunks.to_vec(), have_u32.to_vec()));
    }
    let mut out_ids = Vec::with_capacity(want_chunks.len());
    let mut out_words = Vec::new();
    for &cid in want_chunks {
        let slice = slice_canonical_chunk(have_u32, have_chunks, chunk_len, cid)?;
        out_ids.push(cid);
        out_words.extend_from_slice(&slice);
    }
    Some((out_ids, out_words))
}

fn handle_peer_conn(mut stream: TcpStream, pool: &PeerKvPool) -> std::io::Result<()> {
    let mut magic = [0u8; 8];
    stream.read_exact(&mut magic)?;
    if &magic != PEER_MAGIC {
        return write_status_only(&mut stream, STATUS_ERR);
    }
    let op = read_u8(&mut stream)?;
    match op {
        OP_QUERY_PREFIX => {
            let min_len = read_u32(&mut stream)? as usize;
            let n_toks = read_u32(&mut stream)? as usize;
            if n_toks > 2_000_000 {
                return write_status_only(&mut stream, STATUS_ERR);
            }
            let mut buf = vec![0u8; n_toks * 4];
            stream.read_exact(&mut buf)?;
            let prompt: Vec<i32> = buf
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            match pool.find_best_prefix(&prompt, min_len) {
                Some(hit) => {
                    let st = if hit.tier == TIER_L15_RAM {
                        STATUS_HIT_L15_RAM
                    } else {
                        STATUS_HIT_L2_NVME
                    };
                    let hb = hit.hash.as_bytes();
                    let mut resp = Vec::with_capacity(31 + hb.len());
                    resp.extend_from_slice(PEER_MAGIC);
                    resp.push(st);
                    resp.extend_from_slice(&hit.server_epoch.to_le_bytes());
                    resp.extend_from_slice(&(hit.matched_len as u32).to_le_bytes());
                    resp.extend_from_slice(&hit.total_payload.to_le_bytes());
                    resp.extend_from_slice(&(hb.len() as u16).to_le_bytes());
                    resp.extend_from_slice(hb);
                    stream.write_all(&resp)
                }
                None => write_status_only(&mut stream, STATUS_MISS),
            }
        }
        OP_GET_STRIPE => {
            let expected_epoch = read_u64(&mut stream)?;
            let n_want = read_u32(&mut stream)? as usize;
            if n_want > 1024 {
                return write_status_only(&mut stream, STATUS_ERR);
            }
            let mut want_chunks = Vec::with_capacity(n_want);
            for _ in 0..n_want {
                want_chunks.push(read_u32(&mut stream)?);
            }
            let hlen = read_u16(&mut stream)? as usize;
            if hlen == 0 || hlen > 256 {
                return write_status_only(&mut stream, STATUS_ERR);
            }
            let mut hbuf = vec![0u8; hlen];
            stream.read_exact(&mut hbuf)?;
            let Ok(hash) = String::from_utf8(hbuf) else {
                return write_status_only(&mut stream, STATUS_ERR);
            };
            if expected_epoch != 0 && expected_epoch != pool.epoch() {
                return write_status_only(&mut stream, STATUS_EPOCH_MISMATCH);
            }

            // 1. Check L1.5 host RAM pool first (zero disk I/O, zero GPU lock!).
            if let Some(ram_entry) = pool.get_ram(&hash) {
                if let Some((out_ids, out_words)) = slice_requested_chunks(
                    &want_chunks,
                    &ram_entry.chunk_indices,
                    &ram_entry.payload_u32,
                    ram_entry.chunk_len,
                ) {
                    return send_stripe_response(
                        &mut stream,
                        STATUS_HIT_L15_RAM,
                        pool.epoch(),
                        ram_entry.canonical_world,
                        ram_entry.chunk_len,
                        &out_ids,
                        &ram_entry.meta,
                        &out_words,
                    );
                }
            }

            // 2. Fall back to local L2 NVMe file (100% pure CPU pread + header parse; zero MLX/GPU touch!).
            let Ok(raw) = read_raw_file(pool.disk_dir(), &hash) else {
                return write_status_only(&mut stream, STATUS_MISS);
            };
            // Handle v1 full `.kv` files directly without calling `parse_snapshot_any` (which would
            // materialize MLX arrays from this background TCP thread).
            if raw.len() >= 12 && u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) == 1 {
                if want_chunks.is_empty() {
                    if let Ok((meta, payload_u32)) = parse_v1_raw_payload(&raw, &hash) {
                        let c_len = (payload_u32.len() as u64) * 4;
                        return send_stripe_response(
                            &mut stream,
                            STATUS_HIT_L2_NVME,
                            pool.epoch(),
                            1,
                            c_len,
                            &[0],
                            &meta,
                            &payload_u32,
                        );
                    }
                }
                return write_status_only(&mut stream, STATUS_MISS);
            }
            match parse_snapshot_any(&raw, &hash) {
                Ok(ParsedSnapshot::Canonical {
                    meta,
                    canonical_world,
                    chunk_indices,
                    chunk_len,
                    chunks_u32,
                    ..
                }) => {
                    if let Some((out_ids, out_words)) =
                        slice_requested_chunks(&want_chunks, &chunk_indices, &chunks_u32, chunk_len)
                    {
                        return send_stripe_response(
                            &mut stream,
                            STATUS_HIT_L2_NVME,
                            pool.epoch(),
                            canonical_world,
                            chunk_len,
                            &out_ids,
                            &meta,
                            &out_words,
                        );
                    }
                    write_status_only(&mut stream, STATUS_MISS)
                }
                Ok(ParsedSnapshot::Striped {
                    meta,
                    stripe_rank,
                    stripe_world,
                    stripe_u32,
                    ..
                }) => {
                    let c_len = stripe_len_bytes(meta.total_payload, stripe_world);
                    let have_ids = [stripe_rank];
                    if let Some((out_ids, out_words)) =
                        slice_requested_chunks(&want_chunks, &have_ids, &stripe_u32, c_len)
                    {
                        return send_stripe_response(
                            &mut stream,
                            STATUS_HIT_L2_NVME,
                            pool.epoch(),
                            stripe_world,
                            c_len,
                            &out_ids,
                            &meta,
                            &out_words,
                        );
                    }
                    write_status_only(&mut stream, STATUS_MISS)
                }
                Ok(ParsedSnapshot::Full(_)) => {
                    // v1 full files can be sliced into any requested chunks via raw bytes; for simplicity
                    // treat v1 as canonical_world=1 chunk 0 when want_chunks is empty.
                    if want_chunks.is_empty() {
                        if let Ok((meta, payload_u32)) = parse_v1_raw_payload(&raw, &hash) {
                            let c_len = (payload_u32.len() as u64) * 4;
                            return send_stripe_response(
                                &mut stream,
                                STATUS_HIT_L2_NVME,
                                pool.epoch(),
                                1,
                                c_len,
                                &[0],
                                &meta,
                                &payload_u32,
                            );
                        }
                    }
                    write_status_only(&mut stream, STATUS_MISS)
                }
                Err(_) => write_status_only(&mut stream, STATUS_MISS),
            }
        }
        OP_LIST_PREFIXES => {
            let entries = pool.list_directory();
            let mut resp = Vec::with_capacity(21 + entries.len() * 80);
            resp.extend_from_slice(PEER_MAGIC);
            resp.push(0u8);
            resp.extend_from_slice(&pool.epoch().to_le_bytes());
            resp.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for e in entries {
                let hb = e.hash.as_bytes();
                resp.push(e.tier);
                resp.extend_from_slice(&(e.token_len as u32).to_le_bytes());
                resp.extend_from_slice(&e.bytes.to_le_bytes());
                resp.extend_from_slice(&(hb.len() as u16).to_le_bytes());
                resp.extend_from_slice(hb);
            }
            stream.write_all(&resp)
        }
        _ => write_status_only(&mut stream, STATUS_ERR),
    }
}

fn parse_v1_raw_payload(raw: &[u8], _hash: &str) -> Result<(StripedMeta, Vec<u32>), String> {
    // Parse header without touching MLX GPU, returning raw 4-byte-padded payload words.
    let mut cur = raw;
    let mut magic = [0u8; 8];
    cur.read_exact(&mut magic).map_err(|e| e.to_string())?;
    let ver = read_u32(&mut cur).map_err(|e| e.to_string())?;
    if ver != 1 {
        return Err("not v1".into());
    }
    let position = read_u32(&mut cur).map_err(|e| e.to_string())? as i32;
    let num_blocks = read_u32(&mut cur).map_err(|e| e.to_string())?;
    let num_history = read_u32(&mut cur).map_err(|e| e.to_string())? as usize;
    let mut history = Vec::with_capacity(num_history);
    for _ in 0..num_history {
        let mut h = [0i64; 3];
        for x in &mut h {
            *x = read_u64(&mut cur).map_err(|e| e.to_string())? as i64;
        }
        history.push(h);
    }
    let main_pos = read_u32(&mut cur).map_err(|e| e.to_string())? as i32;
    let has_main = read_u8(&mut cur).map_err(|e| e.to_string())? != 0;
    let token_len = read_u32(&mut cur).map_err(|e| e.to_string())? as usize;
    let tok_bytes = token_len.saturating_mul(4);
    if cur.len() < tok_bytes {
        return Err("truncated tokens".into());
    }
    cur = &cur[tok_bytes..];
    let n_tensors = read_u32(&mut cur).map_err(|e| e.to_string())? as usize;
    let mut descs = Vec::with_capacity(n_tensors);
    let mut total_payload = 0u64;
    for _ in 0..n_tensors {
        let mut h4 = [0u8; 4];
        cur.read_exact(&mut h4).map_err(|e| e.to_string())?;
        let layer = read_u16(&mut cur).map_err(|e| e.to_string())?;
        let shape = [
            read_u32(&mut cur).map_err(|e| e.to_string())? as i32,
            read_u32(&mut cur).map_err(|e| e.to_string())? as i32,
            read_u32(&mut cur).map_err(|e| e.to_string())? as i32,
        ];
        let nbytes = read_u64(&mut cur).map_err(|e| e.to_string())?;
        total_payload = total_payload.saturating_add(nbytes);
        descs.push(kv_disk::TensorDesc {
            tag: h4[0],
            dtype: h4[1],
            ndim: h4[2],
            layer,
            shape,
            nbytes,
        });
    }
    if (cur.len() as u64) < total_payload {
        return Err("truncated payload".into());
    }
    let padded = ((total_payload as usize) + 3) & !3;
    let mut words = vec![0u32; padded / 4];
    if total_payload > 0 {
        let dst: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, padded) };
        dst[..total_payload as usize].copy_from_slice(&cur[..total_payload as usize]);
    }
    Ok((
        StripedMeta { position, num_blocks, history, main_pos, has_main, descs, total_payload },
        words,
    ))
}

#[allow(clippy::too_many_arguments)]
fn send_stripe_response(
    stream: &mut TcpStream,
    status: u8,
    epoch: u64,
    canonical_world: u32,
    chunk_len: u64,
    chunk_indices: &[u32],
    meta: &StripedMeta,
    payload_u32: &[u32],
) -> std::io::Result<()> {
    let meta_bytes = encode_striped_meta(meta);
    let payload_bytes_len = (payload_u32.len() as u64) * 4;
    let payload_slice: &[u8] = unsafe {
        std::slice::from_raw_parts(payload_u32.as_ptr() as *const u8, payload_bytes_len as usize)
    };
    let digest = if payload_bytes_len > 0 {
        payload_digest_256(payload_slice)
    } else {
        [0u8; 32]
    };

    let mut hdr = Vec::with_capacity(77 + chunk_indices.len() * 4 + meta_bytes.len());
    hdr.extend_from_slice(PEER_MAGIC);
    hdr.push(status);
    hdr.extend_from_slice(&epoch.to_le_bytes());
    hdr.extend_from_slice(&canonical_world.to_le_bytes());
    hdr.extend_from_slice(&chunk_len.to_le_bytes());
    hdr.extend_from_slice(&(chunk_indices.len() as u32).to_le_bytes());
    for &cid in chunk_indices {
        hdr.extend_from_slice(&cid.to_le_bytes());
    }
    hdr.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&meta_bytes);
    hdr.extend_from_slice(&digest);
    hdr.extend_from_slice(&payload_bytes_len.to_le_bytes());

    stream.write_all(&hdr)?;
    if payload_bytes_len > 0 {
        stream.write_all(payload_slice)?;
    }

    if status == STATUS_HIT_L15_RAM {
        PEER_STATS.serves_ram.fetch_add(1, Ordering::Relaxed);
    } else {
        PEER_STATS.serves_disk.fetch_add(1, Ordering::Relaxed);
    }
    PEER_STATS
        .bytes_tx
        .fetch_add(payload_bytes_len + (meta_bytes.len() as u64), Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_disk::{
        canonical_chunks_for_rank, desc_of, extract_canonical_chunks_u32, kv_hash,
        reassemble_canonical_chunks, write_canonical_snapshot, DiskSnapshot, TAG_SPARSE_CARRY_0,
        TAG_SPARSE_KV, TAG_WINDOW_KV,
    };
    use mlx_rs::{Array, Dtype};
    use std::fs;

    fn sample_snapshot(tokens: &[i32]) -> (String, Vec<Array>, DiskSnapshot) {
        let hash = kv_hash(40, tokens);
        let a_odd = Array::from_slice(&(0..11).map(|i| i as f32 * 0.25 - 1.25).collect::<Vec<_>>(), &[1, 11])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_kv = Array::from_slice(
            &(0..515 * 128).map(|i| ((i * 23) % 997) as f32 * 0.01 - 4.5).collect::<Vec<_>>(),
            &[515, 128],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let a_carry = Array::from_slice(&(0..131).map(|i| i as f32 * 0.125 - 7.0).collect::<Vec<_>>(), &[1, 131]);
        mlx_rs::transforms::eval([&a_odd, &a_kv, &a_carry]).unwrap();
        let snap = DiskSnapshot {
            hash: hash.clone(),
            position: tokens.len() as i32,
            num_blocks: 40,
            history: vec![[11, 22, 33]],
            main_pos: 500,
            has_main: true,
            tokens: tokens.to_vec(),
            tensors: vec![
                (desc_of(TAG_WINDOW_KV, 0, &a_odd).unwrap(), a_odd.clone()),
                (desc_of(TAG_SPARSE_KV, 1, &a_kv).unwrap(), a_kv.clone()),
                (desc_of(TAG_SPARSE_CARRY_0, 1, &a_carry).unwrap(), a_carry.clone()),
            ],
            stripe: None,
        };
        (hash, vec![a_odd, a_kv, a_carry], snap)
    }

    fn assert_bit_exact(orig: &[Array], loaded: &kv_disk::LoadedSnapshot) {
        assert_eq!(orig.len(), loaded.tensors.len());
        for (a, (_, b)) in orig.iter().zip(&loaded.tensors) {
            let diff = a
                .as_dtype(Dtype::Float32)
                .unwrap()
                .subtract(&b.as_dtype(Dtype::Float32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "reconstructed tensor must be 100% bit-exact");
        }
    }

    #[test]
    fn cross_pair_2xtp2_l15_ram_and_l2_nvme_roundtrip_bit_exact() {
        let base = std::env::temp_dir().join(format!("dsv41_kv_peer_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let tokens: Vec<i32> = (0..1024).map(|i| (i * 4099 + 13) % 100_000).collect();
        let (hash, orig_arrays, snap) = sample_snapshot(&tokens);

        // Simulate Pair A (ms001=rank0 owns canonical [0,1], ms002=rank1 owns canonical [2,3]).
        let cw = 4u32;
        let c0 = canonical_chunks_for_rank(0, 2, cw);
        let c1 = canonical_chunks_for_rank(1, 2, cw);
        assert_eq!(c0, vec![0, 1]);
        assert_eq!(c1, vec![2, 3]);

        let dir_a0 = base.join("pair_a_r0");
        let dir_a1 = base.join("pair_a_r1");
        write_canonical_snapshot(&dir_a0, &snap, &c0, cw).unwrap();
        write_canonical_snapshot(&dir_a1, &snap, &c1, cw).unwrap();

        let (meta0, chunk_len, words0) = extract_canonical_chunks_u32(&snap, &c0, cw).unwrap();
        let (meta1, _, words1) = extract_canonical_chunks_u32(&snap, &c1, cw).unwrap();

        let pool_a0 = PeerKvPool::with_epoch(dir_a0.clone(), 64 << 20, 42);
        let pool_a1 = PeerKvPool::with_epoch(dir_a1.clone(), 64 << 20, 42);
        pool_a0.register_disk(hash.clone(), tokens.clone(), kv_disk::file_len(&dir_a0, &hash));
        pool_a1.register_disk(hash.clone(), Vec::new(), kv_disk::file_len(&dir_a1, &hash));
        pool_a0.insert_ram(PeerRamEntry {
            hash: hash.clone(),
            meta: meta0,
            tokens: tokens.clone(),
            canonical_world: cw,
            chunk_indices: c0.clone(),
            chunk_len,
            payload_u32: words0,
            used_seq: AtomicU64::new(0),
        });
        pool_a1.insert_ram(PeerRamEntry {
            hash: hash.clone(),
            meta: meta1,
            tokens: Vec::new(),
            canonical_world: cw,
            chunk_indices: c1.clone(),
            chunk_len,
            payload_u32: words1,
            used_seq: AtomicU64::new(0),
        });

        let srv_a0 = KvPeerServer::spawn("127.0.0.1:0", pool_a0.clone()).unwrap();
        let srv_a1 = KvPeerServer::spawn("127.0.0.1:0", pool_a1.clone()).unwrap();
        let addr_a0 = srv_a0.local_addr().to_string();
        let addr_a1 = srv_a1.local_addr().to_string();

        // 1) Pair B Rank 0 queries Pair A Rank 0 with a longer prompt sharing the 1024-token prefix.
        let mut query_prompt = tokens.clone();
        query_prompt.extend_from_slice(&[999, 1000, 1001, 1002]);
        let transport = TcpKvPeerTransport;
        let hit = transport.query_prefix(&addr_a0, &query_prompt, 256).unwrap().expect("expected L1.5 hit");
        assert_eq!(hit.hash, hash);
        assert_eq!(hit.matched_len, 1024);
        assert_eq!(hit.tier, TIER_L15_RAM);
        assert_eq!(hit.server_epoch, 42);

        // 2) Directory listing over wire.
        let (ep, dir_list) = list_peer_prefixes(&addr_a0).unwrap();
        assert_eq!(ep, 42);
        assert_eq!(dir_list.len(), 1);
        assert_eq!(dir_list[0].tier, TIER_L15_RAM);

        // 3) Pair B pulls stripes in parallel (ms003 <- ms001, ms004 <- ms002) from L1.5 RAM!
        let f0 = transport.fetch_stripe(&addr_a0, &hash, &[], 42).unwrap().unwrap();
        let f1 = transport.fetch_stripe(&addr_a1, &hash, &[], 42).unwrap().unwrap();
        assert_eq!(f0.tier, TIER_L15_RAM);
        assert_eq!(f1.tier, TIER_L15_RAM);
        let c_u32 = (f0.chunk_len as usize) / 4;
        let pairs: Vec<(u32, &[u32])> = vec![
            (f0.chunk_indices[0], &f0.payload_u32[0..c_u32]),
            (f0.chunk_indices[1], &f0.payload_u32[c_u32..2 * c_u32]),
            (f1.chunk_indices[0], &f1.payload_u32[0..c_u32]),
            (f1.chunk_indices[1], &f1.payload_u32[c_u32..2 * c_u32]),
        ];
        let loaded_ram = reassemble_canonical_chunks(f0.meta.clone(), &pairs, cw, f0.chunk_len, f0.wire_bytes).unwrap();
        assert_bit_exact(&orig_arrays, &loaded_ram);

        // 4) Epoch fencing rejects stale epoch cleanly.
        assert!(transport.fetch_stripe(&addr_a0, &hash, &[], 999).is_err());

        // 5) Evict L1.5 RAM on Pair A -> verify transparent L2 NVMe fallback AND TP=2 -> TP=4 single-chunk slicing!
        pool_a0.remove_ram(&hash);
        pool_a1.remove_ram(&hash);
        let hit_l2 = transport.query_prefix(&addr_a0, &query_prompt, 256).unwrap().expect("expected L2 hit");
        assert_eq!(hit_l2.tier, TIER_L2_NVME);

        // Simulate TP=4 pulling individual canonical chunks [0], [1] from a0 and [2], [3] from a1!
        let p0 = transport.fetch_stripe(&addr_a0, &hash, &[0], 0).unwrap().unwrap();
        let p1 = transport.fetch_stripe(&addr_a0, &hash, &[1], 0).unwrap().unwrap();
        let p2 = transport.fetch_stripe(&addr_a1, &hash, &[2], 0).unwrap().unwrap();
        let p3 = transport.fetch_stripe(&addr_a1, &hash, &[3], 0).unwrap().unwrap();
        assert_eq!(p0.tier, TIER_L2_NVME);
        assert_eq!(p1.chunk_indices, vec![1]);
        assert_eq!(p2.chunk_indices, vec![2]);
        assert_eq!(p3.chunk_indices, vec![3]);

        // Reassemble out-of-order permutation [2, 0, 3, 1] -> must still be 100% bit-exact!
        let perm = vec![
            (2u32, p2.payload_u32.as_slice()),
            (0u32, p0.payload_u32.as_slice()),
            (3u32, p3.payload_u32.as_slice()),
            (1u32, p1.payload_u32.as_slice()),
        ];
        let loaded_l2 = reassemble_canonical_chunks(p0.meta, &perm, cw, p0.chunk_len, p0.wire_bytes).unwrap();
        assert_bit_exact(&orig_arrays, &loaded_l2);

        srv_a0.shutdown();
        srv_a1.shutdown();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn v1_full_l2_nvme_peer_fetch_is_pure_cpu_and_bit_exact() {
        let base = std::env::temp_dir().join(format!("dsv41_kv_peer_v1_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let tokens: Vec<i32> = (0..512).map(|i| (i * 2053 + 7) % 90_000).collect();
        let (hash, orig_arrays, snap) = sample_snapshot(&tokens);

        // Write a v1 full `.kv` file (single-Mac / --alone layout).
        let dir_a = base.join("node_a");
        let fbytes = kv_disk::write_snapshot(&dir_a, &snap).unwrap();
        let pool_a = PeerKvPool::with_epoch(dir_a.clone(), 64 << 20, 77);
        pool_a.register_disk(hash.clone(), tokens.clone(), fbytes);
        assert_eq!(pool_a.ram_len(), 0);
        assert_eq!(pool_a.disk_len(), 1);

        let srv_a = KvPeerServer::spawn("127.0.0.1:0", pool_a.clone()).unwrap();
        let addr_a = srv_a.local_addr().to_string();

        let mut query_prompt = tokens.clone();
        query_prompt.extend_from_slice(&[42, 43, 44]);
        let transport = TcpKvPeerTransport;
        let hit = transport.query_prefix(&addr_a, &query_prompt, 256).unwrap().expect("expected v1 L2 hit");
        assert_eq!(hit.hash, hash);
        assert_eq!(hit.matched_len, 512);
        assert_eq!(hit.tier, TIER_L2_NVME);
        assert_eq!(hit.server_epoch, 77);

        let fetched = transport.fetch_stripe(&addr_a, &hash, &[], 77).unwrap().expect("expected v1 stripe");
        assert_eq!(fetched.tier, TIER_L2_NVME);
        assert_eq!(fetched.canonical_world, 1);
        assert_eq!(fetched.chunk_indices, vec![0]);

        let c_u32 = (fetched.chunk_len as usize) / 4;
        let pairs = vec![(0u32, &fetched.payload_u32[..c_u32])];
        let loaded = reassemble_canonical_chunks(fetched.meta, &pairs, 1, fetched.chunk_len, fetched.wire_bytes).unwrap();
        assert_bit_exact(&orig_arrays, &loaded);

        srv_a.shutdown();
        let _ = fs::remove_dir_all(&base);
    }
}
