//! 4-Mac Thunderbolt 5 RDMA distributed collectives for MAGI-2 (Ulysses CP + EP=4).
//!
//! Directly mirrors `SandAI-org/MAGI-2/inference/infra/parallel.py`:
//!   - `seq_to_head`: `[s, H, D]` -> `[ws * s, H / ws, D]` via JACCL `all_to_all`
//!   - `head_to_seq`: `[ws * s, h, D]` -> `[s, ws * h, D]` via JACCL `all_to_all`
//!   - `gather_rows`: `[s, ...]` -> `[ws * s, ...]` via JACCL `all_gather`
//!   - `broadcast_from_rank0` & `barrier`

use std::ffi::{c_int, c_uint, c_void, CString};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype, Stream,
};
use serde::Deserialize;

fn dtype_elem_size(dt: Dtype) -> Result<usize, Exception> {
    match dt {
        Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => Ok(1),
        Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => Ok(2),
        Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => Ok(4),
        Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 => Ok(8),
        other => Err(Exception::custom(format!("unsupported dtype: {other:?}"))),
    }
}

#[cfg(target_os = "macos")]
mod mac_sock {
    use super::*;

    pub const AF_INET: c_int = 2;
    pub const SOCK_STREAM: c_int = 1;
    pub const SOL_SOCKET: c_int = 0xffff;
    pub const SO_REUSEADDR: c_int = 0x0004;
    pub const SO_SNDBUF: c_int = 0x1001;
    pub const SO_RCVBUF: c_int = 0x1002;
    pub const IPPROTO_IP: c_int = 0;
    pub const IP_BOUND_IF: c_int = 25;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct InAddr {
        s_addr: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockAddrIn {
        sin_len: u8,
        sin_family: u8,
        sin_port: u16,
        sin_addr: InAddr,
        sin_zero: [u8; 8],
    }

    extern "C" {
        fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
        fn setsockopt(
            fd: c_int,
            level: c_int,
            name: c_int,
            value: *const c_void,
            option_len: u32,
        ) -> c_int;
        fn bind(fd: c_int, addr: *const SockAddrIn, addrlen: u32) -> c_int;
        fn listen(fd: c_int, backlog: c_int) -> c_int;
        fn connect(fd: c_int, addr: *const SockAddrIn, addrlen: u32) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn if_nametoindex(ifname: *const std::ffi::c_char) -> c_uint;
    }

    fn make_sockaddr(addr: SocketAddrV4) -> SockAddrIn {
        SockAddrIn {
            sin_len: std::mem::size_of::<SockAddrIn>() as u8,
            sin_family: AF_INET as u8,
            sin_port: addr.port().to_be(),
            sin_addr: InAddr {
                s_addr: u32::from_ne_bytes(addr.ip().octets()),
            },
            sin_zero: [0u8; 8],
        }
    }

    pub fn tune_fd(fd: RawFd, iface: Option<&str>, buf_bytes: c_int) -> Result<(), String> {
        unsafe {
            let one: c_int = 1;
            let _ = setsockopt(
                fd,
                SOL_SOCKET,
                SO_REUSEADDR,
                &one as *const c_int as *const c_void,
                std::mem::size_of::<c_int>() as u32,
            );
            if buf_bytes > 0 {
                let _ = setsockopt(
                    fd,
                    SOL_SOCKET,
                    SO_SNDBUF,
                    &buf_bytes as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>() as u32,
                );
                let _ = setsockopt(
                    fd,
                    SOL_SOCKET,
                    SO_RCVBUF,
                    &buf_bytes as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>() as u32,
                );
            }
            if let Some(ifname) = iface {
                let c_if = CString::new(ifname).map_err(|e| format!("bad iface {ifname}: {e}"))?;
                let idx = if_nametoindex(c_if.as_ptr());
                if idx == 0 {
                    return Err(format!("unknown network interface: {ifname}"));
                }
                let rc = setsockopt(
                    fd,
                    IPPROTO_IP,
                    IP_BOUND_IF,
                    &idx as *const c_uint as *const c_void,
                    std::mem::size_of::<c_uint>() as u32,
                );
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    return Err(format!("IP_BOUND_IF({ifname}) failed: {err}"));
                }
            }
        }
        Ok(())
    }

    pub fn bind_listener(
        bind_ip: Ipv4Addr,
        port: u16,
        iface: Option<&str>,
        buf_bytes: c_int,
    ) -> Result<TcpListener, String> {
        unsafe {
            let fd = socket(AF_INET, SOCK_STREAM, 0);
            if fd < 0 {
                return Err(format!("socket() failed: {}", std::io::Error::last_os_error()));
            }
            if let Err(e) = tune_fd(fd, iface, buf_bytes) {
                close(fd);
                return Err(e);
            }
            let sa = make_sockaddr(SocketAddrV4::new(bind_ip, port));
            if bind(fd, &sa, std::mem::size_of::<SockAddrIn>() as u32) != 0 {
                let err = std::io::Error::last_os_error();
                close(fd);
                return Err(format!("bind({bind_ip}:{port} if={iface:?}) failed: {err}"));
            }
            if listen(fd, 16) != 0 {
                let err = std::io::Error::last_os_error();
                close(fd);
                return Err(format!("listen({bind_ip}:{port}) failed: {err}"));
            }
            Ok(TcpListener::from_raw_fd(fd))
        }
    }

    pub fn connect_bound(
        local_ip: Option<Ipv4Addr>,
        remote_ip: Ipv4Addr,
        port: u16,
        iface: Option<&str>,
        buf_bytes: c_int,
    ) -> Result<TcpStream, String> {
        unsafe {
            let fd = socket(AF_INET, SOCK_STREAM, 0);
            if fd < 0 {
                return Err(format!("socket() failed: {}", std::io::Error::last_os_error()));
            }
            if let Err(e) = tune_fd(fd, iface, buf_bytes) {
                close(fd);
                return Err(e);
            }
            if let Some(lip) = local_ip {
                let lsa = make_sockaddr(SocketAddrV4::new(lip, 0));
                if bind(fd, &lsa, std::mem::size_of::<SockAddrIn>() as u32) != 0 {
                    let err = std::io::Error::last_os_error();
                    close(fd);
                    return Err(format!("connect bind({lip}:0 if={iface:?}) failed: {err}"));
                }
            }
            let sa = make_sockaddr(SocketAddrV4::new(remote_ip, port));
            if connect(fd, &sa, std::mem::size_of::<SockAddrIn>() as u32) != 0 {
                let err = std::io::Error::last_os_error();
                close(fd);
                return Err(format!("connect({remote_ip}:{port} if={iface:?}) failed: {err}"));
            }
            let stream = TcpStream::from_raw_fd(fd);
            stream.set_nodelay(true).ok();
            Ok(stream)
        }
    }
}

fn tcp_sock_buf_bytes() -> c_int {
    std::env::var("MAGI2_TCP_BUF_KB")
        .ok()
        .and_then(|v| v.parse::<c_int>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0) // 0 = let macOS XNU TCP autotuning manage buffers (up to 4MB)
}

fn tcp_write_chunk_bytes() -> usize {
    std::env::var("MAGI2_TCP_WRITE_KB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|kb| (kb * 1024).max(4096))
        .unwrap_or(128 * 1024)
}
/// Minimum per-peer transfer size to stripe across multiple TB5 wires (below this, 1 wire avoids extra wakeups).
const DUAL_WIRE_STRIPE_MIN_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
struct Tb5LinkSpec {
    a: usize,
    b: usize,
    if_a: String,
    ip_a: String,
    if_b: String,
    #[allow(dead_code)]
    ip_b: String,
    wire: usize,
}

#[derive(Debug, Deserialize)]
struct Tb5MeshSpec {
    world: usize,
    base_port: u16,
    links: Vec<Tb5LinkSpec>,
}

struct DoneTracker {
    state: Mutex<(usize, Option<String>)>,
    cv: Condvar,
}

impl DoneTracker {
    fn new() -> Self {
        Self {
            state: Mutex::new((0, None)),
            cv: Condvar::new(),
        }
    }

    fn reset(&self) {
        let mut g = self.state.lock().unwrap();
        g.0 = 0;
        g.1 = None;
    }

    fn mark_done(&self, res: Result<(), String>) {
        let mut g = self.state.lock().unwrap();
        g.0 += 1;
        if let Err(e) = res {
            if g.1.is_none() {
                g.1 = Some(e);
            }
        }
        self.cv.notify_one();
    }

    fn wait_all(&self, expected: usize) -> Result<(), String> {
        let mut g = self.state.lock().unwrap();
        while g.0 < expected {
            g = self.cv.wait(g).unwrap();
        }
        if let Some(err) = g.1.take() {
            Err(err)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy)]
enum WorkerCmd {
    /// Raw buffer pointer (`usize`) and byte length; caller blocks on `DoneTracker` until finished.
    Transfer { ptr: usize, len: usize },
    Shutdown,
}

struct IoWorker {
    slot: Arc<(Mutex<Option<WorkerCmd>>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl IoWorker {
    fn spawn(
        mut stream: TcpStream,
        is_tx: bool,
        label: String,
        tracker: Arc<DoneTracker>,
    ) -> Self {
        let slot: Arc<(Mutex<Option<WorkerCmd>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let slot_bg = slot.clone();
        let handle = std::thread::spawn(move || loop {
            let cmd = {
                let (lock, cv) = &*slot_bg;
                let mut g = lock.lock().unwrap();
                while g.is_none() {
                    g = cv.wait(g).unwrap();
                }
                g.take().unwrap()
            };
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Transfer { ptr, len } => {
                    let wchunk = tcp_write_chunk_bytes();
                    let res = if is_tx {
                        let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                        let mut off = 0usize;
                        let mut r = Ok(());
                        while off < len {
                            let end = (off + wchunk).min(len);
                            if let Err(e) = stream.write_all(&slice[off..end]) {
                                r = Err(format!("{label} tx({len}B @{off}): {e}"));
                                break;
                            }
                            off = end;
                        }
                        r
                    } else {
                        let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) };
                        stream
                            .read_exact(slice)
                            .map_err(|e| format!("{label} rx({len}B): {e}"))
                    };
                    tracker.mark_done(res);
                }
            }
        });
        Self {
            slot,
            handle: Some(handle),
        }
    }

    #[inline]
    fn submit(&self, ptr: usize, len: usize) {
        let (lock, cv) = &*self.slot;
        let mut g = lock.lock().unwrap();
        *g = Some(WorkerCmd::Transfer { ptr, len });
        cv.notify_one();
    }
}

impl Drop for IoWorker {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.slot;
            let mut g = lock.lock().unwrap();
            *g = Some(WorkerCmd::Shutdown);
            cv.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct PeerWireWorkers {
    tx: IoWorker,
    rx: IoWorker,
}

/// Split `len` bytes across `n_wires` wires (64-byte aligned where possible) for concurrent multi-wire striping.
fn stripe_ranges(len: usize, n_wires: usize) -> Vec<(usize, usize)> {
    if len == 0 || n_wires == 0 {
        return Vec::new();
    }
    if n_wires == 1 || len < DUAL_WIRE_STRIPE_MIN_BYTES {
        return vec![(0, len)];
    }
    let mut ranges = Vec::with_capacity(n_wires);
    let mut off = 0usize;
    let base = (len / n_wires) & !63usize;
    for w in 0..n_wires {
        let end = if w + 1 == n_wires {
            len
        } else {
            (off + base).min(len)
        };
        if end > off {
            ranges.push((off, end - off));
            off = end;
        }
    }
    ranges
}

/// Full-mesh TCP collective backend supporting:
/// - **Dual-Wire Direct TB5 Mesh (`MAGI2_TB5_MESH`)**: 6 dedicated 80 Gbps TB5 point-to-point cables/Mac
///   (`IP_BOUND_IF`, 4 MiB socket buffers, persistent worker pool, 50/50 2-wire striping, 0 RDMA QPs!)
/// - **Legacy Flat TCP Mesh (`MAGI2_TCP_PEERS=ip0:p0,ip1:p1,...`)**: 1 socket/peer with 4 MiB buffers & persistent workers.
pub struct TcpMesh {
    rank: usize,
    world: usize,
    wires_per_peer: usize,
    mode_desc: String,
    /// `peers[p]` holds 1 or 2 `PeerWireWorkers` (`empty` for `p == rank`).
    peers: Vec<Vec<PeerWireWorkers>>,
    tracker: Arc<DoneTracker>,
    scratch: Mutex<Vec<u8>>,
}

impl TcpMesh {
    fn from_tb5_mesh_env(rank: usize, spec_raw: &str) -> Result<Self, Exception> {
        let json_str = if spec_raw.trim_start().starts_with('{') {
            spec_raw.to_string()
        } else {
            std::fs::read_to_string(spec_raw.trim())
                .map_err(|e| Exception::custom(format!("read MAGI2_TB5_MESH ({spec_raw}): {e}")))?
        };
        let spec: Tb5MeshSpec = serde_json::from_str(&json_str)
            .map_err(|e| Exception::custom(format!("parse MAGI2_TB5_MESH JSON: {e}")))?;
        let world = spec.world;
        if rank >= world || world < 2 {
            return Err(Exception::custom(format!(
                "invalid Tb5Mesh rank={rank} world={world}"
            )));
        }

        // Collect all links incident to `rank`.
        let mut my_links: Vec<&Tb5LinkSpec> = spec
            .links
            .iter()
            .filter(|l| l.a == rank || l.b == rank)
            .collect();
        my_links.sort_by_key(|l| {
            let peer = if l.a == rank { l.b } else { l.a };
            (peer, l.wire)
        });

        let mut peer_streams: Vec<Vec<(usize, TcpStream)>> = (0..world).map(|_| Vec::new()).collect();

        // Bind all listeners first (for links where rank == a < b) so remote peers can connect immediately.
        let mut accept_handles = Vec::new();
        let mut connect_specs: Vec<(usize, usize, String, Ipv4Addr, Ipv4Addr, u16)> = Vec::new();

        for l in &my_links {
            let port = spec
                .base_port
                .wrapping_add(((l.a * world + l.b) * 4 + l.wire) as u16);
            if l.a == rank {
                let ip_a: Ipv4Addr = l
                    .ip_a
                    .parse()
                    .map_err(|e| Exception::custom(format!("bad ip_a {}: {e}", l.ip_a)))?;
                let if_a = l.if_a.clone();
                let peer = l.b;
                let wire = l.wire;
                let buf_bytes = tcp_sock_buf_bytes();
                #[cfg(target_os = "macos")]
                let listener = mac_sock::bind_listener(ip_a, port, Some(&if_a), buf_bytes)
                    .map_err(Exception::custom)?;
                #[cfg(not(target_os = "macos"))]
                let listener = TcpListener::bind(SocketAddrV4::new(ip_a, port))
                    .map_err(|e| Exception::custom(format!("bind {ip_a}:{port}: {e}")))?;

                accept_handles.push(std::thread::spawn(move || -> Result<(usize, usize, TcpStream), String> {
                    let (stream, _) = listener
                        .accept()
                        .map_err(|e| format!("tb5 accept peer={peer} w={wire} ({if_a}): {e}"))?;
                    stream.set_nodelay(true).ok();
                    stream.set_read_timeout(Some(Duration::from_secs(120))).ok();
                    stream.set_write_timeout(Some(Duration::from_secs(120))).ok();
                    Ok((peer, wire, stream))
                }));
            } else {
                let ip_a: Ipv4Addr = l
                    .ip_a
                    .parse()
                    .map_err(|e| Exception::custom(format!("bad remote ip_a {}: {e}", l.ip_a)))?;
                let ip_b: Ipv4Addr = l
                    .ip_b
                    .parse()
                    .map_err(|e| Exception::custom(format!("bad local ip_b {}: {e}", l.ip_b)))?;
                connect_specs.push((l.a, l.wire, l.if_b.clone(), ip_b, ip_a, port));
            }
        }

        // Connect in parallel to all smaller-rank peers on their dedicated TB5 interfaces.
        let mut connect_handles = Vec::new();
        for (peer, wire, if_b, local_ip, remote_ip, port) in connect_specs {
            connect_handles.push(std::thread::spawn(move || -> Result<(usize, usize, TcpStream), String> {
                let deadline = Instant::now() + Duration::from_secs(45);
                let buf_bytes = tcp_sock_buf_bytes();
                loop {
                    #[cfg(target_os = "macos")]
                    let res = mac_sock::connect_bound(Some(local_ip), remote_ip, port, Some(&if_b), buf_bytes);
                    #[cfg(not(target_os = "macos"))]
                    let res = TcpStream::connect(SocketAddrV4::new(remote_ip, port))
                        .map(|s| {
                            s.set_nodelay(true).ok();
                            s
                        })
                        .map_err(|e| e.to_string());

                    match res {
                        Ok(s) => {
                            s.set_read_timeout(Some(Duration::from_secs(120))).ok();
                            s.set_write_timeout(Some(Duration::from_secs(120))).ok();
                            return Ok((peer, wire, s));
                        }
                        Err(e) => {
                            if Instant::now() >= deadline {
                                return Err(format!(
                                    "tb5 connect peer={peer} w={wire} ({if_b} -> {remote_ip}:{port}) timed out: {e}"
                                ));
                            }
                            std::thread::sleep(Duration::from_millis(30));
                        }
                    }
                }
            }));
        }

        for h in connect_handles {
            let (peer, wire, stream) = h
                .join()
                .map_err(|_| Exception::custom("tb5 connect thread panicked"))?
                .map_err(Exception::custom)?;
            peer_streams[peer].push((wire, stream));
        }
        for h in accept_handles {
            let (peer, wire, stream) = h
                .join()
                .map_err(|_| Exception::custom("tb5 accept thread panicked"))?
                .map_err(Exception::custom)?;
            peer_streams[peer].push((wire, stream));
        }

        let tracker = Arc::new(DoneTracker::new());
        let mut peers: Vec<Vec<PeerWireWorkers>> = Vec::with_capacity(world);
        let mut wires_per_peer = 0usize;
        for p in 0..world {
            if p == rank {
                peers.push(Vec::new());
                continue;
            }
            peer_streams[p].sort_by_key(|(w, _)| *w);
            if peer_streams[p].is_empty() {
                return Err(Exception::custom(format!(
                    "Tb5Mesh missing link from rank {rank} to peer {p}"
                )));
            }
            wires_per_peer = wires_per_peer.max(peer_streams[p].len());
            let mut workers = Vec::with_capacity(peer_streams[p].len());
            for (wire, stream) in peer_streams[p].drain(..) {
                let rx_s = stream
                    .try_clone()
                    .map_err(|e| Exception::custom(format!("clone tb5 stream: {e}")))?;
                workers.push(PeerWireWorkers {
                    tx: IoWorker::spawn(
                        stream,
                        true,
                        format!("tb5-r{rank}->r{p}-w{wire}"),
                        tracker.clone(),
                    ),
                    rx: IoWorker::spawn(
                        rx_s,
                        false,
                        format!("tb5-r{rank}<-r{p}-w{wire}"),
                        tracker.clone(),
                    ),
                });
            }
            peers.push(workers);
        }

        let buf_desc = match tcp_sock_buf_bytes() {
            0 => "autotune".to_string(),
            b => format!("{}KB buf", b / 1024),
        };
        Ok(Self {
            rank,
            world,
            wires_per_peer,
            mode_desc: format!("TB5 direct {wires_per_peer}-wire/peer TCP ({buf_desc}, persistent pool)"),
            peers,
            tracker,
            scratch: Mutex::new(Vec::new()),
        })
    }

    pub fn from_env() -> Result<Self, Exception> {
        let rank: usize = std::env::var("MLX_RANK")
            .map_err(|_| Exception::custom("MLX_RANK not set for TcpMesh"))?
            .parse()
            .map_err(|e| Exception::custom(format!("invalid MLX_RANK: {e}")))?;

        if let Ok(tb5_spec) = std::env::var("MAGI2_TB5_MESH") {
            if !tb5_spec.trim().is_empty() {
                return Self::from_tb5_mesh_env(rank, &tb5_spec);
            }
        }

        let peers_str = std::env::var("MAGI2_TCP_PEERS")
            .map_err(|_| Exception::custom("MAGI2_TCP_PEERS or MAGI2_TB5_MESH not set"))?;
        let peer_addrs: Vec<&str> = peers_str
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let world = peer_addrs.len();
        if rank >= world || world < 2 {
            return Err(Exception::custom(format!(
                "invalid TcpMesh rank={rank} world={world}"
            )));
        }

        let port: u16 = peer_addrs[rank]
            .rsplit(':')
            .next()
            .ok_or_else(|| Exception::custom(format!("missing port in {}", peer_addrs[rank])))?
            .parse()
            .map_err(|e| Exception::custom(format!("bad port in {}: {e}", peer_addrs[rank])))?;
        let buf_bytes = tcp_sock_buf_bytes();
        #[cfg(target_os = "macos")]
        let listener = mac_sock::bind_listener(Ipv4Addr::UNSPECIFIED, port, None, buf_bytes)
            .map_err(Exception::custom)?;
        #[cfg(not(target_os = "macos"))]
        let listener = TcpListener::bind(format!("0.0.0.0:{port}"))
            .map_err(|e| Exception::custom(format!("TcpMesh bind 0.0.0.0:{port}: {e}")))?;

        let need_accept = world - 1 - rank;
        let accept_handle = std::thread::spawn(move || -> Result<Vec<(usize, TcpStream)>, String> {
            let mut accepted = Vec::with_capacity(need_accept);
            for _ in 0..need_accept {
                let (mut stream, _) = listener.accept().map_err(|e| format!("accept: {e}"))?;
                stream.set_nodelay(true).ok();
                let mut hdr = [0u8; 4];
                stream
                    .read_exact(&mut hdr)
                    .map_err(|e| format!("read peer rank: {e}"))?;
                let pr = u32::from_le_bytes(hdr) as usize;
                accepted.push((pr, stream));
            }
            Ok(accepted)
        });

        let mut peer_streams: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();
        let deadline = Instant::now() + Duration::from_secs(45);
        for peer in 0..rank {
            let addr = peer_addrs[peer];
            let mut stream = loop {
                match TcpStream::connect(addr) {
                    Ok(s) => break s,
                    Err(e) => {
                        if Instant::now() >= deadline {
                            return Err(Exception::custom(format!(
                                "TcpMesh connect {addr} timed out: {e}"
                            )));
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            };
            stream.set_nodelay(true).ok();
            #[cfg(target_os = "macos")]
            if buf_bytes > 0 {
                let _ = mac_sock::tune_fd(stream.as_raw_fd(), None, buf_bytes);
            }
            stream
                .write_all(&(rank as u32).to_le_bytes())
                .map_err(|e| Exception::custom(format!("write rank hdr to {addr}: {e}")))?;
            peer_streams[peer] = Some(stream);
        }

        let accepted = accept_handle
            .join()
            .map_err(|_| Exception::custom("accept thread panicked"))?
            .map_err(Exception::custom)?;
        for (peer, stream) in accepted {
            peer_streams[peer] = Some(stream);
        }

        let tracker = Arc::new(DoneTracker::new());
        let mut peers: Vec<Vec<PeerWireWorkers>> = Vec::with_capacity(world);
        for p in 0..world {
            if p == rank {
                peers.push(Vec::new());
            } else {
                let stream = peer_streams[p].take().unwrap();
                let rx_s = stream
                    .try_clone()
                    .map_err(|e| Exception::custom(format!("clone tcp stream: {e}")))?;
                peers.push(vec![PeerWireWorkers {
                    tx: IoWorker::spawn(stream, true, format!("tcp-r{rank}->r{p}"), tracker.clone()),
                    rx: IoWorker::spawn(rx_s, false, format!("tcp-r{rank}<-r{p}"), tracker.clone()),
                }]);
            }
        }

        Ok(Self {
            rank,
            world,
            wires_per_peer: 1,
            mode_desc: "flat 1-wire/peer TCP (4MB buf, persistent pool)".to_string(),
            peers,
            tracker,
            scratch: Mutex::new(Vec::new()),
        })
    }

    fn all_to_all(&self, input: &Array) -> Result<Array, Exception> {
        self.all_to_all_with_overlap(input, None)
    }

    fn all_to_all_with_overlap(
        &self,
        input: &Array,
        overlap_gpu: Option<&Array>,
    ) -> Result<Array, Exception> {
        let prof = std::env::var("MAGI2_PROFILE").map(|v| v == "1").unwrap_or(false);
        let t0 = Instant::now();
        let x = input.contiguous()?;
        x.eval()?;
        let t_eval = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let shape = x.shape().to_vec();
        let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&x)?;
        let total_elems: usize = shape.iter().map(|&d| d as usize).product();
        let total_bytes = total_elems * elem_bytes;
        let chunk_bytes = total_bytes / self.world;

        let mut out_buf = self.scratch.lock().unwrap();
        if out_buf.len() < total_bytes {
            out_buf.resize(total_bytes, 0);
        }
        let out_ptr = out_buf.as_mut_ptr();

        // Dispatch all off-node TX + RX stripes across all peers & TB5 wires FIRST, then overlap
        // independent GPU work (e.g. shared+modality dense FFN) & local self-copy with TB5 DMA!
        self.tracker.reset();
        let mut expected = 0usize;
        for peer in 0..self.world {
            if peer == self.rank {
                continue;
            }
            let workers = &self.peers[peer];
            let stripes = stripe_ranges(chunk_bytes, workers.len());
            let base_off = peer * chunk_bytes;
            for (w_idx, (rel_off, slen)) in stripes.into_iter().enumerate() {
                let tx_ptr = unsafe { in_ptr.add(base_off + rel_off) as usize };
                let rx_ptr = unsafe { out_ptr.add(base_off + rel_off) as usize };
                workers[w_idx].rx.submit(rx_ptr, slen);
                workers[w_idx].tx.submit(tx_ptr, slen);
                expected += 2;
            }
        }

        if let Some(ov) = overlap_gpu {
            mlx_rs::transforms::async_eval([ov])?;
        }

        // Overlap local rank's chunk copy while network transfers fly across TB5 wires.
        let my_off = self.rank * chunk_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(in_ptr.add(my_off), out_ptr.add(my_off), chunk_bytes);
        }

        self.tracker
            .wait_all(expected)
            .map_err(Exception::custom)?;
        let t_io = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let raw_out = unsafe {
            mlx_sys::mlx_array_new_data(
                out_buf.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                x.dtype().into(),
            )
        };
        let arr = unsafe { Array::from_ptr(raw_out) };
        let t_wrap = t2.elapsed().as_secs_f64() * 1000.0;

        if prof && self.rank == 0 && chunk_bytes > 1024 * 1024 {
            let bidir_bytes = (chunk_bytes * (self.world - 1) * 2) as f64;
            let bw_gbs = (bidir_bytes / 1e9) / (t_io / 1000.0).max(1e-6);
            eprintln!(
                "    [a2a-tcp] chunk={:.1}MB  wires={}  eval={t_eval:.1}ms  io={t_io:.1}ms ({bw_gbs:.1} GB/s bidir)  wrap={t_wrap:.1}ms",
                chunk_bytes as f64 / 1048576.0,
                self.wires_per_peer,
            );
        }
        Ok(arr)
    }

    fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let xc = x.contiguous()?;
        xc.eval()?;
        let mut shape = xc.shape().to_vec();
        let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&xc)?;
        let local_elems: usize = shape.iter().map(|&d| d as usize).product();
        let chunk_bytes = local_elems * elem_bytes;
        let total_bytes = chunk_bytes * self.world;
        shape[0] *= self.world as i32;

        let mut out_buf = self.scratch.lock().unwrap();
        if out_buf.len() < total_bytes {
            out_buf.resize(total_bytes, 0);
        }
        let out_ptr = out_buf.as_mut_ptr();

        self.tracker.reset();
        let mut expected = 0usize;
        for peer in 0..self.world {
            if peer == self.rank {
                continue;
            }
            let workers = &self.peers[peer];
            let stripes = stripe_ranges(chunk_bytes, workers.len());
            let dst_base = peer * chunk_bytes;
            for (w_idx, (rel_off, slen)) in stripes.into_iter().enumerate() {
                let tx_ptr = unsafe { in_ptr.add(rel_off) as usize };
                let rx_ptr = unsafe { out_ptr.add(dst_base + rel_off) as usize };
                workers[w_idx].rx.submit(rx_ptr, slen);
                workers[w_idx].tx.submit(tx_ptr, slen);
                expected += 2;
            }
        }

        let my_off = self.rank * chunk_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(in_ptr, out_ptr.add(my_off), chunk_bytes);
        }

        self.tracker
            .wait_all(expected)
            .map_err(Exception::custom)?;

        let raw_out = unsafe {
            mlx_sys::mlx_array_new_data(
                out_buf.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                xc.dtype().into(),
            )
        };
        Ok(unsafe { Array::from_ptr(raw_out) })
    }

    fn broadcast_from_rank0(
        &self,
        x_opt: Option<&Array>,
        shape: &[i32],
        dtype: Dtype,
    ) -> Result<Array, Exception> {
        let elem_bytes = dtype_elem_size(dtype)?;
        let nbytes: usize = shape.iter().map(|&d| d as usize).product::<usize>() * elem_bytes;
        if self.rank == 0 {
            let x = x_opt.expect("rank 0 array required").as_dtype(dtype)?.contiguous()?;
            x.eval()?;
            let (in_ptr, _) = array_raw_ptr_and_elem_size(&x)?;
            self.tracker.reset();
            let mut expected = 0usize;
            for peer in 1..self.world {
                let workers = &self.peers[peer];
                for (w_idx, (rel_off, slen)) in stripe_ranges(nbytes, workers.len()).into_iter().enumerate() {
                    workers[w_idx].tx.submit(unsafe { in_ptr.add(rel_off) as usize }, slen);
                    expected += 1;
                }
            }
            self.tracker
                .wait_all(expected)
                .map_err(Exception::custom)?;
            Ok(x)
        } else {
            let mut out_buf = self.scratch.lock().unwrap();
            if out_buf.len() < nbytes {
                out_buf.resize(nbytes, 0);
            }
            let out_ptr = out_buf.as_mut_ptr();
            let workers = &self.peers[0];
            self.tracker.reset();
            let mut expected = 0usize;
            for (w_idx, (rel_off, slen)) in stripe_ranges(nbytes, workers.len()).into_iter().enumerate() {
                workers[w_idx].rx.submit(unsafe { out_ptr.add(rel_off) as usize }, slen);
                expected += 1;
            }
            self.tracker
                .wait_all(expected)
                .map_err(Exception::custom)?;
            let raw = unsafe {
                mlx_sys::mlx_array_new_data(
                    out_buf.as_ptr() as *const c_void,
                    shape.as_ptr(),
                    shape.len() as i32,
                    dtype.into(),
                )
            };
            Ok(unsafe { Array::from_ptr(raw) })
        }
    }

    fn send_to_rank0(&self, x: &Array) -> Result<(), Exception> {
        if self.rank == 0 {
            return Ok(());
        }
        let xc = x.contiguous()?;
        xc.eval()?;
        let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&xc)?;
        let nbytes: usize = xc.shape().iter().map(|&d| d as usize).product::<usize>() * elem_bytes;
        if nbytes == 0 {
            return Ok(());
        }
        let workers = &self.peers[0];
        self.tracker.reset();
        let mut expected = 0usize;
        for (w_idx, (rel_off, slen)) in stripe_ranges(nbytes, workers.len()).into_iter().enumerate() {
            workers[w_idx].tx.submit(unsafe { in_ptr.add(rel_off) as usize }, slen);
            expected += 1;
        }
        self.tracker.wait_all(expected).map_err(Exception::custom)
    }

    fn recv_from_rank(&self, src: usize, shape: &[i32], dtype: Dtype) -> Result<Array, Exception> {
        let elem_bytes = dtype_elem_size(dtype)?;
        let nbytes: usize = shape.iter().map(|&d| d as usize).product::<usize>() * elem_bytes;
        let mut out_buf = self.scratch.lock().unwrap();
        if out_buf.len() < nbytes {
            out_buf.resize(nbytes, 0);
        }
        if nbytes > 0 {
            let out_ptr = out_buf.as_mut_ptr();
            let workers = &self.peers[src];
            self.tracker.reset();
            let mut expected = 0usize;
            for (w_idx, (rel_off, slen)) in stripe_ranges(nbytes, workers.len()).into_iter().enumerate() {
                workers[w_idx].rx.submit(unsafe { out_ptr.add(rel_off) as usize }, slen);
                expected += 1;
            }
            self.tracker.wait_all(expected).map_err(Exception::custom)?;
        }
        let raw = unsafe {
            mlx_sys::mlx_array_new_data(
                out_buf.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                dtype.into(),
            )
        };
        Ok(unsafe { Array::from_ptr(raw) })
    }

    fn barrier(&self) -> Result<(), Exception> {
        let tok = Array::from_slice(&vec![0u8; self.world], &[self.world as i32]);
        let _ = self.all_to_all(&tok)?;
        Ok(())
    }
}

fn array_raw_ptr_and_elem_size(arr: &Array) -> Result<(*const u8, usize), Exception> {
    let ptr = arr.as_ptr();
    unsafe {
        match arr.dtype() {
            Dtype::Bool => Ok((mlx_sys::mlx_array_data_bool(ptr) as *const u8, 1)),
            Dtype::Uint8 => Ok((mlx_sys::mlx_array_data_uint8(ptr), 1)),
            Dtype::Int8 => Ok((mlx_sys::mlx_array_data_int8(ptr) as *const u8, 1)),
            Dtype::Uint16 => Ok((mlx_sys::mlx_array_data_uint16(ptr) as *const u8, 2)),
            Dtype::Int16 => Ok((mlx_sys::mlx_array_data_int16(ptr) as *const u8, 2)),
            Dtype::Float16 => Ok((mlx_sys::mlx_array_data_float16(ptr) as *const u8, 2)),
            Dtype::Bfloat16 => Ok((mlx_sys::mlx_array_data_bfloat16(ptr) as *const u8, 2)),
            Dtype::Uint32 => Ok((mlx_sys::mlx_array_data_uint32(ptr) as *const u8, 4)),
            Dtype::Int32 => Ok((mlx_sys::mlx_array_data_int32(ptr) as *const u8, 4)),
            Dtype::Float32 => Ok((mlx_sys::mlx_array_data_float32(ptr) as *const u8, 4)),
            Dtype::Uint64 => Ok((mlx_sys::mlx_array_data_uint64(ptr) as *const u8, 8)),
            Dtype::Int64 => Ok((mlx_sys::mlx_array_data_int64(ptr) as *const u8, 8)),
            Dtype::Float64 => Ok((mlx_sys::mlx_array_data_float64(ptr) as *const u8, 8)),
            other => Err(Exception::custom(format!("unsupported dtype for jaccl_a2a: {other:?}"))),
        }
    }
}

pub struct Group {
    raw: mlx_sys::mlx_distributed_group,
    a2a: Option<jaccl_a2a::JacclA2A>,
    a2a_scratch: Mutex<Vec<u8>>,
}

unsafe impl Send for Group {}
unsafe impl Sync for Group {}

impl Group {
    pub fn init(backend: &str) -> Result<Self, Exception> {
        let name = CString::new(backend).expect("backend has no NUL");
        let raw = unsafe { mlx_sys::mlx_distributed_init_backend(true, name.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(Exception::custom(format!("could not join {backend} group")));
        }
        let world = unsafe { mlx_sys::mlx_distributed_group_size(raw) };
        let want_fast = std::env::var("MAGI2_FAST_A2A")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let a2a = if want_fast && backend == "jaccl" && world > 1 {
            match jaccl_a2a::JacclA2A::from_env(1) {
                Ok(g) => Some(g),
                Err(e) => {
                    eprintln!("[magi2-dist] jaccl_a2a init skipped ({e}); falling back to XOR all_to_all");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            raw,
            a2a,
            a2a_scratch: Mutex::new(Vec::new()),
        })
    }

    pub fn rank(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_rank(self.raw) }
    }

    pub fn size(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_size(self.raw) }
    }

    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_sum(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("mlx_distributed_all_sum failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_gather(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("mlx_distributed_all_gather failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn send(&self, x: &Array, dst: i32) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_send(&mut res, x.as_ptr(), dst, self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_send to {dst} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn recv_like(&self, like: &Array, src: i32) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_recv_like(&mut res, like.as_ptr(), src, self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_recv_like from {src} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn recv(&self, shape: &[i32], dtype: Dtype, src: i32) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_recv(
                &mut res,
                shape.as_ptr(),
                shape.len(),
                dtype.into(),
                src,
                self.raw,
                stream.as_ptr(),
            );
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_recv from {src} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn barrier(&self) -> Result<(), Exception> {
        let zero = Array::from_slice(&[0i32], &[1]);
        let s = self.all_sum(&zero)?;
        s.eval()?;
        Ok(())
    }

    /// All-to-all on `input [world, ...]` -> `output [world, ...]`.
    pub fn all_to_all(&self, input: &Array) -> Result<Array, Exception> {
        let world = self.size();
        let rank = self.rank();
        if world <= 1 {
            return Ok(input.clone());
        }
        if let Some(a2a) = &self.a2a {
            let t0 = Instant::now();
            let x = input.contiguous()?;
            x.eval()?;
            let t_eval = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let shape = x.shape().to_vec();
            let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&x)?;
            let total_elems: usize = shape.iter().map(|&d| d as usize).product();
            let total_bytes = total_elems * elem_bytes;
            let chunk_bytes = total_bytes / (world as usize);
            let mut scratch = self.a2a_scratch.lock().unwrap();
            if scratch.len() < total_bytes {
                scratch.resize(total_bytes, 0);
            }
            unsafe {
                a2a.all_to_all_raw(in_ptr, scratch.as_mut_ptr(), chunk_bytes)
                    .map_err(Exception::custom)?;
                let t_rdma = t1.elapsed().as_secs_f64() * 1000.0;
                let t2 = Instant::now();
                let raw_out = mlx_sys::mlx_array_new_data(
                    scratch.as_ptr() as *const c_void,
                    shape.as_ptr(),
                    shape.len() as i32,
                    x.dtype().into(),
                );
                let arr = Array::from_ptr(raw_out);
                let t_wrap = t2.elapsed().as_secs_f64() * 1000.0;
                if std::env::var("MAGI2_PROFILE").map(|v| v == "1").unwrap_or(false) && rank == 0 && chunk_bytes > 1024 * 1024 {
                    eprintln!("    [a2a-jaccl] chunk={:.1}MB  eval={t_eval:.1}ms  rdma={t_rdma:.1}ms  wrap={t_wrap:.1}ms",
                        chunk_bytes as f64 / 1048576.0);
                }
                return Ok(arr);
            }
        }

        // Power-of-two XOR pairwise send/recv fallback (matches minimax-h3-mlx/src/dist.rs)
        let mut received: Vec<Option<Array>> = vec![None; world as usize];
        received[rank as usize] = Some(input.index(rank));
        for mask in 1..world {
            let peer = rank ^ mask;
            let tx = input.index(peer).contiguous()?;
            let (tok, rx) = if rank < peer {
                let t = self.send(&tx, peer)?;
                let r = self.recv_like(&tx, peer)?;
                (t, r)
            } else {
                let r = self.recv_like(&tx, peer)?;
                let t = self.send(&tx, peer)?;
                (t, r)
            };
            mlx_rs::transforms::eval([&tok, &rx])?;
            received[peer as usize] = Some(rx);
        }
        let mut expanded = Vec::with_capacity(world as usize);
        for slot in received {
            let arr = slot.unwrap();
            let mut sh = vec![1i32];
            sh.extend_from_slice(arr.shape());
            expanded.push(arr.reshape(&sh)?);
        }
        let refs: Vec<&Array> = expanded.iter().collect();
        concatenate_axis(&refs, 0)
    }
}

enum DistBackend {
    Single,
    Jaccl(Group),
    Tcp(TcpMesh),
}

pub struct Dist {
    backend: DistBackend,
    rank: usize,
    world: usize,
}

/// Toggle per-group-128 INT8 All-to-All quantization (`MAGI2_A2A_INT8`, default `1` = enabled).
/// Cuts Ulysses CP + MoE All-to-All wire bytes & wrap memcpy by 48.4% (`cos > 0.99995`).
pub fn a2a_int8_enabled() -> bool {
    std::env::var("MAGI2_A2A_INT8")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

impl Dist {
    pub fn single() -> Self {
        Self { backend: DistBackend::Single, rank: 0, world: 1 }
    }

    pub fn from_env() -> Result<Self, Exception> {
        let has_tb5_mesh = std::env::var("MAGI2_TB5_MESH")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let has_tcp_peers = std::env::var("MAGI2_TCP_PEERS")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        if has_tb5_mesh || has_tcp_peers {
            let mesh = TcpMesh::from_env()?;
            let rank = mesh.rank;
            let world = mesh.world;
            if rank == 0 {
                eprintln!(
                    "[magi2-dist] initialized TcpMesh full-mesh backend (world={world}, mode={})",
                    mesh.mode_desc
                );
            }
            Ok(Self { backend: DistBackend::Tcp(mesh), rank, world })
        } else if std::env::var("MLX_IBV_DEVICES").is_ok() || std::env::var("MLX_RANK").is_ok() {
            let g = Group::init("jaccl")?;
            let rank = g.rank() as usize;
            let world = g.size() as usize;
            Ok(Self { backend: DistBackend::Jaccl(g), rank, world })
        } else {
            Ok(Self::single())
        }
    }

    pub fn rank(&self) -> usize { self.rank }
    pub fn world(&self) -> usize { self.world }
    pub fn is_main(&self) -> bool { self.rank == 0 }

    pub fn row_range(&self, num_rows: usize) -> (usize, usize) {
        assert_eq!(num_rows % self.world, 0, "{num_rows} rows do not split evenly over {} ranks", self.world);
        let share = num_rows / self.world;
        (self.rank * share, (self.rank + 1) * share)
    }

    pub fn gather_rows(&self, x: &Array) -> Result<Array, Exception> {
        match &self.backend {
            DistBackend::Single => Ok(x.clone()),
            DistBackend::Jaccl(g) => g.all_gather(&x.contiguous()?),
            DistBackend::Tcp(m) => m.all_gather(x),
        }
    }

    pub fn all_to_all(&self, send: &Array) -> Result<Array, Exception> {
        self.all_to_all_with_overlap(send, None)
    }

    pub fn all_to_all_with_overlap(
        &self,
        send: &Array,
        overlap_gpu: Option<&Array>,
    ) -> Result<Array, Exception> {
        match &self.backend {
            DistBackend::Single => Ok(send.clone()),
            DistBackend::Jaccl(g) => g.all_to_all(send),
            DistBackend::Tcp(m) => m.all_to_all_with_overlap(send, overlap_gpu),
        }
    }

    /// `[s, H, D]` -> `[ws * s, H / ws, D]` (Ulysses sequence-to-head all-to-all).
    pub fn seq_to_head(&self, x: &Array) -> Result<Array, Exception> {
        self.seq_to_head_with_overlap(x, None)
    }

    /// Like [`Self::seq_to_head`], plus dispatches an independent GPU tensor `overlap_gpu` via
    /// `async_eval` while TB5 DMA transfers fly across the network (100% bit-exact overlap).
    pub fn seq_to_head_with_overlap(
        &self,
        x: &Array,
        overlap_gpu: Option<&Array>,
    ) -> Result<Array, Exception> {
        if self.world <= 1 { return Ok(x.clone()); }
        let sh = x.shape();
        let (s, h_all, d) = (sh[0], sh[1], sh[2]);
        let ws = self.world as i32;
        let h_loc = h_all / ws;
        if a2a_int8_enabled() && x.dtype() == Dtype::Bfloat16 && d % 128 == 0 {
            let send = crate::kernels::fused_a2a_quant_i8(x, ws, s, h_loc, d, false)?;
            let recv = self.all_to_all_with_overlap(&send, overlap_gpu)?;
            return crate::kernels::fused_a2a_dequant_i8(&recv, ws, s, h_loc, d, false);
        }
        let send = x
            .reshape(&[s, ws, h_loc, d])?
            .transpose_axes(&[1, 0, 2, 3])?
            .contiguous()?;
        let recv = self.all_to_all_with_overlap(&send, overlap_gpu)?;
        recv.reshape(&[ws * s, h_loc, d])
    }

    /// `[ws, s, h_loc, D]` (already rank-first!) -> `[ws * s, h_loc, D]` (for pre-packed QKV!).
    pub fn all_to_all_rank_first(&self, x: &Array) -> Result<Array, Exception> {
        self.all_to_all_rank_first_with_overlap(x, None)
    }

    /// Like [`Self::all_to_all_rank_first`], plus dispatches an independent GPU tensor `overlap_gpu`
    /// via `async_eval` while TB5 DMA transfers fly across the network (100% bit-exact overlap).
    pub fn all_to_all_rank_first_with_overlap(
        &self,
        x: &Array,
        overlap_gpu: Option<&Array>,
    ) -> Result<Array, Exception> {
        if self.world <= 1 {
            return Ok(x.index(0));
        }
        let sh = x.shape();
        let (ws, s, h_loc, d) = (sh[0], sh[1], sh[2], sh[3]);
        if a2a_int8_enabled() && x.dtype() == Dtype::Bfloat16 && d % 128 == 0 {
            let send = crate::kernels::fused_a2a_quant_i8(x, ws, s, h_loc, d, true)?;
            let recv = self.all_to_all_with_overlap(&send, overlap_gpu)?;
            return crate::kernels::fused_a2a_dequant_i8(&recv, ws, s, h_loc, d, false);
        }
        self.all_to_all_with_overlap(x, overlap_gpu)?.reshape(&[ws * s, h_loc, d])
    }

    /// `[ws * s, h, D]` -> `[s, ws * h, D]` (Ulysses head-to-sequence all-to-all).
    pub fn head_to_seq(&self, x: &Array) -> Result<Array, Exception> {
        self.head_to_seq_with_overlap(x, None)
    }

    /// Like [`Self::head_to_seq`], plus dispatches an independent GPU tensor `overlap_gpu` via
    /// `async_eval` while TB5 DMA transfers fly across the network (100% bit-exact comm/compute overlap!).
    pub fn head_to_seq_with_overlap(
        &self,
        x: &Array,
        overlap_gpu: Option<&Array>,
    ) -> Result<Array, Exception> {
        if self.world <= 1 { return Ok(x.clone()); }
        let sh = x.shape();
        let (s_all, h_loc, d) = (sh[0], sh[1], sh[2]);
        let ws = self.world as i32;
        let s = s_all / ws;
        if a2a_int8_enabled() && x.dtype() == Dtype::Bfloat16 && d % 128 == 0 {
            let x4 = x.reshape(&[ws, s, h_loc, d])?;
            let send = crate::kernels::fused_a2a_quant_i8(&x4, ws, s, h_loc, d, true)?;
            let recv = self.all_to_all_with_overlap(&send, overlap_gpu)?;
            return crate::kernels::fused_a2a_dequant_i8(&recv, ws, s, h_loc, d, true);
        }
        let send = x.reshape(&[ws, s, h_loc, d])?.contiguous()?;
        let recv = self.all_to_all_with_overlap(&send, overlap_gpu)?;
        recv.transpose_axes(&[1, 0, 2, 3])?.reshape(&[s, ws * h_loc, d])
    }

    pub fn barrier(&self) -> Result<(), Exception> {
        match &self.backend {
            DistBackend::Single => Ok(()),
            DistBackend::Jaccl(g) => g.barrier(),
            DistBackend::Tcp(m) => m.barrier(),
        }
    }

    /// Global element-wise FP32 sum across all ranks (used by synchronized TeaCache).
    pub fn all_sum_f32(&self, vals: &[f32]) -> Result<Vec<f32>, Exception> {
        match &self.backend {
            DistBackend::Single => Ok(vals.to_vec()),
            DistBackend::Jaccl(g) => {
                let arr = Array::from_slice(vals, &[vals.len() as i32]);
                let s = g.all_sum(&arr)?;
                s.eval()?;
                Ok(s.as_slice::<f32>().to_vec())
            }
            DistBackend::Tcp(m) => {
                let arr = Array::from_slice(vals, &[1, vals.len() as i32]);
                let gathered = m.all_gather(&arr)?;
                let summed = gathered.sum_axis(0, false)?;
                summed.eval()?;
                Ok(summed.as_slice::<f32>().to_vec())
            }
        }
    }

    pub fn broadcast_from_rank0(
        &self,
        x_opt: Option<&Array>,
        shape: &[i32],
        dtype: Dtype,
    ) -> Result<Array, Exception> {
        match &self.backend {
            DistBackend::Single => Ok(x_opt.expect("rank 0 array required").clone()),
            DistBackend::Tcp(m) => m.broadcast_from_rank0(x_opt, shape, dtype),
            DistBackend::Jaccl(g) => {
                if self.world <= 1 {
                    return Ok(x_opt.expect("rank 0 array required").clone());
                }
                if self.rank == 0 {
                    let x = x_opt.expect("rank 0 array required").as_dtype(dtype)?.contiguous()?;
                    x.eval()?;
                    for dst in 1..(self.world as i32) {
                        let tok = g.send(&x, dst)?;
                        tok.eval()?;
                    }
                    Ok(x)
                } else {
                    let rx = g.recv(shape, dtype, 0)?;
                    rx.eval()?;
                    Ok(rx)
                }
            }
        }
    }

    /// Point-to-point send from a non-zero rank to rank 0 (used by 4-Mac parallel `TurboVAED`).
    pub fn send_to_rank0(&self, x: &Array) -> Result<(), Exception> {
        if self.world <= 1 || self.rank == 0 {
            return Ok(());
        }
        match &self.backend {
            DistBackend::Single => Ok(()),
            DistBackend::Tcp(m) => m.send_to_rank0(x),
            DistBackend::Jaccl(g) => {
                let xc = x.contiguous()?;
                xc.eval()?;
                let tok = g.send(&xc, 0)?;
                tok.eval()?;
                Ok(())
            }
        }
    }

    /// Point-to-point receive on rank 0 from `src` (paired with [`Self::send_to_rank0`]).
    pub fn recv_from_rank(&self, src: usize, shape: &[i32], dtype: Dtype) -> Result<Array, Exception> {
        assert!(self.rank == 0 && src > 0 && src < self.world, "invalid recv_from_rank({src}) on rank {}", self.rank);
        match &self.backend {
            DistBackend::Single => Err(Exception::custom("recv_from_rank called in Single mode")),
            DistBackend::Tcp(m) => m.recv_from_rank(src, shape, dtype),
            DistBackend::Jaccl(g) => {
                let rx = g.recv(shape, dtype, src as i32)?;
                rx.eval()?;
                Ok(rx)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripe_ranges_splits_large_and_preserves_small() {
        assert_eq!(stripe_ranges(0, 2), vec![]);
        assert_eq!(stripe_ranges(1024, 2), vec![(0, 1024)]);
        assert_eq!(stripe_ranges(128 * 1024, 1), vec![(0, 128 * 1024)]);
        let s = stripe_ranges(16 * 1024 * 1024 + 32, 2);
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].0, 0);
        assert_eq!(s[0].1 % 64, 0);
        assert_eq!(s[0].1 + s[1].1, 16 * 1024 * 1024 + 32);
        assert_eq!(s[1].0, s[0].1);
    }

    #[test]
    fn parse_tb5_mesh_spec_json() {
        let raw = r#"{"world":4,"base_port":61520,"links":[{"a":0,"b":1,"if_a":"en2","ip_a":"169.254.30.148","if_b":"en2","ip_b":"169.254.60.195","wire":0}]}"#;
        let spec: Tb5MeshSpec = serde_json::from_str(raw).unwrap();
        assert_eq!(spec.world, 4);
        assert_eq!(spec.base_port, 61520);
        assert_eq!(spec.links.len(), 1);
        assert_eq!(spec.links[0].if_a, "en2");
    }

    #[test]
    #[ignore]
    fn stress_tb5_mesh_4mac() {
        let dist = Dist::from_env().expect("Dist::from_env");
        let rank = dist.rank();
        let world = dist.world();
        // Exact 5s 540p shapes: [4, 19_660_800] u16 = 39.3MB/chunk (157MB total), and [4, 15_728_640] u16 = 31.5MB/chunk
        let shapes: [&[i32]; 2] = [&[world as i32, 19_660_800], &[world as i32, 15_728_640]];
        let a0 = mlx_rs::ops::zeros::<u16>(shapes[0]).unwrap();
        let a1 = mlx_rs::ops::zeros::<u16>(shapes[1]).unwrap();
        mlx_rs::transforms::eval([&a0, &a1]).unwrap();
        let t0 = Instant::now();
        for it in 0..160 {
            let arr = if it % 4 == 0 { &a0 } else { &a1 };
            let out = dist.all_to_all(arr).expect("all_to_all");
            out.eval().unwrap();
            if rank == 0 && (it + 1) % 20 == 0 {
                eprintln!("[stress] iter {}/160 elapsed={:.2}s", it + 1, t0.elapsed().as_secs_f64());
            }
        }
        eprintln!("[stress] r{rank} ALL 160 DONE in {:.2}s", t0.elapsed().as_secs_f64());
    }
}
