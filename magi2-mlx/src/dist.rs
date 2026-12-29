//! 4-Mac Thunderbolt 5 RDMA distributed collectives for MAGI-2 (Ulysses CP + EP=4).
//!
//! Directly mirrors `SandAI-org/MAGI-2/inference/infra/parallel.py`:
//!   - `seq_to_head`: `[s, H, D]` -> `[ws * s, H / ws, D]` via JACCL `all_to_all`
//!   - `head_to_seq`: `[ws * s, h, D]` -> `[s, ws * h, D]` via JACCL `all_to_all`
//!   - `gather_rows`: `[s, ...]` -> `[ws * s, ...]` via JACCL `all_gather`
//!   - `broadcast_from_rank0` & `barrier`

use std::ffi::{c_void, CString};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype, Stream,
};

fn dtype_elem_size(dt: Dtype) -> Result<usize, Exception> {
    match dt {
        Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => Ok(1),
        Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => Ok(2),
        Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => Ok(4),
        Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 => Ok(8),
        other => Err(Exception::custom(format!("unsupported dtype: {other:?}"))),
    }
}

/// Full-mesh TCP collective backend (`MAGI2_TCP_PEERS=ip0:p0,ip1:p1,...`) for running 4-Mac
/// MAGI-2 alongside live RDMA daemons when hardware TB5 RDMA queue pairs are saturated.
pub struct TcpMesh {
    rank: usize,
    world: usize,
    /// Per-peer `(tx, rx)` cloned TCP streams (`None` for self).
    tx: Vec<Option<Mutex<TcpStream>>>,
    rx: Vec<Option<Mutex<TcpStream>>>,
    scratch: Mutex<Vec<u8>>,
}

impl TcpMesh {
    pub fn from_env() -> Result<Self, Exception> {
        let rank: usize = std::env::var("MLX_RANK")
            .map_err(|_| Exception::custom("MLX_RANK not set for TcpMesh"))?
            .parse()
            .map_err(|e| Exception::custom(format!("invalid MLX_RANK: {e}")))?;
        let peers_str = std::env::var("MAGI2_TCP_PEERS")
            .map_err(|_| Exception::custom("MAGI2_TCP_PEERS not set"))?;
        let peers: Vec<&str> = peers_str.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let world = peers.len();
        if rank >= world || world < 2 {
            return Err(Exception::custom(format!("invalid TcpMesh rank={rank} world={world}")));
        }

        let port = peers[rank]
            .rsplit(':')
            .next()
            .ok_or_else(|| Exception::custom(format!("missing port in {}", peers[rank])))?;
        let listener = TcpListener::bind(format!("0.0.0.0:{port}"))
            .map_err(|e| Exception::custom(format!("TcpMesh bind 0.0.0.0:{port}: {e}")))?;

        let mut tx: Vec<Option<Mutex<TcpStream>>> = (0..world).map(|_| None).collect();
        let mut rx: Vec<Option<Mutex<TcpStream>>> = (0..world).map(|_| None).collect();

        // Connect to all peers with smaller rank; accept from all peers with larger rank.
        let need_accept = world - 1 - rank;
        let accept_handle = std::thread::spawn(move || -> Result<Vec<(usize, TcpStream)>, String> {
            let mut accepted = Vec::with_capacity(need_accept);
            for _ in 0..need_accept {
                let (mut stream, _) = listener.accept().map_err(|e| format!("accept: {e}"))?;
                stream.set_nodelay(true).ok();
                let mut hdr = [0u8; 4];
                stream.read_exact(&mut hdr).map_err(|e| format!("read peer rank: {e}"))?;
                let pr = u32::from_le_bytes(hdr) as usize;
                accepted.push((pr, stream));
            }
            Ok(accepted)
        });

        let deadline = Instant::now() + Duration::from_secs(45);
        for peer in 0..rank {
            let addr = peers[peer];
            let mut stream = loop {
                match TcpStream::connect(addr) {
                    Ok(s) => break s,
                    Err(e) => {
                        if Instant::now() >= deadline {
                            return Err(Exception::custom(format!("TcpMesh connect {addr} timed out: {e}")));
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            };
            stream.set_nodelay(true).ok();
            stream
                .write_all(&(rank as u32).to_le_bytes())
                .map_err(|e| Exception::custom(format!("write rank hdr to {addr}: {e}")))?;
            let rx_s = stream
                .try_clone()
                .map_err(|e| Exception::custom(format!("clone tcp stream: {e}")))?;
            tx[peer] = Some(Mutex::new(stream));
            rx[peer] = Some(Mutex::new(rx_s));
        }

        let accepted = accept_handle
            .join()
            .map_err(|_| Exception::custom("accept thread panicked"))?
            .map_err(Exception::custom)?;
        for (peer, stream) in accepted {
            let rx_s = stream
                .try_clone()
                .map_err(|e| Exception::custom(format!("clone tcp stream: {e}")))?;
            tx[peer] = Some(Mutex::new(stream));
            rx[peer] = Some(Mutex::new(rx_s));
        }

        Ok(Self {
            rank,
            world,
            tx,
            rx,
            scratch: Mutex::new(Vec::new()),
        })
    }

    fn all_to_all(&self, input: &Array) -> Result<Array, Exception> {
        let x = input.contiguous()?;
        x.eval()?;
        let shape = x.shape().to_vec();
        let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&x)?;
        let total_elems: usize = shape.iter().map(|&d| d as usize).product();
        let total_bytes = total_elems * elem_bytes;
        let chunk_bytes = total_bytes / self.world;

        let mut out_buf = self.scratch.lock().unwrap();
        if out_buf.len() < total_bytes {
            out_buf.resize(total_bytes, 0);
        }
        let in_slice = unsafe { std::slice::from_raw_parts(in_ptr, total_bytes) };
        let my_off = self.rank * chunk_bytes;
        out_buf[my_off..my_off + chunk_bytes].copy_from_slice(&in_slice[my_off..my_off + chunk_bytes]);

        // Split out_buf into disjoint mutable chunks per peer so threads can fill them simultaneously.
        let mut peer_slices: Vec<(usize, &mut [u8])> = out_buf[..total_bytes]
            .chunks_mut(chunk_bytes)
            .enumerate()
            .filter(|(p, _)| *p != self.rank)
            .collect();

        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            for peer in 0..self.world {
                if peer == self.rank {
                    continue;
                }
                let tx_m = self.tx[peer].as_ref().unwrap();
                let src = &in_slice[peer * chunk_bytes..(peer + 1) * chunk_bytes];
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut st = tx_m.lock().unwrap();
                    if let Err(e) = st.write_all(src) {
                        *err_ref.lock().unwrap() = Some(format!("tcp tx to peer {peer}: {e}"));
                    }
                });
            }
            for (peer, dst) in peer_slices.iter_mut() {
                let p = *peer;
                let rx_m = self.rx[p].as_ref().unwrap();
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut st = rx_m.lock().unwrap();
                    if let Err(e) = st.read_exact(dst) {
                        *err_ref.lock().unwrap() = Some(format!("tcp rx from peer {p}: {e}"));
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(Exception::custom(e));
        }
        let raw_out = unsafe {
            mlx_sys::mlx_array_new_data(
                out_buf.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                x.dtype().into(),
            )
        };
        Ok(unsafe { Array::from_ptr(raw_out) })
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

        let in_slice = unsafe { std::slice::from_raw_parts(in_ptr, chunk_bytes) };
        let mut out_buf = vec![0u8; total_bytes];
        out_buf[self.rank * chunk_bytes..(self.rank + 1) * chunk_bytes].copy_from_slice(in_slice);

        let mut peer_slices: Vec<(usize, &mut [u8])> = out_buf
            .chunks_mut(chunk_bytes)
            .enumerate()
            .filter(|(p, _)| *p != self.rank)
            .collect();

        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            for peer in 0..self.world {
                if peer == self.rank {
                    continue;
                }
                let tx_m = self.tx[peer].as_ref().unwrap();
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut st = tx_m.lock().unwrap();
                    if let Err(e) = st.write_all(in_slice) {
                        *err_ref.lock().unwrap() = Some(format!("tcp gather tx peer {peer}: {e}"));
                    }
                });
            }
            for (peer, dst) in peer_slices.iter_mut() {
                let p = *peer;
                let rx_m = self.rx[p].as_ref().unwrap();
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut st = rx_m.lock().unwrap();
                    if let Err(e) = st.read_exact(dst) {
                        *err_ref.lock().unwrap() = Some(format!("tcp gather rx peer {p}: {e}"));
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(Exception::custom(e));
        }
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
            let slice = unsafe { std::slice::from_raw_parts(in_ptr, nbytes) };
            let err_slot: Mutex<Option<String>> = Mutex::new(None);
            std::thread::scope(|s| {
                for peer in 1..self.world {
                    let tx_m = self.tx[peer].as_ref().unwrap();
                    let err_ref = &err_slot;
                    s.spawn(move || {
                        let mut st = tx_m.lock().unwrap();
                        if let Err(e) = st.write_all(slice) {
                            *err_ref.lock().unwrap() = Some(format!("tcp bcast tx peer {peer}: {e}"));
                        }
                    });
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(Exception::custom(e));
            }
            Ok(x)
        } else {
            let mut buf = vec![0u8; nbytes];
            let mut st = self.rx[0].as_ref().unwrap().lock().unwrap();
            st.read_exact(&mut buf)
                .map_err(|e| Exception::custom(format!("tcp bcast rx from rank 0: {e}")))?;
            let raw = unsafe {
                mlx_sys::mlx_array_new_data(
                    buf.as_ptr() as *const c_void,
                    shape.as_ptr(),
                    shape.len() as i32,
                    dtype.into(),
                )
            };
            Ok(unsafe { Array::from_ptr(raw) })
        }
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

impl Dist {
    pub fn single() -> Self {
        Self { backend: DistBackend::Single, rank: 0, world: 1 }
    }

    pub fn from_env() -> Result<Self, Exception> {
        if std::env::var("MAGI2_TCP_PEERS").is_ok() {
            let mesh = TcpMesh::from_env()?;
            let rank = mesh.rank;
            let world = mesh.world;
            if rank == 0 {
                eprintln!("[magi2-dist] initialized TcpMesh full-mesh backend (world={world})");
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

    fn all_to_all(&self, send: &Array) -> Result<Array, Exception> {
        match &self.backend {
            DistBackend::Single => Ok(send.clone()),
            DistBackend::Jaccl(g) => g.all_to_all(send),
            DistBackend::Tcp(m) => m.all_to_all(send),
        }
    }

    /// `[s, H, D]` -> `[ws * s, H / ws, D]` (Ulysses sequence-to-head all-to-all).
    pub fn seq_to_head(&self, x: &Array) -> Result<Array, Exception> {
        if self.world <= 1 { return Ok(x.clone()); }
        let sh = x.shape();
        let (s, h_all, d) = (sh[0], sh[1], sh[2]);
        let ws = self.world as i32;
        let h_loc = h_all / ws;
        let send = x
            .reshape(&[s, ws, h_loc, d])?
            .transpose_axes(&[1, 0, 2, 3])?
            .contiguous()?;
        let recv = self.all_to_all(&send)?;
        recv.reshape(&[ws * s, h_loc, d])
    }

    /// `[ws * s, h, D]` -> `[s, ws * h, D]` (Ulysses head-to-sequence all-to-all).
    pub fn head_to_seq(&self, x: &Array) -> Result<Array, Exception> {
        if self.world <= 1 { return Ok(x.clone()); }
        let sh = x.shape();
        let (s_all, h_loc, d) = (sh[0], sh[1], sh[2]);
        let ws = self.world as i32;
        let s = s_all / ws;
        let send = x.reshape(&[ws, s, h_loc, d])?.contiguous()?;
        let recv = self.all_to_all(&send)?;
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
}
