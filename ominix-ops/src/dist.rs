//! Unified distributed primitives for Apple Silicon MLX clusters:
//!
//! 1. [`Group`]: MLX native JACCL / Ring collective handle (`all_sum`, `all_gather`,
//!    `maybe_all_sum`, `maybe_all_gather`) — replaces duplicated `dist.rs` across
//!    `deepseek-v41-mlx`, `glm53-mlx`, and `mistral5-mlx`.
//! 2. [`SpDist`] (feature `jaccl-a2a`): Native C++ dual-wire concurrent TB5 RDMA
//!    `all_to_all` (`90.5 GB/s`), `all_gather`, `broadcast_from_rank0` (`~18 GB/s`),
//!    and `barrier` for Ulysses SP DiTs (`minimax-h3-mlx`, `qwen-image21-mlx`).
//! 3. [`CtrlChan`]: Zero-CPU-idle blocking `TCP_NODELAY` JSON job channel between Rank 0
//!    and worker ranks for resident cluster daemons (eliminates 100% idle RDMA poll spin).

use std::ffi::CString;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

#[cfg(feature = "jaccl-a2a")]
use mlx_rs::Dtype;
use mlx_rs::{error::Exception, Array, Stream};
use serde::{de::DeserializeOwned, Serialize};

// ============================================================================
// 1. MLX native distributed Group (JACCL / Ring TP collectives)
// ============================================================================

pub struct Group {
    raw: mlx_sys::mlx_distributed_group,
}

// MLX distributed group handle is safe to move to the GPU scheduler thread.
unsafe impl Send for Group {}

impl Group {
    /// Join the MLX distributed group over `backend` (`"jaccl"` for TB5 RDMA, `"ring"` for TCP).
    pub fn init(backend: &str) -> Result<Self, Exception> {
        let name = CString::new(backend).expect("backend has no NUL");
        let raw = unsafe { mlx_sys::mlx_distributed_init_backend(true, name.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(Exception::custom(format!(
                "failed to join distributed group ({backend})"
            )));
        }
        Ok(Self { raw })
    }

    /// Initialize only if `MLX_RANK` is set; returns `Ok(None)` for single-Mac runs.
    /// Reads backend name from `backend_env` (falling back to `"jaccl"`).
    pub fn init_if_distributed(backend_env: &str) -> Result<Option<Self>, Exception> {
        if std::env::var("MLX_RANK").is_err() {
            return Ok(None);
        }
        let backend = std::env::var(backend_env).unwrap_or_else(|_| "jaccl".to_string());
        Ok(Some(Self::init(&backend)?))
    }

    pub fn rank(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_rank(self.raw) }
    }

    pub fn size(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_size(self.raw) }
    }

    /// Element-wise `all_sum` across all ranks (executes on MLX CPU collective stream).
    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status =
                mlx_sys::mlx_distributed_all_sum(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("distributed all_sum failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    /// `all_gather` along axis 0: `[N, ...]` -> `[size * N, ...]`.
    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_gather(
                &mut res,
                x.as_ptr(),
                self.raw,
                stream.as_ptr(),
            );
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("distributed all_gather failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_distributed_group_free(self.raw) };
    }
}

pub fn maybe_all_sum(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_sum(&x),
        _ => Ok(x),
    }
}

pub fn maybe_all_gather(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_gather(&x),
        _ => Ok(x),
    }
}

// ============================================================================
// 2. Native C++ dual-wire concurrent TB5 RDMA SpDist (via jaccl-a2a)
// ============================================================================

#[cfg(feature = "jaccl-a2a")]
mod sp_dist_impl {
    use std::ffi::c_void;
    use std::sync::Mutex;

    use super::*;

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
                other => Err(Exception::custom(format!(
                    "unsupported dtype for jaccl_a2a: {other:?}"
                ))),
            }
        }
    }

    fn dtype_elem_size(dt: Dtype) -> Result<usize, Exception> {
        match dt {
            Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => Ok(1),
            Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => Ok(2),
            Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => Ok(4),
            Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 => Ok(8),
            other => Err(Exception::custom(format!("unsupported dtype: {other:?}"))),
        }
    }

    /// Dual-wire concurrent TB5 RDMA handle (`jaccl-a2a`) supporting 1-Mac (`None`) or 2/4-Mac runs.
    pub struct SpDist {
        inner: Option<jaccl_a2a::JacclA2A>,
        scratch: Mutex<Vec<u8>>,
    }

    impl SpDist {
        pub fn single() -> Self {
            Self {
                inner: None,
                scratch: Mutex::new(Vec::new()),
            }
        }

        pub fn from_env() -> Result<Self, Exception> {
            Self::from_env_offset(0)
        }

        pub fn from_env_offset(port_offset: i32) -> Result<Self, Exception> {
            if std::env::var("MLX_RANK").is_ok() || std::env::var("JACCL_RANK").is_ok() {
                let g = jaccl_a2a::JacclA2A::from_env(port_offset).map_err(Exception::custom)?;
                Ok(Self {
                    inner: Some(g),
                    scratch: Mutex::new(Vec::new()),
                })
            } else {
                Ok(Self::single())
            }
        }

        pub fn rank(&self) -> usize {
            self.inner.as_ref().map(|g| g.rank()).unwrap_or(0)
        }

        pub fn world(&self) -> usize {
            self.inner.as_ref().map(|g| g.world()).unwrap_or(1)
        }

        pub fn is_distributed(&self) -> bool {
            self.world() > 1
        }

        pub fn barrier(&self) -> Result<(), Exception> {
            if let Some(g) = &self.inner {
                g.barrier().map_err(Exception::custom)?;
            }
            Ok(())
        }

        /// Dual-wire concurrent All-to-All (`[world, ...]`).
        pub fn all_to_all(&self, input: &Array) -> Result<Array, Exception> {
            let Some(g) = &self.inner else {
                return Ok(input.clone());
            };
            let world = g.world();
            if world <= 1 {
                return Ok(input.clone());
            }
            let input_c = input.contiguous()?;
            input_c.eval()?;
            let shape = input_c.shape();
            if shape.is_empty() || shape[0] as usize != world {
                return Err(Exception::custom(format!(
                    "all_to_all expects leading dim == world ({world}), got {shape:?}"
                )));
            }
            let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&input_c)?;
            let total_elems: usize = shape.iter().map(|&d| d as usize).product();
            let total_bytes = total_elems * elem_bytes;
            let chunk_bytes = total_bytes / world;

            let mut scratch = self.scratch.lock().unwrap();
            if scratch.len() < total_bytes {
                scratch.resize(total_bytes, 0);
            }
            unsafe {
                g.all_to_all_raw(in_ptr, scratch.as_mut_ptr(), chunk_bytes)
                    .map_err(Exception::custom)?;
                let raw_out = mlx_sys::mlx_array_new_data(
                    scratch.as_ptr() as *const c_void,
                    shape.as_ptr(),
                    shape.len() as i32,
                    input_c.dtype().into(),
                );
                Ok(Array::from_ptr(raw_out))
            }
        }

        /// Dual-wire concurrent All-Gather along axis 0: `[N, ...]` -> `[world * N, ...]`.
        pub fn all_gather(&self, input: &Array) -> Result<Array, Exception> {
            let Some(g) = &self.inner else {
                return Ok(input.clone());
            };
            let world = g.world();
            if world <= 1 {
                return Ok(input.clone());
            }
            let input_c = input.contiguous()?;
            input_c.eval()?;
            let shape = input_c.shape();
            let (in_ptr, elem_bytes) = array_raw_ptr_and_elem_size(&input_c)?;
            let chunk_elems: usize = shape.iter().map(|&d| d as usize).product();
            let chunk_bytes = chunk_elems * elem_bytes;
            let total_bytes = chunk_bytes * world;

            let mut out_shape: Vec<i32> = shape.to_vec();
            out_shape[0] *= world as i32;

            let mut scratch = self.scratch.lock().unwrap();
            if scratch.len() < total_bytes {
                scratch.resize(total_bytes, 0);
            }
            unsafe {
                let in_slice = std::slice::from_raw_parts(in_ptr, chunk_bytes);
                g.all_gather(in_slice, &mut scratch[..total_bytes])
                    .map_err(Exception::custom)?;
                let raw_out = mlx_sys::mlx_array_new_data(
                    scratch.as_ptr() as *const c_void,
                    out_shape.as_ptr(),
                    out_shape.len() as i32,
                    input_c.dtype().into(),
                );
                Ok(Array::from_ptr(raw_out))
            }
        }

        /// Dual-wire concurrent Broadcast from Rank 0 (`~18 GB/s`).
        pub fn broadcast_from_rank0(
            &self,
            x_opt: Option<&Array>,
            shape: &[i32],
            dtype: Dtype,
        ) -> Result<Array, Exception> {
            let Some(g) = &self.inner else {
                return Ok(x_opt.expect("rank 0 array required").as_dtype(dtype)?);
            };
            if g.world() <= 1 {
                return Ok(x_opt.expect("rank 0 array required").as_dtype(dtype)?);
            }
            let elem_bytes = dtype_elem_size(dtype)?;
            let total_elems: usize = shape.iter().map(|&d| d as usize).product();
            let total_bytes = total_elems * elem_bytes;

            let mut scratch = self.scratch.lock().unwrap();
            if scratch.len() < total_bytes {
                scratch.resize(total_bytes, 0);
            }
            if g.rank() == 0 {
                let x = x_opt
                    .expect("rank 0 array required")
                    .as_dtype(dtype)?
                    .contiguous()?;
                x.eval()?;
                let (in_ptr, _) = array_raw_ptr_and_elem_size(&x)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(in_ptr, scratch.as_mut_ptr(), total_bytes);
                }
                g.broadcast(&mut scratch[..total_bytes], 0)
                    .map_err(Exception::custom)?;
                Ok(x)
            } else {
                g.broadcast(&mut scratch[..total_bytes], 0)
                    .map_err(Exception::custom)?;
                unsafe {
                    let raw_out = mlx_sys::mlx_array_new_data(
                        scratch.as_ptr() as *const c_void,
                        shape.as_ptr(),
                        shape.len() as i32,
                        dtype.into(),
                    );
                    Ok(Array::from_ptr(raw_out))
                }
            }
        }

        pub fn broadcast_bytes_from_rank0(&self, data: &mut [u8]) -> Result<(), Exception> {
            if let Some(g) = &self.inner {
                g.broadcast(data, 0).map_err(Exception::custom)?;
            }
            Ok(())
        }

        pub fn send_bytes(&self, data: &[u8], dst: usize) -> Result<(), Exception> {
            if let Some(g) = &self.inner {
                g.send(data, dst).map_err(Exception::custom)?;
            }
            Ok(())
        }

        pub fn recv_bytes(&self, data: &mut [u8], src: usize) -> Result<(), Exception> {
            if let Some(g) = &self.inner {
                g.recv(data, src).map_err(Exception::custom)?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "jaccl-a2a")]
pub use sp_dist_impl::SpDist;

// ============================================================================
// 3. Zero-CPU-idle blocking TCP_NODELAY control channel for resident daemons
// ============================================================================

/// Blocking `TCP_NODELAY` control channel between Rank 0 and worker ranks `1..world`.
/// Workers sleep inside `read_exact` (`0.00%` idle CPU) rather than busy-spinning RDMA `poll()`.
pub enum CtrlChan {
    Master(Vec<TcpStream>),
    Worker(TcpStream),
    Single,
}

impl CtrlChan {
    pub fn connect(
        rank: usize,
        world: usize,
        coord_host: &str,
        ctrl_port: u16,
    ) -> Result<Self, Exception> {
        if world <= 1 {
            return Ok(Self::Single);
        }
        if rank == 0 {
            let listener = TcpListener::bind(("0.0.0.0", ctrl_port))
                .map_err(|e| Exception::custom(format!("bind ctrl :{ctrl_port}: {e}")))?;
            let mut peers = Vec::with_capacity(world - 1);
            for _ in 1..world {
                let (s, _) = listener
                    .accept()
                    .map_err(|e| Exception::custom(format!("accept ctrl peer: {e}")))?;
                let _ = s.set_nodelay(true);
                peers.push(s);
            }
            Ok(Self::Master(peers))
        } else {
            for attempt in 0..200 {
                match TcpStream::connect((coord_host, ctrl_port)) {
                    Ok(s) => {
                        let _ = s.set_nodelay(true);
                        return Ok(Self::Worker(s));
                    }
                    Err(_) if attempt < 199 => std::thread::sleep(Duration::from_millis(50)),
                    Err(e) => {
                        return Err(Exception::custom(format!(
                            "connect ctrl {coord_host}:{ctrl_port}: {e}"
                        )))
                    }
                }
            }
            unreachable!()
        }
    }

    pub fn send_job<T: Serialize>(&mut self, job: &T) -> Result<(), Exception> {
        if let Self::Master(peers) = self {
            let bytes = serde_json::to_vec(job)
                .map_err(|e| Exception::custom(format!("serialize ctrl job: {e}")))?;
            let len_b = (bytes.len() as u32).to_le_bytes();
            for p in peers.iter_mut() {
                p.write_all(&len_b)
                    .and_then(|_| p.write_all(&bytes))
                    .and_then(|_| p.flush())
                    .map_err(|e| Exception::custom(format!("send ctrl job: {e}")))?;
            }
        }
        Ok(())
    }

    pub fn recv_job<T: DeserializeOwned>(&mut self) -> Result<T, Exception> {
        match self {
            Self::Worker(s) => {
                let mut len_b = [0u8; 4];
                s.read_exact(&mut len_b)
                    .map_err(|e| Exception::custom(format!("recv ctrl len: {e}")))?;
                let len = u32::from_le_bytes(len_b) as usize;
                let mut buf = vec![0u8; len];
                s.read_exact(&mut buf)
                    .map_err(|e| Exception::custom(format!("recv ctrl payload: {e}")))?;
                serde_json::from_slice(&buf)
                    .map_err(|e| Exception::custom(format!("parse ctrl job: {e}")))
            }
            _ => Err(Exception::custom("recv_job called on non-worker CtrlChan")),
        }
    }
}
