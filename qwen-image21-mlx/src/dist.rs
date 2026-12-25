//! Native C++ dual-wire Thunderbolt 5 RDMA distributed collectives (`jaccl-a2a`)
//! for 4-Mac Apple Silicon `Qwen-Image-2.1`.

use std::ffi::c_void;
use std::sync::Mutex;

use mlx_rs::{error::Exception, Array, Dtype};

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

fn dtype_elem_size(dt: Dtype) -> Result<usize, Exception> {
    match dt {
        Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => Ok(1),
        Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => Ok(2),
        Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => Ok(4),
        Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 => Ok(8),
        other => Err(Exception::custom(format!("unsupported dtype: {other:?}"))),
    }
}

/// Distributed handle: runs identically on 1 Mac (`None`) or 2/4 Macs (`Some(JacclA2A)`).
pub struct Dist {
    inner: Option<jaccl_a2a::JacclA2A>,
    scratch: Mutex<Vec<u8>>,
}

impl Dist {
    pub fn single() -> Self {
        Self {
            inner: None,
            scratch: Mutex::new(Vec::new()),
        }
    }

    pub fn from_env() -> Result<Self, Exception> {
        if std::env::var("MLX_RANK").is_ok() || std::env::var("JACCL_RANK").is_ok() {
            let g = jaccl_a2a::JacclA2A::from_env(0).map_err(Exception::custom)?;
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

    /// Native C++ dual-wire concurrent All-to-All (`90.5 GB/s` across 4 Macs).
    /// Input/output shape: `[world, ...]`.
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

    /// Concurrent dual-wire All-Gather along axis 0: `[N, ...]` -> `[world * N, ...]`.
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

    /// Concurrent dual-wire Broadcast from rank 0 to all peers (`~18 GB/s`).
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
            let x = x_opt.expect("rank 0 array required").as_dtype(dtype)?.contiguous()?;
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

    /// Broadcast a raw byte slice from rank 0 to all peers (used for metadata/configs).
    pub fn broadcast_bytes_from_rank0(&self, data: &mut [u8]) -> Result<(), Exception> {
        if let Some(g) = &self.inner {
            g.broadcast(data, 0).map_err(Exception::custom)?;
        }
        Ok(())
    }

    /// Send raw bytes to `dst`.
    pub fn send_bytes(&self, data: &[u8], dst: usize) -> Result<(), Exception> {
        if let Some(g) = &self.inner {
            g.send(data, dst).map_err(Exception::custom)?;
        }
        Ok(())
    }

    /// Receive raw bytes from `src`.
    pub fn recv_bytes(&self, data: &mut [u8], src: usize) -> Result<(), Exception> {
        if let Some(g) = &self.inner {
            g.recv(data, src).map_err(Exception::custom)?;
        }
        Ok(())
    }
}
