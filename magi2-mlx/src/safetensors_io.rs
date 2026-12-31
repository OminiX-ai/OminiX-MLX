//! Zero-spike POSIX `pread` safetensors loader for huge checkpoints (`model-00001-of-00037.safetensors`,
//! 34.81 GiB). Reads one tensor at a time on demand so quantizing to Q8 or loading a subset of layers
//! never spikes unified memory across the 4-Mac cluster.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;
use std::path::Path;

use mlx_rs::{error::Exception, Array, Dtype};
use serde::Deserialize;

#[cfg(target_os = "macos")]
const F_NOCACHE: c_int = 48;

#[cfg(target_os = "macos")]
extern "C" {
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

/// Minimum tensor byte size that routes through macOS `F_NOCACHE` (`MAGI2_NOCACHE_MIN_MB`,
/// default `1` MiB; set `0` to disable). Bypassing the OS unified buffer cache (UBC) for
/// `>= 1 MiB` tensors eliminates ~102 GB/Mac of duplicate file-page-cache RAM pressure when
/// loading 40-layer MAGI-2 shards (`ep4/` + `model-00001`), while keeping `< 1 MiB` small
/// tensors on the cached fd so kernel read-ahead stays fast.
fn nocache_min_bytes() -> Option<usize> {
    let mb: usize = std::env::var("MAGI2_NOCACHE_MIN_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(1);
    if mb == 0 {
        None
    } else {
        Some(mb.saturating_mul(1024 * 1024))
    }
}

#[derive(Debug, Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<i32>,
    data_offsets: [u64; 2],
}

pub struct SafetensorsFile {
    file: File,
    nocache_file: Option<File>,
    nocache_min: Option<usize>,
    data_base: u64,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Exception> {
        let p = path.as_ref();
        let mut file = File::open(p)
            .map_err(|e| Exception::custom(format!("open {}: {e}", p.display())))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| Exception::custom(format!("read safetensors header len: {e}")))?;
        let header_len = u64::from_le_bytes(len_buf);
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| Exception::custom(format!("read safetensors header: {e}")))?;

        let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
            .map_err(|e| Exception::custom(format!("parse safetensors header JSON: {e}")))?;
        let mut tensors = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if k == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(v)
                .map_err(|e| Exception::custom(format!("parse tensor meta {k}: {e}")))?;
            tensors.insert(k, meta);
        }

        let nocache_min = nocache_min_bytes();
        #[cfg(target_os = "macos")]
        let nocache_file = if nocache_min.is_some() {
            match File::open(p) {
                Ok(nc) => {
                    let rc = unsafe { fcntl(nc.as_raw_fd(), F_NOCACHE, 1 as c_int) };
                    if rc == 0 { Some(nc) } else { None }
                }
                Err(_) => None,
            }
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let nocache_file: Option<File> = None;

        Ok(Self {
            file,
            nocache_file,
            nocache_min,
            data_base: 8 + header_len,
            tensors,
        })
    }

    pub fn load(&self, key: &str) -> Result<Array, Exception> {
        let meta = self
            .tensors
            .get(key)
            .ok_or_else(|| Exception::custom(format!("missing tensor: {key}")))?;
        let dtype = match meta.dtype.as_str() {
            "BF16" => Dtype::Bfloat16,
            "F32" => Dtype::Float32,
            "F16" => Dtype::Float16,
            "U32" => Dtype::Uint32,
            "U8" => Dtype::Uint8,
            "I32" => Dtype::Int32,
            "I64" => Dtype::Int64,
            other => {
                return Err(Exception::custom(format!(
                    "unsupported safetensors dtype {other} for {key}"
                )))
            }
        };
        let nbytes = (meta.data_offsets[1] - meta.data_offsets[0]) as usize;
        let mut buf = vec![0u8; nbytes];
        let reader = match (&self.nocache_file, self.nocache_min) {
            (Some(nc), Some(min_b)) if nbytes >= min_b => nc,
            _ => &self.file,
        };
        reader
            .read_exact_at(&mut buf, self.data_base + meta.data_offsets[0])
            .map_err(|e| Exception::custom(format!("pread {key} ({nbytes}B): {e}")))?;
        let raw = unsafe {
            mlx_sys::mlx_array_new_data(
                buf.as_ptr() as *const c_void,
                meta.shape.as_ptr(),
                meta.shape.len() as i32,
                dtype.into(),
            )
        };
        Ok(unsafe { Array::from_ptr(raw) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_fd_nocache_reads_small_and_large_tensors() -> Result<(), Exception> {
        let tmp = std::env::temp_dir().join(format!(
            "magi2_st_nocache_test_{}.safetensors",
            std::process::id()
        ));
        let small = Array::from_slice(&[1.5f32, -2.25, 3.0, 4.75], &[4]);
        // 1.5 MiB tensor exercises the F_NOCACHE path (>= 1 MiB)
        let large_len = 384 * 1024usize;
        let large_vals: Vec<f32> = (0..large_len).map(|i| ((i % 251) as f32) * 0.25 - 30.0).collect();
        let large = Array::from_slice(&large_vals, &[large_len as i32]);
        let mut map = HashMap::new();
        map.insert("small".to_string(), small);
        map.insert("large".to_string(), large);
        Array::save_safetensors(map, None, &tmp)
            .map_err(|e| Exception::custom(format!("save temp safetensors: {e:?}")))?;

        let sf = SafetensorsFile::open(&tmp)?;
        let s_out = sf.load("small")?;
        let l_out = sf.load("large")?;
        mlx_rs::transforms::eval([&s_out, &l_out])?;
        assert_eq!(s_out.as_slice::<f32>(), &[1.5f32, -2.25, 3.0, 4.75]);
        assert_eq!(l_out.as_slice::<f32>(), large_vals.as_slice());

        let _ = std::fs::remove_file(&tmp);
        Ok(())
    }
}
