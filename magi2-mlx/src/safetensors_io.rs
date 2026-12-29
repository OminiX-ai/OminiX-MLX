//! Zero-spike POSIX `pread` safetensors loader for huge checkpoints (`model-00001-of-00037.safetensors`,
//! 34.81 GiB). Reads one tensor at a time on demand so quantizing to Q8 or loading a subset of layers
//! never spikes unified memory across the 4-Mac cluster.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

use mlx_rs::{error::Exception, Array, Dtype};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<i32>,
    data_offsets: [u64; 2],
}

pub struct SafetensorsFile {
    file: File,
    data_base: u64,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Exception> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| Exception::custom(format!("open {}: {e}", path.as_ref().display())))?;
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
        Ok(Self {
            file,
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
        self.file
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
