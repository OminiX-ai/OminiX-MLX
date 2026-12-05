//! Weight-loading utilities shared across Qwen4 PLE and MTP modules.
//!
//! Handles both unquantized HF BF16/F16/F32 checkpoints and MLX mixed-precision
//! affine-quantized checkpoints (`weight` + `scales` + `biases`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use mlx_rs::{
    module::{ModuleParameters, Param},
    nn,
    quantization::MaybeQuantized,
    Array,
};
use serde::Deserialize;

use crate::config::{QuantConfig, QuantSpec};
use crate::error::{Error, Result};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Read the tensor-key -> shard-filename mapping from `model.safetensors.index.json`,
/// or scan all `*.safetensors` headers directly in `model_dir` when no index file exists.
pub fn load_weight_map(model_dir: &Path) -> Result<HashMap<String, String>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let json = std::fs::read_to_string(&index_path)?;
        let parsed: SafetensorsIndex = serde_json::from_str(&json)?;
        return Ok(parsed.weight_map);
    }

    let mut entries: Vec<_> = std::fs::read_dir(model_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    entries.sort();

    let mut weight_map = HashMap::new();
    for path in entries {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::Safetensors(format!("invalid filename: {}", path.display())))?
            .to_string();
        let header = read_safetensors_header(&path)?;
        for key in header.keys() {
            if key != "__metadata__" {
                weight_map.insert(key.clone(), fname.clone());
            }
        }
    }
    Ok(weight_map)
}

/// Metadata for one tensor inside a `.safetensors` header.
#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Parse only the JSON header of a `.safetensors` file (O(header_len) bytes read).
pub fn read_safetensors_header(path: &Path) -> Result<HashMap<String, serde_json::Value>> {
    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)?;
    let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)?;
    Ok(map)
}

/// Parse a safetensors header returning `(data_start_offset, tensor_entries)`.
pub fn parse_safetensors_entries(path: &Path) -> Result<(usize, HashMap<String, SafetensorEntry>)> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(0))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)?;
    let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)?;
    let mut entries = HashMap::with_capacity(raw.len());
    for (k, v) in raw {
        if k == "__metadata__" {
            continue;
        }
        let entry: SafetensorEntry = serde_json::from_value(v)?;
        entries.insert(k, entry);
    }
    Ok((8 + header_len, entries))
}

/// Load a specific subset of tensor keys from a sharded model directory, reading only
/// the shard files that actually hold at least one requested key.
pub fn load_selected_weights(
    model_dir: &Path,
    keys: &[String],
) -> Result<HashMap<String, Array>> {
    let weight_map = load_weight_map(model_dir)?;
    let mut by_file: HashMap<String, Vec<String>> = HashMap::new();
    for key in keys {
        if let Some(fname) = weight_map.get(key) {
            by_file.entry(fname.clone()).or_default().push(key.clone());
        }
    }
    let mut shard_files: Vec<(String, Vec<String>)> = by_file.into_iter().collect();
    shard_files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = HashMap::with_capacity(keys.len());
    for (fname, wanted) in shard_files {
        {
            let mut loaded = Array::load_safetensors(model_dir.join(&fname))?;
            for k in wanted {
                if let Some(arr) = loaded.remove(&k) {
                    out.insert(k, arr);
                }
            }
        }
        mlx_rs_core::memory::clear_cache();
    }
    Ok(out)
}

/// Retrieve a required tensor from a weight map.
pub fn get_weight(weights: &HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| Error::WeightNotFound(key.to_string()))
}

/// Retrieve the first matching tensor from a list of candidate keys.
pub fn get_weight_any(weights: &HashMap<String, Array>, candidates: &[String]) -> Result<Array> {
    for key in candidates {
        if let Some(arr) = weights.get(key) {
            return Ok(arr.clone());
        }
    }
    Err(Error::WeightNotFound(candidates.join(" | ")))
}

/// Infer `(bits, group_size)` for an affine-quantized matrix from tensor shapes when
/// `QuantConfig` is unavailable or does not carry an explicit override.
pub fn infer_affine_quant_spec(
    weight_shape: &[i32],
    scales_shape: &[i32],
    logical_in_dim: usize,
) -> Result<QuantSpec> {
    if weight_shape.len() < 2 || scales_shape.len() != weight_shape.len() {
        return Err(Error::Config(format!(
            "mismatched quantized tensor ranks: weight={weight_shape:?}, scales={scales_shape:?}"
        )));
    }
    let packed_cols = *weight_shape.last().unwrap() as usize;
    let num_groups = *scales_shape.last().unwrap() as usize;
    if num_groups == 0 || logical_in_dim % num_groups != 0 {
        return Err(Error::Config(format!(
            "cannot infer group_size: logical_in_dim={logical_in_dim}, num_groups={num_groups}"
        )));
    }
    let group_size = (logical_in_dim / num_groups) as i32;
    let packed_bits = packed_cols * 32;
    if packed_bits % logical_in_dim != 0 {
        return Err(Error::Config(format!(
            "cannot infer bits: logical_in_dim={logical_in_dim}, packed_cols={packed_cols}"
        )));
    }
    let bits = (packed_bits / logical_in_dim) as i32;
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(group_size, 32 | 64 | 128) {
        return Err(Error::Config(format!(
            "unsupported affine quantization spec: bits={bits}, group_size={group_size}"
        )));
    }
    Ok(QuantSpec { bits, group_size })
}

/// Load a bias-free linear projection as `MaybeQuantized<nn::Linear>`, auto-detecting
/// whether `{prefix}.scales` and `{prefix}.biases` are present in `weights`.
pub fn load_maybe_quantized_linear(
    weights: &HashMap<String, Array>,
    prefix: &str,
    in_dim: usize,
    quant: Option<&QuantConfig>,
) -> Result<MaybeQuantized<nn::Linear>> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");
    let weight = get_weight(weights, &w_key)?;

    match (weights.get(&s_key), weights.get(&b_key)) {
        (Some(scales), Some(biases)) => {
            let spec = quant
                .map(|q| q.quant_for(prefix))
                .or_else(|| infer_affine_quant_spec(weight.shape(), scales.shape(), in_dim).ok())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "unable to determine quantization spec for linear {prefix}"
                    ))
                })?;
            // Double-check against actual tensor shapes in case QuantConfig default differs from override.
            let effective = infer_affine_quant_spec(weight.shape(), scales.shape(), in_dim)
                .unwrap_or(spec);
            let inner = nn::Linear {
                weight: Param::new(weight),
                bias: Param::new(None),
            };
            let mut ql = nn::QuantizedLinear {
                group_size: effective.group_size,
                bits: effective.bits,
                scales: Param::new(scales.clone()),
                biases: Param::new(biases.clone()),
                inner,
            };
            ql.freeze_parameters(true);
            Ok(MaybeQuantized::Quantized(ql))
        }
        (None, None) => Ok(MaybeQuantized::Original(nn::Linear {
            weight: Param::new(weight),
            bias: Param::new(None),
        })),
        _ => Err(Error::Config(format!(
            "incomplete affine quantization tensors for {prefix}: both scales and biases required"
        ))),
    }
}
