//! 3D Interleaved Multimodal RoPE (M-RoPE) for Qwen4-MoE.
//!
//! Matches `Qwen4MoeModel.get_rope_index` and `Qwen4MoeTextRotaryEmbedding`
//! (`mrope_interleaved=true`, `mrope_section=[11, 11, 10]`, `partial_rotary_factor=0.25`,
//! `head_dim=256`, `rope_theta=10_000_000`).

use mlx_rs::{ops, Array, Dtype};

use crate::config::MropeConfig;
use crate::error::{Error, Result};

/// Output of [`get_rope_index`].
#[derive(Debug)]
pub struct RopeIndexOutput {
    /// 3D M-RoPE position IDs `[3, batch_size, seq_len]` (`i32`) for `(T, H, W)`.
    pub position_ids: Array,
    /// Per-sequence delta `[batch_size, 1]` (`i32`) equal to `max_pos + 1 - valid_seq_len`,
    /// added to `cache_offset` during autoregressive decode steps.
    pub mrope_position_deltas: Array,
}

/// Derive modality type IDs (`0` = text, `1` = image, `2` = video) from `input_ids`.
pub fn infer_mm_token_type_ids(input_ids: &[Vec<i32>], cfg: &MropeConfig) -> Vec<Vec<i32>> {
    input_ids
        .iter()
        .map(|seq| {
            seq.iter()
                .map(|&tok| {
                    if tok == cfg.image_token_id {
                        1
                    } else if tok == cfg.video_token_id {
                        2
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect()
}

/// Compute 3D M-RoPE `position_ids` (`[3, B, L]`) and `mrope_position_deltas` (`[B, 1]`).
///
/// Mirrors `Qwen4MoeModel.get_rope_index`:
/// - Video grids `(t, h, w)` are split into `t` independent per-frame `(1, h, w)` grids because
///   Qwen4 separates video frames with text timestamp tokens (`<t seconds>`).
/// - Consecutive text runs advance `(T, H, W)` identically by `text_len`.
/// - Each image/video visual span advances `current_pos` by `max(h, w) / spatial_merge_size`.
pub fn get_rope_index(
    input_ids: &[Vec<i32>],
    mm_token_type_ids: Option<&[Vec<i32>]>,
    image_grid_thw: &[[i32; 3]],
    video_grid_thw: &[[i32; 3]],
    attention_mask: Option<&[Vec<i32>]>,
    cfg: &MropeConfig,
) -> Result<RopeIndexOutput> {
    cfg.validate()?;
    if input_ids.is_empty() {
        return Err(Error::InvalidInput("input_ids batch must be non-empty".into()));
    }
    let batch_size = input_ids.len();
    let seq_len = input_ids[0].len();
    if input_ids.iter().any(|s| s.len() != seq_len) {
        return Err(Error::InvalidInput(
            "all sequences in input_ids batch must have equal length".into(),
        ));
    }

    let derived_mm;
    let mm_types: &[Vec<i32>] = match mm_token_type_ids {
        Some(m) => {
            if m.len() != batch_size || m.iter().any(|s| s.len() != seq_len) {
                return Err(Error::InvalidInput(
                    "mm_token_type_ids shape must match input_ids".into(),
                ));
            }
            m
        }
        None => {
            derived_mm = infer_mm_token_type_ids(input_ids, cfg);
            &derived_mm
        }
    };

    if let Some(mask) = attention_mask {
        if mask.len() != batch_size || mask.iter().any(|s| s.len() != seq_len) {
            return Err(Error::InvalidInput(
                "attention_mask shape must match input_ids".into(),
            ));
        }
    }

    // Split video grids into per-frame (1, h, w) entries.
    let mut expanded_video_grids: Vec<[i32; 3]> = Vec::new();
    for &[t, h, w] in video_grid_thw {
        if t <= 0 || h <= 0 || w <= 0 {
            return Err(Error::InvalidInput(format!(
                "invalid video grid_thw [{t}, {h}, {w}]"
            )));
        }
        for _ in 0..t {
            expanded_video_grids.push([1, h, w]);
        }
    }

    let merge = cfg.spatial_merge_size;
    let mut img_iter = image_grid_thw.iter().copied();
    let mut vid_iter = expanded_video_grids.into_iter();

    let mut pos_t = vec![0i32; batch_size * seq_len];
    let mut pos_h = vec![0i32; batch_size * seq_len];
    let mut pos_w = vec![0i32; batch_size * seq_len];
    let mut deltas = vec![0i32; batch_size];

    for b in 0..batch_size {
        // Gather valid token positions and their modality types.
        let mut valid_indices = Vec::with_capacity(seq_len);
        let mut valid_types = Vec::with_capacity(seq_len);
        for s in 0..seq_len {
            let keep = attention_mask.map_or(true, |m| m[b][s] != 0);
            if keep {
                valid_indices.push(s);
                valid_types.push(mm_types[b][s]);
            }
        }

        let mut current_pos: i32 = 0;
        let mut max_pos: i32 = -1;
        let mut idx = 0usize;
        let n_valid = valid_types.len();

        while idx < n_valid {
            let modality = valid_types[idx];
            let run_start = idx;
            while idx < n_valid && valid_types[idx] == modality {
                idx += 1;
            }
            let run_len = idx - run_start;

            if modality == 0 {
                // Pure text run
                for offset in 0..run_len {
                    let p = current_pos + offset as i32;
                    let s = valid_indices[run_start + offset];
                    let flat = b * seq_len + s;
                    pos_t[flat] = p;
                    pos_h[flat] = p;
                    pos_w[flat] = p;
                    if p > max_pos {
                        max_pos = p;
                    }
                }
                current_pos += run_len as i32;
            } else {
                let grid = match modality {
                    1 => img_iter.next().ok_or_else(|| {
                        Error::InvalidInput("more image token runs than image_grid_thw entries".into())
                    })?,
                    2 => vid_iter.next().ok_or_else(|| {
                        Error::InvalidInput("more video token runs than video_grid_thw frames".into())
                    })?,
                    other => {
                        return Err(Error::InvalidInput(format!(
                            "unknown mm_token_type_id {other} (expected 0=text, 1=image, 2=video)"
                        )));
                    }
                };

                if grid[1] % merge != 0 || grid[2] % merge != 0 {
                    return Err(Error::InvalidInput(format!(
                        "grid_thw {:?} spatial dims not divisible by spatial_merge_size={merge}",
                        grid
                    )));
                }
                let llm_t = grid[0];
                let llm_h = grid[1] / merge;
                let llm_w = grid[2] / merge;
                let expected_tokens = (llm_t * llm_h * llm_w) as usize;
                if run_len != expected_tokens {
                    return Err(Error::InvalidInput(format!(
                        "modality {modality} token run length ({run_len}) != grid_thw {:?} merged tokens ({expected_tokens})",
                        grid
                    )));
                }

                let mut k = 0usize;
                for ti in 0..llm_t {
                    for hi in 0..llm_h {
                        for wi in 0..llm_w {
                            let pt = current_pos + ti;
                            let ph = current_pos + hi;
                            let pw = current_pos + wi;
                            let s = valid_indices[run_start + k];
                            let flat = b * seq_len + s;
                            pos_t[flat] = pt;
                            pos_h[flat] = ph;
                            pos_w[flat] = pw;
                            max_pos = max_pos.max(pt).max(ph).max(pw);
                            k += 1;
                        }
                    }
                }
                current_pos += grid[1].max(grid[2]) / merge;
            }
        }

        deltas[b] = if n_valid == 0 {
            0
        } else {
            max_pos + 1 - n_valid as i32
        };
    }

    let mut all_pos = Vec::with_capacity(3 * batch_size * seq_len);
    all_pos.extend_from_slice(&pos_t);
    all_pos.extend_from_slice(&pos_h);
    all_pos.extend_from_slice(&pos_w);

    let position_ids = Array::from_slice(&all_pos, &[3, batch_size as i32, seq_len as i32]);
    let mrope_position_deltas = Array::from_slice(&deltas, &[batch_size as i32, 1]);

    Ok(RopeIndexOutput {
        position_ids,
        mrope_position_deltas,
    })
}

/// Compute 3D `position_ids` (`[3, B, seq_len]`) for autoregressive decode steps using cached
/// `mrope_position_deltas` (`[B, 1]`).
pub fn decode_step_position_ids(
    cache_offset: i32,
    seq_len: i32,
    mrope_position_deltas: &Array,
) -> Result<Array> {
    let batch_size = mrope_position_deltas.shape()[0];
    let steps: Vec<i32> = (cache_offset..cache_offset + seq_len).collect();
    let base = Array::from_slice(&steps, &[1, 1, seq_len]);
    let deltas = mrope_position_deltas.reshape(&[1, batch_size, 1])?;
    let pos_1d = base.add(&deltas)?; // [1, B, seq_len]
    Ok(ops::concatenate_axis(&[&pos_1d, &pos_1d, &pos_1d], 0)?)
}

/// Build the per-frequency-pair modality selector map of length `sum(mrope_section)` (`32`).
///
/// Each entry is `0` (T), `1` (H), or `2` (W).
///
/// For `mrope_interleaved = true` and `mrope_section = [11, 11, 10]` (matching
/// `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`):
/// - Start with all slots = `0` (T).
/// - `H` (`1`) overwrites `1, 4, 7, ..., 31` (`mrope_section[1] = 11` slots).
/// - `W` (`2`) overwrites `2, 5, 8, ..., 29` (`mrope_section[2] = 10` slots).
/// - `T` (`0`) retains `0, 3, 6, ..., 30` (`11` slots).
pub fn mrope_axis_schedule(mrope_section: [usize; 3], interleaved: bool) -> Vec<usize> {
    let half_dim: usize = mrope_section.iter().sum();
    if !interleaved {
        let mut out = Vec::with_capacity(half_dim);
        out.extend(std::iter::repeat_n(0usize, mrope_section[0]));
        out.extend(std::iter::repeat_n(1usize, mrope_section[1]));
        out.extend(std::iter::repeat_n(2usize, mrope_section[2]));
        return out;
    }

    let mut schedule = vec![0usize; half_dim];
    for (dim, offset) in [(1usize, 1usize), (2usize, 2usize)] {
        let length = (mrope_section[dim] * 3).min(half_dim);
        let mut idx = offset;
        while idx < length {
            schedule[idx] = dim;
            idx += 3;
        }
    }
    schedule
}

/// Recompose 3-axis frequencies `[3, B, L, half_dim]` into interleaved `[B, L, rotary_dim]`
/// (`cat([freqs_thw, freqs_thw], -1)`).
pub fn recompose_mrope_frequencies(
    freqs_3d: &Array,
    mrope_section: [usize; 3],
    interleaved: bool,
) -> Result<Array> {
    let shape = freqs_3d.shape();
    if shape.len() != 4 || shape[0] != 3 {
        return Err(Error::InvalidInput(format!(
            "expected freqs_3d shape [3, B, L, half_dim], got {shape:?}"
        )));
    }
    let b = shape[1];
    let l = shape[2];
    let half_dim = shape[3] as usize;
    let schedule = mrope_axis_schedule(mrope_section, interleaved);
    if schedule.len() != half_dim {
        return Err(Error::InvalidInput(format!(
            "mrope_section sum ({}) != freqs_3d half_dim ({half_dim})",
            schedule.len()
        )));
    }

    // Build flat gather index into reshaped [B, L, 3 * half_dim] where slot (axis * half_dim + i)
    // selects axis in {0,1,2} for frequency i.
    let permuted = freqs_3d
        .transpose_axes(&[1, 2, 0, 3])? // [B, L, 3, half_dim]
        .reshape(&[b, l, (3 * half_dim) as i32])?;

    let gather_idx: Vec<i32> = schedule
        .iter()
        .enumerate()
        .map(|(i, &axis)| (axis * half_dim + i) as i32)
        .collect();
    let idx_arr = Array::from_slice(&gather_idx, &[half_dim as i32]);
    let combined = permuted.take_axis(&idx_arr, -1)?; // [B, L, half_dim]
    Ok(ops::concatenate_axis(&[&combined, &combined], -1)?) // [B, L, rotary_dim]
}

/// Compute `(cos, sin)` tables of shape `[B, L, rotary_dim]` in `float32` from 3D `position_ids`
/// (`[3, B, L]`) or 2D `position_ids` (`[B, L]`, automatically broadcast to `[3, B, L]`).
pub fn compute_mrope_cos_sin(position_ids: &Array, cfg: &MropeConfig) -> Result<(Array, Array)> {
    cfg.validate()?;
    let pos_3d = match position_ids.shape() {
        [3, _, _] => position_ids.clone(),
        [b, l] => {
            let expanded = position_ids.reshape(&[1, *b, *l])?;
            ops::concatenate_axis(&[&expanded, &expanded, &expanded], 0)?
        }
        other => {
            return Err(Error::InvalidInput(format!(
                "expected position_ids shape [3, B, L] or [B, L], got {other:?}"
            )));
        }
    };

    let rotary_dim = cfg.rotary_dim();
    let half_dim = rotary_dim / 2;
    let inv_freq_vec: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / cfg.rope_theta.powf(exp)) as f32
        })
        .collect();
    let inv_freq = Array::from_slice(&inv_freq_vec, &[1, 1, 1, half_dim as i32]);

    let pos_f32 = pos_3d.as_dtype(Dtype::Float32)?;
    let s = pos_f32.shape();
    let freqs_3d = pos_f32
        .reshape(&[s[0], s[1], s[2], 1])?
        .multiply(&inv_freq)?; // [3, B, L, half_dim]

    let cos_3d = freqs_3d.cos()?;
    let sin_3d = freqs_3d.sin()?;

    let cos = recompose_mrope_frequencies(&cos_3d, cfg.mrope_section, cfg.mrope_interleaved)?;
    let sin = recompose_mrope_frequencies(&sin_3d, cfg.mrope_section, cfg.mrope_interleaved)?;
    Ok((cos, sin))
}

/// NeoX half-rotation: `cat([-x[..., D/2:], x[..., :D/2]], axis=-1)`.
pub fn rotate_half(x: &Array) -> Result<Array> {
    let parts = ops::split(x, 2, -1)?;
    Ok(ops::concatenate_axis(&[&parts[1].negative()?, &parts[0]], -1)?)
}

/// Apply partial or full RoPE to `q` (and optionally `k`) of shape `[B, H, L, head_dim]`
/// using `cos, sin` of shape `[B, L, rotary_dim]` (broadcast along head axis 1).
pub fn apply_partial_mrope(
    q: &Array,
    k: Option<&Array>,
    cos: &Array,
    sin: &Array,
) -> Result<(Array, Option<Array>)> {
    let cos_shape = cos.shape();
    if cos_shape.len() != 3 {
        return Err(Error::InvalidInput(format!(
            "expected cos shape [B, L, rotary_dim], got {cos_shape:?}"
        )));
    }
    let rotary_dim = cos_shape[2];
    let cos_b = cos.reshape(&[cos_shape[0], 1, cos_shape[1], rotary_dim])?;
    let sin_b = sin.reshape(&[cos_shape[0], 1, cos_shape[1], rotary_dim])?;

    let apply_one = |x: &Array| -> Result<Array> {
        let orig_dtype = x.dtype();
        let head_dim = *x.shape().last().ok_or_else(|| {
            Error::InvalidInput("cannot apply M-RoPE to scalar tensor".into())
        })?;
        if rotary_dim > head_dim {
            return Err(Error::InvalidInput(format!(
                "rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})"
            )));
        }
        let x_f32 = x.as_dtype(Dtype::Float32)?;
        if rotary_dim == head_dim {
            let rotated = x_f32
                .multiply(&cos_b)?
                .add(&rotate_half(&x_f32)?.multiply(&sin_b)?)?;
            return Ok(rotated.as_dtype(orig_dtype)?);
        }
        let split = ops::split_sections(&x_f32, &[rotary_dim], -1)?;
        let x_rope = &split[0];
        let x_pass = &split[1];
        let x_rot = x_rope
            .multiply(&cos_b)?
            .add(&rotate_half(x_rope)?.multiply(&sin_b)?)?;
        let out = ops::concatenate_axis(&[&x_rot, x_pass], -1)?;
        Ok(out.as_dtype(orig_dtype)?)
    };

    let q_rot = apply_one(q)?;
    let k_rot = match k {
        Some(kv) => Some(apply_one(kv)?),
        None => None,
    };
    Ok((q_rot, k_rot))
}
