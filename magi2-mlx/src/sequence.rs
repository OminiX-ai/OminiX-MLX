//! MAGI-2 token sequence builder, 4-axis multimodal coordinates, FourierRope, and shifted Euler schedule.
//! Exact 1-to-1 Rust port of `SandAI-org/MAGI-2/inference/pipeline/data_proxy.py` & `pipeline.py`.

use mlx_rs::{error::Exception, Array};

use crate::config::DataProxyConfig;

pub const VIDEO: i32 = 0;
pub const AUDIO: i32 = 1;
pub const TEXT: i32 = 2;
pub const NUM_MODALITY: usize = 3;

/// Resolution lookup matching `pipeline.py::SIZES`.
pub fn resolve_size(resolution: &str, aspect_ratio: &str) -> Result<(usize, usize), Exception> {
    let pair = match (resolution, aspect_ratio) {
        ("540p", "16:9") => (896, 512),
        ("540p", "9:16") => (512, 896),
        ("540p", "4:3") => (832, 624),
        ("540p", "3:4") => (624, 832),
        ("540p", "1:1") => (720, 720),
        ("540p", "21:9") => (1120, 480),
        ("720p", "16:9") => (1280, 720),
        ("720p", "9:16") => (720, 1280),
        ("720p", "4:3") => (1120, 832),
        ("720p", "3:4") => (832, 1120),
        ("720p", "1:1") => (960, 960),
        ("720p", "21:9") => (1472, 640),
        _ => {
            return Err(Exception::custom(format!(
                "unsupported resolution/aspect_ratio: {resolution} / {aspect_ratio}"
            )))
        }
    };
    Ok(pair)
}

pub fn tail_frames(fps: f64) -> usize {
    if (fps - 25.0).abs() < 1e-6 { 1 } else { 0 }
}

/// `(video_latent_frames, audio_latent_frames)` matching `pipeline.py::latent_lengths`.
pub fn latent_lengths(seconds: f64, fps: f64, stride: usize) -> (usize, usize) {
    let tail = tail_frames(fps) as f64;
    let raw = seconds * fps;
    let snapped = if (raw - raw.round()).abs() <= 1e-6 { raw.round() } else { raw };
    let video = ((((snapped - 1.0 - tail) / (stride as f64)).ceil() as isize) + 1).max(1) as usize;
    let clip = (1.0 + (stride * (video - 1)) as f64 + tail) / fps;
    let audio = ((clip * 44100.0 / 1024.0).ceil() as usize).max(1);
    (video, audio)
}

pub fn shift_schedule(steps: usize, shift: f32) -> Vec<f32> {
    (0..=steps)
        .map(|i| {
            let t = 1.0f32 - (i as f32) / (steps as f32);
            shift * t / (1.0 + (shift - 1.0) * t)
        })
        .collect()
}

/// Exact match to `data_proxy.py::sinusoidal_embedding_1d`.
pub fn sinusoidal_embedding_1d_cpu(dim: usize, positions: &[f32]) -> Vec<f32> {
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-10000.0f64.ln() * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    let mut out = vec![0.0f32; positions.len() * dim];
    for (r, &p) in positions.iter().enumerate() {
        let pos = p * 1000.0;
        let base = r * dim;
        for i in 0..half {
            let a = pos * freqs[i];
            out[base + i] = a.cos();
            out[base + half + i] = a.sin();
        }
    }
    out
}

/// Exact match to `magi2.py::FourierRope`:
/// `coords [L, 10]` (multimodal 4-axis) -> `[L, 2 * 4 * (rope_dim / 8)]` `[sin | cos]` FP32.
/// For MAGI-2 (`hidden=6144, num_heads_q=64 -> rope_dim = 96`), `num_bands = 12`, output is `[L, 96]`.
pub fn compute_fourier_rope_cpu(coords: &[f32], num_rows: usize, rope_dim: usize, multimodal: bool) -> Vec<f32> {
    let num_bands = rope_dim / 8;
    let bands: Vec<f32> = (0..num_bands)
        .map(|i| (1.0 / 10000.0f64.powf((i as f64) / (num_bands as f64))) as f32)
        .collect();
    let c_stride = if multimodal { 10 } else { 9 };
    let first = if multimodal { 1 } else { 0 };
    let n_axes = if multimodal { 4 } else { 3 };
    let half_out = n_axes * num_bands;
    let mut out = vec![0.0f32; num_rows * 2 * half_out];

    for r in 0..num_rows {
        let row = &coords[r * c_stride..(r + 1) * c_stride];
        let mut pos = [0.0f32; 4];
        let mut p_idx = 0usize;
        if multimodal {
            pos[0] = row[0];
            p_idx = 1;
        }
        for ax in 0..3 {
            let coord = row[first + ax];
            let sz = row[first + 3 + ax];
            let rf = row[first + 6 + ax];
            let scale = if (rf - 1.0).abs() < 1e-6 && (sz - 1.0).abs() < 1e-6 {
                1.0f32
            } else {
                (rf - 1.0) / (sz - 1.0)
            };
            let center = if ax == 0 { 0.0f32 } else { (sz - 1.0) / 2.0 };
            pos[p_idx + ax] = (coord - center) * scale;
        }
        let ob = r * 2 * half_out;
        for ax in 0..n_axes {
            for b in 0..num_bands {
                let arg = pos[ax] * bands[b];
                let k = ax * num_bands + b;
                out[ob + k] = arg.sin();
                out[ob + half_out + k] = arg.cos();
            }
        }
    }
    out
}

fn video_seconds(latent_t: usize, stride: usize, fps: f64) -> f64 {
    if latent_t == 0 { 0.0 } else { (1.0 + ((latent_t - 1) * stride) as f64) / fps }
}

fn audio_seconds(n: usize, audio_latent_fps: f64) -> f64 {
    if n == 0 { 0.0 } else { (n as f64) / audio_latent_fps }
}

fn video_positions(latent_t: usize, _stride: usize, fps: f64, seconds: f64, time_pos_fps: f64) -> Vec<f32> {
    if latent_t == 1 {
        return vec![0.0f32];
    }
    let chunk = (seconds - 1.0 / fps) / ((latent_t - 1) as f64);
    let mut out = Vec::with_capacity(latent_t);
    out.push(0.0f32);
    for i in 0..(latent_t - 1) {
        out.push(((1.0 / fps + chunk * (i as f64 + 0.5)) * time_pos_fps) as f32);
    }
    out
}

fn audio_positions(n: usize, start: f64, seconds: f64, time_pos_fps: f64) -> Vec<f32> {
    let step = seconds / (n as f64);
    (0..n)
        .map(|i| (start + (i as f64 + 0.5) * step * time_pos_fps) as f32)
        .collect()
}

/// Sequence metadata built identically on all 4 ranks for T2V / I2V denoising.
pub struct Magi2Sequence {
    pub grid: (usize, usize, usize), // (T, H, W)
    pub v_tokens: usize,
    pub a_tokens: usize,
    pub text_tokens: usize,
    pub valid: usize,
    pub total: usize,
    pub modality: Vec<i32>,     // [total]
    pub coords_4axis: Vec<f32>, // [total * 10]
    pub text_padded: Array,     // [total_text_rows, 5120] bf16 (text + pad zeros)
    pub time_channel_dim: usize,
}

impl Magi2Sequence {
    /// Build sequence for T2V or I2V (no extra R2V refs yet; extensible to refs trivially).
    pub fn build_t2v_i2v(
        cfg: &DataProxyConfig,
        grid: (usize, usize, usize),
        fps: f64,
        stride: usize,
        audio_len: usize,
        text_bf16: &Array, // [L, 5120]
        world_size: usize,
    ) -> Result<Self, Exception> {
        let (t, h, w) = grid;
        let v_tokens = t * h * w;
        let a_tokens = audio_len;
        let text_tokens = text_bf16.shape()[0] as usize;
        let valid = v_tokens + a_tokens + text_tokens;
        let total = ((valid + world_size - 1) / world_size) * world_size;
        let pad = total - valid;

        let mut modality = Vec::with_capacity(total);
        modality.resize(v_tokens, VIDEO);
        modality.resize(v_tokens + a_tokens, AUDIO);
        modality.resize(total, TEXT); // text + pad rows are TEXT

        let secs = video_seconds(t, stride, fps).max(audio_seconds(a_tokens, cfg.audio_latent_fps));
        let v_pos = video_positions(t, stride, fps, secs, cfg.time_pos_fps);
        let a_pos = if a_tokens > 0 {
            audio_positions(a_tokens, 0.0, secs, cfg.time_pos_fps)
        } else {
            Vec::new()
        };

        let mut coords = Vec::with_capacity(total * 10);
        let mut cursor = 0usize;
        // 1. Video coords
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    coords.extend_from_slice(&[
                        cursor as f32,
                        v_pos[ti], hi as f32, wi as f32,
                        t as f32, h as f32, w as f32,
                        t as f32, h as f32, w as f32,
                    ]);
                }
            }
        }
        cursor += 1;
        // 2. Audio coords
        if a_tokens > 0 {
            for ai in 0..a_tokens {
                coords.extend_from_slice(&[
                    cursor as f32,
                    a_pos[ai], 0.0, 0.0,
                    a_tokens as f32, 1.0, 1.0,
                    a_tokens as f32, 1.0, 1.0,
                ]);
            }
            cursor += 1;
        }
        // 3. Text coords (zero_thw = true, text axis = cursor + i, ref = 1,1,1)
        for li in 0..text_tokens {
            coords.extend_from_slice(&[
                (cursor + li) as f32,
                0.0, 0.0, 0.0,
                text_tokens as f32, 1.0, 1.0,
                1.0, 1.0, 1.0,
            ]);
        }
        // 4. Pad coords (text_pos = 0, zero_thw = true, ref_shape = (pad, 1, 1))
        for _ in 0..pad {
            coords.extend_from_slice(&[
                0.0,
                0.0, 0.0, 0.0,
                pad as f32, 1.0, 1.0,
                pad as f32, 1.0, 1.0,
            ]);
        }

        let text_padded = if pad > 0 {
            let z = mlx_rs::ops::zeros::<f32>(&[pad as i32, text_bf16.shape()[1]])?
                .as_dtype(text_bf16.dtype())?;
            mlx_rs::ops::concatenate_axis(&[text_bf16, &z], 0)?
        } else {
            text_bf16.clone()
        };

        Ok(Self {
            grid,
            v_tokens,
            a_tokens,
            text_tokens,
            valid,
            total,
            modality,
            coords_4axis: coords,
            text_padded,
            time_channel_dim: cfg.time_channel_dim,
        })
    }

    /// Build `[total, time_channel_dim]` sinusoidal time embedding for one Euler step.
    pub fn build_time_features(&self, video_t: &[f32], audio_t: f32) -> Array {
        let mut raw_t = vec![0.0f32; self.total];
        let hw = self.grid.1 * self.grid.2;
        for (ti, &vt) in video_t.iter().enumerate() {
            let start = ti * hw;
            raw_t[start..start + hw].fill(vt);
        }
        for i in 0..self.a_tokens {
            raw_t[self.v_tokens + i] = audio_t;
        }
        let mut tf = sinusoidal_embedding_1d_cpu(self.time_channel_dim, &raw_t);
        // Zero out padding rows [valid..]
        for r in self.valid..self.total {
            let base = r * self.time_channel_dim;
            tf[base..base + self.time_channel_dim].fill(0.0);
        }
        Array::from_slice(&tf, &[self.total as i32, self.time_channel_dim as i32])
    }
}
