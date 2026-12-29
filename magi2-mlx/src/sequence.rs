//! MAGI-2 token sequence builder, 4-axis multimodal coordinates, FourierRope, and shifted Euler schedule.
//! Exact 1-to-1 Rust port of `SandAI-org/MAGI-2/inference/pipeline/data_proxy.py` & `pipeline.py`.

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, zeros},
    Array, Dtype,
};

use crate::config::DataProxyConfig;

pub const VIDEO: i32 = 0;
pub const AUDIO: i32 = 1;
pub const TEXT: i32 = 2;
pub const NUM_MODALITY: usize = 3;
pub const REFERENCE_VIDEO_FPS: f64 = 12.5;

/// Reference latents of an R2V request, in slot order per kind.
/// `audio_parents[k]` is the index of the reference video whose own track audio `k` is, or `-1` for standalone audio.
#[derive(Default, Clone)]
pub struct References {
    pub audios: Vec<Array>,      // each [T_a, 64] f32
    pub images: Vec<Array>,      // each [48, 1, h, w] f32
    pub videos: Vec<Array>,      // each [48, t, h, w] f32
    pub audio_parents: Vec<i32>, // len == audios.len()
}

impl References {
    pub fn is_empty(&self) -> bool {
        self.audios.is_empty() && self.images.is_empty() && self.videos.is_empty()
    }
}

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

fn video_positions(latent_t: usize, stride: usize, fps: f64, seconds: Option<f64>, time_pos_fps: f64) -> Vec<f32> {
    let secs = seconds.unwrap_or_else(|| video_seconds(latent_t, stride, fps));
    if latent_t == 1 {
        return vec![0.0f32];
    }
    let chunk = (secs - 1.0 / fps) / ((latent_t - 1) as f64);
    let mut out = Vec::with_capacity(latent_t);
    out.push(0.0f32);
    for i in 0..(latent_t - 1) {
        out.push(((1.0 / fps + chunk * (i as f64 + 0.5)) * time_pos_fps) as f32);
    }
    out
}

fn audio_positions(n: usize, start: f64, seconds: Option<f64>, audio_latent_fps: f64, time_pos_fps: f64) -> Vec<f32> {
    let step = match seconds {
        Some(s) => s / (n as f64),
        None => 1.0 / audio_latent_fps,
    };
    (0..n)
        .map(|i| (start + (i as f64 + 0.5) * step * time_pos_fps) as f32)
        .collect()
}

/// `[C, T, H, W]` -> `[T*H*W, 64]` FP32 (right-padded with zeros to 64 channels).
fn latent_to_rows64(latent: &Array) -> Result<Array, Exception> {
    let sh = latent.shape();
    let (c, t, h, w) = (sh[0], sh[1], sh[2], sh[3]);
    let rows = latent
        .as_dtype(Dtype::Float32)?
        .reshape(&[c, t * h * w])?
        .t()
        .contiguous()?;
    if c < 64 {
        let z = zeros::<f32>(&[t * h * w, 64 - c])?;
        concatenate_axis(&[&rows, &z], 1)
    } else {
        Ok(rows)
    }
}

/// Sequence metadata built identically on all 4 ranks for T2V, I2V, and R2V denoising.
/// Row layout: `[video] [audio] [text] [ref_audios] [ref_images] [ref_videos] [pad]`.
pub struct Magi2Sequence {
    pub grid: (usize, usize, usize), // (T, H, W)
    pub v_tokens: usize,
    pub a_tokens: usize,
    pub text_tokens: usize,
    pub ref_tokens: usize,
    pub valid: usize,
    pub total: usize,
    pub modality: Vec<i32>,     // [total]
    pub coords_4axis: Vec<f32>, // [total * 10]
    pub text_padded: Array,     // [text_tokens + pad, 5120] bf16
    /// Static rows `[text_zeros | ref_audios | ref_images | ref_videos | pad_zeros]` of shape `[total - V - A, 64]` f32.
    pub tail_x: Array,
    pub time_channel_dim: usize,
}

impl Magi2Sequence {
    /// Build sequence for T2V or I2V (zero extra R2V references).
    pub fn build_t2v_i2v(
        cfg: &DataProxyConfig,
        grid: (usize, usize, usize),
        fps: f64,
        stride: usize,
        audio_len: usize,
        text_bf16: &Array,
        world_size: usize,
    ) -> Result<Self, Exception> {
        Self::build_with_refs(
            cfg,
            grid,
            fps,
            stride,
            audio_len,
            text_bf16,
            &References::default(),
            world_size,
        )
    }

    /// Build full T2V / I2V / R2V sequence matching `data_proxy.py::Sequence` verbatim.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_refs(
        cfg: &DataProxyConfig,
        grid: (usize, usize, usize),
        fps: f64,
        stride: usize,
        audio_len: usize,
        text_bf16: &Array, // [L, 5120]
        refs: &References,
        world_size: usize,
    ) -> Result<Self, Exception> {
        let (t, h, w) = grid;
        let v_tokens = t * h * w;
        let a_tokens = audio_len;
        let text_tokens = text_bf16.shape()[0] as usize;

        let mut ref_chunks: Vec<(i32, Array)> = Vec::new();
        for a in &refs.audios {
            let af = a.as_dtype(Dtype::Float32)?.contiguous()?;
            ref_chunks.push((AUDIO, af));
        }
        for img in &refs.images {
            ref_chunks.push((VIDEO, latent_to_rows64(img)?));
        }
        for vid in &refs.videos {
            ref_chunks.push((VIDEO, latent_to_rows64(vid)?));
        }
        let ref_tokens: usize = ref_chunks.iter().map(|(_, a)| a.shape()[0] as usize).sum();

        let valid = v_tokens + a_tokens + text_tokens + ref_tokens;
        let total = ((valid + world_size - 1) / world_size) * world_size;
        let pad = total - valid;

        let mut modality = Vec::with_capacity(total);
        modality.resize(v_tokens, VIDEO);
        modality.resize(v_tokens + a_tokens, AUDIO);
        modality.resize(v_tokens + a_tokens + text_tokens, TEXT);
        for (m, rows) in &ref_chunks {
            modality.extend(std::iter::repeat(*m).take(rows.shape()[0] as usize));
        }
        modality.resize(total, TEXT); // pad rows are TEXT

        let secs = video_seconds(t, stride, fps).max(audio_seconds(a_tokens, cfg.audio_latent_fps));
        let v_pos = video_positions(t, stride, fps, Some(secs), cfg.time_pos_fps);
        let a_pos = if a_tokens > 0 {
            audio_positions(a_tokens, 0.0, Some(secs), cfg.audio_latent_fps, cfg.time_pos_fps)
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
        if text_tokens > 0 {
            for li in 0..text_tokens {
                coords.extend_from_slice(&[
                    (cursor + li) as f32,
                    0.0, 0.0, 0.0,
                    text_tokens as f32, 1.0, 1.0,
                    1.0, 1.0, 1.0,
                ]);
            }
            cursor += text_tokens + 1;
        }

        // 4. Reference slot scheduling (exact match to data_proxy.py::_coords!)
        if !refs.is_empty() {
            let mut paired: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for (k, &p) in refs.audio_parents.iter().enumerate() {
                if p >= 0 {
                    paired.insert(p as usize, k);
                }
            }
            #[derive(Hash, Eq, PartialEq, Clone, Copy)]
            enum SlotKey {
                Audio(usize),
                Image(usize),
                Video(usize),
            }
            let mut slots: Vec<(SlotKey, f64)> = Vec::new();
            for (k, a) in refs.audios.iter().enumerate() {
                let parent = refs.audio_parents.get(k).copied().unwrap_or(-1);
                if parent == -1 {
                    slots.push((SlotKey::Audio(k), audio_seconds(a.shape()[0] as usize, cfg.audio_latent_fps)));
                }
            }
            for k in 0..refs.images.len() {
                slots.push((SlotKey::Image(k), 0.0));
            }
            for (k, v) in refs.videos.iter().enumerate() {
                let mut span = video_seconds(v.shape()[1] as usize, stride, REFERENCE_VIDEO_FPS);
                if let Some(&ak) = paired.get(&k) {
                    span = span.max(audio_seconds(refs.audios[ak].shape()[0] as usize, cfg.audio_latent_fps));
                }
                slots.push((SlotKey::Video(k), span));
            }
            let mut where_map: std::collections::HashMap<SlotKey, (usize, f64)> = std::collections::HashMap::new();
            let mut start_t = (secs + 1.0) * cfg.time_pos_fps;
            for (key, span) in slots {
                where_map.insert(key, (cursor, start_t));
                cursor += 1;
                start_t += (span + 1.0) * cfg.time_pos_fps;
            }

            // Emit ref_audios, then ref_images, then ref_videos in exact chunk order
            for (k, a) in refs.audios.iter().enumerate() {
                let parent = refs.audio_parents.get(k).copied().unwrap_or(-1);
                let sk = if parent == -1 { SlotKey::Audio(k) } else { SlotKey::Video(parent as usize) };
                let (group, t0) = where_map[&sk];
                let n = a.shape()[0] as usize;
                let pos = audio_positions(n, t0, None, cfg.audio_latent_fps, cfg.time_pos_fps);
                for ai in 0..n {
                    coords.extend_from_slice(&[
                        group as f32,
                        pos[ai], 0.0, 0.0,
                        n as f32, 1.0, 1.0,
                        n as f32, 1.0, 1.0,
                    ]);
                }
            }
            for (k, img) in refs.images.iter().enumerate() {
                let (group, t0) = where_map[&SlotKey::Image(k)];
                let ih = img.shape()[2] as usize;
                let iw = img.shape()[3] as usize;
                for hi in 0..ih {
                    for wi in 0..iw {
                        coords.extend_from_slice(&[
                            group as f32,
                            t0 as f32, hi as f32, wi as f32,
                            1.0, ih as f32, iw as f32,
                            1.0, ih as f32, iw as f32,
                        ]);
                    }
                }
            }
            for (k, vid) in refs.videos.iter().enumerate() {
                let (group, t0) = where_map[&SlotKey::Video(k)];
                let vt = vid.shape()[1] as usize;
                let vh = vid.shape()[2] as usize;
                let vw = vid.shape()[3] as usize;
                let vpos = video_positions(vt, stride, REFERENCE_VIDEO_FPS, None, cfg.time_pos_fps);
                for ti in 0..vt {
                    let tp = (t0 as f32) + vpos[ti];
                    for hi in 0..vh {
                        for wi in 0..vw {
                            coords.extend_from_slice(&[
                                group as f32,
                                tp, hi as f32, wi as f32,
                                vt as f32, vh as f32, vw as f32,
                                vt as f32, vh as f32, vw as f32,
                            ]);
                        }
                    }
                }
            }
        }

        // 5. Pad coords (text_pos = 0, zero_thw = true, ref_shape = (pad, 1, 1))
        for _ in 0..pad {
            coords.extend_from_slice(&[
                0.0,
                0.0, 0.0, 0.0,
                pad as f32, 1.0, 1.0,
                pad as f32, 1.0, 1.0,
            ]);
        }

        let text_padded = if pad > 0 {
            let z = zeros::<f32>(&[pad as i32, text_bf16.shape()[1]])?
                .as_dtype(text_bf16.dtype())?;
            concatenate_axis(&[text_bf16, &z], 0)?
        } else {
            text_bf16.clone()
        };

        // Build static tail_x [text_tokens + ref_tokens + pad, 64] FP32
        let mut tail_parts: Vec<Array> = Vec::new();
        if text_tokens > 0 {
            tail_parts.push(zeros::<f32>(&[text_tokens as i32, 64])?);
        }
        for (_, rows) in ref_chunks {
            tail_parts.push(rows);
        }
        if pad > 0 {
            tail_parts.push(zeros::<f32>(&[pad as i32, 64])?);
        }
        let tail_x = if tail_parts.is_empty() {
            zeros::<f32>(&[0, 64])?
        } else if tail_parts.len() == 1 {
            tail_parts.pop().unwrap()
        } else {
            let refs_t: Vec<&Array> = tail_parts.iter().collect();
            concatenate_axis(&refs_t, 0)?
        };

        Ok(Self {
            grid,
            v_tokens,
            a_tokens,
            text_tokens,
            ref_tokens,
            valid,
            total,
            modality,
            coords_4axis: coords,
            text_padded,
            tail_x,
            time_channel_dim: cfg.time_channel_dim,
        })
    }

    /// Pack `[video_tokens (padded to 64) | audio_tokens | tail_x (text zeros + static ref latents + pad)]`.
    pub fn pack_x(&self, video: &Array, audio: &Array) -> Result<Array, Exception> {
        let v_ch = video.shape()[0];
        let v_tok = video.reshape(&[v_ch, self.v_tokens as i32])?.t();
        let v_tok_64 = if v_ch < 64 {
            let z = zeros::<f32>(&[self.v_tokens as i32, 64 - v_ch])?;
            concatenate_axis(&[&v_tok, &z], 1)?
        } else {
            v_tok
        };
        if self.a_tokens > 0 {
            concatenate_axis(&[&v_tok_64, audio, &self.tail_x], 0)
        } else {
            concatenate_axis(&[&v_tok_64, &self.tail_x], 0)
        }
    }

    /// Build `[total, time_channel_dim]` sinusoidal time embedding for one Euler step.
    /// Reference rows stay clean at `t = 0.0`; padding rows `[valid..]` are zeroed.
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
        for r in self.valid..self.total {
            let base = r * self.time_channel_dim;
            tf[base..base + self.time_channel_dim].fill(0.0);
        }
        Array::from_slice(&tf, &[self.total as i32, self.time_channel_dim as i32])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequence_with_refs_layout_and_coords() -> Result<(), Exception> {
        let cfg = DataProxyConfig {
            audio_latent_fps: 43.06640625,
            time_pos_fps: 12.5,
            time_channel_dim: 64,
        };
        let text = zeros::<f32>(&[10, 5120])?.as_dtype(Dtype::Bfloat16)?;
        let ref_aud = zeros::<f32>(&[43, 64])?;
        let ref_img = zeros::<f32>(&[48, 1, 8, 12])?;
        let ref_vid = zeros::<f32>(&[48, 2, 8, 12])?;
        let refs = References {
            audios: vec![ref_aud],
            images: vec![ref_img],
            videos: vec![ref_vid],
            audio_parents: vec![0], // paired with video 0!
        };
        let seq = Magi2Sequence::build_with_refs(&cfg, (2, 4, 4), 12.5, 4, 20, &text, &refs, 4)?;
        // V=32, A=20, L=10, ref_aud=43, ref_img=96, ref_vid=192 -> valid=393 -> total=396 (pad=3)
        assert_eq!(seq.valid, 32 + 20 + 10 + 43 + 96 + 192);
        assert_eq!(seq.total, 396);
        assert_eq!(seq.modality.len(), 396);
        assert_eq!(seq.coords_4axis.len(), 396 * 10);
        // Paired audio (row 62) and video 0 (row 62+43+96=201) must share the same text_pos group!
        let aud_group = seq.coords_4axis[62 * 10];
        let img_group = seq.coords_4axis[(62 + 43) * 10];
        let vid_group = seq.coords_4axis[(62 + 43 + 96) * 10];
        assert_eq!(aud_group, vid_group, "paired ref audio & video must share slot group");
        assert_eq!(img_group + 1.0, vid_group, "image slot precedes video slot");

        let v = zeros::<f32>(&[48, 2, 4, 4])?;
        let a = zeros::<f32>(&[20, 64])?;
        let x = seq.pack_x(&v, &a)?;
        assert_eq!(x.shape(), &[396, 64]);
        Ok(())
    }
}
