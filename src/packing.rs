//! Bit-exact packed-sequence geometry for MiniMax-H3 (`[text | keyframe cond | audio | video]`).
//!
//! Coordinates are built in float64 to match the upstream NumPy/PyTorch 40-units-per-second
//! shared rotary clock before casting to float32.

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, cos, sin},
    Array, Dtype,
};

pub const FPS: usize = 24;
pub const SHORT_EDGE: usize = 768;
pub const MAX_PIXELS: usize = 768 * 1344;
pub const CANVAS_MULTIPLE: usize = 32;
pub const FRAMES_PER_CHUNK: usize = 17;
pub const LATENTS_PER_CHUNK: usize = 5;
pub const AUDIO_LATENTS_PER_SECOND: usize = 40;
pub const AUDIO_CHANNELS: usize = 2;
pub const KEYFRAME_NOISE_AUG: f32 = 0.999;

pub const TAG_VIDEO: i32 = 0;
pub const TAG_TEXT: i32 = 1;
pub const TAG_AUDIO: i32 = 2;
pub const MODALITY_NUM: i32 = 3;

const ROPE_FRAME_RESCALE: f64 = 5.0 / 3.0;
const ROPE_FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const ROPE_SPATIAL_SCALE: f64 = 32.0;

pub fn resolve_canvas_size(aspect_w: f64, aspect_h: f64) -> (usize, usize) {
    let ratio = aspect_w / aspect_h;
    let (mut width, mut height) = if ratio >= 1.0 {
        (SHORT_EDGE as f64 * ratio, SHORT_EDGE as f64)
    } else {
        (SHORT_EDGE as f64, SHORT_EDGE as f64 / ratio)
    };
    let area = width * height;
    if area > MAX_PIXELS as f64 {
        let scale = (MAX_PIXELS as f64 / area).sqrt();
        width *= scale;
        height *= scale;
    }
    let m = CANVAS_MULTIPLE as f64;
    let h = ((height / m).round() * m).max(m) as usize;
    let w = ((width / m).round() * m).max(m) as usize;
    (h, w)
}

pub fn align_num_frames(mut num_frames: usize) -> usize {
    assert!(num_frames >= 1);
    while num_frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK {
        num_frames += 1;
    }
    num_frames
}

pub fn video_latent_num_frames(num_frames: usize) -> usize {
    assert_eq!(num_frames % FRAMES_PER_CHUNK, LATENTS_PER_CHUNK);
    (num_frames - LATENTS_PER_CHUNK) / FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2
}

pub fn audio_latent_num_frames(num_frames: usize) -> usize {
    ((num_frames as f64) / (FPS as f64) * (AUDIO_LATENTS_PER_SECOND as f64)).round() as usize
}

fn spatial_position_grid(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let n = dim / patch;
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let step = ratio / (n as f64);
    (0..n)
        .map(|i| (left + (i as f64) * step) * ROPE_SPATIAL_SCALE)
        .collect()
}

fn temporal_position_grid(num_latent_frames: usize, origin: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(num_latent_frames);
    let mut acc = 0.0f64;
    out.push(origin);
    for i in 0..num_latent_frames.saturating_sub(1) {
        acc += ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % 5];
        out.push(origin + acc);
    }
    out
}

fn temporal_position_span(num_latent_frames: usize) -> f64 {
    let mut spans: Vec<f64> = (0..num_latent_frames)
        .map(|i| ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % 5])
        .collect();
    // Pairwise sum matching NumPy's float64 sum
    while spans.len() > 1 {
        let mut next = Vec::with_capacity((spans.len() + 1) / 2);
        let mut i = 0;
        while i + 1 < spans.len() {
            next.push(spans[i] + spans[i + 1]);
            i += 2;
        }
        if i < spans.len() {
            next.push(spans[i]);
        }
        spans = next;
    }
    spans.first().copied().unwrap_or(0.0)
}

#[derive(Debug, Clone)]
pub struct PackedSequence {
    pub seq_len: usize,
    pub num_text: usize,
    pub num_cond_video: usize,
    pub num_audio: usize,
    pub num_target_video: usize,
    pub condition_start: usize,
    pub audio_start: usize,
    pub video_start: usize,
    /// `[seq_len, 3]` float32
    pub position_ids: Array,
    /// `[seq_len]` int32
    pub token_tags: Vec<i32>,
    pub token_tags_arr: Array,
}

impl PackedSequence {
    pub fn build(
        text_tags: &[i32],
        num_latent_frames: usize,
        latent_h: usize,
        latent_w: usize,
        num_audio_latents: usize,
        patch_size: [usize; 3],
        keyframe_anchors: &[&str],
    ) -> Result<Self, Exception> {
        let [_, ph, pw] = patch_size;
        let rows_per_frame = (latent_h / ph) * (latent_w / pw);
        let num_text = text_tags.len();
        let num_cond_video = keyframe_anchors.len() * rows_per_frame;
        let num_audio = num_audio_latents * AUDIO_CHANNELS;
        let num_target_video = num_latent_frames * rows_per_frame;
        let seq_len = num_text + num_cond_video + num_audio + num_target_video;

        let condition_start = num_text;
        let audio_start = condition_start + num_cond_video;
        let video_start = audio_start + num_audio;

        let mut pos = vec![0.0f64; seq_len * 3];
        for i in 0..num_text {
            pos[i * 3] = i as f64;
        }

        let sqrt_area = ((latent_h * latent_w) as f64).sqrt();
        let h_grid = spatial_position_grid(latent_h, ph, sqrt_area);
        let w_grid = spatial_position_grid(latent_w, pw, sqrt_area);
        let mut frame_hw = Vec::with_capacity(rows_per_frame * 2);
        for &hv in &h_grid {
            for &wv in &w_grid {
                frame_hw.push((hv, wv));
            }
        }

        for (idx, &anchor) in keyframe_anchors.iter().enumerate() {
            let anchor_t = match anchor {
                "first" => num_text as f64,
                "last" => num_text as f64 + temporal_position_span(num_latent_frames) - ROPE_FRAME_RESCALE,
                other => return Err(Exception::custom(format!("unknown keyframe anchor: {other}"))),
            };
            let lo = condition_start + idx * rows_per_frame;
            for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
                let o = (lo + r) * 3;
                pos[o] = anchor_t;
                pos[o + 1] = hv;
                pos[o + 2] = wv;
            }
        }

        // Audio rows: channel-major, shared clock, pinned to width extremes.
        let w_left = w_grid[0];
        let w_right = *w_grid.last().unwrap();
        for ch in 0..AUDIO_CHANNELS {
            let wv = if ch == 0 { w_left } else { w_right };
            for a in 0..num_audio_latents {
                let row = audio_start + ch * num_audio_latents + a;
                pos[row * 3] = num_text as f64 + a as f64;
                pos[row * 3 + 1] = 0.0;
                pos[row * 3 + 2] = wv;
            }
        }

        // Target video rows
        let t_grid = temporal_position_grid(num_latent_frames, num_text as f64);
        for (f, &tv) in t_grid.iter().enumerate() {
            let lo = video_start + f * rows_per_frame;
            for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
                let o = (lo + r) * 3;
                pos[o] = tv;
                pos[o + 1] = hv;
                pos[o + 2] = wv;
            }
        }

        let pos_f32: Vec<f32> = pos.into_iter().map(|v| v as f32).collect();
        let position_ids = Array::from_slice(&pos_f32, &[seq_len as i32, 3]);

        let mut token_tags = Vec::with_capacity(seq_len);
        token_tags.extend_from_slice(text_tags);
        token_tags.resize(audio_start, TAG_VIDEO);
        token_tags.resize(video_start, TAG_AUDIO);
        token_tags.resize(seq_len, TAG_VIDEO);
        let token_tags_arr = Array::from_slice(&token_tags, &[seq_len as i32]);

        Ok(Self {
            seq_len,
            num_text,
            num_cond_video,
            num_audio,
            num_target_video,
            condition_start,
            audio_start,
            video_start,
            position_ids,
            token_tags,
            token_tags_arr,
        })
    }

    /// Build 3D RoPE `(cos, sin)` tables of shape `[seq_len, 2 * 3 * inv_freq_len]` in float32.
    pub fn build_rope(&self, inv_freq_len: usize, theta: f64) -> Result<(Array, Array), Exception> {
        let inv_freq_vec: Vec<f32> = (0..inv_freq_len)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / (2 * inv_freq_len) as f64)) as f32)
            .collect();
        let inv_freq = Array::from_slice(&inv_freq_vec, &[1, 1, inv_freq_len as i32]);
        let pos = self.position_ids.reshape(&[self.seq_len as i32, 3, 1])?;
        let freqs = pos.multiply(&inv_freq)?; // [seq, 3, n]
        let freqs = freqs.reshape(&[self.seq_len as i32, (3 * inv_freq_len) as i32])?;
        let freqs2 = concatenate_axis(&[&freqs, &freqs], -1)?;
        let c = cos(&freqs2)?;
        let s = sin(&freqs2)?;
        c.eval()?;
        s.eval()?;
        Ok((c, s))
    }

    /// Build per-row `adaln_indices` `[seq_len]` int32 for a step against a global timestep lookup.
    pub fn build_step_adaln_indices(
        &self,
        video_t_idx: i32,
        audio_t_idx: i32,
        cond_video_t_idx: i32,
    ) -> (Array, Array) {
        let mut t_idx = vec![video_t_idx; self.seq_len];
        for i in self.condition_start..self.audio_start {
            t_idx[i] = cond_video_t_idx;
        }
        for i in self.audio_start..self.video_start {
            t_idx[i] = audio_t_idx;
        }
        let mut adaln = Vec::with_capacity(self.seq_len);
        for i in 0..self.seq_len {
            let tag = self.token_tags[i].max(0);
            adaln.push(t_idx[i] * MODALITY_NUM + tag);
        }
        (
            Array::from_slice(&t_idx, &[self.seq_len as i32]),
            Array::from_slice(&adaln, &[self.seq_len as i32]),
        )
    }
}

/// Patchify `[1, C, F, H, W]` -> `[F/pt * H/ph * W/pw, C * pt * ph * pw]`.
pub fn patchify_video_latents(latents: &Array, patch_size: [usize; 3]) -> Result<Array, Exception> {
    let sh = latents.shape();
    let [b, c, f, h, w] = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let [pt, ph, pw] = [patch_size[0] as i32, patch_size[1] as i32, patch_size[2] as i32];
    let x = latents.reshape(&[b, c, f / pt, pt, h / ph, ph, w / pw, pw])?;
    let x = x.transpose_axes(&[0, 2, 4, 6, 1, 3, 5, 7])?;
    x.reshape(&[-1, c * pt * ph * pw])
}

/// Unpatchify `[N, C * pt * ph * pw]` -> `[1, C, F, H, W]`.
pub fn unpatchify_video_tokens(
    rows: &Array,
    num_latent_frames: usize,
    latent_h: usize,
    latent_w: usize,
    channels: usize,
    patch_size: [usize; 3],
) -> Result<Array, Exception> {
    let [pt, ph, pw] = [patch_size[0] as i32, patch_size[1] as i32, patch_size[2] as i32];
    let x = rows.reshape(&[
        1,
        num_latent_frames as i32 / pt,
        latent_h as i32 / ph,
        latent_w as i32 / pw,
        channels as i32,
        pt,
        ph,
        pw,
    ])?;
    let x = x.transpose_axes(&[0, 4, 1, 5, 2, 6, 3, 7])?;
    x.reshape(&[1, channels as i32, num_latent_frames as i32, latent_h as i32, latent_w as i32])
}

/// Unpack `[2 * A, C]` audio rows -> `[2, C, A]` (two stereo channels as batch=2).
pub fn unpack_audio_tokens(rows: &Array, num_audio_latents: usize) -> Result<Array, Exception> {
    let c = rows.shape()[rows.ndim() - 1];
    let x = rows.reshape(&[AUDIO_CHANNELS as i32, num_audio_latents as i32, c])?;
    x.transpose_axes(&[0, 2, 1])
}

/// Compute `timestep_embedding(timesteps, dim)` in float32, cosine before sine.
pub fn timestep_embedding(timesteps: &Array, dim: usize) -> Result<Array, Exception> {
    let half = dim / 2;
    let max_period = 10000.0f64;
    let freqs_vec: Vec<f32> = (0..half)
        .map(|i| (-max_period.ln() * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    let freqs = Array::from_slice(&freqs_vec, &[1, half as i32]);
    let t = timesteps.as_dtype(Dtype::Float32)?.reshape(&[-1, 1])?;
    let args = t.multiply(&freqs)?;
    concatenate_axis(&[&cos(&args)?, &sin(&args)?], -1)
}
