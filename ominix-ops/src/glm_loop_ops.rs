//! Shared Metal SIMD operators for Loop Transformers (GLM-5.4 `glm_loop`):
//! - Zero-shared-memory 128-dim orthonormal Walsh-Hadamard Transform (`normalized_hadamard`)
//! - Interleaved 3-axis MRoPE (`mrope_interleave`, exact HF `apply_rotary_pos_emb_interleave`)
//! - Fused Indexer Interleaved MRoPE + 128-dim WHT (`mrope_wht_128`, single GPU launch!)
//! - Fused Loop Damp Gate beta + residual blend (`loop_damp_beta`, `loop_damp_blend`)

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};
use crate::metal_headers::METAL_SIMD_HDR;

/// Default BF16 epsilon matching PyTorch `F.rms_norm(bf16_tensor, (D,))` (`torch.finfo(bfloat16).eps = 2^-7`).
pub const BF16_FINFO_EPS: f32 = 1.0 / 128.0;

/// Compute the round-robin 3-axis MRoPE pair assignment table matching
/// HuggingFace `GlmLoopRotaryEmbedding.compute_mrope_axes(mrope_section)`.
///
/// For `[8, 12, 12]`, returns 32 axis IDs in `{0 (T), 1 (H), 2 (W)}`.
pub fn compute_mrope_axes(mrope_section: &[usize; 3]) -> Vec<i32> {
    let mut rem = *mrope_section;
    let total: usize = rem.iter().sum();
    let mut axes = Vec::with_capacity(total);
    for pair in 0..total {
        let mut axis = pair % 3;
        while rem[axis] == 0 {
            axis = (axis + 1) % 3;
        }
        axes.push(axis as i32);
        rem[axis] -= 1;
    }
    axes
}

/// Precompute inverse RoPE frequencies `1.0 / (theta ** (2*i / rope_dim))` (`F32 [rope_dim / 2]`).
pub fn compute_rope_inv_freq(rope_dim: usize, rope_theta: f32) -> Vec<f32> {
    let half = rope_dim / 2;
    (0..half)
        .map(|i| {
            let exp = (2 * i) as f64 / (rope_dim as f64);
            (1.0 / (rope_theta as f64).powf(exp)) as f32
        })
        .collect()
}

pub struct GlmLoopOps {
    wht_128: MetalKernel,
    mrope_interleave: MetalKernel,
    mrope_wht_128: MetalKernel,
    damp_beta: MetalKernel,
    damp_blend: MetalKernel,
}

impl GlmLoopOps {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            wht_128: MetalKernel::new(
                "ominix_wht_128",
                &["x"],
                &["y"],
                include_str!("../metal/wht_128.metal"),
                METAL_SIMD_HDR,
            )?,
            mrope_interleave: MetalKernel::new(
                "ominix_mrope_interleave",
                &["x", "pos_ids", "inv_freq", "axis_map"],
                &["y"],
                include_str!("../metal/mrope_interleave.metal"),
                METAL_SIMD_HDR,
            )?,
            mrope_wht_128: MetalKernel::new(
                "ominix_mrope_wht_128",
                &["x", "pos_ids", "inv_freq", "axis_map"],
                &["y"],
                include_str!("../metal/mrope_wht_128.metal"),
                METAL_SIMD_HDR,
            )?,
            damp_beta: MetalKernel::new(
                "ominix_loop_damp_beta",
                &["x", "gate_w", "gate_b", "eps"],
                &["beta"],
                include_str!("../metal/loop_damp_beta.metal"),
                METAL_SIMD_HDR,
            )?,
            damp_blend: MetalKernel::new(
                "ominix_loop_damp_blend",
                &["ci", "h", "beta"],
                &["out"],
                include_str!("../metal/loop_damp_blend.metal"),
                METAL_SIMD_HDR,
            )?,
        })
    }

    /// Orthonormal Walsh-Hadamard Transform along the last dimension (FP32 butterflies, scaled by `D^-0.5`).
    /// Uses zero-shared-mem Metal SIMD `ominix_wht_128` for `D == 128` BF16, and exact FP32 MLX fallback otherwise.
    pub fn normalized_hadamard(&self, x: &Array) -> Result<Array, Exception> {
        let orig_shape = x.shape().to_vec();
        let width = *orig_shape.last().unwrap();
        if width <= 0 || (width & (width - 1)) != 0 {
            return Err(Exception::custom(format!(
                "normalized_hadamard requires power-of-two width, got {width}"
            )));
        }
        let rows: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
        if width == 128 && x.dtype() == Dtype::Bfloat16 {
            let x2d = mlx_rs::ops::contiguous(&x.reshape(&[rows, 128])?)?;
            let out = self
                .wht_128
                .apply(
                    &[&x2d],
                    &Launch {
                        outputs: &[(&[rows, 128], Dtype::Bfloat16)],
                        grid: [rows * 32, 1, 1],
                        threadgroup: [32, 1, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            return out.reshape(&orig_shape);
        }
        normalized_hadamard_ref(x)
    }

    /// Interleaved 3-axis MRoPE matching HuggingFace `apply_rotary_pos_emb_interleave`:
    /// reads interleaved pairs `(x[2i], x[2i+1])` on `[0..rope_dim)` and outputs de-interleaved
    /// `[real_0..H-1, imag_0..H-1, pass_dims...]`.
    ///
    /// - `x`: `[B, H, L, D]` (BF16)
    /// - `pos_ids`: `[3, L]` (Int32)
    /// - `inv_freq`: `[rope_dim / 2]` (Float32)
    /// - `axis_map`: `[rope_dim / 2]` (Int32)
    pub fn mrope_interleave(
        &self,
        x: &Array,
        pos_ids: &Array,
        inv_freq: &Array,
        axis_map: &Array,
        rope_dim: i32,
    ) -> Result<Array, Exception> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(Exception::custom(format!(
                "mrope_interleave expects 4D [B, H, L, D], got {:?}",
                sh
            )));
        }
        let (b, h, l, d) = (sh[0], sh[1], sh[2], sh[3]);
        let bh = b * h;
        let half_r = rope_dim / 2;
        let x3d = mlx_rs::ops::contiguous(&x.as_dtype(Dtype::Bfloat16)?.reshape(&[bh, l, d])?)?;
        let pos_c = mlx_rs::ops::contiguous(&pos_ids.as_dtype(Dtype::Int32)?)?;
        let inv_c = mlx_rs::ops::contiguous(&inv_freq.as_dtype(Dtype::Float32)?)?;
        let ax_c = mlx_rs::ops::contiguous(&axis_map.as_dtype(Dtype::Int32)?)?;

        let y3d = self
            .mrope_interleave
            .apply(
                &[&x3d, &pos_c, &inv_c, &ax_c],
                &Launch {
                    outputs: &[(&[bh, l, d], Dtype::Bfloat16)],
                    grid: [l * half_r, bh, 1],
                    threadgroup: [half_r, 1, 1],
                    ints: &[("ROPE_DIM", rope_dim)],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        y3d.reshape(&[b, h, l, d])
    }

    /// Fused GLM-5.4 Indexer Interleaved MRoPE + Orthonormal Walsh-Hadamard Transform.
    /// When `D == 128 && rope_dim == 64`, executes in a SINGLE Metal SIMD launch (`ominix_mrope_wht_128`).
    /// For smaller synthetic widths (`D != 128` or `rope_dim != 64`), composes `mrope_interleave` + `normalized_hadamard`.
    pub fn mrope_wht(
        &self,
        x: &Array,
        pos_ids: &Array,
        inv_freq: &Array,
        axis_map: &Array,
        rope_dim: i32,
    ) -> Result<Array, Exception> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(Exception::custom(format!(
                "mrope_wht expects 4D [B, H, L, D], got {:?}",
                sh
            )));
        }
        let (b, h, l, d) = (sh[0], sh[1], sh[2], sh[3]);
        if d == 128 && rope_dim == 64 {
            let bh = b * h;
            let x3d =
                mlx_rs::ops::contiguous(&x.as_dtype(Dtype::Bfloat16)?.reshape(&[bh, l, 128])?)?;
            let pos_c = mlx_rs::ops::contiguous(&pos_ids.as_dtype(Dtype::Int32)?)?;
            let inv_c = mlx_rs::ops::contiguous(&inv_freq.as_dtype(Dtype::Float32)?)?;
            let ax_c = mlx_rs::ops::contiguous(&axis_map.as_dtype(Dtype::Int32)?)?;
            let y3d = self
                .mrope_wht_128
                .apply(
                    &[&x3d, &pos_c, &inv_c, &ax_c],
                    &Launch {
                        outputs: &[(&[bh, l, 128], Dtype::Bfloat16)],
                        grid: [l * 32, bh, 1],
                        threadgroup: [32, 1, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            return y3d.reshape(&[b, h, l, 128]);
        }
        let rot = self.mrope_interleave(x, pos_ids, inv_freq, axis_map, rope_dim)?;
        self.normalized_hadamard(&rot)
    }

    /// Fused Loop Damp Gate beta: `sigmoid(linear(rms_norm(cycle_input, eps), gate_w, gate_b))`.
    /// - `cycle_input`: `[B, L, D]` BF16
    /// - `gate_w`: `[1, D]` BF16
    /// - `gate_b`: `[1]` BF16
    /// Returns `beta`: `[B, L, 1]` BF16.
    pub fn loop_damp_beta(
        &self,
        cycle_input: &Array,
        gate_w: &Array,
        gate_b: &Array,
        eps: f32,
    ) -> Result<Array, Exception> {
        let orig = cycle_input.shape().to_vec();
        let d = *orig.last().unwrap();
        let m: i32 = orig[..orig.len() - 1].iter().product();
        let x2d = mlx_rs::ops::contiguous(&cycle_input.as_dtype(Dtype::Bfloat16)?.reshape(&[m, d])?)?;
        let w2d = mlx_rs::ops::contiguous(&gate_w.as_dtype(Dtype::Bfloat16)?.reshape(&[1, d])?)?;
        let b1d = mlx_rs::ops::contiguous(&gate_b.as_dtype(Dtype::Bfloat16)?.reshape(&[1])?)?;
        let eps_arr = Array::from_slice(&[eps], &[1]);

        let beta2d = self
            .damp_beta
            .apply(
                &[&x2d, &w2d, &b1d, &eps_arr],
                &Launch {
                    outputs: &[(&[m, 1], Dtype::Bfloat16)],
                    grid: [m * 256, 1, 1],
                    threadgroup: [256, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        let mut out_sh = orig;
        *out_sh.last_mut().unwrap() = 1;
        beta2d.reshape(&out_sh)
    }

    /// Fused Loop Damp Blend: `cycle_input + beta * (h - cycle_input)`.
    pub fn loop_damp_blend(
        &self,
        cycle_input: &Array,
        h: &Array,
        beta: &Array,
    ) -> Result<Array, Exception> {
        let orig = cycle_input.shape().to_vec();
        let d = *orig.last().unwrap();
        let m: i32 = orig[..orig.len() - 1].iter().product();
        let ci2d = mlx_rs::ops::contiguous(&cycle_input.as_dtype(Dtype::Bfloat16)?.reshape(&[m, d])?)?;
        let h2d = mlx_rs::ops::contiguous(&h.as_dtype(Dtype::Bfloat16)?.reshape(&[m, d])?)?;
        let b2d = mlx_rs::ops::contiguous(&beta.as_dtype(Dtype::Bfloat16)?.reshape(&[m, 1])?)?;
        let gx = ((d + 255) / 256) * 256;
        let y2d = self
            .damp_blend
            .apply(
                &[&ci2d, &h2d, &b2d],
                &Launch {
                    outputs: &[(&[m, d], Dtype::Bfloat16)],
                    grid: [gx, m, 1],
                    threadgroup: [256, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        y2d.reshape(&orig)
    }
}

/// Pure-MLX FP32 butterfly orthonormal Walsh-Hadamard reference (supports any power-of-2 width).
pub fn normalized_hadamard_ref(x: &Array) -> Result<Array, Exception> {
    let orig_dtype = x.dtype();
    let orig_shape = x.shape().to_vec();
    let width = *orig_shape.last().unwrap();
    let rows: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
    let mut vals = x.as_dtype(Dtype::Float32)?.reshape(&[rows, width])?;
    let mut stride = 1i32;
    while stride < width {
        let blocks = width / (2 * stride);
        let pairs = vals.reshape(&[rows, blocks, 2, stride])?;
        let left = pairs.index((.., .., 0, ..));
        let right = pairs.index((.., .., 1, ..));
        let sum = left.add(&right)?;
        let diff = left.subtract(&right)?;
        vals = mlx_rs::ops::stack_axis(&[&sum, &diff], 2)?.reshape(&[rows, width])?;
        stride *= 2;
    }
    let scale = Array::from_f32((width as f32).powf(-0.5));
    vals.multiply(&scale)?
        .as_dtype(orig_dtype)?
        .reshape(&orig_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_mrope_axes_8_12_12() {
        let axes = compute_mrope_axes(&[8, 12, 12]);
        assert_eq!(axes.len(), 32);
        assert_eq!(axes.iter().filter(|&&a| a == 0).count(), 8);
        assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 12);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 12);
        // Matches HuggingFace GlmLoopRotaryEmbedding.compute_mrope_axes([8, 12, 12]):
        // first 24 entries cycle 0,1,2; once axis 0 exhausts at pair=24, pair%3==0 wraps to axis 1.
        assert_eq!(&axes[0..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(&axes[24..32], &[1, 1, 2, 1, 1, 2, 2, 2]);
    }

    #[test]
    fn test_wht_128_gpu_parity_and_orthonormality() {
        let ops = GlmLoopOps::new().expect("GlmLoopOps::new");
        let rows = 37i32;
        let data: Vec<f32> = (0..(rows * 128))
            .map(|i| ((i as f32 * 0.37).sin() * 2.5) + ((i % 13) as f32 - 6.0) * 0.15)
            .collect();
        let x = Array::from_slice(&data, &[rows, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let y_gpu = ops.normalized_hadamard(&x).unwrap();
        let y_ref = normalized_hadamard_ref(&x).unwrap();
        // Involutory check: H(H(x)) == x!
        let y_inv = ops.normalized_hadamard(&y_gpu).unwrap();

        let y_gpu_f = y_gpu.as_dtype(Dtype::Float32).unwrap();
        let y_ref_f = y_ref.as_dtype(Dtype::Float32).unwrap();
        let y_inv_f = y_inv.as_dtype(Dtype::Float32).unwrap();
        let x_f = x.as_dtype(Dtype::Float32).unwrap();
        mlx_rs::transforms::eval([&y_gpu_f, &y_ref_f, &y_inv_f, &x_f]).unwrap();

        let mut max_err = 0.0f32;
        for (a, b) in y_gpu_f.as_slice::<f32>().iter().zip(y_ref_f.as_slice::<f32>()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err <= 1e-4, "WHT-128 GPU vs ref max_err={max_err}");

        let mut max_inv_err = 0.0f32;
        for (a, b) in y_inv_f.as_slice::<f32>().iter().zip(x_f.as_slice::<f32>()) {
            max_inv_err = max_inv_err.max((a - b).abs());
        }
        assert!(max_inv_err < 0.08, "WHT-128 H(H(x)) vs x max_err={max_inv_err}");
    }

    #[test]
    fn test_mrope_wht_128_fused_matches_unfused() {
        let ops = GlmLoopOps::new().expect("GlmLoopOps::new");
        let (b, h, l, d) = (1i32, 32i32, 5i32, 128i32);
        let data: Vec<f32> = (0..(b * h * l * d))
            .map(|i| ((i as f32 * 0.19).cos() * 1.3) - ((i % 7) as f32) * 0.1)
            .collect();
        let x = Array::from_slice(&data, &[b, h, l, d])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        // Distinct T, H, W positions (multimodal!)
        let pos_vec: Vec<i32> = vec![
            0, 1, 1, 2, 5, // T
            0, 1, 2, 3, 5, // H
            0, 2, 1, 4, 5, // W
        ];
        let pos_ids = Array::from_slice(&pos_vec, &[3, l]);
        let inv_freq = Array::from_slice(&compute_rope_inv_freq(64, 8_000_000.0), &[32]);
        let axis_map = Array::from_slice(&compute_mrope_axes(&[8, 12, 12]), &[32]);

        let y_fused = ops.mrope_wht(&x, &pos_ids, &inv_freq, &axis_map, 64).unwrap();
        let rot = ops
            .mrope_interleave(&x, &pos_ids, &inv_freq, &axis_map, 64)
            .unwrap();
        let y_unfused = ops.normalized_hadamard(&rot).unwrap();

        let yf = y_fused.as_dtype(Dtype::Float32).unwrap();
        let yu = y_unfused.as_dtype(Dtype::Float32).unwrap();
        mlx_rs::transforms::eval([&yf, &yu]).unwrap();

        let mut max_err = 0.0f32;
        for (a, b) in yf.as_slice::<f32>().iter().zip(yu.as_slice::<f32>()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err == 0.0, "Fused mrope_wht_128 should be bit-exact to unfused, got {max_err}");
    }

    #[test]
    fn test_loop_damp_gate_gpu_parity() {
        let ops = GlmLoopOps::new().expect("GlmLoopOps::new");
        let (b, l, d) = (1i32, 4i32, 6144i32);
        let ci_vec: Vec<f32> = (0..(b * l * d))
            .map(|i| ((i as f32 * 0.013).sin()) * 1.7)
            .collect();
        let h_vec: Vec<f32> = (0..(b * l * d))
            .map(|i| ((i as f32 * 0.029).cos()) * 2.1)
            .collect();
        let gw_vec: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.11).sin()) * 0.05).collect();
        let gb_vec: Vec<f32> = vec![-0.25f32];

        let ci = Array::from_slice(&ci_vec, &[b, l, d])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let h = Array::from_slice(&h_vec, &[b, l, d])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let gw = Array::from_slice(&gw_vec, &[1, d])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let gb = Array::from_slice(&gb_vec, &[1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();

        let beta_gpu = ops.loop_damp_beta(&ci, &gw, &gb, BF16_FINFO_EPS).unwrap();
        let out_gpu = ops.loop_damp_blend(&ci, &h, &beta_gpu).unwrap();

        // Reference via MLX ops
        let ci32 = ci.as_dtype(Dtype::Float32).unwrap();
        let var = ci32.multiply(&ci32).unwrap().mean_axis(-1, true).unwrap();
        let inv_rms = var
            .add(Array::from_f32(BF16_FINFO_EPS))
            .unwrap()
            .rsqrt()
            .unwrap();
        let normed = ci32.multiply(&inv_rms).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
        let lin = mlx_rs::ops::matmul(&normed.as_dtype(Dtype::Float32).unwrap(), &gw.as_dtype(Dtype::Float32).unwrap().t())
            .unwrap()
            .add(&gb.as_dtype(Dtype::Float32).unwrap())
            .unwrap();
        let beta_ref = mlx_rs::ops::sigmoid(&lin).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
        let diff = h.subtract(&ci).unwrap();
        let out_ref = ci.add(&beta_ref.multiply(&diff).unwrap()).unwrap();

        let bg = beta_gpu.as_dtype(Dtype::Float32).unwrap();
        let br = beta_ref.as_dtype(Dtype::Float32).unwrap();
        let og = out_gpu.as_dtype(Dtype::Float32).unwrap();
        let or_ = out_ref.as_dtype(Dtype::Float32).unwrap();
        mlx_rs::transforms::eval([&bg, &br, &og, &or_]).unwrap();

        let mut b_err = 0.0f32;
        for (a, b) in bg.as_slice::<f32>().iter().zip(br.as_slice::<f32>()) {
            b_err = b_err.max((a - b).abs());
        }
        let mut o_err = 0.0f32;
        for (a, b) in og.as_slice::<f32>().iter().zip(or_.as_slice::<f32>()) {
            o_err = o_err.max((a - b).abs());
        }
        assert!(b_err <= 1e-2, "beta max_err={b_err}");
        assert!(o_err <= 2e-2, "blend max_err={o_err}");
    }
}
