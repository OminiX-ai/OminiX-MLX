//! Native MLX 0.32.5 Metal 4 NAX `nvfp4` (`E2M1` + `E4M3FN` `gs=16`) quantized matmul,
//! grouped expert `gather_qmm`, `dequantize`, CuTe `32x4x4` scale unswizzle for
//! `DAGroup-PKU/RBA-MAGI-2-NVFP4`, and native SDPA with attention sinks.

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Dtype, Stream};

/// Global scale denominator baked into `DAGroup-PKU/RBA-MAGI-2-NVFP4` `float8_e4m3fn` block scales:
/// `w_hat = e2m1(q) * (float32(s_e4m3fn) / 1024.0)`.
pub const RBA_NVFP4_GLOBAL_GAIN: f32 = 1024.0;
pub const RBA_NVFP4_INV_GAIN: f32 = 1.0 / RBA_NVFP4_GLOBAL_GAIN;

fn opt_int(v: i32) -> mlx_sys::mlx_optional_int_ {
    mlx_sys::mlx_optional_int_ {
        value: v,
        has_value: true,
    }
}

fn opt_dtype(dt: Option<Dtype>) -> mlx_sys::mlx_optional_dtype_ {
    match dt {
        Some(d) => mlx_sys::mlx_optional_dtype_ {
            value: d.into(),
            has_value: true,
        },
        None => mlx_sys::mlx_optional_dtype_ {
            value: 0,
            has_value: false,
        },
    }
}

/// Unswizzle `DAGroup-PKU/RBA-MAGI-2-NVFP4` CuTe `32x4x4` `scales_swizzled`
/// (`[E, N * K / 16]` `uint8`) into row-major `[E, N, K / 16]` `uint8` (`float8_e4m3fn` raw bytes)
/// directly consumable by MLX `nvfp4` (`group_size=16, bits=4`).
pub fn unswizzle_rba_scales(
    scales_swizzled: &Array,
    n: i32,
    k: i32,
) -> Result<Array, Exception> {
    let sh = scales_swizzled.shape();
    let e = sh[0];
    let g = k / 16;
    if n % 128 != 0 || g % 4 != 0 {
        return Err(Exception::custom(format!(
            "unswizzle_rba_scales expects N%128==0 and (K/16)%4==0, got N={n}, K={k}"
        )));
    }
    scales_swizzled
        .reshape(&[e, n / 128, g / 4, 32, 4, 4])?
        .transpose_axes(&[0, 1, 4, 3, 2, 5])?
        .reshape(&[e, n, g])?
        .contiguous()
}

/// View packed `[..., N, K/2]` `uint8` nibbles as `[..., N, K/8]` `uint32` (little-endian
/// identical byte order: nibble 0 in bits 0..3, nibble 1 in bits 4..7, ..., nibble 7 in bits 28..31)
/// for MLX `quantized_matmul` / `gather_qmm` (`mode="nvfp4", group_size=16, bits=4`).
pub fn view_u8_nibbles_as_u32(qweight_u8: &Array) -> Result<Array, Exception> {
    let c = qweight_u8.contiguous()?;
    let mut new_shape = c.shape().to_vec();
    let last = new_shape.last_mut().ok_or_else(|| Exception::custom("empty qweight shape"))?;
    if *last % 4 != 0 {
        return Err(Exception::custom(format!(
            "qweight last dim must be multiple of 4 bytes, got {}",
            *last
        )));
    }
    *last /= 4;
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_view(
            &mut res,
            c.as_ptr(),
            Dtype::Uint32.into(),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_view u8->u32 failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Native MLX `nvfp4` (`group_size=16, bits=4`, no biases) dequantize.
pub fn nvfp4_dequantize(
    w_u32: &Array,
    scales_u8: &Array,
    out_dtype: Dtype,
) -> Result<Array, Exception> {
    let mode = CString::new("nvfp4").unwrap();
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let null_biases = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_dequantize(
            &mut res,
            w_u32.as_ptr(),
            scales_u8.as_ptr(),
            null_biases,
            opt_int(16),
            opt_int(4),
            mode.as_ptr(),
            opt_dtype(Some(out_dtype)),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_dequantize(mode=nvfp4) failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Native MLX Metal 4 NAX `nvfp4` (`group_size=16, bits=4`, no biases) quantized matmul.
pub fn nvfp4_quantized_matmul(
    x: &Array,
    w_u32: &Array,
    scales_u8: &Array,
    transpose: bool,
) -> Result<Array, Exception> {
    let mode = CString::new("nvfp4").unwrap();
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let null_biases = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_quantized_matmul(
            &mut res,
            x.as_ptr(),
            w_u32.as_ptr(),
            scales_u8.as_ptr(),
            null_biases,
            transpose,
            opt_int(16),
            opt_int(4),
            mode.as_ptr(),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_quantized_matmul(mode=nvfp4) failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Native MLX Metal 4 NAX `nvfp4` (`group_size=16, bits=4`, no biases) grouped expert `gather_qmm`.
pub fn nvfp4_gather_qmm(
    x: &Array,
    w_u32: &Array,
    scales_u8: &Array,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    transpose: bool,
    sorted_indices: bool,
) -> Result<Array, Exception> {
    let mode = CString::new("nvfp4").unwrap();
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let null_biases = mlx_sys::mlx_array_new();
        let lhs_ptr = lhs_indices.map(|a| a.as_ptr()).unwrap_or_else(|| mlx_sys::mlx_array_new());
        let rhs_ptr = rhs_indices.map(|a| a.as_ptr()).unwrap_or_else(|| mlx_sys::mlx_array_new());
        let status = mlx_sys::mlx_gather_qmm(
            &mut res,
            x.as_ptr(),
            w_u32.as_ptr(),
            scales_u8.as_ptr(),
            null_biases,
            lhs_ptr,
            rhs_ptr,
            transpose,
            opt_int(16),
            opt_int(4),
            mode.as_ptr(),
            sorted_indices,
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_gather_qmm(mode=nvfp4) failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Resolve Sol-Sage2 block-sparse `keep_frac` from `MAGI2_SOL_KEEP` env var:
/// - `"0"` / `"off"` / `"dense"` -> `0.0` (exact dense SageAttention-2)
/// - `"auto"` (default) -> `0.0` for `S < 20480`, `0.20` for `20480..48000` (540p 12.5fps), `0.16` for `S >= 48000` (540p 25fps & 720p; full `+/-1` frame pinning floor in `nax_sage.rs` still guaranteed!)
/// - explicit float (e.g. `"0.16"`, `"0.25"`) -> that exact `keep_frac`.
pub fn resolve_sol_keep_frac(seq_len: i32) -> f32 {
    match std::env::var("MAGI2_SOL_KEEP") {
        Ok(val) => {
            let s = val.trim().to_ascii_lowercase();
            if s.is_empty() || s == "auto" {
                auto_sol_keep(seq_len)
            } else if s == "0" || s == "off" || s == "false" || s == "dense" {
                0.0
            } else {
                s.parse::<f32>().unwrap_or(0.0)
            }
        }
        Err(_) => auto_sol_keep(seq_len),
    }
}

/// Resolve Step-0 middle-layer (`MoE layers 2..37`) Sol-Sage2 `keep_frac` from `MAGI2_STEP0_SOL_KEEP`:
/// Boundary `mm_layers` (`0, 1, 38, 39`) ALWAYS stay 100% dense on Step 0 to establish global structure
/// from pure Gaussian noise; middle MoE layers can safely engage higher-keep `Sol-Sage2` (`0.30` at `S >= 48K`)
/// once L0–L1 have established global text-conditioned structure. Returns `0.0` whenever `MAGI2_SOL_KEEP=0`.
pub fn resolve_step0_sol_keep_frac(seq_len: i32) -> f32 {
    if resolve_sol_keep_frac(seq_len) <= 0.0 {
        return 0.0;
    }
    match std::env::var("MAGI2_STEP0_SOL_KEEP") {
        Ok(val) => {
            let s = val.trim().to_ascii_lowercase();
            if s.is_empty() || s == "auto" {
                if seq_len >= 48_000 { 0.30 } else { 0.0 }
            } else if s == "0" || s == "off" || s == "false" || s == "dense" {
                0.0
            } else {
                s.parse::<f32>().unwrap_or(0.0)
            }
        }
        Err(_) => {
            if seq_len >= 48_000 { 0.30 } else { 0.0 }
        }
    }
}

fn auto_sol_keep(seq_len: i32) -> f32 {
    if seq_len >= 48_000 {
        0.16
    } else if seq_len >= 20_480 {
        0.20
    } else {
        0.0
    }
}

/// Native MLX `fast::scaled_dot_product_attention` with per-head attention `sinks [H]` (FP32/BF16).
/// Inputs `q [B, H_q, S, D]`, `k [B, H_kv, S, D]`, `v [B, H_kv, S, D]`.
/// When `MAGI2_SAGE_ATTN != 0` (default enabled), automatically uses 4-SG Metal 4 NAX INT8 GQA
/// SageAttention-2 (dense or Sol-Sage2 block-sparse when `video_tokens > 0 && keep_frac > 0`).
pub fn sdpa_with_sinks(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: &Array,
) -> Result<Array, Exception> {
    sdpa_with_sinks_sol(q, k, v, scale, sinks, 0, 0, 0.0)
}

/// MAGI-2 attention dispatch supporting:
///   1. Unified Direct Block-Sparse `Sol-Sage2 GQA+Sinks` (video-first block-sparse + exact suffix)
///   2. Dense 4-SG NAX INT8 GQA `SageAttention-2 + Sinks`
///   3. Exact MLX built-in BF16 SDPA + Sinks fallback (`MAGI2_SAGE_ATTN=0`).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_with_sinks_sol(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: &Array,
    video_tokens: i32,
    rows_per_frame: i32,
    keep_frac: f32,
) -> Result<Array, Exception> {
    let want_sage = std::env::var("MAGI2_SAGE_ATTN")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if want_sage {
        if keep_frac > 0.0 && video_tokens >= 2048 {
            if let Some(out) = ominix_ops::nax_sage::sol_sage2_attention_gqa_sinks(
                q,
                k,
                v,
                scale,
                sinks,
                video_tokens,
                rows_per_frame,
                keep_frac,
            )? {
                return Ok(out);
            }
        }
        if let Some(out) = ominix_ops::nax_sage::sage2_attention_gqa_sinks(q, k, v, scale, sinks)? {
            return Ok(out);
        }
    }
    sdpa_with_sinks_mlx(q, k, v, scale, sinks)
}

/// Exact MLX built-in BF16 SDPA with per-head attention sinks (fallback & reference).
pub fn sdpa_with_sinks_mlx(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: &Array,
) -> Result<Array, Exception> {
    let sinks_q = if sinks.dtype() != q.dtype() {
        sinks.as_dtype(q.dtype())?
    } else {
        sinks.clone()
    };
    let mask_mode = CString::new("").unwrap();
    let stream = Stream::gpu();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let null_mask = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_fast_scaled_dot_product_attention(
            &mut res,
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            scale,
            mask_mode.as_ptr(),
            null_mask,
            sinks_q.as_ptr(),
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_fast_scaled_dot_product_attention(sinks) failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{exp, log, softmax_axis};

    /// Exact CPU decoder for IEEE 4-bit E2M1 nibble.
    fn decode_e2m1(nibble: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mag = LUT[(nibble & 0x7) as usize];
        if (nibble & 0x8) != 0 { -mag } else { mag }
    }

    /// Exact CPU decoder for IEEE float8_e4m3fn (no Inf, 0x7f/0xff = NaN, bias = 7).
    fn decode_e4m3fn(byte: u8) -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((byte >> 3) & 0x0f) as i32;
        let mant = (byte & 0x07) as u32;
        if exp == 0 {
            sign * (mant as f32) * 2.0f32.powi(-9)
        } else {
            sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    #[test]
    fn test_mlx_nvfp4_matches_rba_formula_bit_exact() -> Result<(), Exception> {
        // Test E=4 experts, N=128, K=64 (group_size=16 -> G=4)
        let (e, n, k) = (4usize, 128usize, 64usize);
        let g = k / 16;
        let mut qw_bytes = vec![0u8; e * n * (k / 2)];
        let mut sc_bytes = vec![0u8; e * n * g];
        for (i, b) in qw_bytes.iter_mut().enumerate() {
            let lo = ((i * 7 + 3) % 16) as u8;
            let hi = ((i * 11 + 5) % 16) as u8;
            *b = (hi << 4) | lo;
        }
        // Valid positive E4M3FN scales (exp in 1..14, mant in 0..7)
        for (i, s) in sc_bytes.iter_mut().enumerate() {
            let exp_bits = ((i % 10) + 3) as u8;
            let mant_bits = ((i * 3) % 8) as u8;
            *s = (exp_bits << 3) | mant_bits;
        }

        // CPU exact reference dequant: w_hat = e2m1(q) * e4m3fn(s)
        let mut w_ref = vec![0.0f32; e * n * k];
        for ei in 0..e {
            for ni in 0..n {
                for ki in 0..k {
                    let byte = qw_bytes[(ei * n + ni) * (k / 2) + (ki / 2)];
                    let nib = if (ki & 1) == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f };
                    let s_b = sc_bytes[(ei * n + ni) * g + (ki / 16)];
                    w_ref[(ei * n + ni) * k + ki] = decode_e2m1(nib) * decode_e4m3fn(s_b);
                }
            }
        }

        let qw_u8 = Array::from_slice(&qw_bytes, &[e as i32, n as i32, (k / 2) as i32]);
        let qw_u32 = view_u8_nibbles_as_u32(&qw_u8)?;
        let sc_u8 = Array::from_slice(&sc_bytes, &[e as i32, n as i32, g as i32]);
        let w_mlx = nvfp4_dequantize(&qw_u32, &sc_u8, Dtype::Float32)?;
        w_mlx.eval()?;
        let got = w_mlx.as_slice::<f32>();
        let max_err = w_ref
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "nvfp4_dequantize max_err={max_err}");

        // Also test nvfp4_gather_qmm with rhs_indices + global gain scaling
        mlx_rs::random::seed(42)?;
        let m = 16i32;
        let x = mlx_rs::random::normal::<f32>(&[m, 1, 1, k as i32], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let rhs_idx = Array::from_slice(&[0u32, 2, 1, 3, 1, 0, 3, 2, 2, 1, 0, 3, 3, 2, 1, 0], &[m, 1]);
        let x_scaled = x.multiply(Array::from_f32(RBA_NVFP4_INV_GAIN).as_dtype(Dtype::Bfloat16)?)?;
        let y_qmm = nvfp4_gather_qmm(&x_scaled, &qw_u32, &sc_u8, None, Some(&rhs_idx), true, false)?
            .reshape(&[m, n as i32])?
            .as_dtype(Dtype::Float32)?;

        // Reference per-row matmul using w_mlx / 1024
        let w_ref_arr = w_mlx.multiply(Array::from_f32(RBA_NVFP4_INV_GAIN))?;
        let mut ref_rows = Vec::with_capacity(m as usize);
        let idx_v = [0i32, 2, 1, 3, 1, 0, 3, 2, 2, 1, 0, 3, 3, 2, 1, 0];
        let x_2d = x.reshape(&[m, k as i32])?.as_dtype(Dtype::Float32)?;
        for (ri, &ei) in idx_v.iter().enumerate() {
            use mlx_rs::ops::indexing::IndexOp;
            let xr = x_2d.index(ri as i32..ri as i32 + 1);
            let we = w_ref_arr.index(ei);
            ref_rows.push(xr.matmul(&we.t())?);
        }
        let rrefs: Vec<&Array> = ref_rows.iter().collect();
        let y_ref = mlx_rs::ops::concatenate_axis(&rrefs, 0)?;
        mlx_rs::transforms::eval([&y_qmm, &y_ref])?;

        let a = y_qmm.as_slice::<f32>();
        let b = y_ref.as_slice::<f32>();
        let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        assert!(cos > 0.9999, "nvfp4_gather_qmm cosine={cos}");
        Ok(())
    }

    #[test]
    fn test_sdpa_with_sinks_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(99)?;
        let (hq, hkv, s, d) = (16i32, 2i32, 64i32, 128i32);
        let q = mlx_rs::random::normal::<f32>(&[1, hq, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let k = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let v = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let sinks = mlx_rs::random::normal::<f32>(&[hq], None, None, None)?;
        let scale = (d as f32).powf(-0.5);

        let got = sdpa_with_sinks(&q, &k, &v, scale, &sinks)?.as_dtype(Dtype::Float32)?.contiguous()?;
        // Manual GQA + sink reference in FP32
        let rep = hq / hkv;
        let k_exp = mlx_rs::ops::broadcast_to(
            &k.as_dtype(Dtype::Float32)?.reshape(&[1, hkv, 1, s, d])?,
            &[1, hkv, rep, s, d],
        )?.reshape(&[1, hq, s, d])?;
        let v_exp = mlx_rs::ops::broadcast_to(
            &v.as_dtype(Dtype::Float32)?.reshape(&[1, hkv, 1, s, d])?,
            &[1, hkv, rep, s, d],
        )?.reshape(&[1, hq, s, d])?;
        let scores = q.as_dtype(Dtype::Float32)?
            .matmul(&k_exp.transpose_axes(&[0, 1, 3, 2])?)?
            .multiply(Array::from_f32(scale))?; // [1, hq, s, s]
        let sink_col = mlx_rs::ops::broadcast_to(
            &sinks.reshape(&[1, hq, 1, 1])?,
            &[1, hq, s, 1],
        )?;
        let scores_aug = mlx_rs::ops::concatenate_axis(&[&scores, &sink_col], -1)?;
        let probs = softmax_axis(&scores_aug, -1, true)?;
        use mlx_rs::ops::indexing::IndexOp;
        let probs_no_sink = probs.index((.., .., .., ..s));
        let ref_out = probs_no_sink.matmul(&v_exp)?.contiguous()?;
        // silence unused import warnings
        let _ = (exp(&Array::from_f32(0.0)), log(&Array::from_f32(1.0)));
        mlx_rs::transforms::eval([&got, &ref_out])?;

        let a = got.as_slice::<f32>();
        let b = ref_out.as_slice::<f32>();
        let max_diff = a.iter().zip(b.iter()).map(|(&u, &v)| (u - v).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 0.02, "sdpa_with_sinks max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn test_sage2_gqa_sinks_parity_and_speed() -> Result<(), Exception> {
        mlx_rs::random::seed(2026)?;
        let (hq, hkv, s, d) = (16i32, 2i32, 2048i32, 128i32);
        let scale = (d as f32).powf(-0.5);
        // Non-zero mean on K specifically exercises Smooth-K sink compensation!
        let q = mlx_rs::random::normal::<f32>(&[1, hq, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let k = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?
            .add(Array::from_f32(1.5))?
            .as_dtype(Dtype::Bfloat16)?;
        let v = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        // Mix of strong, moderate, and weak attention sinks across the 16 heads
        let sink_vals: Vec<f32> = (0..hq).map(|h| -2.0 + (h as f32) * 0.6).collect();
        let sinks = Array::from_slice(&sink_vals, &[hq]);
        mlx_rs::transforms::eval([&q, &k, &v, &sinks])?;

        let ref_out = sdpa_with_sinks_mlx(&q, &k, &v, scale, &sinks)?.as_dtype(Dtype::Float32)?.contiguous()?;
        let got_out = ominix_ops::nax_sage::sage2_attention_gqa_sinks(&q, &k, &v, scale, &sinks)?
            .expect("sage2_attention_gqa_sinks should engage for S=2048")
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        mlx_rs::transforms::eval([&ref_out, &got_out])?;

        let a = got_out.as_slice::<f32>();
        let b = ref_out.as_slice::<f32>();
        let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        let rel_l2 = a.iter().zip(b.iter()).map(|(&u, &v)| ((u - v) as f64).powi(2)).sum::<f64>().sqrt() / (nb + 1e-12);
        eprintln!("[sage2_gqa_sinks S=2048 16Q/2KV+SmoothK+Sinks] cos={cos:.6} rel_l2={rel_l2:.5}");
        assert!(cos > 0.996, "sage2_gqa_sinks cos too low: {cos}");
        assert!(rel_l2 < 0.09, "sage2_gqa_sinks rel_l2 too high: {rel_l2}");
        Ok(())
    }

    #[test]
    #[ignore = "MAGI-2 S=30731 16Q/2KV+Sinks speed benchmark; run with -- --ignored --nocapture"]
    fn bench_sage2_gqa_sinks_30k() -> Result<(), Exception> {
        mlx_rs::random::seed(2026)?;
        let (hq, hkv, s_big, d) = (16i32, 2i32, 30731i32, 128i32);
        let scale = (d as f32).powf(-0.5);
        let sink_vals: Vec<f32> = (0..hq).map(|h| -2.0 + (h as f32) * 0.6).collect();
        let sinks = Array::from_slice(&sink_vals, &[hq]);
        let qb = mlx_rs::random::normal::<f32>(&[1, hq, s_big, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let kb = mlx_rs::random::normal::<f32>(&[1, hkv, s_big, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let vb = mlx_rs::random::normal::<f32>(&[1, hkv, s_big, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&qb, &kb, &vb, &sinks])?;
        let o1 = sdpa_with_sinks_mlx(&qb, &kb, &vb, scale, &sinks)?;
        let o2 = ominix_ops::nax_sage::sage2_attention_gqa_sinks(&qb, &kb, &vb, scale, &sinks)?.unwrap();
        mlx_rs::transforms::eval([&o1, &o2])?;

        let iters = 3;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let o = sdpa_with_sinks_mlx(&qb, &kb, &vb, scale, &sinks)?;
            o.eval()?;
        }
        let ms_mlx = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let o = ominix_ops::nax_sage::sage2_attention_gqa_sinks(&qb, &kb, &vb, scale, &sinks)?.unwrap();
            o.eval()?;
        }
        let ms_sage = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let flops = 4.0 * (s_big as f64).powi(2) * (hq as f64) * (d as f64);
        eprintln!(
            "[MAGI-2 S=30731 16Q/2KV+Sinks] MLX-SDPA={ms_mlx:.1}ms ({:.1} TF/s) vs NAX-Sage2={ms_sage:.1}ms ({:.1} TF/s) -> {:.2}x speedup!",
            flops / (ms_mlx * 1e9),
            flops / (ms_sage * 1e9),
            ms_mlx / ms_sage
        );
        Ok(())
    }

    #[test]
    fn test_sol_sage2_gqa_sinks_parity() -> Result<(), Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        mlx_rs::random::seed(2027)?;
        let (hq, hkv, d) = (16i32, 2i32, 128i32);
        let v_tokens = 7680i32; // 15 frames * 512 tokens/frame
        let suffix = 512i32;    // audio + text + ref suffix
        let s = v_tokens + suffix;
        let nb = (s + 127) / 128;
        let scale = (d as f32).powf(-0.5);

        let mk_coherent = |h: i32, shift: f32| -> Result<Array, Exception> {
            let base = mlx_rs::random::normal::<f32>(&[1, h, nb, 1, d], None, None, None)?
                .add(Array::from_f32(shift))?;
            mlx_rs::ops::broadcast_to(&base, &[1, h, nb, 128, d])?
                .reshape(&[1, h, nb * 128, d])?
                .index((.., .., ..s, ..))
                .add(&mlx_rs::random::normal::<f32>(&[1, h, s, d], None, None, None)?.multiply(Array::from_f32(0.15))?)?
                .as_dtype(Dtype::Bfloat16)
        };
        let q = mk_coherent(hq, 0.0)?;
        let k = mk_coherent(hkv, 1.5)?;
        let v = mk_coherent(hkv, 0.0)?;
        let sink_vals: Vec<f32> = (0..hq).map(|h| -2.0 + (h as f32) * 0.6).collect();
        let sinks = Array::from_slice(&sink_vals, &[hq]);
        mlx_rs::transforms::eval([&q, &k, &v, &sinks])?;

        let ref_out = sdpa_with_sinks_mlx(&q, &k, &v, scale, &sinks)?.as_dtype(Dtype::Float32)?.contiguous()?;
        let sol_out = ominix_ops::nax_sage::sol_sage2_attention_gqa_sinks(
            &q, &k, &v, scale, &sinks, v_tokens, 512, 0.20,
        )?
        .expect("sol_sage2_attention_gqa_sinks should engage")
        .as_dtype(Dtype::Float32)?
        .contiguous()?;
        mlx_rs::transforms::eval([&ref_out, &sol_out])?;

        let cos_slice = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
            let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            dot / (na * nb + 1e-12)
        };
        let a = sol_out.as_slice::<f32>();
        let b = ref_out.as_slice::<f32>();
        let cos_all = cos_slice(a, b);
        // Check suffix rows (audio/text) specifically — must be nearly exact!
        let sol_suf = sol_out.index((.., .., v_tokens.., ..)).contiguous()?;
        let ref_suf = ref_out.index((.., .., v_tokens.., ..)).contiguous()?;
        mlx_rs::transforms::eval([&sol_suf, &ref_suf])?;
        let cos_suf = cos_slice(sol_suf.as_slice::<f32>(), ref_suf.as_slice::<f32>());
        eprintln!("[Sol-Sage2 GQA+Sinks S={s} keep=0.20] cos_all={cos_all:.6}, cos_suffix(audio/text)={cos_suf:.6}");
        assert!(cos_all > 0.992, "Sol-Sage2 GQA cos_all too low: {cos_all}");
        assert!(cos_suf > 0.999, "Sol-Sage2 GQA suffix must stay exact: {cos_suf}");
        Ok(())
    }

    #[test]
    #[ignore = "MAGI-2 540p/720p Sol-Sage2 GQA speed benchmark; run with -- --ignored --nocapture"]
    fn bench_sol_sage2_gqa_sinks_720p() -> Result<(), Exception> {
        mlx_rs::random::seed(2028)?;
        let (hq, hkv, d) = (16i32, 2i32, 128i32);
        let scale = (d as f32).powf(-0.5);
        let sink_vals: Vec<f32> = (0..hq).map(|h| -2.0 + (h as f32) * 0.6).collect();
        let sinks = Array::from_slice(&sink_vals, &[hq]);

        let v_tok = 91392i32;
        let rpf = 1792i32;
        let s = v_tok + 440;
        let q = mlx_rs::random::normal::<f32>(&[1, hq, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let k = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let v = mlx_rs::random::normal::<f32>(&[1, hkv, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&q, &k, &v])?;

        let o_den = ominix_ops::nax_sage::sage2_attention_gqa_sinks(&q, &k, &v, scale, &sinks)?.unwrap();
        o_den.eval()?;
        let t0 = std::time::Instant::now();
        let o_den2 = ominix_ops::nax_sage::sage2_attention_gqa_sinks(&q, &k, &v, scale, &sinks)?.unwrap();
        o_den2.eval()?;
        let ms_dense = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[540p_8s_25fps S={s}] Dense-Sage2 = {ms_dense:.1} ms");

        for keep in [0.30f32, 0.22, 0.16, 0.12, 0.10] {
            let o_w = ominix_ops::nax_sage::sol_sage2_attention_gqa_sinks(&q, &k, &v, scale, &sinks, v_tok, rpf, keep)?.unwrap();
            o_w.eval()?;
            let t1 = std::time::Instant::now();
            for _ in 0..2 {
                let o = ominix_ops::nax_sage::sol_sage2_attention_gqa_sinks(&q, &k, &v, scale, &sinks, v_tok, rpf, keep)?.unwrap();
                o.eval()?;
            }
            let ms_sol = t1.elapsed().as_secs_f64() * 1000.0 / 2.0;
            eprintln!("[540p_8s_25fps S={s} keep={keep:.2}] Sol-Sage2 = {ms_sol:.1} ms ({:.2}x vs dense)", ms_dense / ms_sol);
        }

        // Also time 4 heads x argsort(552960 u32 in 0..255) + take_axis!
        use mlx_rs::ops::indexing::IndexOp;
        let ids_f = mlx_rs::random::uniform::<_, f32>(0.0f32, 256.0f32, &[4, 552960], None)?.as_dtype(Dtype::Uint32)?;
        ids_f.eval()?;
        for _ in 0..2 {
            let ts = std::time::Instant::now();
            for h in 0..4 {
                let row = ids_f.index(h);
                let ord = mlx_rs::ops::argsort(&row)?;
                let srhs = row.take_axis(&ord, 0)?;
                mlx_rs::transforms::eval([&ord, &srhs])?;
            }
            eprintln!("[4x argsort+take 552960 u32] {:.2} ms", ts.elapsed().as_secs_f64() * 1000.0);
        }
        unsafe { mlx_sys::mlx_clear_cache(); }
        Ok(())
    }

    #[test]
    fn test_zero_copy_fused_moe_parity() -> Result<(), Exception> {
        use mlx_rs::ops::{argsort, floor_divide, indexing::IndexOp};
        mlx_rs::random::seed(777)?;
        let (lh, cs, top_k, d_head, d_exp, num_exp) = (4i32, 64i32, 2i32, 64i32, 128i32, 16i32);
        let rows_c = lh * cs;
        let flat_n = rows_c * top_k;
        let total_e = lh * num_exp;

        // Quantize synthetic NVFP4 weights via random nibbles + valid E4M3FN scales
        let mk_nvfp4 = |n: i32, k: i32| -> Result<(Array, Array), Exception> {
            let g = k / 16;
            let qw: Vec<u8> = (0..(total_e * n * (k / 2)) as usize).map(|i| ((i * 13 + 7) % 256) as u8).collect();
            let sc: Vec<u8> = (0..(total_e * n * g) as usize).map(|i| ((((i % 8) + 4) << 3) | ((i * 3) % 8)) as u8).collect();
            let qw_u32 = view_u8_nibbles_as_u32(&Array::from_slice(&qw, &[total_e, n, k / 2]))?;
            let sc_u8 = Array::from_slice(&sc, &[total_e, n, g]);
            Ok((qw_u32, sc_u8))
        };
        let (w_gu_u32, w_gu_sc) = mk_nvfp4(2 * d_exp, d_head)?;
        let (w_dn_u32, w_dn_sc) = mk_nvfp4(d_head, d_exp)?;

        let x_c = mlx_rs::random::normal::<f32>(&[rows_c, d_head], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let ids_vec: Vec<u32> = (0..flat_n as usize).map(|i| ((i * 17 + 3) % (total_e as usize)) as u32).collect();
        let id_c = Array::from_slice(&ids_vec, &[flat_n]);
        let probs = mlx_rs::random::uniform::<f32, f32>(0.1, 1.0, &[rows_c, top_k], None)?;
        let inv_gain_bf = Array::from_f32(RBA_NVFP4_INV_GAIN).as_dtype(Dtype::Bfloat16)?;
        let top_k_arr = Array::from_int(top_k);
        let order = argsort(&id_c)?;
        let sorted_rhs = id_c.take_axis(&order, 0)?.reshape(&[flat_n, 1])?;
        let sorted_row = floor_divide(&order, &top_k_arr)?;

        // Reference path (materialized x_in + 2nd argsort + separate inv_gain + FP32 unpermute/sum)
        let inv_order_ref = argsort(&order)?;
        let x_in_ref = x_c.multiply(&inv_gain_bf)?.take_axis(&sorted_row, 0)?.reshape(&[flat_n, 1, 1, d_head])?;
        let gu_ref = nvfp4_gather_qmm(&x_in_ref, &w_gu_u32, &w_gu_sc, None, Some(&sorted_rhs), true, true)?
            .reshape(&[flat_n, 2 * d_exp])?;
        let act_ref = crate::kernels::fused_swiglu7(&gu_ref)?.multiply(&inv_gain_bf)?.reshape(&[flat_n, 1, 1, d_exp])?;
        let dn_ref = nvfp4_gather_qmm(&act_ref, &w_dn_u32, &w_dn_sc, None, Some(&sorted_rhs), true, true)?
            .reshape(&[flat_n, d_head])?;
        let out_ref = dn_ref
            .take_axis(&inv_order_ref, 0)?
            .reshape(&[rows_c, top_k, d_head])?
            .as_dtype(Dtype::Float32)?
            .multiply(&probs.reshape(&[rows_c, top_k, 1])?)?
            .sum_axis(1, false)?
            .as_dtype(Dtype::Bfloat16)?
            .reshape(&[lh, cs, d_head])?
            .transpose_axes(&[1, 0, 2])?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;

        // New Fused MoE path (`fused_moe_gather_scale` + `lhs_indices=None` NAX GEMM + `fused_swiglu7_scaled` + `fused_moe_combine_t`!)
        let x_in_new = crate::kernels::fused_moe_gather_scale(&x_c, &order, top_k, RBA_NVFP4_INV_GAIN)?
            .reshape(&[flat_n, 1, 1, d_head])?;
        let gu_new = nvfp4_gather_qmm(&x_in_new, &w_gu_u32, &w_gu_sc, None, Some(&sorted_rhs), true, true)?
            .reshape(&[flat_n, 2 * d_exp])?;
        let act_new = crate::kernels::fused_swiglu7_scaled(&gu_new, RBA_NVFP4_INV_GAIN)?
            .reshape(&[flat_n, 1, 1, d_exp])?;
        let dn_new = nvfp4_gather_qmm(&act_new, &w_dn_u32, &w_dn_sc, None, Some(&sorted_rhs), true, true)?
            .reshape(&[flat_n, d_head])?;
        let out_new = crate::kernels::fused_moe_combine_t(&dn_new, &order, &probs, lh, cs, top_k, d_head)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;

        let _ = out_ref.index(0); // keep IndexOp used
        mlx_rs::transforms::eval([&out_ref, &out_new])?;
        let a = out_new.as_slice::<f32>();
        let b = out_ref.as_slice::<f32>();
        let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        let max_err = a.iter().zip(b.iter()).map(|(&u, &v)| (u - v).abs()).fold(0.0f32, f32::max);
        eprintln!("[zero-copy fused NVFP4 MoE] cos={cos:.8} max_err={max_err:.6}");
        assert!(cos > 0.99999, "zero-copy fused MoE parity mismatch: cos={cos}");
        Ok(())
    }

    #[test]
    fn test_real_rba_magi2_shard2_unswizzle_and_nvfp4_qmm() -> Result<(), Exception> {
        let p = std::path::Path::new("/Users/Shared/models/MAGI-2-NVFP4/raw_scratch/model-00002-of-00037.safetensors");
        if !p.exists() {
            eprintln!("skipping real shard2 test (not present)");
            return Ok(());
        }
        let raw = Array::load_safetensors(p).map_err(|e| Exception::custom(format!("{e:?}")))?;
        let qw_u8 = &raw["block.layers.2.mlp.moe_mlp.W_gate_up.part_0.qweight"];
        let sc_swz = &raw["block.layers.2.mlp.moe_mlp.W_gate_up.part_0.scales_swizzled"];
        assert_eq!(qw_u8.shape(), &[512, 4096, 256]);
        assert_eq!(sc_swz.shape(), &[512, 131072]);

        // Unswizzle first 4 experts & check exact parity between nvfp4_gather_qmm and nvfp4_dequantize matmul!
        use mlx_rs::ops::indexing::IndexOp;
        let qw_sub_u32 = view_u8_nibbles_as_u32(&qw_u8.index(..4))?;
        let sc_sub = unswizzle_rba_scales(&sc_swz.index(..4), 4096, 512)?;
        assert_eq!(qw_sub_u32.shape(), &[4, 4096, 64]);
        assert_eq!(sc_sub.shape(), &[4, 4096, 32]);

        let w_deq = nvfp4_dequantize(&qw_sub_u32, &sc_sub, Dtype::Float32)?
            .multiply(Array::from_f32(RBA_NVFP4_INV_GAIN))?;
        w_deq.eval()?;
        let w_slice = w_deq.as_slice::<f32>();
        let finite_ok = w_slice.iter().all(|v| v.is_finite());
        let rms = (w_slice.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (w_slice.len() as f64)).sqrt();
        eprintln!("[shard2 real L2 W_gate_up.part_0[0..4]] finite={finite_ok}, rms={rms:.6}");
        assert!(finite_ok && rms > 1e-4 && rms < 1.0, "unexpected real weight stats: finite={finite_ok} rms={rms}");

        mlx_rs::random::seed(123)?;
        let x = mlx_rs::random::normal::<f32>(&[8, 1, 1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let rhs_idx = Array::from_slice(&[0u32, 1, 2, 3, 3, 2, 1, 0], &[8, 1]);
        let x_sc = x.multiply(Array::from_f32(RBA_NVFP4_INV_GAIN).as_dtype(Dtype::Bfloat16)?)?;
        let y_qmm = nvfp4_gather_qmm(&x_sc, &qw_sub_u32, &sc_sub, None, Some(&rhs_idx), true, false)?
            .reshape(&[8, 4096])?
            .as_dtype(Dtype::Float32)?;

        let x_f = x.reshape(&[8, 512])?.as_dtype(Dtype::Float32)?;
        let mut refs = Vec::new();
        for (ri, &ei) in [0i32, 1, 2, 3, 3, 2, 1, 0].iter().enumerate() {
            refs.push(x_f.index(ri as i32..ri as i32 + 1).matmul(&w_deq.index(ei).t())?);
        }
        let r_refs: Vec<&Array> = refs.iter().collect();
        let y_ref = mlx_rs::ops::concatenate_axis(&r_refs, 0)?;
        mlx_rs::transforms::eval([&y_qmm, &y_ref])?;

        let a = y_qmm.as_slice::<f32>();
        let b = y_ref.as_slice::<f32>();
        let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        eprintln!("[shard2 real L2 nvfp4_gather_qmm vs dequant matmul] cosine={cos:.8}");
        assert!(cos > 0.9999, "real shard2 cosine={cos}");
        Ok(())
    }

    #[test]
    #[ignore = "microbenchmark on 245k rows; run with -- --ignored --nocapture"]
    fn bench_rust_nvfp4_gather_qmm_245k() -> Result<(), Exception> {
        let p = std::path::Path::new("/Users/Shared/models/MAGI-2-NVFP4/ep4/layer_02_rank0.safetensors");
        if !p.exists() { return Ok(()); }
        unsafe {
            let mut prev = 0usize;
            mlx_sys::mlx_set_cache_limit(&mut prev, 32usize << 30);
        }
        let sf = crate::safetensors_io::SafetensorsFile::open(p)?;
        let gu_u32 = sf.load("W_gate_up.qweight_u32")?;
        let gu_sc = sf.load("W_gate_up.scales_u8")?;
        let dn_u32 = sf.load("W_down.qweight_u32")?;
        let dn_sc = sf.load("W_down.scales_u8")?;
        mlx_rs::transforms::eval([&gu_u32, &gu_sc, &dn_u32, &dn_sc])?;

        let n = 30732 * 2 * 4;
        mlx_rs::random::seed(1)?;
        let x = mlx_rs::random::normal::<f32>(&[n, 1, 1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let ids_raw: Vec<u32> = (0..n).map(|i| ((i as u32) * 1024) / (n as u32)).collect();
        let rhs = Array::from_slice(&ids_raw, &[n, 1]);
        mlx_rs::transforms::eval([&x, &rhs])?;

        // Warmup
        let y0 = nvfp4_gather_qmm(&x, &gu_u32, &gu_sc, None, Some(&rhs), true, true)?.reshape(&[n, 4096])?;
        let a0 = crate::kernels::fused_swiglu7(&y0)?.reshape(&[n, 1, 1, 2048])?;
        let z0 = nvfp4_gather_qmm(&a0, &dn_u32, &dn_sc, None, Some(&rhs), true, true)?;
        z0.eval()?;

        for it in 0..3 {
            let t0 = std::time::Instant::now();
            let y = nvfp4_gather_qmm(&x, &gu_u32, &gu_sc, None, Some(&rhs), true, true)?.reshape(&[n, 4096])?;
            y.eval()?;
            let t_gu = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let a = crate::kernels::fused_swiglu7(&y)?.reshape(&[n, 1, 1, 2048])?;
            a.eval()?;
            let t_sw = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = std::time::Instant::now();
            let z = nvfp4_gather_qmm(&a, &dn_u32, &dn_sc, None, Some(&rhs), true, true)?;
            z.eval()?;
            let t_dn = t2.elapsed().as_secs_f64() * 1000.0;
            eprintln!("[rust-bench it={it}] gu={t_gu:.1}ms  swiglu={t_sw:.1}ms  dn={t_dn:.1}ms  total={:.1}ms", t_gu + t_sw + t_dn);
        }
        Ok(())
    }
}
