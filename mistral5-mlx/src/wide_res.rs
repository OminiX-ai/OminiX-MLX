//! 3-stream Wide Residual Connection & Readout matching Mistral 5 `wide_residual.py`.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::Launch;
use crate::mxfp4::Mistral5Kernels;

pub struct WideResidualConn {
    pub read_logit: Array,      // [3] BF16
    pub write_logit: Array,     // [3] BF16
    pub retention_logit: Array, // [3] BF16
}

pub struct WideResidualReadout {
    pub read_logit: Array, // [3] BF16
}

/// Expand token embeddings `[T, D]` into `[T, 3, D]` by repeating across the 3 streams.
pub fn init_wide_streams(embed: &Array, num_streams: i32) -> Result<Array, Exception> {
    let s = embed.shape();
    let t = s[0];
    let d = s[1];
    let e = embed.reshape(&[t, 1, d])?;
    let refs: Vec<&Array> = (0..num_streams).map(|_| &e).collect();
    mlx_rs::ops::concatenate_axis(&refs, 1)
}

/// Pure single read + RMSNorm: `streams [T, 3, D] -> out [T, D]`.
pub fn wide_read_rms_norm(
    streams: &Array,
    read_logit: &Array,
    norm_weight: &Array,
    eps: f32,
    kernels: &Mistral5Kernels,
) -> Result<Array, Exception> {
    let s = streams.shape();
    let (t, d) = (s[0], s[2]);
    let dummy = &kernels.dummy_bf16;
    let params_owned;
    let params = if (eps - 1e-5).abs() < 1e-9 {
        &kernels.wide_params_00_1e5
    } else {
        params_owned = Array::from_slice(&[0.0f32, eps, eps], &[3]);
        &params_owned
    };
    let outs = kernels.wide_residual.apply(
        &[
            &mlx_rs::ops::contiguous(streams)?,
            dummy,
            dummy,
            read_logit,
            read_logit,
            read_logit,
            norm_weight,
            read_logit,
            norm_weight,
            params,
        ],
        &Launch {
            outputs: &[
                (&[1], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
                (&[1], Dtype::Bfloat16),
            ],
            grid: [256, t, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[
                ("DO_WRITE", false),
                ("DO_EXTRA", false),
                ("DO_READ2", false),
            ],
        },
    )?;
    Ok(outs.into_iter().nth(1).unwrap())
}

/// Dual read + RMSNorm from the same pre-mixer streams (mixer + shortcut MoE).
pub fn wide_dual_read_rms_norm(
    streams: &Array,
    read_logit1: &Array,
    weight1: &Array,
    read_logit2: &Array,
    weight2: &Array,
    eps: f32,
    kernels: &Mistral5Kernels,
) -> Result<(Array, Array), Exception> {
    let s = streams.shape();
    let (t, d) = (s[0], s[2]);
    let dummy = &kernels.dummy_bf16;
    let params_owned;
    let params = if (eps - 1e-5).abs() < 1e-9 {
        &kernels.wide_params_00_1e5
    } else {
        params_owned = Array::from_slice(&[0.0f32, eps, eps], &[3]);
        &params_owned
    };
    let mut outs = kernels.wide_residual.apply(
        &[
            &mlx_rs::ops::contiguous(streams)?,
            dummy,
            dummy,
            read_logit1,
            read_logit1,
            read_logit1,
            weight1,
            read_logit2,
            weight2,
            params,
        ],
        &Launch {
            outputs: &[
                (&[1], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
            ],
            grid: [256, t, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[
                ("DO_WRITE", false),
                ("DO_EXTRA", false),
                ("DO_READ2", true),
            ],
        },
    )?;
    let out2 = outs.pop().unwrap();
    let out1 = outs.pop().unwrap();
    Ok((out1, out2))
}

/// Fused write (`update` + optional `extra_update`) + next single read + RMSNorm.
pub fn wide_write_and_read(
    streams: &Array,
    conn: &WideResidualConn,
    update: &Array,
    extra_update: Option<&Array>,
    next_read_logit: &Array,
    next_norm_weight: &Array,
    max_forget: f32,
    eps: f32,
    kernels: &Mistral5Kernels,
) -> Result<(Array, Array), Exception> {
    let s = streams.shape();
    let (t, ns, d) = (s[0], s[1], s[2]);
    let do_extra = extra_update.is_some();
    let extra = extra_update.unwrap_or(&kernels.dummy_bf16);
    let params_owned;
    let params = if (max_forget - 0.1).abs() < 1e-6 && (eps - 1e-5).abs() < 1e-9 {
        &kernels.wide_params_01_1e5
    } else {
        params_owned = Array::from_slice(&[max_forget, eps, eps], &[3]);
        &params_owned
    };
    let mut outs = kernels.wide_residual.apply(
        &[
            &mlx_rs::ops::contiguous(streams)?,
            &mlx_rs::ops::contiguous(update)?,
            &mlx_rs::ops::contiguous(extra)?,
            &conn.write_logit,
            &conn.retention_logit,
            next_read_logit,
            next_norm_weight,
            next_read_logit,
            next_norm_weight,
            params,
        ],
        &Launch {
            outputs: &[
                (&[t, ns, d], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
                (&[1], Dtype::Bfloat16),
            ],
            grid: [256, t, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[
                ("DO_WRITE", true),
                ("DO_EXTRA", do_extra),
                ("DO_READ2", false),
            ],
        },
    )?;
    let _ = outs.pop();
    let out1 = outs.pop().unwrap();
    let new_streams = outs.pop().unwrap();
    Ok((new_streams, out1))
}

/// Fused write (`update` + optional `extra_update`) + next DUAL read (next block's mixer + shortcut MoE).
pub fn wide_write_and_dual_read(
    streams: &Array,
    conn: &WideResidualConn,
    update: &Array,
    extra_update: Option<&Array>,
    next_read_logit1: &Array,
    next_weight1: &Array,
    next_read_logit2: &Array,
    next_weight2: &Array,
    max_forget: f32,
    eps: f32,
    kernels: &Mistral5Kernels,
) -> Result<(Array, Array, Array), Exception> {
    let s = streams.shape();
    let (t, ns, d) = (s[0], s[1], s[2]);
    let do_extra = extra_update.is_some();
    let extra = extra_update.unwrap_or(&kernels.dummy_bf16);
    let params_owned;
    let params = if (max_forget - 0.1).abs() < 1e-6 && (eps - 1e-5).abs() < 1e-9 {
        &kernels.wide_params_01_1e5
    } else {
        params_owned = Array::from_slice(&[max_forget, eps, eps], &[3]);
        &params_owned
    };
    let mut outs = kernels.wide_residual.apply(
        &[
            &mlx_rs::ops::contiguous(streams)?,
            &mlx_rs::ops::contiguous(update)?,
            &mlx_rs::ops::contiguous(extra)?,
            &conn.write_logit,
            &conn.retention_logit,
            next_read_logit1,
            next_weight1,
            next_read_logit2,
            next_weight2,
            params,
        ],
        &Launch {
            outputs: &[
                (&[t, ns, d], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
                (&[t, d], Dtype::Bfloat16),
            ],
            grid: [256, t, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[
                ("DO_WRITE", true),
                ("DO_EXTRA", do_extra),
                ("DO_READ2", true),
            ],
        },
    )?;
    let out2 = outs.pop().unwrap();
    let out1 = outs.pop().unwrap();
    let new_streams = outs.pop().unwrap();
    Ok((new_streams, out1, out2))
}
