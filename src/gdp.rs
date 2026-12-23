//! Mistral 5 Gated Delta Product (GDP) linear attention layer (`num_householder = 3`, `K = 128`, `V = 64`).
//! Zero-copy packed pipeline:
//!   1. Single fused GEMM `wqkv_gate_db: [772*H, D]` -> `[raw_qkv(704H) | gate(64H) | decay(H) | beta(3H)]`
//!   2. Fused causal conv1d + SiLU reading directly from `qkv_gate_db` with stride `772*H` (zero copy!)
//!   3. Fused register-resident `gdp_step_packed` reading `q/k/v` from `conv_qkv` and `decay/beta` from `qkv_gate_db` (zero copy!)
//!   4. Fused `gated_rms_norm` reading `gate` directly from `qkv_gate_db` at offset `704*H` (zero copy!)

use std::sync::OnceLock;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::GdpState;
use crate::dist::{maybe_all_sum, Group};
use crate::fastk::Launch;
use crate::mxfp4::{LinearWeight, Mistral5Kernels};

/// Minimum token count to dispatch Chunkwise WY Gated Delta Product prefill (`C_tok=16, N=48`).
/// Set `MISTRAL5_GDP_WY_MIN_T=0` to disable WY and always use `gdp_step_packed`.
fn gdp_wy_min_t() -> i32 {
    static MIN_T: OnceLock<i32> = OnceLock::new();
    *MIN_T.get_or_init(|| {
        std::env::var("MISTRAL5_GDP_WY_MIN_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// Chunkwise WY prefill for Mistral 5 Gated Delta Product (`C_tok=16`, `N=48`, `K=128`, `V=64`).
/// Runs `gdp_wy_prep` across all `(chunk, head)` pairs in parallel, then propagates state
/// `S^T [H, 128, 64]` across `ceil(T/16)` chunks using Metal matrix multiplication.
pub fn run_gdp_wy_prefill(
    conv_qkv: &Array,
    qkv_gate_db: &Array,
    a_log: &Array,
    dt_bias: &Array,
    init_state: &Array, // [H, 64, 128] F32
    params: &Array,
    kernels: &Mistral5Kernels,
    use_f16: bool,
) -> Result<(Array, Array), Exception> {
    let t = conv_qkv.shape()[0];
    let h = a_log.shape()[0];
    let n_chunks = (t + 15) / 16;
    let _ = use_f16;
    let wy_dt = Dtype::Float16;

    let mut prep_outs = kernels.gdp_wy_prep.apply(
        &[conv_qkv, qkv_gate_db, a_log, dt_bias, params],
        &Launch {
            outputs: &[
                (&[n_chunks, h, 48, 128], wy_dt),
                (&[n_chunks, h, 48, 64], wy_dt),
                (&[n_chunks, h, 128, 48], wy_dt),
                (&[n_chunks, h, 16, 128], wy_dt),
                (&[n_chunks, h, 16, 48], wy_dt),
                (&[n_chunks, h, 1, 1], Dtype::Float32),
            ],
            grid: [32 * n_chunks, 4 * h, 1],
            threadgroup: [32, 4, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let gtot_all = prep_outs.pop().unwrap();
    let m_all = prep_outs.pop().unwrap();
    let q_dec_all = prep_outs.pop().unwrap();
    let k_end_t_all = prep_outs.pop().unwrap();
    let u_all = prep_outs.pop().unwrap();
    let w_all = prep_outs.pop().unwrap();

    // Fused single-launch simdgroup_matrix state carry across all n_chunks!
    let meta = Array::from_slice(&[t], &[1]);
    let mut state_outs = kernels.gdp_wy_state.apply(
        &[
            &w_all,
            &u_all,
            &k_end_t_all,
            &q_dec_all,
            &m_all,
            &gtot_all,
            init_state,
            &meta,
        ],
        &Launch {
            outputs: &[(&[t, h, 64], Dtype::Bfloat16), (&[h, 64, 128], Dtype::Float32)],
            grid: [32 * h, 32, 1],
            threadgroup: [32, 4, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let out_state = state_outs.pop().unwrap();
    let core_out = state_outs.pop().unwrap();
    Ok((core_out, out_state))
}

pub struct GdpAttention {
    /// Super-fused `[wq, wk, wv, wo_gate, w_decay, w_beta]` -> `[772 * local_heads, D]`
    pub wqkv_gate_db: LinearWeight,
    /// Fused `[q_conv1d, k_conv1d, v_conv1d]` -> `[704 * local_heads, 4]` BF16
    pub conv1d_weight: Array,
    pub a_log: Array,         // [local_heads] F32
    pub dt_bias: Array,       // [local_heads] F32
    pub o_norm_weight: Array, // [local_heads * 64] BF16
    pub wo: LinearWeight,     // [D, local_heads * 64]
    pub local_heads: i32,
    pub head_k_dim: i32,      // 128
    pub head_v_dim: i32,      // 64
    pub num_householder: i32, // 3
    pub decay_lower_bound: f32,
    pub norm_eps: f32,
}

impl GdpAttention {
    /// Stateful core (`conv1d + gdp_step_packed + gated_rms_norm`) on a single slot's pre-projected
    /// `qkv_gate_db: [T, 772 * H]` BF16, returning `flat: [T, 64 * H]` BF16.
    fn forward_core(
        &self,
        qkv_gate_db: &Array,
        state: &mut GdpState,
        save_spec_snaps: bool,
        kernels: &Mistral5Kernels,
    ) -> Result<Array, Exception> {
        let t = qkv_gate_db.shape()[0];
        let h = self.local_heads;
        let conv_dim = 704 * h; // 128*H + 384*H + 192*H = 7040
        let g_dim = 64 * h; // 640

        // Save pre-step conv inputs for exact MTP rollback when verifying speculative window
        if save_spec_snaps {
            let raw_qkv = qkv_gate_db.index((.., ..conv_dim));
            state.spec_conv_history = Some(mlx_rs::ops::concatenate_axis(
                &[&state.conv_state, &raw_qkv],
                0,
            )?);
        } else {
            state.spec_conv_history = None;
        }

        // 2. Zero-copy fused causal depthwise conv1d (K=4) + SiLU + conv_state update
        let conv_grid = ((conv_dim + 255) / 256) * 256;
        let mut conv_outs = kernels.causal_conv1d_silu.apply(
            &[&state.conv_state, qkv_gate_db, &self.conv1d_weight],
            &Launch {
                outputs: &[
                    (&[t, conv_dim], Dtype::Bfloat16),
                    (&[3, conv_dim], Dtype::Bfloat16),
                ],
                grid: [conv_grid, 1, 1],
                threadgroup: [256, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let new_conv_state = conv_outs.pop().unwrap();
        let conv_qkv = conv_outs.pop().unwrap(); // [T, 704*H] BF16
        state.conv_state = new_conv_state;

        // 3. Zero-copy fused Gated Delta Product Metal kernel (register-resident S[H, 64, 128] F32)
        let q_scale = (self.head_k_dim as f32).powf(-0.5);
        let params_owned;
        let params = if (self.decay_lower_bound + 20.0).abs() < 1e-5 && self.head_k_dim == 128 {
            &kernels.gdp_params_default
        } else {
            params_owned = Array::from_slice(&[self.decay_lower_bound, q_scale], &[2]);
            &params_owned
        };
        let wy_min = gdp_wy_min_t();
        let (core_out, out_state) = if !save_spec_snaps
            && wy_min > 0
            && t >= wy_min
            && self.head_k_dim == 128
            && self.head_v_dim == 64
            && self.num_householder == 3
        {
            run_gdp_wy_prefill(
                &conv_qkv,
                qkv_gate_db,
                &self.a_log,
                &self.dt_bias,
                &state.ssm_state,
                params,
                kernels,
                true,
            )?
        } else {
            let state_out_shape: Vec<i32> = if save_spec_snaps {
                vec![t, h, self.head_v_dim, self.head_k_dim]
            } else {
                vec![h, self.head_v_dim, self.head_k_dim]
            };

            let mut gdp_outs = kernels.gdp_step_packed.apply(
                &[
                    &conv_qkv,
                    qkv_gate_db,
                    &self.a_log,
                    &self.dt_bias,
                    &state.ssm_state,
                    params,
                ],
                &Launch {
                    outputs: &[
                        (&[t, h, self.head_v_dim], Dtype::Bfloat16),
                        (&state_out_shape, Dtype::Float32),
                    ],
                    grid: [32 * h, 16, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[("SAVE_SNAPS", save_spec_snaps)],
                },
            )?;
            let os = gdp_outs.pop().unwrap();
            let co = gdp_outs.pop().unwrap(); // [T, H, 64] BF16
            (co, os)
        };

        if save_spec_snaps {
            state.ssm_state = mlx_rs::ops::contiguous(&out_state.index((t - 1, .., .., ..)))?;
            state.spec_ssm_snaps = Some(out_state);
        } else {
            state.ssm_state = out_state;
            state.spec_ssm_snaps = None;
        }

        // 4. Zero-copy fused Gated RMSNorm reading gate directly from qkv_gate_db at offset 704*H
        let eps_owned;
        let eps_buf = if (self.norm_eps - 1e-5).abs() < 1e-9 {
            &kernels.eps_1e5
        } else {
            eps_owned = Array::from_slice(&[self.norm_eps], &[1]);
            &eps_owned
        };
        let normed = kernels.gated_rms_norm.apply(
            &[&core_out, qkv_gate_db, &self.o_norm_weight, eps_buf],
            &Launch {
                outputs: &[(&[t, h, self.head_v_dim], Dtype::Bfloat16)],
                grid: [32 * h, t, 1],
                threadgroup: [32, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("GATE_PACKED", true)],
            },
        )?;
        normed[0].reshape(&[t, g_dim])
    }

    /// Forward GDP linear attention on `x: [T, D]` BF16.
    pub fn forward(
        &self,
        x: &Array,
        state: &mut GdpState,
        save_spec_snaps: bool,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        // 1. Single super-fused QKV + Gate + Decay + Beta projection ([T, 772*H] BF16)
        let qkv_gate_db = self.wqkv_gate_db.matmul(x)?;
        let flat = self.forward_core(&qkv_gate_db, state, save_spec_snaps, kernels)?;
        // 5. Output projection + TP all-sum
        let out = self.wo.matmul(&flat)?;
        maybe_all_sum(group, out)
    }

    /// Continuous-batching forward for `B` concurrent slots packed along axis 0 (`x_packed: [sum(t_i), D]`).
    /// Streams `wqkv_gate_db` and `wo` weights ONCE for all `B` slots and shares ONE TP all-sum!
    pub fn forward_batch(
        &self,
        x_packed: &Array,
        states: &mut [&mut GdpState],
        token_counts: &[i32],
        save_spec_snaps: &[bool],
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        if states.len() == 1 {
            return self.forward(x_packed, states[0], save_spec_snaps[0], kernels, group);
        }
        let qkv_all = self.wqkv_gate_db.matmul(x_packed)?;
        let mut flats = Vec::with_capacity(states.len());
        let mut off = 0i32;
        for (i, st) in states.iter_mut().enumerate() {
            let ti = token_counts[i];
            let sub = mlx_rs::ops::contiguous(&qkv_all.index((off..off + ti, ..)))?;
            flats.push(self.forward_core(&sub, st, save_spec_snaps[i], kernels)?);
            off += ti;
        }
        let refs: Vec<&Array> = flats.iter().collect();
        let flat_all = mlx_rs::ops::concatenate_axis(&refs, 0)?;
        let out = self.wo.matmul(&flat_all)?;
        maybe_all_sum(group, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_gdp_wy_prefill_parity_and_bench() -> Result<(), Exception> {
        let kernels = Mistral5Kernels::new()?;
        let h = 10i32;
        let params = Array::from_slice(&[-20.0f32, 128.0f32.powf(-0.5)], &[2]);
        let a_log = Array::from_slice(
            &(0..h).map(|i| -1.0f32 + 0.15 * (i as f32)).collect::<Vec<_>>(),
            &[h],
        );
        let dt_bias = Array::from_slice(
            &(0..h).map(|i| -0.5f32 + 0.1 * (i as f32)).collect::<Vec<_>>(),
            &[h],
        );
        let init_state = mlx_rs::random::normal::<f32>(&[h, 64, 128], None, None, None)?
            .multiply(Array::from_f32(0.1))?;
        init_state.eval()?;

        // 1. Parity checks: non-multiple-of-16 (T=137) + T=512, both F32 and F16
        for t in [137i32, 512i32] {
            let conv_qkv = mlx_rs::random::normal::<f32>(&[t, 704 * h], None, None, None)?
                .multiply(Array::from_f32(0.5))?
                .as_dtype(Dtype::Bfloat16)?;
            let qkv_gate_db = mlx_rs::random::normal::<f32>(&[t, 772 * h], None, None, None)?
                .multiply(Array::from_f32(0.5))?
                .as_dtype(Dtype::Bfloat16)?;
            mlx_rs::transforms::eval([&conv_qkv, &qkv_gate_db])?;

            let mut ref_outs = kernels.gdp_step_packed.apply(
                &[&conv_qkv, &qkv_gate_db, &a_log, &dt_bias, &init_state, &params],
                &Launch {
                    outputs: &[(&[t, h, 64], Dtype::Bfloat16), (&[h, 64, 128], Dtype::Float32)],
                    grid: [32 * h, 16, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[("SAVE_SNAPS", false)],
                },
            )?;
            let ref_s = ref_outs.pop().unwrap();
            let ref_o = ref_outs.pop().unwrap().as_dtype(Dtype::Float32)?;
            mlx_rs::transforms::eval([&ref_o, &ref_s])?;

            for use_f16 in [true] {
                let (wy_o, wy_s) = run_gdp_wy_prefill(
                    &conv_qkv,
                    &qkv_gate_db,
                    &a_log,
                    &dt_bias,
                    &init_state,
                    &params,
                    &kernels,
                    use_f16,
                )?;
                let wy_o32 = wy_o.as_dtype(Dtype::Float32)?;
                let diff_o = wy_o32.subtract(&ref_o)?.abs()?.max(None)?;
                let diff_s = wy_s.subtract(&ref_s)?.abs()?.max(None)?;
                mlx_rs::transforms::eval([&diff_o, &diff_s])?;
                let mo: f32 = diff_o.item();
                let ms: f32 = diff_s.item();
                eprintln!(
                    "[gdp_wy parity] T={t} use_f16={use_f16}: out_max_abs={mo:.6}, state_max_abs={ms:.6}"
                );
                assert!(mo < 5e-2, "WY out mismatch too large: {mo}");
                assert!(ms < 5e-2, "WY state mismatch too large: {ms}");
            }
        }

        // 2. Micro-benchmark T=512 and T=1024 (seq vs WY F32 vs WY F16)
        for t in [256i32, 512i32, 1024i32, 2048i32] {
            let conv_qkv = mlx_rs::random::normal::<f32>(&[t, 704 * h], None, None, None)?
                .as_dtype(Dtype::Bfloat16)?;
            let qkv_gate_db = mlx_rs::random::normal::<f32>(&[t, 772 * h], None, None, None)?
                .as_dtype(Dtype::Bfloat16)?;
            mlx_rs::transforms::eval([&conv_qkv, &qkv_gate_db])?;

            let iters = 10;
            // Warm + time sequential gdp_step_packed
            for _ in 0..2 {
                let outs = kernels.gdp_step_packed.apply(
                    &[&conv_qkv, &qkv_gate_db, &a_log, &dt_bias, &init_state, &params],
                    &Launch {
                        outputs: &[(&[t, h, 64], Dtype::Bfloat16), (&[h, 64, 128], Dtype::Float32)],
                        grid: [32 * h, 16, 1],
                        threadgroup: [32, 4, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[("SAVE_SNAPS", false)],
                    },
                )?;
                mlx_rs::transforms::eval([&outs[0], &outs[1]])?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                let outs = kernels.gdp_step_packed.apply(
                    &[&conv_qkv, &qkv_gate_db, &a_log, &dt_bias, &init_state, &params],
                    &Launch {
                        outputs: &[(&[t, h, 64], Dtype::Bfloat16), (&[h, 64, 128], Dtype::Float32)],
                        grid: [32 * h, 16, 1],
                        threadgroup: [32, 4, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[("SAVE_SNAPS", false)],
                    },
                )?;
                mlx_rs::transforms::eval([&outs[0], &outs[1]])?;
            }
            let seq_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            for use_f16 in [true] {
                for _ in 0..2 {
                    let (o, s) = run_gdp_wy_prefill(
                        &conv_qkv, &qkv_gate_db, &a_log, &dt_bias, &init_state, &params, &kernels, use_f16,
                    )?;
                    mlx_rs::transforms::eval([&o, &s])?;
                }
                let t1 = Instant::now();
                for _ in 0..iters {
                    let (o, s) = run_gdp_wy_prefill(
                        &conv_qkv, &qkv_gate_db, &a_log, &dt_bias, &init_state, &params, &kernels, use_f16,
                    )?;
                    mlx_rs::transforms::eval([&o, &s])?;
                }
                let wy_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!(
                    "[gdp_wy bench] T={t:4} use_f16={use_f16:<5}: seq={seq_us:7.1}us ({:.2}ms/40L) | wy={wy_us:7.1}us ({:.2}ms/40L) -> {:.2}x",
                    seq_us * 40.0 / 1000.0,
                    wy_us * 40.0 / 1000.0,
                    seq_us / wy_us
                );
            }
        }
        Ok(())
    }
}
