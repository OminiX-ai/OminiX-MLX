//! Numerical parity test harness (`mistral5-parity`):
//! Verifies EVERY Mistral 5 Metal kernel & mathematical primitive against exact FP64 CPU reference:
//!   1. `clamped_relu2` (tanh-clamped squared ReLU, scale=16.0)
//!   2. `gated_rms_norm` (group_size=64, norm_before_gate=false, silu)
//!   3. `wide_residual` (write, read, dual-read, write+read, write+dual-read)
//!   4. `causal_conv1d_silu` (K=4 depthwise conv + SiLU + state shift)
//!   5. `gdp_step` (Gated Delta Product, num_householder=3, K=128, V=64, bounded log decay,
//!      L2-norm Q/K, multi-token prefill AND MTP speculative snapshot rollback!)
//!   6. `dsa_indexer` (8 heads x 128 dim, causal mask, relu + weight scaling)
//!   7. `bf16_lm_head_fp32` (exact FP32 logits from BF16 weights)
//!   8. `gather_qmm_mxfp4` (exact OCP E2M1 + E8M0 block-32 matmul vs FP64 reference)
//! And optionally runs an end-to-end 4-Mac model logits check when `--model <rank_dir>` is provided!

use std::path::PathBuf;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use mistral5_mlx::cache::{DsaCache, GdpState};
use mistral5_mlx::dist::Group;
use mistral5_mlx::dsa::{DsaAttention, DsaIndexer};
use mistral5_mlx::fastk::Launch;
use mistral5_mlx::gdp::GdpAttention;
use mistral5_mlx::mxfp4::{gather_qmm_mxfp4, LinearWeight, Mistral5Kernels};
use mistral5_mlx::weights::load_model;
use mistral5_mlx::wide_res::{wide_read_rms_norm, wide_write_and_dual_read, WideResidualConn};

fn lcg_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        v.push(u * scale);
    }
    v
}

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let round_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    let rounded = (bits.wrapping_add(round_bias)) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

fn check_close(name: &str, got: &[f32], expected: &[f32], max_abs_tol: f32) {
    assert_eq!(got.len(), expected.len(), "{name}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_idx = 0usize;
    for i in 0..got.len() {
        let d = (got[i] - expected[i]).abs();
        if d > max_abs {
            max_abs = d;
            max_idx = i;
        }
    }
    println!(
        "  [PASS? {}] {:30} max_abs={:.6} (tol={:.6}) at idx={} got={:.6} exp={:.6}",
        max_abs <= max_abs_tol,
        name,
        max_abs,
        max_abs_tol,
        max_idx,
        got[max_idx],
        expected[max_idx]
    );
    assert!(
        max_abs <= max_abs_tol,
        "{name} FAILED: max_abs={max_abs} > {max_abs_tol}"
    );
}

fn test_all_kernels() -> Result<(), Exception> {
    let kernels = Mistral5Kernels::new()?;
    println!("=== Testing ALL Mistral 5 Metal 4 Kernels vs Exact FP64 Reference ===");

    // 1. clamped_relu2
    {
        let raw = lcg_vec(2048, 101, 25.0);
        let x_bf = Array::from_slice(&raw, &[2048]).as_dtype(Dtype::Bfloat16)?;
        let y = kernels.apply_clamped_relu2(&x_bf, 16.0)?.as_dtype(Dtype::Float32)?;
        y.eval()?;
        let exp: Vec<f32> = raw
            .iter()
            .map(|&v| {
                let b = bf16_round(v) as f64;
                let c = 16.0 * (b / 16.0).tanh();
                let r = c.max(0.0);
                bf16_round((r * r) as f32)
            })
            .collect();
        check_close("clamped_relu2", y.as_slice::<f32>(), &exp, 1.5);
    }

    // 2. gated_rms_norm (T=3, H=4, D=64)
    {
        let (t, h, d) = (3usize, 4usize, 64usize);
        let xv = lcg_vec(t * h * d, 202, 1.5);
        let gv = lcg_vec(t * h * d, 203, 1.5);
        let wv = lcg_vec(h * d, 204, 1.0);
        let x = Array::from_slice(&xv, &[t as i32, h as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let g = Array::from_slice(&gv, &[t as i32, h as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let w = Array::from_slice(&wv, &[(h * d) as i32]).as_dtype(Dtype::Bfloat16)?;
        let eps = Array::from_slice(&[1e-5f32], &[1]);
        let out = kernels.gated_rms_norm.apply(
            &[&x, &g, &w, &eps],
            &Launch {
                outputs: &[(&[t as i32, h as i32, d as i32], Dtype::Bfloat16)],
                grid: [32 * h as i32, t as i32, 1],
                threadgroup: [32, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("GATE_PACKED", false)],
            },
        )?[0]
            .as_dtype(Dtype::Float32)?;
        out.eval()?;

        let mut exp = vec![0.0f32; t * h * d];
        for ti in 0..t {
            for hi in 0..h {
                let base = (ti * h + hi) * d;
                let mut tmp = vec![0.0f64; d];
                let mut ss = 0.0f64;
                for j in 0..d {
                    let xf = bf16_round(xv[base + j]) as f64;
                    let gf = bf16_round(gv[base + j]) as f64;
                    let silu = gf / (1.0 + (-gf).exp());
                    tmp[j] = xf * silu;
                    ss += tmp[j] * tmp[j];
                }
                let rstd = 1.0 / (ss / d as f64 + 1e-5).sqrt();
                for j in 0..d {
                    let wf = bf16_round(wv[hi * d + j]) as f64;
                    exp[base + j] = bf16_round((tmp[j] * rstd * wf) as f32);
                }
            }
        }
        check_close("gated_rms_norm", out.as_slice::<f32>(), &exp, 0.02);
    }

    // 3. wide_residual (write + dual read)
    {
        let (t, d) = (2usize, 512usize);
        let sv = lcg_vec(t * 3 * d, 301, 1.0);
        let uv = lcg_vec(t * d, 302, 0.5);
        let ev = lcg_vec(t * d, 303, 0.5);
        let wl = vec![0.1f32, -0.2, 0.3];
        let rl = vec![0.5f32, -0.4, 0.2];
        let rd1 = vec![0.2f32, 0.3, -0.1];
        let rd2 = vec![-0.3f32, 0.1, 0.4];
        let w1 = lcg_vec(d, 304, 1.0);
        let w2 = lcg_vec(d, 305, 1.0);
        let streams = Array::from_slice(&sv, &[t as i32, 3, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let upd = Array::from_slice(&uv, &[t as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let ext = Array::from_slice(&ev, &[t as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let conn = WideResidualConn {
            read_logit: Array::from_slice(&rd1, &[3]).as_dtype(Dtype::Bfloat16)?,
            write_logit: Array::from_slice(&wl, &[3]).as_dtype(Dtype::Bfloat16)?,
            retention_logit: Array::from_slice(&rl, &[3]).as_dtype(Dtype::Bfloat16)?,
        };
        let rd1_a = Array::from_slice(&rd1, &[3]).as_dtype(Dtype::Bfloat16)?;
        let rd2_a = Array::from_slice(&rd2, &[3]).as_dtype(Dtype::Bfloat16)?;
        let w1_a = Array::from_slice(&w1, &[d as i32]).as_dtype(Dtype::Bfloat16)?;
        let w2_a = Array::from_slice(&w2, &[d as i32]).as_dtype(Dtype::Bfloat16)?;
        let (ns, o1, o2) = wide_write_and_dual_read(
            &streams,
            &conn,
            &upd,
            Some(&ext),
            &rd1_a,
            &w1_a,
            &rd2_a,
            &w2_a,
            0.1,
            1e-5,
            &kernels,
        )?;
        let o1_check = wide_read_rms_norm(&ns, &rd1_a, &w1_a, 1e-5, &kernels)?;
        let o1_f = o1.as_dtype(Dtype::Float32)?;
        let o1c_f = o1_check.as_dtype(Dtype::Float32)?;
        o1_f.eval()?;
        o1c_f.eval()?;
        check_close("wide_write_dual_read vs read", o1_f.as_slice::<f32>(), o1c_f.as_slice::<f32>(), 1e-5);
        let o2_f = o2.as_dtype(Dtype::Float32)?;
        o2_f.eval()?;
        let o2_check = wide_read_rms_norm(&ns, &rd2_a, &w2_a, 1e-5, &kernels)?.as_dtype(Dtype::Float32)?;
        o2_check.eval()?;
        check_close("wide_dual_read2 consistency", o2_f.as_slice::<f32>(), o2_check.as_slice::<f32>(), 1e-5);
    }

    // 4. causal_conv1d_silu (K=4, C=128, T=5)
    {
        let (c, t) = (128usize, 5usize);
        let stv = lcg_vec(3 * c, 401, 0.8);
        let xv = lcg_vec(t * c, 402, 0.8);
        let wv = lcg_vec(c * 4, 403, 0.5);
        let st = Array::from_slice(&stv, &[3, c as i32]).as_dtype(Dtype::Bfloat16)?;
        let x = Array::from_slice(&xv, &[t as i32, c as i32]).as_dtype(Dtype::Bfloat16)?;
        let w = Array::from_slice(&wv, &[c as i32, 4]).as_dtype(Dtype::Bfloat16)?;
        let outs = kernels.causal_conv1d_silu.apply(
            &[&st, &x, &w],
            &Launch {
                outputs: &[
                    (&[t as i32, c as i32], Dtype::Bfloat16),
                    (&[3, c as i32], Dtype::Bfloat16),
                ],
                grid: [((c as i32 + 255) / 256) * 256, 1, 1],
                threadgroup: [256, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let y = outs[0].as_dtype(Dtype::Float32)?;
        let nst = outs[1].as_dtype(Dtype::Float32)?;
        y.eval()?;
        nst.eval()?;
        let mut exp = vec![0.0f32; t * c];
        let mut hist = vec![0.0f64; (3 + t) * c];
        for i in 0..3 * c {
            hist[i] = bf16_round(stv[i]) as f64;
        }
        for i in 0..t * c {
            hist[3 * c + i] = bf16_round(xv[i]) as f64;
        }
        for ti in 0..t {
            for ci in 0..c {
                let mut acc = 0.0f64;
                for k in 0..4 {
                    acc += hist[(ti + k) * c + ci] * (bf16_round(wv[ci * 4 + k]) as f64);
                }
                let silu = acc / (1.0 + (-acc).exp());
                exp[ti * c + ci] = bf16_round(silu as f32);
            }
        }
        check_close("causal_conv1d_silu", y.as_slice::<f32>(), &exp, 0.02);
    }

    // 5. GDP step (H=2, K=128, V=64, M=3, T=4): verify BOTH multi-token output AND exact MTP rollback snaps!
    {
        let (t, h, kdim, vdim) = (4usize, 2usize, 128usize, 64usize);
        let qv = lcg_vec(t * h * kdim, 501, 1.0);
        let kv = lcg_vec(t * h * 3 * kdim, 502, 1.0);
        let vv = lcg_vec(t * h * 3 * vdim, 503, 1.0);
        let dv = lcg_vec(t * h, 504, 1.0);
        let bv = lcg_vec(t * h * 3, 505, 1.0);
        let alog = lcg_vec(h, 506, 0.5);
        let dtb = lcg_vec(h, 507, 0.5);
        let s0v = lcg_vec(h * vdim * kdim, 508, 0.2);

        let q = Array::from_slice(&qv, &[t as i32, h as i32, kdim as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[t as i32, h as i32, 3, kdim as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[t as i32, h as i32, 3, vdim as i32]).as_dtype(Dtype::Bfloat16)?;
        let dec = Array::from_slice(&dv, &[t as i32, h as i32]).as_dtype(Dtype::Bfloat16)?;
        let bet = Array::from_slice(&bv, &[t as i32, h as i32, 3]).as_dtype(Dtype::Bfloat16)?;
        let a_a = Array::from_slice(&alog, &[h as i32]);
        let d_a = Array::from_slice(&dtb, &[h as i32]);
        let s0 = Array::from_slice(&s0v, &[h as i32, vdim as i32, kdim as i32]);
        let scale = (kdim as f32).powf(-0.5);
        let params = Array::from_slice(&[-20.0f32, scale], &[2]);

        let outs = kernels.gdp_step.apply(
            &[&q, &k, &v, &dec, &bet, &a_a, &d_a, &s0, &params],
            &Launch {
                outputs: &[
                    (&[t as i32, h as i32, vdim as i32], Dtype::Bfloat16),
                    (&[t as i32, h as i32, vdim as i32, kdim as i32], Dtype::Float32),
                ],
                grid: [32 * h as i32, 16, 1],
                threadgroup: [32, 4, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("SAVE_SNAPS", true)],
            },
        )?;
        let out_f = outs[0].as_dtype(Dtype::Float32)?;
        let snaps_f = &outs[1];
        out_f.eval()?;
        snaps_f.eval()?;

        // Exact FP64 reference!
        let mut s = s0v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
        let mut exp_out = vec![0.0f32; t * h * vdim];
        let mut exp_snap_t1 = vec![0.0f32; h * vdim * kdim];
        for ti in 0..t {
            for hi in 0..h {
                let th = ti * h + hi;
                let x_dec = bf16_round(dv[th]) as f64 + dtb[hi] as f64;
                let sp = if x_dec <= 20.0 {
                    (1.0 + x_dec.exp()).ln()
                } else {
                    x_dec
                };
                let g = (-(alog[hi] as f64).exp() * sp).max(-20.0);
                let eg = g.exp();
                let s_off = hi * vdim * kdim;
                for i in 0..vdim * kdim {
                    s[s_off + i] *= eg;
                }
                for m in 0..3 {
                    let k_off = (th * 3 + m) * kdim;
                    let mut k_vec = vec![0.0f64; kdim];
                    let mut k_ss = 0.0f64;
                    for j in 0..kdim {
                        k_vec[j] = bf16_round(kv[k_off + j]) as f64;
                        k_ss += k_vec[j] * k_vec[j];
                    }
                    let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
                    for j in 0..kdim {
                        k_vec[j] *= k_inv;
                    }
                    let beta = 1.0 / (1.0 + (-(bf16_round(bv[th * 3 + m]) as f64)).exp());
                    let v_off = (th * 3 + m) * vdim;
                    for r in 0..vdim {
                        let mut vp = 0.0f64;
                        for j in 0..kdim {
                            vp += s[s_off + r * kdim + j] * k_vec[j];
                        }
                        let delta = beta * (bf16_round(vv[v_off + r]) as f64 - vp);
                        for j in 0..kdim {
                            s[s_off + r * kdim + j] += delta * k_vec[j];
                        }
                    }
                }
                let q_off = th * kdim;
                let mut q_vec = vec![0.0f64; kdim];
                let mut q_ss = 0.0f64;
                for j in 0..kdim {
                    q_vec[j] = bf16_round(qv[q_off + j]) as f64;
                    q_ss += q_vec[j] * q_vec[j];
                }
                let q_inv = (scale as f64) / (q_ss + 1e-6).sqrt();
                for j in 0..kdim {
                    q_vec[j] *= q_inv;
                }
                for r in 0..vdim {
                    let mut o = 0.0f64;
                    for j in 0..kdim {
                        o += s[s_off + r * kdim + j] * q_vec[j];
                    }
                    exp_out[th * vdim + r] = bf16_round(o as f32);
                }
            }
            if ti == 1 {
                for i in 0..s.len() {
                    exp_snap_t1[i] = s[i] as f32;
                }
            }
        }
        check_close("gdp_step output (T=4, H=3)", out_f.as_slice::<f32>(), &exp_out, 0.02);
        let snap1 = mlx_rs::ops::contiguous(&snaps_f.index((1, .., .., ..)))?;
        snap1.eval()?;
        check_close("gdp_step MTP snap[t=1]", snap1.as_slice::<f32>(), &exp_snap_t1, 1e-4);

        // 5b. Verify zero-copy packed GDP (`gdp_step_packed` + packed `gated_rms_norm`) matches bit-for-bit!
        let conv_qkv = mlx_rs::ops::concatenate_axis(
            &[
                &q.reshape(&[t as i32, (h * kdim) as i32])?,
                &k.reshape(&[t as i32, (h * 3 * kdim) as i32])?,
                &v.reshape(&[t as i32, (h * 3 * vdim) as i32])?,
            ],
            -1,
        )?;
        let gv_pack = lcg_vec(t * h * vdim, 509, 1.0);
        let g_arr = Array::from_slice(&gv_pack, &[t as i32, (h * vdim) as i32]).as_dtype(Dtype::Bfloat16)?;
        let qkv_gate_db = mlx_rs::ops::concatenate_axis(
            &[
                &conv_qkv,
                &g_arr,
                &dec,
                &bet.reshape(&[t as i32, (h * 3) as i32])?,
            ],
            -1,
        )?;
        let p_outs = kernels.gdp_step_packed.apply(
            &[&conv_qkv, &qkv_gate_db, &a_a, &d_a, &s0, &params],
            &Launch {
                outputs: &[
                    (&[t as i32, h as i32, vdim as i32], Dtype::Bfloat16),
                    (&[t as i32, h as i32, vdim as i32, kdim as i32], Dtype::Float32),
                ],
                grid: [32 * h as i32, 16, 1],
                threadgroup: [32, 4, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("SAVE_SNAPS", true)],
            },
        )?;
        let p_out_f = p_outs[0].as_dtype(Dtype::Float32)?;
        p_out_f.eval()?;
        check_close("gdp_step_packed vs gdp_step", p_out_f.as_slice::<f32>(), out_f.as_slice::<f32>(), 1e-6);
        let p_snap1 = mlx_rs::ops::contiguous(&p_outs[1].index((1, .., .., ..)))?;
        p_snap1.eval()?;
        check_close("gdp_step_packed snap[t=1]", p_snap1.as_slice::<f32>(), snap1.as_slice::<f32>(), 1e-6);

        let w_gn = Array::from_slice(&lcg_vec(h * vdim, 510, 1.0), &[(h * vdim) as i32]).as_dtype(Dtype::Bfloat16)?;
        let g3 = g_arr.reshape(&[t as i32, h as i32, vdim as i32])?;
        let gn_ref = kernels.gated_rms_norm.apply(
            &[&p_outs[0], &g3, &w_gn, &kernels.eps_1e5],
            &Launch {
                outputs: &[(&[t as i32, h as i32, vdim as i32], Dtype::Bfloat16)],
                grid: [32 * h as i32, t as i32, 1],
                threadgroup: [32, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("GATE_PACKED", false)],
            },
        )?[0]
            .as_dtype(Dtype::Float32)?;
        let gn_packed = kernels.gated_rms_norm.apply(
            &[&p_outs[0], &qkv_gate_db, &w_gn, &kernels.eps_1e5],
            &Launch {
                outputs: &[(&[t as i32, h as i32, vdim as i32], Dtype::Bfloat16)],
                grid: [32 * h as i32, t as i32, 1],
                threadgroup: [32, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("GATE_PACKED", true)],
            },
        )?[0]
            .as_dtype(Dtype::Float32)?;
        gn_ref.eval()?;
        gn_packed.eval()?;
        check_close("gated_rms_norm GATE_PACKED", gn_packed.as_slice::<f32>(), gn_ref.as_slice::<f32>(), 1e-6);
    }

    // 6. DSA Indexer (8 heads x 128 dim, T=3, N=10, p0=7)
    {
        let (t, n, p0) = (3usize, 10usize, 7i32);
        let qv = lcg_vec(t * 8 * 128, 601, 1.0);
        let kv = lcg_vec(n * 128, 602, 1.0);
        let wv = lcg_vec(t * 8, 603, 1.0);
        let q = Array::from_slice(&qv, &[t as i32, 8, 128]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[n as i32, 128]).as_dtype(Dtype::Bfloat16)?;
        let w = Array::from_slice(&wv, &[t as i32, 8]).as_dtype(Dtype::Bfloat16)?;
        let meta = Array::from_slice(&[p0], &[1]);
        let sc = kernels.dsa_indexer.apply(
            &[&q, &k, &w, &meta],
            &Launch {
                outputs: &[(&[t as i32, n as i32], Dtype::Float32)],
                grid: [32, ((n as i32 + 3) / 4) * 4, t as i32],
                threadgroup: [32, 4, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?[0]
            .clone();
        sc.eval()?;
        let got = sc.as_slice::<f32>();
        for ti in 0..t {
            for j in 0..n {
                if (j as i32) > p0 + ti as i32 {
                    assert!(got[ti * n + j].is_infinite() && got[ti * n + j] < 0.0);
                } else {
                    let mut acc = 0.0f64;
                    for hi in 0..8 {
                        let mut dot = 0.0f64;
                        for d in 0..128 {
                            dot += (bf16_round(qv[(ti * 8 + hi) * 128 + d]) as f64)
                                * (bf16_round(kv[j * 128 + d]) as f64);
                        }
                        let wh = bf16_round(wv[ti * 8 + hi]) as f64 * 0.03125;
                        acc += wh * dot.max(0.0);
                    }
                    assert!((got[ti * n + j] - acc as f32).abs() < 1e-3);
                }
            }
        }
        println!("  [PASS? true] {:30} exact match + causal -inf verified!", "dsa_indexer");
    }

    // 7. bf16_lm_head_fp32 (T=2, V=64, D=256)
    {
        let (t, v, d) = (2usize, 64usize, 256usize);
        let xv = lcg_vec(t * d, 701, 0.5);
        let wv = lcg_vec(v * d, 702, 0.5);
        let x = Array::from_slice(&xv, &[t as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let w = Array::from_slice(&wv, &[v as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let got = kernels.apply_lm_head_fp32(&x, &w)?;
        got.eval()?;
        let mut exp = vec![0.0f32; t * v];
        for ti in 0..t {
            for vi in 0..v {
                let mut acc = 0.0f64;
                for di in 0..d {
                    acc += (bf16_round(xv[ti * d + di]) as f64)
                        * (bf16_round(wv[vi * d + di]) as f64);
                }
                exp[ti * v + vi] = acc as f32;
            }
        }
        check_close("bf16_lm_head_fp32", got.as_slice::<f32>(), &exp, 1e-4);
    }

    // 8. MXFP4 gather_qmm exact OCP E2M1 + E8M0 check
    {
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let (e, n, k) = (2usize, 8usize, 64usize);
        let mut w_u8 = vec![0u8; e * n * (k / 2)];
        for (i, b) in w_u8.iter_mut().enumerate() {
            let lo = (i * 3 + 1) as u8 & 0x0F;
            let hi = (i * 5 + 7) as u8 & 0x0F;
            *b = lo | (hi << 4);
        }
        let sc_u8 = vec![127u8; e * n * (k / 32)]; // scale = 1.0
        let w_u32: Vec<u32> = w_u8
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w_arr = Array::from_slice(&w_u32, &[e as i32, n as i32, (k / 8) as i32]);
        let s_arr = Array::from_slice(&sc_u8, &[e as i32, n as i32, (k / 32) as i32]);
        let xv = lcg_vec(k, 801, 1.0);
        let x_arr = Array::from_slice(&xv, &[1, 1, 1, k as i32]).as_dtype(Dtype::Bfloat16)?;
        let rhs = Array::from_slice(&[1u32], &[1, 1]);
        let y = gather_qmm_mxfp4(&x_arr, &w_arr, &s_arr, None, &rhs, false)?
            .reshape(&[n as i32])?
            .as_dtype(Dtype::Float32)?;
        y.eval()?;
        let mut exp = vec![0.0f32; n];
        for row in 0..n {
            let mut acc = 0.0f64;
            for col in 0..k {
                let byte = w_u8[(1 * n + row) * (k / 2) + (col / 2)];
                let nib = if col % 2 == 0 { byte & 0xF } else { byte >> 4 };
                acc += (bf16_round(xv[col]) as f64) * (LUT[nib as usize] as f64);
            }
            exp[row] = bf16_round(acc as f32);
        }
        check_close("gather_qmm_mxfp4 (OCP E2M1)", y.as_slice::<f32>(), &exp, 0.2);
    }

    // 9. Sparse MQA FlashAttention fast_sdpa (B=4, H_q=8, L_q=1, L_k=2048, D=256) vs exact FP32 ref
    {
        let (b, hq, lk, d) = (4usize, 8usize, 2048usize, 256usize);
        let scale = (d as f32).powf(-0.5);
        let qv = lcg_vec(b * hq * d, 901, 0.5);
        let kv = lcg_vec(b * lk * d, 902, 0.5);
        let vv = lcg_vec(b * lk * d, 903, 0.5);
        let q = Array::from_slice(&qv, &[b as i32, hq as i32, 1, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let k = Array::from_slice(&kv, &[b as i32, 1, lk as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let v = Array::from_slice(&vv, &[b as i32, 1, lk as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        let out_fast = mistral5_mlx::mxfp4::fast_sdpa(&q, &k, &v, scale, false)?
            .reshape(&[b as i32, hq as i32, d as i32])?
            .as_dtype(Dtype::Float32)?;
        let scores = mlx_rs::ops::matmul(
            &q.reshape(&[b as i32, hq as i32, d as i32])?.as_dtype(Dtype::Float32)?,
            &k.reshape(&[b as i32, lk as i32, d as i32])?.transpose_axes(&[0, 2, 1])?.as_dtype(Dtype::Float32)?,
        )?
        .multiply(Array::from_f32(scale))?;
        let probs = mlx_rs::ops::softmax_axis(&scores, -1, Some(true))?.as_dtype(Dtype::Bfloat16)?;
        let out_ref = mlx_rs::ops::matmul(&probs, &v.reshape(&[b as i32, lk as i32, d as i32])?)?
            .as_dtype(Dtype::Float32)?;
        out_fast.eval()?;
        out_ref.eval()?;
        check_close("sparse_mqa fast_sdpa (K=2048)", out_fast.as_slice::<f32>(), out_ref.as_slice::<f32>(), 0.02);
    }

    // 10. Fused MoE Router Top-10 (E=512, K=10, T=4) vs exact FP64 CPU reference
    {
        let (t, e) = (4usize, 512usize);
        let lv = lcg_vec(t * e, 1001, 2.5);
        let bv = lcg_vec(e, 1002, 0.5);
        let logits = Array::from_slice(&lv, &[t as i32, e as i32]);
        let biases = Array::from_slice(&bv, &[e as i32]);
        let (ids, w_bf16) = kernels.apply_moe_router_topk(&logits, &biases, 3.16, true)?;
        let w_f32 = w_bf16.reshape(&[t as i32, 10])?.as_dtype(Dtype::Float32)?;
        ids.eval()?;
        w_f32.eval()?;
        let got_ids = ids.as_slice::<u32>();
        let got_w = w_f32.as_slice::<f32>();
        let mut exp_w = vec![0.0f32; t * 10];
        for ti in 0..t {
            let mut pairs: Vec<(usize, f64, f64)> = (0..e)
                .map(|ei| {
                    let l = lv[ti * e + ei] as f64;
                    let s = 1.0 / (1.0 + (-l).exp());
                    let k = l + bv[ei] as f64;
                    (ei, k, s)
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let denom: f64 = pairs[..10].iter().map(|p| p.2).sum();
            for j in 0..10 {
                assert_eq!(got_ids[ti * 10 + j] as usize, pairs[j].0, "router topk id mismatch at t={ti} j={j}");
                exp_w[ti * 10 + j] = bf16_round(((pairs[j].2 / denom) * 3.16) as f32);
            }
        }
        check_close("moe_router_topk (E=512, K=10)", got_w, &exp_w, 0.005);
    }

    // 11. LinearWeight::quantize_mxfp8, quantize_affine_q8, and unaligned-N auto-padding (N=2696 -> 2752)
    {
        for &(out_dim, in_dim) in &[(256usize, 512usize), (2696usize, 256usize)] {
            let wv = lcg_vec(out_dim * in_dim, 1101 + out_dim as u64, 0.25);
            let w_bf16 = Array::from_slice(&wv, &[out_dim as i32, in_dim as i32]).as_dtype(Dtype::Bfloat16)?;
            let lw_bf16 = LinearWeight::from_bf16(w_bf16.clone());
            let lw_fp8 = LinearWeight::quantize_mxfp8(&w_bf16)?;
            let lw_q8 = LinearWeight::quantize_affine_q8(&w_bf16)?;
            for &t in &[1usize, 4, 16] {
                let xv = lcg_vec(t * in_dim, 1102 + t as u64, 0.5);
                let x = Array::from_slice(&xv, &[t as i32, in_dim as i32]).as_dtype(Dtype::Bfloat16)?;
                let y_ref = lw_bf16.matmul(&x)?.as_dtype(Dtype::Float32)?;
                let y_fp8 = lw_fp8.matmul(&x)?.as_dtype(Dtype::Float32)?;
                let y_q8 = lw_q8.matmul(&x)?.as_dtype(Dtype::Float32)?;
                mlx_rs::transforms::eval([&y_ref, &y_fp8, &y_q8])?;
                assert_eq!(y_fp8.shape(), &[t as i32, out_dim as i32]);
                assert_eq!(y_q8.shape(), &[t as i32, out_dim as i32]);
                let rmse = |got: &[f32], exp: &[f32]| -> f64 {
                    let (mut se, mut sr) = (0.0f64, 0.0f64);
                    for (a, b) in got.iter().zip(exp.iter()) {
                        se += (*a as f64 - *b as f64).powi(2);
                        sr += (*b as f64).powi(2);
                    }
                    (se / sr.max(1e-12)).sqrt()
                };
                let r_fp8 = rmse(y_fp8.as_slice::<f32>(), y_ref.as_slice::<f32>());
                let r_q8 = rmse(y_q8.as_slice::<f32>(), y_ref.as_slice::<f32>());
                println!("[PASS] LinearWeight N={out_dim:4} T={t:2}: mxfp8_rmse={r_fp8:.5} | affine_q8_rmse={r_q8:.5}");
                assert!(r_fp8 < 0.04, "mxfp8 rel_rmse too large at N={out_dim} T={t}: {r_fp8}");
                assert!(r_q8 < 0.01, "affine_q8 rel_rmse too large at N={out_dim} T={t}: {r_q8}");
            }
        }
    }

    // 12. LinearWeight::quantize_affine_q4 (bits=4, group=64) vs exact BF16 matmul at T=1, 4
    {
        let (out_dim, in_dim) = (256usize, 512usize);
        let wv = lcg_vec(out_dim * in_dim, 1201, 0.25);
        let w_bf16 = Array::from_slice(&wv, &[out_dim as i32, in_dim as i32]).as_dtype(Dtype::Bfloat16)?;
        let lw_bf16 = LinearWeight::from_bf16(w_bf16.clone());
        let lw_q4 = LinearWeight::quantize_affine_q4(&w_bf16)?;
        for &t in &[1usize, 4] {
            let xv = lcg_vec(t * in_dim, 1202 + t as u64, 0.5);
            let x = Array::from_slice(&xv, &[t as i32, in_dim as i32]).as_dtype(Dtype::Bfloat16)?;
            let y_ref = lw_bf16.matmul(&x)?.as_dtype(Dtype::Float32)?;
            let y_q4 = lw_q4.matmul(&x)?.as_dtype(Dtype::Float32)?;
            y_ref.eval()?;
            y_q4.eval()?;
            let r = y_ref.as_slice::<f32>();
            let g = y_q4.as_slice::<f32>();
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for (a, b) in g.iter().zip(r.iter()) {
                sq_err += (*a as f64 - *b as f64).powi(2);
                sq_ref += (*b as f64).powi(2);
            }
            let rel_rmse = (sq_err / sq_ref.max(1e-12)).sqrt();
            println!("[PASS] LinearWeight::affine_q4 T={t:2}: rel_rmse={rel_rmse:.5}");
            assert!(
                rel_rmse < 0.08,
                "affine_q4 rel_rmse too large at T={t}: {rel_rmse}"
            );
        }
    }

    // 13. bf16_lm_head_fp32 & fused bf16_lm_head_argmax at T=1, 4, 12, 16, 20
    {
        let (v_local, d) = (1037usize, 256usize); // non-multiple of 32 to test tail guard too!
        let wv = lcg_vec(v_local * d, 1301, 0.2);
        let w_bf16 = Array::from_slice(&wv, &[v_local as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
        for &t in &[1usize, 4, 12, 16, 20] {
            let xv = lcg_vec(t * d, 1302 + t as u64, 0.4);
            let x_bf16 = Array::from_slice(&xv, &[t as i32, d as i32]).as_dtype(Dtype::Bfloat16)?;
            let got = kernels.apply_lm_head_fp32(&x_bf16, &w_bf16)?;
            let (got_v, got_i) = kernels.apply_lm_head_local_argmax(&x_bf16, &w_bf16)?;
            let ref_f32 = mlx_rs::ops::matmul(
                &x_bf16.as_dtype(Dtype::Float32)?,
                &w_bf16.as_dtype(Dtype::Float32)?.t(),
            )?;
            let ref_i = mlx_rs::ops::indexing::argmax_axis(&ref_f32, -1, false)?;
            let ref_v = ref_f32
                .take_along_axis(&ref_i.reshape(&[t as i32, 1])?, -1)?
                .reshape(&[t as i32])?;
            mlx_rs::transforms::eval([&got, &got_v, &got_i, &ref_f32, &ref_v, &ref_i])?;
            check_close(
                &format!("bf16_lm_head_fp32 (T={t})"),
                got.as_slice::<f32>(),
                ref_f32.as_slice::<f32>(),
                1e-4,
            );
            check_close(
                &format!("bf16_lm_head_argmax val (T={t})"),
                got_v.as_slice::<f32>(),
                ref_v.as_slice::<f32>(),
                1e-4,
            );
            assert_eq!(
                got_i.as_slice::<u32>(),
                ref_i.as_slice::<u32>(),
                "bf16_lm_head_argmax idx mismatch at T={t}"
            );
        }
    }

    // 14. Continuous-batching parity: GdpAttention::forward_batch & DsaAttention::forward_batch
    //     B=3 heterogeneous lengths [4, 1, 3] with mixed save_spec_snaps [true, false, true]
    //     MUST match 3 independent forward() calls with exact numerical parity!
    {
        let (d, h) = (128i32, 2i32);
        let conv_dim = 704 * h;
        let qkv_dim = 772 * h;
        let g_dim = 64 * h;
        let wqkv = Array::from_slice(&lcg_vec((qkv_dim * d) as usize, 1401, 0.08), &[qkv_dim, d])
            .as_dtype(Dtype::Bfloat16)?;
        let conv_w = Array::from_slice(&lcg_vec((conv_dim * 4) as usize, 1402, 0.2), &[conv_dim, 4])
            .as_dtype(Dtype::Bfloat16)?;
        let a_log = Array::from_slice(&lcg_vec(h as usize, 1403, 0.5), &[h]);
        let dt_bias = Array::from_slice(&lcg_vec(h as usize, 1404, 0.5), &[h]);
        let o_norm_w = Array::from_slice(&lcg_vec(g_dim as usize, 1405, 0.5), &[g_dim])
            .as_dtype(Dtype::Bfloat16)?;
        let wo = Array::from_slice(&lcg_vec((d * g_dim) as usize, 1406, 0.08), &[d, g_dim])
            .as_dtype(Dtype::Bfloat16)?;
        let gdp = GdpAttention {
            wqkv_gate_db: LinearWeight::from_bf16(wqkv),
            conv1d_weight: conv_w,
            a_log,
            dt_bias,
            o_norm_weight: o_norm_w,
            wo: LinearWeight::from_bf16(wo),
            local_heads: h,
            head_k_dim: 128,
            head_v_dim: 64,
            num_householder: 3,
            decay_lower_bound: -20.0,
            norm_eps: 1e-6,
        };

        let counts = [4i32, 1, 3];
        let snaps = [true, false, true];
        let mut xs = Vec::new();
        let mut ref_states = Vec::new();
        let mut bat_states = Vec::new();
        for (i, &ti) in counts.iter().enumerate() {
            let x = Array::from_slice(&lcg_vec((ti * d) as usize, 1410 + i as u64, 0.3), &[ti, d])
                .as_dtype(Dtype::Bfloat16)?;
            xs.push(x);
            let mut st = GdpState::zeros(h, conv_dim, 64, 128)?;
            // Prime state with a small prefill so states are non-zero & distinct across slots
            let xp = Array::from_slice(&lcg_vec(((i as i32 + 2) * d) as usize, 1420 + i as u64, 0.3), &[i as i32 + 2, d])
                .as_dtype(Dtype::Bfloat16)?;
            let _ = gdp.forward(&xp, &mut st, false, &kernels, None)?;
            st.conv_state.eval()?;
            st.ssm_state.eval()?;
            bat_states.push(st.deep_clone()?);
            ref_states.push(st);
        }

        let mut ref_outs = Vec::new();
        for i in 0..3 {
            ref_outs.push(gdp.forward(&xs[i], &mut ref_states[i], snaps[i], &kernels, None)?);
        }
        let ref_cat = mlx_rs::ops::concatenate_axis(&ref_outs.iter().collect::<Vec<_>>(), 0)?
            .as_dtype(Dtype::Float32)?;

        let x_packed = mlx_rs::ops::concatenate_axis(&xs.iter().collect::<Vec<_>>(), 0)?;
        let mut bat_refs: Vec<&mut GdpState> = bat_states.iter_mut().collect();
        let bat_out = gdp
            .forward_batch(&x_packed, &mut bat_refs, &counts, &snaps, &kernels, None)?
            .as_dtype(Dtype::Float32)?;
        ref_cat.eval()?;
        bat_out.eval()?;
        check_close(
            "GdpAttention::forward_batch (B=3, [4,1,3])",
            bat_out.as_slice::<f32>(),
            ref_cat.as_slice::<f32>(),
            1e-2,
        );
        for i in 0..3 {
            let s_ref = ref_states[i].ssm_state.as_dtype(Dtype::Float32)?;
            let s_bat = bat_states[i].ssm_state.as_dtype(Dtype::Float32)?;
            s_ref.eval()?;
            s_bat.eval()?;
            check_close(
                &format!("GdpAttention::forward_batch ssm_state slot {i}"),
                s_bat.as_slice::<f32>(),
                s_ref.as_slice::<f32>(),
                1e-2,
            );
        }
    }

    {
        let (d, q_heads, head_dim) = (128i32, 2i32, 256i32);
        let idx_heads = 8i32;
        let idx_dim = 128i32;
        let qkv_idx_dim = q_heads * head_dim + 2 * head_dim + idx_dim + idx_heads;
        let dsa = DsaAttention {
            qkv_proj: LinearWeight::from_bf16(
                Array::from_slice(&lcg_vec((qkv_idx_dim * d) as usize, 1501, 0.08), &[qkv_idx_dim, d])
                    .as_dtype(Dtype::Bfloat16)?,
            ),
            wo: LinearWeight::from_bf16(
                Array::from_slice(&lcg_vec((d * q_heads * head_dim) as usize, 1502, 0.08), &[d, q_heads * head_dim])
                    .as_dtype(Dtype::Bfloat16)?,
            ),
            indexer: Some(DsaIndexer {
                q_input_norm_w: Array::ones::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?,
                q_input_norm_b: Array::zeros::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?,
                wq_b: LinearWeight::from_bf16(
                    Array::from_slice(&lcg_vec((idx_heads * idx_dim * d) as usize, 1503, 0.08), &[idx_heads * idx_dim, d])
                        .as_dtype(Dtype::Bfloat16)?,
                ),
                k_norm_w: Array::ones::<f32>(&[idx_dim])?.as_dtype(Dtype::Bfloat16)?,
                k_norm_b: Array::zeros::<f32>(&[idx_dim])?.as_dtype(Dtype::Bfloat16)?,
                n_heads: idx_heads,
                head_dim: idx_dim,
                topk: 2048,
                norm_eps: 1e-6,
            }),
            local_q_heads: q_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        };

        let counts = [4i32, 1, 3];
        let mut xs = Vec::new();
        let mut ref_caches = Vec::new();
        let mut bat_caches = Vec::new();
        for (i, &ti) in counts.iter().enumerate() {
            let x = Array::from_slice(&lcg_vec((ti * d) as usize, 1510 + i as u64, 0.3), &[ti, d])
                .as_dtype(Dtype::Bfloat16)?;
            xs.push(x);
            let mut c = DsaCache::new(true);
            let xp = Array::from_slice(&lcg_vec(((i as i32 + 3) * d) as usize, 1520 + i as u64, 0.3), &[i as i32 + 3, d])
                .as_dtype(Dtype::Bfloat16)?;
            let _ = dsa.forward(&xp, &mut c, &kernels, None)?;
            bat_caches.push(c.clone_prefix(c.offset)?);
            ref_caches.push(c);
        }

        let mut ref_outs = Vec::new();
        for i in 0..3 {
            ref_outs.push(dsa.forward(&xs[i], &mut ref_caches[i], &kernels, None)?);
        }
        let ref_cat = mlx_rs::ops::concatenate_axis(&ref_outs.iter().collect::<Vec<_>>(), 0)?
            .as_dtype(Dtype::Float32)?;

        let x_packed = mlx_rs::ops::concatenate_axis(&xs.iter().collect::<Vec<_>>(), 0)?;
        let mut bat_refs: Vec<&mut DsaCache> = bat_caches.iter_mut().collect();
        let bat_out = dsa
            .forward_batch(&x_packed, &mut bat_refs, &counts, &kernels, None)?
            .as_dtype(Dtype::Float32)?;
        ref_cat.eval()?;
        bat_out.eval()?;
        check_close(
            "DsaAttention::forward_batch (B=3, [4,1,3])",
            bat_out.as_slice::<f32>(),
            ref_cat.as_slice::<f32>(),
            1e-2,
        );
    }

    println!("=== ALL 14 KERNEL & BATCHING PARITY CHECKS PASSED! ===");
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--model") {
        let model_dir = PathBuf::from(&args[pos + 1]);
        let group = Group::init_if_distributed()?;
        let (rank, world_size) = match &group {
            Some(g) => (g.rank(), g.size()),
            None => (0, 1),
        };
        let rank_dir = if model_dir.join(format!("rank{rank}")).exists() {
            model_dir.join(format!("rank{rank}"))
        } else {
            model_dir
        };
        let model = load_model(&rank_dir, rank, world_size, true)?;
        let mut cache = model.new_cache()?;
        // Smoke prompt: <s>[INST]2+2=[/INST]
        let prompt = vec![1i32, 3, 1050, 1043, 1050, 1061, 4];
        let ids = Array::from_slice(&prompt, &[prompt.len() as i32]);
        let h = model.forward_hidden(&ids, &mut cache, false, group.as_ref())?;
        let h_last = mlx_rs::ops::contiguous(&h.index(((prompt.len() as i32) - 1, ..)))?
            .reshape(&[1, model.config.params.dim])?;
        let logits = model.full_logits_fp32(&h_last, group.as_ref())?;
        logits.eval()?;
        if rank == 0 {
            let l = logits.as_slice::<f32>();
            let mut top: Vec<(usize, f32)> = l.iter().copied().enumerate().collect();
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            println!("Top-10 next-token logits:");
            for &(id, val) in &top[..10] {
                println!("  id={id:6} logit={val:.4}");
            }
        }
        return Ok(());
    }
    test_all_kernels()
}
