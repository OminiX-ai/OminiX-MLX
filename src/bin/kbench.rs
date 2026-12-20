//! Micro-benchmark for Mistral 5 custom Metal 4 kernels (GDP, WideResidual, ClampedReLU2, DSA Indexer, MXFP4 MoE).

use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use mistral5_mlx::fastk::Launch;
use mistral5_mlx::mxfp4::{gather_qmm_mxfp4, LinearWeight, Mistral5Kernels};

fn main() -> Result<(), Exception> {
    let kernels = Mistral5Kernels::new()?;
    let iters = 50;

    // 1. Clamped ReLU2 [T=1, 7168] and [T=1, 10, 1792]
    for (label, n) in [("clamped_relu2 T=1 MoE (17920)", 17920i32), ("clamped_relu2 T=4 MoE (71680)", 71680i32)] {
        let x = Array::ones::<f32>(&[n])?.as_dtype(Dtype::Bfloat16)?;
        let _ = kernels.apply_clamped_relu2(&x, 16.0)?;
        x.eval()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let y = kernels.apply_clamped_relu2(&x, 16.0)?;
            y.eval()?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{label:42}: {us:8.1} us");
    }

    // 2. GDP step (H=10 local heads, K=128, V=64, householder=3) for T=1, T=4 (snaps), T=512
    for (label, t, snaps) in [
        ("gdp_step T=1 (decode)", 1i32, false),
        ("gdp_step T=4 (MTP verify + snaps)", 4i32, true),
        ("gdp_step T=512 (prefill)", 512i32, false),
    ] {
        let h = 10i32;
        let q = Array::ones::<f32>(&[t, h, 128])?.as_dtype(Dtype::Bfloat16)?;
        let k = Array::ones::<f32>(&[t, h, 3, 128])?.as_dtype(Dtype::Bfloat16)?;
        let v = Array::ones::<f32>(&[t, h, 3, 64])?.as_dtype(Dtype::Bfloat16)?;
        let decay = Array::zeros::<f32>(&[t, h])?.as_dtype(Dtype::Bfloat16)?;
        let beta = Array::zeros::<f32>(&[t, h, 3])?.as_dtype(Dtype::Bfloat16)?;
        let a_log = Array::zeros::<f32>(&[h])?;
        let dt_bias = Array::zeros::<f32>(&[h])?;
        let init_s = Array::zeros::<f32>(&[h, 64, 128])?;
        let params = Array::from_slice(&[-20.0f32, 128.0f32.powf(-0.5)], &[2]);
        let st_shape: Vec<i32> = if snaps {
            vec![t, h, 64, 128]
        } else {
            vec![h, 64, 128]
        };
        let run = || {
            kernels.gdp_step.apply(
                &[&q, &k, &v, &decay, &beta, &a_log, &dt_bias, &init_s, &params],
                &Launch {
                    outputs: &[(&[t, h, 64], Dtype::Bfloat16), (&st_shape, Dtype::Float32)],
                    grid: [32 * h, 16, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[("SAVE_SNAPS", snaps)],
                },
            )
        };
        let warm = run()?;
        warm[0].eval()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let outs = run()?;
            outs[0].eval()?;
            outs[1].eval()?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{label:42}: {us:8.1} us (40 layers = {:.2} ms)", us * 40.0 / 1000.0);
    }

    // 3. MXFP4 Routed MoE gather_qmm (512 experts, top-10, latent=1536, inter_local=1792)
    let u127 = Array::from_int(127).as_dtype(Dtype::Uint8)?;
    let w1 = Array::zeros::<u32>(&[512, 1792, 192])?;
    let s1 = Array::full::<u8>(&[512, 1792, 48], &u127)?;
    let w2 = Array::zeros::<u32>(&[512, 1536, 224])?;
    let s2 = Array::full::<u8>(&[512, 1536, 56], &u127)?;
    w1.eval()?;
    w2.eval()?;
    for t in [1i32, 4i32, 8i32, 12i32, 16i32] {
        let x = Array::ones::<f32>(&[t, 1, 1, 1536])?.as_dtype(Dtype::Bfloat16)?;
        let x3 = x.reshape(&[t, 1, 1536])?;
        let ids: Vec<u32> = (0..(t * 10) as u32).map(|i| (i * 37) % 512).collect();
        let topk = Array::from_slice(&ids, &[t, 10]);
        let y0 = gather_qmm_mxfp4(&x, &w1, &s1, None, &topk, false)?;
        let y1 = gather_qmm_mxfp4(&y0, &w2, &s2, None, &topk, false)?;
        y1.eval()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let h1 = gather_qmm_mxfp4(&x, &w1, &s1, None, &topk, false)?;
            let a1 = kernels.apply_clamped_relu2(&h1, 16.0)?;
            let h2 = gather_qmm_mxfp4(&a1, &w2, &s2, None, &topk, false)?;
            h2.eval()?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let total = t * 10;
            let flat = topk.reshape(&[total])?;
            let order = mlx_rs::ops::argsort(&flat)?;
            let inv = mlx_rs::ops::argsort(&order)?;
            let s_exp = flat.take_axis(&order, 0)?;
            let s_tok = order.floor_divide(Array::from_int(10))?.as_dtype(Dtype::Uint32)?;
            let h1 = gather_qmm_mxfp4(&x3, &w1, &s1, Some(&s_tok), &s_exp, true)?;
            let a1 = kernels.apply_clamped_relu2(&h1, 16.0)?;
            let h2 = gather_qmm_mxfp4(&a1, &w2, &s2, None, &s_exp, true)?;
            let out = h2.reshape(&[total, 1536])?.take_axis(&inv, 0)?;
            out.eval()?;
        }
        let us_s = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "{:42}: unsorted={us:6.1}us ({:.2}ms) | sorted={us_s:6.1}us ({:.2}ms, {:.2}x)",
            format!("mxfp4_moe T={t:2} (w1+act+w2 x36)"),
            us * 36.0 / 1000.0,
            us_s * 36.0 / 1000.0,
            us / us_s
        );
    }

    // 4. DSA Indexer (8 heads x 128 dim, N=8192 and N=32768)
    for n in [8192i32, 32768i32] {
        let q = Array::ones::<f32>(&[1, 8, 128])?.as_dtype(Dtype::Bfloat16)?;
        let keys = Array::ones::<f32>(&[n, 128])?.as_dtype(Dtype::Bfloat16)?;
        let w = Array::ones::<f32>(&[1, 8])?.as_dtype(Dtype::Bfloat16)?;
        let meta = Array::from_slice(&[n - 1], &[1]);
        let run = || {
            kernels.dsa_indexer.apply(
                &[&q, &keys, &w, &meta],
                &Launch {
                    outputs: &[(&[1, n], Dtype::Float32)],
                    grid: [32, ((n + 3) / 4) * 4, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )
        };
        let warm = run()?;
        warm[0].eval()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let outs = run()?;
            outs[0].eval()?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "{:42}: {us:8.1} us (12 layers = {:.2} ms)",
            format!("dsa_indexer T=1 N={n}"),
            us * 12.0 / 1000.0
        );
    }

    // 5. LM head FP32 custom kernel vs MLX native BF16 matmul (V_local=65536, D=5632)
    {
        let w = Array::zeros::<f32>(&[65536, 5632])?.as_dtype(Dtype::Bfloat16)?;
        w.eval()?;
        for t in [1i32, 4i32, 8i32, 12i32, 16i32] {
            let x = Array::ones::<f32>(&[t, 5632])?.as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let _ = kernels.apply_lm_head_fp32(&x, &w)?.eval()?;
            let t0 = Instant::now();
            for _ in 0..20 {
                let y = kernels.apply_lm_head_fp32(&x, &w)?;
                let idx = mlx_rs::ops::indexing::argmax_axis(&y, -1, false)?;
                let val = y.take_along_axis(&idx.reshape(&[t, 1])?, -1)?;
                mlx_rs::transforms::eval([&idx, &val])?;
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            println!("{:42}: {us:8.1} us (BW={:.0} GB/s)", format!("lm_head_fp32+argmax T={t:2}"), 738.2e3 / us);

            let (v0, i0) = kernels.apply_lm_head_local_argmax(&x, &w)?;
            mlx_rs::transforms::eval([&v0, &i0])?;
            let t1 = Instant::now();
            for _ in 0..20 {
                let (v, i) = kernels.apply_lm_head_local_argmax(&x, &w)?;
                mlx_rs::transforms::eval([&v, &i])?;
            }
            let us_f = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
            println!(
                "{:42}: {us_f:8.1} us (BW={:.0} GB/s, {:.2}x vs unfused)",
                format!("lm_head_fused_argmax T={t:2}"),
                738.2e3 / us_f,
                us / us_f
            );
        }
    }

    // 6. Pipelined multi-layer DRAM-resident linear: BF16 vs MXFP8(g32) vs AffineQ8(g64) vs Q4(g64)!
    for (name, n, d, reps) in [
        ("gdp_wqkv_7720    [7720x5632] x40", 7720i32, 5632i32, 40usize),
        ("gdp_wqkv_7744pad [7744x5632] x40", 7744i32, 5632i32, 40usize),
        ("dsa_qkv_2696     [2696x5632] x12", 2696i32, 5632i32, 12usize),
        ("dsa_qkv_2752pad  [2752x5632] x12", 2752i32, 5632i32, 12usize),
        ("moe_shared_w1    [1792x5632] x36", 1792i32, 5632i32, 36usize),
        ("moe_up_proj      [5632x1536] x36", 5632i32, 1536i32, 36usize),
        ("gdp_wo           [5632x640]  x40", 5632i32, 640i32, 40usize),
        ("mtp_linear       [5632x11264] x3", 5632i32, 11264i32, 3usize),
    ] {
        // Allocate distinct weights so ops genuinely stream from DRAM rather than SLC
        let n_uniq = if (n as usize) * (d as usize) * 2 >= 40_000_000 { 6usize } else { 12usize };
        let mut w_bf16 = Vec::with_capacity(n_uniq);
        let mut w_fp8 = Vec::with_capacity(n_uniq);
        let mut w_aq8 = Vec::with_capacity(n_uniq);
        let mut w_q4 = Vec::with_capacity(n_uniq);
        for k in 0..n_uniq {
            let w = Array::full::<f32>(&[n, d], Array::from_f32(0.001 * (k + 1) as f32))?
                .as_dtype(Dtype::Bfloat16)?;
            w.eval()?;
            w_fp8.push(LinearWeight::quantize_mxfp8(&w)?);
            let (qw8, qs8, qb8) = mlx_rs::ops::quantize(&w, Some(64), Some(8), Some("affine"))?;
            mlx_rs::transforms::eval([&qw8, &qs8, &qb8])?;
            w_aq8.push((qw8, qs8, qb8));
            w_q4.push(LinearWeight::quantize_affine_q4(&w)?);
            w_bf16.push(LinearWeight::from_bf16(w));
        }
        let mb_bf16 = (n as f64) * (d as f64) * 2.0 * (reps as f64) / 1e6;
        for t in [1i32, 4i32, 8i32, 16i32] {
            let x = Array::ones::<f32>(&[t, d])?.as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let _ = w_bf16[0].matmul(&x)?.eval()?;
            let _ = w_fp8[0].matmul(&x)?.eval()?;
            let _ = mlx_rs::ops::quantized_matmul(
                &x, &w_aq8[0].0, &w_aq8[0].1, &w_aq8[0].2,
                Some(true), Some(64), Some(8), Some("affine"),
            )?.eval()?;
            let _ = w_q4[0].matmul(&x)?.eval()?;

            let run_set = |ws: &[LinearWeight]| -> Result<f64, Exception> {
                let t0 = Instant::now();
                let mut ys = Vec::with_capacity(reps);
                for r in 0..reps {
                    ys.push(ws[r % n_uniq].matmul(&x)?);
                }
                mlx_rs::transforms::eval(ys.iter())?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            let run_aq8 = || -> Result<f64, Exception> {
                let t0 = Instant::now();
                let mut ys = Vec::with_capacity(reps);
                for r in 0..reps {
                    let (qw, qs, qb) = &w_aq8[r % n_uniq];
                    ys.push(mlx_rs::ops::quantized_matmul(
                        &x, qw, qs, qb, Some(true), Some(64), Some(8), Some("affine"),
                    )?);
                }
                mlx_rs::transforms::eval(ys.iter())?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };

            let ms_bf16 = run_set(&w_bf16)?;
            let ms_fp8 = run_set(&w_fp8)?;
            let ms_aq8 = run_aq8()?;
            let ms_q4 = run_set(&w_q4)?;
            println!(
                "{name} T={t:2}: BF16={ms_bf16:5.2}ms ({:4.0} GB/s) | MXFP8={ms_fp8:5.2}ms ({:.2}x) | AQ8={ms_aq8:5.2}ms ({:.2}x) | Q4={ms_q4:5.2}ms ({:.2}x)",
                mb_bf16 / ms_bf16,
                ms_bf16 / ms_fp8,
                ms_bf16 / ms_aq8,
                ms_bf16 / ms_q4
            );
        }
    }

    Ok(())
}
