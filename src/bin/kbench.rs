//! Micro-benchmark for Mistral 5 custom Metal 4 kernels (GDP, WideResidual, ClampedReLU2, DSA Indexer, MXFP4 MoE).

use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use mistral5_mlx::fastk::Launch;
use mistral5_mlx::mxfp4::{gather_qmm_mxfp4, Mistral5Kernels};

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
    for t in [1i32, 4i32] {
        let x = Array::ones::<f32>(&[t, 1, 1, 1536])?.as_dtype(Dtype::Bfloat16)?;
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
        println!(
            "{:42}: {us:8.1} us (36 layers = {:.2} ms)",
            format!("mxfp4_moe T={t} (w1+act+w2)"),
            us * 36.0 / 1000.0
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
        let wt = w.t();
        w.eval()?;
        for t in [1i32, 4i32] {
            let x = Array::ones::<f32>(&[t, 5632])?.as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let _ = kernels.apply_lm_head_fp32(&x, &w)?.eval()?;
            let t0 = Instant::now();
            for _ in 0..20 {
                let y = kernels.apply_lm_head_fp32(&x, &w)?;
                y.eval()?;
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            println!("{:42}: {us:8.1} us (BW={:.0} GB/s)", format!("lm_head_fp32_custom T={t}"), 738.2e3 / us);

            let _ = mlx_rs::ops::matmul(&x, &wt)?.eval()?;
            let t0 = Instant::now();
            for _ in 0..20 {
                let y = mlx_rs::ops::matmul(&x, &wt)?;
                y.eval()?;
            }
            let us2 = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            println!("{:42}: {us2:8.1} us (BW={:.0} GB/s)", format!("lm_head_mlx_bf16_matmul T={t}"), 738.2e3 / us2);
        }
    }

    // 6. Pipelined multi-layer DRAM-resident BF16 linear: custom bf16_gemv_bf16 vs MLX Steel matmul!
    for (name, n, d, reps) in [
        ("gdp_wqkv_gate_db [7720x5632] x40", 7720i32, 5632i32, 40usize),
        ("moe_shared_w1    [1792x5632] x36", 1792i32, 5632i32, 36usize),
        ("moe_up_proj      [5632x1536] x36", 5632i32, 1536i32, 36usize),
        ("gdp_wo           [5632x640]  x40", 5632i32, 640i32, 40usize),
    ] {
        // Allocate 8 distinct weights (>256 MB total so every op streams from DRAM, not SLC!)
        let mut ws = Vec::new();
        let mut wts = Vec::new();
        for k in 0..8 {
            let w = Array::full::<f32>(&[n, d], Array::from_f32(0.001 * (k + 1) as f32))?.as_dtype(Dtype::Bfloat16)?;
            w.eval()?;
            wts.push(w.t());
            ws.push(w);
        }
        let mb = (n as f64) * (d as f64) * 2.0 * (reps as f64) / 1e6;
        for t in [1i32, 4i32, 6i32] {
            let x = Array::ones::<f32>(&[t, d])?.as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let _ = mlx_rs::ops::matmul(&x, &wts[0])?.eval()?;

            let t0 = Instant::now();
            let mut ys = Vec::with_capacity(reps);
            for r in 0..reps {
                ys.push(mlx_rs::ops::matmul(&x, &wts[r % 8])?);
            }
            for y in &ys {
                y.eval()?;
            }
            let ms_mlx = t0.elapsed().as_secs_f64() * 1e3;

            println!("{name} T={t}: MLX={ms_mlx:5.2}ms ({:4.0} GB/s)", mb / ms_mlx);
        }
    }

    Ok(())
}
