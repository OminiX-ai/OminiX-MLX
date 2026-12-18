use std::path::Path;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use glm53_mlx::cache::LayerCache;
use glm53_mlx::moe::MlpLayer;
use glm53_mlx::weights::load_single_layer;

fn main() -> Result<(), Exception> {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/Shared/models/GLM-5.3-FP8-TP4".to_string());
    let layer_idx: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(11);

    let (cfg, layer, fp8, idx_kernel) = load_single_layer(Path::new(&model_dir), 0, 4, layer_idx)?;
    println!("=== COLD-DRAM (2.4 GB sweep across ALL 256 experts > SLC!) Layer {layer_idx} ===");

    if let MlpLayer::Moe(ref moe) = layer.mlp {
        for &m in &[1i32, 4] {
            let x = (mlx_rs::random::normal::<f32>(&[m, cfg.hidden_size], None, None, None)?
                .multiply(Array::from_f32(0.05))?)
            .as_dtype(Dtype::Bfloat16)?;
            x.eval()?;

            // 32 steps rotating through ALL 256 experts (32 * 8 = 256 -> 2.416 GB total DRAM!)
            let steps = if m == 1 { 32 } else { 8 };
            let mut ind_sets = Vec::new();
            let mut sc_sets = Vec::new();
            for s in 0..steps {
                let mut v = Vec::new();
                for t in 0..m {
                    for k in 0..8 {
                        v.push(((s as i32 * m * 8 + t * 8 + k) % 256) as i32);
                    }
                }
                let a = Array::from_slice(&v, &[m, 8]);
                let sc = Array::from_slice(&vec![0.3125f32; (m * 8) as usize], &[m, 8]);
                a.eval()?;
                sc.eval()?;
                ind_sets.push(a);
                sc_sets.push(sc);
            }

            // Warmup
            let w0 = fp8.moe_decode_fused(&x, &ind_sets[0], &sc_sets[0], &moe.switch_gate, &moe.switch_up, &moe.switch_down, &moe.shared_gate, &moe.shared_up, &moe.shared_down)?;
            w0.eval()?;

            // Measure COLD-DRAM sweep (serially dependent via tiny residual scale)
            let t0 = Instant::now();
            let mut cur = x.clone();
            for s in 0..steps {
                let y = fp8.moe_decode_fused(&cur, &ind_sets[s], &sc_sets[s], &moe.switch_gate, &moe.switch_up, &moe.switch_down, &moe.shared_gate, &moe.shared_up, &moe.shared_down)?;
                cur = y.multiply(Array::from_f32(1e-4).as_dtype(Dtype::Bfloat16)?)?;
            }
            cur.eval()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (steps as f64);
            let bytes = 75.50e6 * (m as f64) + 9.44e6;
            println!(
                "  [COLD DRAM] M={m} ({:.1} MB/step, 100% distinct experts): {ms:.3} ms/layer | {:.1} GB/s | 76L={:.1} ms",
                bytes / 1e6,
                bytes / (ms * 1e6),
                ms * 76.0
            );

            // Also measure M=4 with realistic 35% expert overlap across 4 adjacent MTP tokens (21 unique routed experts + 1 shared = 207 MB)
            if m == 4 {
                let mut ov_sets = Vec::new();
                for s in 0..12 {
                    let base = (s * 21) % 256;
                    let mut v = Vec::new();
                    for t in 0..4 {
                        for k in 0..8 {
                            // 4 tokens share ~11 experts -> 21 unique routed experts
                            let off = if k < 3 { k } else { 3 + t * 5 + (k - 3) };
                            v.push((base + off) % 256);
                        }
                    }
                    let a = Array::from_slice(&v, &[4, 8]);
                    a.eval()?;
                    ov_sets.push(a);
                }
                let t1 = Instant::now();
                let mut cur2 = x.clone();
                for s in 0..12 {
                    let y = fp8.moe_decode_fused(&cur2, &ov_sets[s], &sc_sets[0], &moe.switch_gate, &moe.switch_up, &moe.switch_down, &moe.shared_gate, &moe.shared_up, &moe.shared_down)?;
                    cur2 = y.multiply(Array::from_f32(1e-4).as_dtype(Dtype::Bfloat16)?)?;
                }
                cur2.eval()?;
                let ms_ov = t1.elapsed().as_secs_f64() * 1e3 / 12.0;
                let bytes_ov = 21.0 * 9.437e6 + 9.437e6; // 207.6 MB
                println!(
                    "  [COLD DRAM REALISTIC 35% OVERLAP] M=4 (21 uniq + 1 shared = {:.1} MB): {ms_ov:.3} ms/layer | {:.1} GB/s | 76L={:.1} ms",
                    bytes_ov / 1e6,
                    bytes_ov / (ms_ov * 1e6),
                    ms_ov * 76.0
                );
            }
        }
    }

    // Measure MLA alone across ctx=512 and ctx=4096 (using valid normalized x)
    println!("\n=== MLA + Route + FullLayer (normalized, no NaN!) ===");
    for &(ctx, m) in &[(512i32, 1i32), (4096, 1), (16384, 1), (512, 4), (16384, 4)] {
        let mut cache = LayerCache::new(layer.self_attn.indexer.is_some());
        let seed_kv = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.kv_lora_rank], Dtype::Bfloat16)?;
        let seed_pe = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.qk_rope_head_dim], Dtype::Bfloat16)?;
        let _ = cache.update_mla(&seed_kv, &seed_pe)?;
        if cache.has_indexer {
            let seed_ik = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.index_head_dim], Dtype::Bfloat16)?;
            let _ = cache.update_indexer(&seed_ik)?;
        }
        let x = (mlx_rs::random::normal::<f32>(&[1, m, cfg.hidden_size], None, None, None)?
            .multiply(Array::from_f32(0.05))?)
        .as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        for _ in 0..3 {
            cache.truncate(ctx);
            let (y, _) = layer.forward(&x, &mut cache, None, None, &fp8, &idx_kernel, None)?;
            y.eval()?;
        }
        let t0 = Instant::now();
        let mut cur = x.clone();
        for _ in 0..20 {
            cache.truncate(ctx);
            let (y, _) = layer.self_attn.forward(&cur, &mut cache, None, None, &fp8, &idx_kernel, None)?;
            cur = y.multiply(Array::from_f32(0.1).as_dtype(Dtype::Bfloat16)?)?;
        }
        cur.eval()?;
        let ms_mla = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        println!("  ctx={ctx:4}, M={m}: MLA={ms_mla:.3} ms (78L={:.1} ms)", ms_mla * 78.0);
    }


    // Sub-op breakdown of MLA (M=1, ctx=512) and Prefill NAX BK=64 (M=512)
    println!("\n=== Sub-Op Breakdown (M=1, ctx=512) & Prefill NAX BK=64 (M=512) ===");
    {
        let x1 = mlx_rs::random::normal::<f32>(&[1, 1, cfg.hidden_size], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let x2d = x1.reshape(&[1, cfg.hidden_size])?;
        let qr = mlx_rs::random::normal::<f32>(&[1, 1, cfg.q_lora_rank], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qn = mlx_rs::random::normal::<f32>(&[1, 16, 1, 192], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qabs = mlx_rs::random::normal::<f32>(&[1, 16, 1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qp = mlx_rs::random::normal::<f32>(&[1, 16, 1, 64], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let kv512 = mlx_rs::random::normal::<f32>(&[1, 1, 512, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let kpe512 = mlx_rs::random::normal::<f32>(&[1, 1, 512, 64], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let pe512 = mlx_rs::random::normal::<f32>(&[1, 16, 1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let flat = mlx_rs::random::normal::<f32>(&[1, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&x1, &x2d, &qr, &qn, &qabs, &qp, &kv512, &kpe512, &pe512, &flat])?;

        let bench = |name: &str, f: &dyn Fn() -> Result<Array, Exception>| -> Result<(), Exception> {
            for _ in 0..3 { let y = f()?; y.eval()?; }
            let t0 = Instant::now();
            let mut v = Vec::new();
            for _ in 0..40 { v.push(f()?); }
            let refs: Vec<&Array> = v.iter().collect();
            mlx_rs::transforms::eval(refs)?;
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
            println!("  {name:24}: {ms:.4} ms (78L={:.2} ms)", ms * 78.0);
            Ok(())
        };

        bench("qkv_a_proj (16.5MB)", &|| fp8.linear(&x2d, &layer.self_attn.qkv_a_proj))?;
        bench("q_b_proj (8.4MB)", &|| fp8.linear(&qr, &layer.self_attn.q_b_proj))?;
        bench("embed_q_t matmul", &|| mlx_rs::ops::matmul(&qn, &layer.self_attn.embed_q_t))?;
        bench("pe_scores matmul", &|| mlx_rs::ops::matmul(&qp, &kpe512.swap_axes(-1, -2)?))?;
        bench("fast_sdpa (D=512,S=512)", &|| glm53_mlx::attn::fast_sdpa(&qabs, &kv512, &kv512, 0.0625, Some(&pe512), false))?;
        bench("unembed_out_t matmul", &|| mlx_rs::ops::matmul(&qabs, &layer.self_attn.unembed_out_t))?;
        bench("o_proj (25.2MB)", &|| fp8.linear(&flat, &layer.self_attn.o_proj))?;

        // Prefill M=512 BK=64 NAX!
        let x512 = mlx_rs::random::normal::<f32>(&[512, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        x512.eval()?;
        for _ in 0..3 { let y = fp8.linear(&x512, &layer.self_attn.o_proj)?; y.eval()?; }
        let t0 = Instant::now();
        for _ in 0..10 { let y = fp8.linear(&x512, &layer.self_attn.o_proj)?; y.eval()?; }
        let ms_o512 = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        let tf_o512 = (2.0 * 512.0 * 6144.0 * 4096.0) / (ms_o512 * 1e9);
        println!("  [BK=64 NAX] o_proj M=512: {ms_o512:.3} ms ({tf_o512:.2} TF/s)");

        if let MlpLayer::Moe(ref moe) = layer.mlp {
            let xm512 = mlx_rs::random::normal::<f32>(&[512, cfg.hidden_size], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            xm512.eval()?;
            for _ in 0..2 { let y = moe.forward(&xm512, &fp8, None)?; y.eval()?; }
            let t1 = Instant::now();
            for _ in 0..5 { let y = moe.forward(&xm512, &fp8, None)?; y.eval()?; }
            let ms_m512 = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
            let tf_m512 = (512.0 * 9.0 * 3.0 * 2.0 * 512.0 * 6144.0) / (ms_m512 * 1e9);
            println!("  [BK=64 NAX] MoE M=512   : {ms_m512:.2} ms/layer ({tf_m512:.1} TF/s) | 76L={:.2}s ({:.0} tok/s)", ms_m512*76.0/1000.0, 512.0/(ms_m512*76.0/1000.0));
        }
    }

    Ok(())
}
