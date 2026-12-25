//! Safe single-layer + Vision-tower real-weight microbenchmark for GLM-5.4 (`~2.5 GB` RAM,
//! completely safe alongside live `dsv41-serve`!).
//!
//! Measures real M5 Ultra FP8 E4M3 cold-DRAM MoE, WHT Indexer, Cycle-0 vs Cycle-1 Dual-Bank SWA MLA,
//! Loop Damp Gate, and optional 24-layer BF16 Vision Tower latency!

use std::path::Path;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use glm54_mlx::cache::{LayerCache, SwaLayerCache};
use glm54_mlx::glm_loop_ops::BF16_FINFO_EPS;
use glm54_mlx::moe::MlpLayer;
use glm54_mlx::vision::{text_mrope_positions, Glm54VisionModel};
use glm54_mlx::weights::load_single_layer;

fn main() -> Result<(), Exception> {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/Shared/models/GLM-5.4-FP8-TP4".to_string());
    let layer_idx: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(26); // Layer 26 is first Loop Region full-indexer MoE layer!

    let (cfg, layer, mrope, fp8, idx_kernel, loop_ops) =
        load_single_layer(Path::new(&model_dir), 0, 4, layer_idx)?;
    println!(
        "=== GLM-5.4 Real-Weight Microbenchmark (Layer {layer_idx}, eff_layers={}, full_idx={}) ===",
        cfg.effective_num_hidden_layers(),
        layer.self_attn.indexer.is_some()
    );

    // 1. Cold-DRAM MoE sweep across ALL 256 experts (2.4 GB > SLC)
    if let MlpLayer::Moe(ref moe) = layer.mlp {
        for &m in &[1i32, 4] {
            let x = (mlx_rs::random::normal::<f32>(&[m, cfg.text.hidden_size], None, None, None)?
                .multiply(Array::from_f32(0.05))?)
            .as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let steps = if m == 1 { 32 } else { 8 };
            let mut ind_sets = Vec::new();
            let mut sc_sets = Vec::new();
            for s in 0..steps {
                let mut v = Vec::new();
                for t in 0..m {
                    for k in 0..8 {
                        v.push((s as i32 * m * 8 + t * 8 + k) % 256);
                    }
                }
                let a = Array::from_slice(&v, &[m, 8]);
                let sc = Array::from_slice(&vec![0.3125f32; (m * 8) as usize], &[m, 8]);
                mlx_rs::transforms::eval([&a, &sc])?;
                ind_sets.push(a);
                sc_sets.push(sc);
            }
            let w0 = fp8.moe_decode_fused(
                &x,
                &ind_sets[0],
                &sc_sets[0],
                &moe.switch_gate,
                &moe.switch_up,
                &moe.switch_down,
                &moe.shared_gate,
                &moe.shared_up,
                &moe.shared_down,
            )?;
            w0.eval()?;

            let t0 = Instant::now();
            let mut cur = x.clone();
            for s in 0..steps {
                let y = fp8.moe_decode_fused(
                    &cur,
                    &ind_sets[s],
                    &sc_sets[s],
                    &moe.switch_gate,
                    &moe.switch_up,
                    &moe.switch_down,
                    &moe.shared_gate,
                    &moe.shared_up,
                    &moe.shared_down,
                )?;
                cur = y.multiply(Array::from_f32(1e-4).as_dtype(Dtype::Bfloat16)?)?;
            }
            cur.eval()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (steps as f64);
            let bytes = 75.50e6 * (m as f64) + 9.44e6;
            println!(
                "  [COLD DRAM MoE] M={m} ({:.1} MB/step): {ms:.3} ms/L | {:.1} GB/s | 103 MoE slots={:.1} ms",
                bytes / 1e6,
                bytes / (ms * 1e6),
                ms * 103.0
            );
        }
    }

    // 2. Cycle-0 (Full + WHT Indexer) vs Cycle-1 (Dual-Bank SWA=128) MLA latency!
    println!("\n=== Cycle-0 Full WHT-MLA vs Cycle-1 Dual-Bank SWA-128 MLA ===");
    for &(ctx, m) in &[(512i32, 1i32), (4096, 1), (16384, 1), (4096, 4)] {
        let mut full_c = LayerCache::new(layer.self_attn.indexer.is_some());
        let mut swa_c = SwaLayerCache::new(cfg.text.loop_swa_window);
        let seed_kv = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.text.kv_lora_rank], Dtype::Bfloat16)?;
        let seed_pe = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.text.qk_rope_head_dim], Dtype::Bfloat16)?;
        let _ = full_c.update_mla(&seed_kv, &seed_pe)?;
        if full_c.has_indexer {
            let seed_ik = mlx_rs::ops::zeros_dtype(&[1, 1, ctx, cfg.text.index_head_dim], Dtype::Bfloat16)?;
            let _ = full_c.update_indexer(&seed_ik)?;
        }
        let seed_swa_len = ctx.min(cfg.text.loop_swa_window + 16);
        let swa_kv_s = mlx_rs::ops::zeros_dtype(&[1, 1, seed_swa_len, cfg.text.kv_lora_rank], Dtype::Bfloat16)?;
        let swa_pe_s = mlx_rs::ops::zeros_dtype(&[1, 1, seed_swa_len, cfg.text.qk_rope_head_dim], Dtype::Bfloat16)?;
        swa_c.start_pos = ctx - seed_swa_len;
        swa_c.offset = ctx - seed_swa_len;
        let _ = swa_c.update_swa(&swa_kv_s, &swa_pe_s)?;

        let x = (mlx_rs::random::normal::<f32>(&[1, m, cfg.text.hidden_size], None, None, None)?
            .multiply(Array::from_f32(0.05))?)
        .as_dtype(Dtype::Bfloat16)?;
        let pos = text_mrope_positions(ctx, m);
        mlx_rs::transforms::eval([&x, &pos])?;

        // Warmup + measure Cycle 0
        for _ in 0..3 {
            full_c.truncate(ctx);
            let (y, _, _) = layer.self_attn.forward_full(&x, &pos, &mrope, &mut full_c, None, None, &fp8, &idx_kernel, &loop_ops, None)?;
            y.eval()?;
        }
        let t0 = Instant::now();
        let mut last_kv = None;
        let mut last_tk = None;
        let mut cur = x.clone();
        for _ in 0..20 {
            full_c.truncate(ctx);
            let (y, tk, kv) = layer.self_attn.forward_full(&cur, &pos, &mrope, &mut full_c, None, None, &fp8, &idx_kernel, &loop_ops, None)?;
            cur = y.multiply(Array::from_f32(0.1).as_dtype(Dtype::Bfloat16)?)?;
            last_kv = Some(kv);
            last_tk = tk;
        }
        cur.eval()?;
        let ms_c0 = t0.elapsed().as_secs_f64() * 1e3 / 20.0;

        // Warmup + measure Cycle 1 Dual-Bank SWA (reusing Cycle 0's gathered Bank A!)
        let handoff = last_kv.unwrap();
        for _ in 0..3 {
            swa_c.truncate(ctx);
            let y = layer.self_attn.forward_dual_bank(&x, &pos, &mrope, &mut swa_c, &handoff, last_tk.as_ref(), &fp8, &loop_ops, None)?;
            y.eval()?;
        }
        let t1 = Instant::now();
        let mut cur1 = x.clone();
        for _ in 0..20 {
            swa_c.truncate(ctx);
            let y = layer.self_attn.forward_dual_bank(&cur1, &pos, &mrope, &mut swa_c, &handoff, last_tk.as_ref(), &fp8, &loop_ops, None)?;
            cur1 = y.multiply(Array::from_f32(0.1).as_dtype(Dtype::Bfloat16)?)?;
        }
        cur1.eval()?;
        let ms_c1 = t1.elapsed().as_secs_f64() * 1e3 / 20.0;

        println!(
            "  ctx={ctx:5}, M={m}: Cycle0_FullWHT={ms_c0:.3} ms | Cycle1_DualSWA={ms_c1:.3} ms | Est 106-slot MLA={:.1} ms",
            ms_c0 * 78.0 + ms_c1 * 28.0
        );
    }

    // 3. Fused WHT-128 & Loop Damp Gate microbench
    {
        let q_idx = mlx_rs::random::normal::<f32>(&[1, 32, 1, 128], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let pos1 = text_mrope_positions(4096, 1);
        let ci = mlx_rs::random::normal::<f32>(&[1, 1, cfg.text.hidden_size], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let gw = mlx_rs::random::normal::<f32>(&[1, cfg.text.hidden_size], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let gb = Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&q_idx, &pos1, &ci, &gw, &gb])?;

        for _ in 0..5 {
            let y = loop_ops.mrope_wht(&q_idx, &pos1, &mrope.inv_freq, &mrope.axis_map, 64)?;
            let b = loop_ops.loop_damp_beta(&ci, &gw, &gb, BF16_FINFO_EPS)?;
            let o = loop_ops.loop_damp_blend(&ci, &ci, &b)?;
            mlx_rs::transforms::eval([&y, &o])?;
        }
        let t0 = Instant::now();
        let mut outs = Vec::new();
        for _ in 0..100 {
            outs.push(loop_ops.mrope_wht(&q_idx, &pos1, &mrope.inv_freq, &mrope.axis_map, 64)?);
        }
        mlx_rs::transforms::eval(outs.iter().collect::<Vec<_>>())?;
        let us_wht = t0.elapsed().as_secs_f64() * 1e6 / 100.0;

        let t1 = Instant::now();
        let mut gouts = Vec::new();
        for _ in 0..100 {
            let b = loop_ops.loop_damp_beta(&ci, &gw, &gb, BF16_FINFO_EPS)?;
            gouts.push(loop_ops.loop_damp_blend(&ci, &ci, &b)?);
        }
        mlx_rs::transforms::eval(gouts.iter().collect::<Vec<_>>())?;
        let us_damp = t1.elapsed().as_secs_f64() * 1e6 / 100.0;
        println!("=== GLM-5.4 Fused SIMD Ops (M=1) ===");
        println!("  fused mrope_wht_128 [32x128]: {us_wht:.1} us");
        println!("  fused loop_damp beta+blend  : {us_damp:.1} us");

        // Sub-op breakdown of MLA (M=1)
        let x2d = ci.reshape(&[1, cfg.text.hidden_size])?;
        let qr = mlx_rs::random::normal::<f32>(&[1, 1, cfg.text.q_lora_rank], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qn = mlx_rs::random::normal::<f32>(&[1, 16, 1, 192], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qp = mlx_rs::random::normal::<f32>(&[1, 16, 1, 64], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qabs = mlx_rs::random::normal::<f32>(&[1, 16, 1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let kv2176 = mlx_rs::random::normal::<f32>(&[1, 1, 2176, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let pe2176 = mlx_rs::random::normal::<f32>(&[1, 16, 1, 2176], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let flat = mlx_rs::random::normal::<f32>(&[1, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&x2d, &qr, &qn, &qp, &qabs, &kv2176, &pe2176, &flat])?;

        let bench = |name: &str, f: &dyn Fn() -> Result<Array, Exception>| -> Result<(), Exception> {
            for _ in 0..3 { let y = f()?; y.eval()?; }
            let t0 = Instant::now();
            let mut v = Vec::new();
            for _ in 0..40 { v.push(f()?); }
            mlx_rs::transforms::eval(v.iter().collect::<Vec<_>>())?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / 40.0;
            println!("  {name:28}: {us:6.1} us (106 slots={:.2} ms)", us * 106.0 / 1000.0);
            Ok(())
        };
        println!("\n=== MLA Sub-Op Breakdown (M=1, real Layer {layer_idx}) ===");
        bench("qkv_a_proj (FP8 QMV)", &|| fp8.linear(&x2d, &layer.self_attn.qkv_a_proj))?;
        bench("q_b_proj (FP8 QMV)", &|| fp8.linear(&qr, &layer.self_attn.q_b_proj))?;
        bench("mrope_interleave q_pe", &|| loop_ops.mrope_interleave(&qp, &pos1, &mrope.inv_freq, &mrope.axis_map, 64))?;
        bench("embed_q_t matmul", &|| mlx_rs::ops::matmul(&qn, &layer.self_attn.embed_q_t))?;
        bench("fast_sdpa (2048+128=2176)", &|| glm54_mlx::attn::fast_sdpa(&qabs, &kv2176, &kv2176, 0.0625, Some(&pe2176), false))?;
        bench("unembed_out_t matmul", &|| mlx_rs::ops::matmul(&qabs, &layer.self_attn.unembed_out_t))?;
        bench("o_proj (FP8 QMV)", &|| fp8.linear(&flat, &layer.self_attn.o_proj))?;
        if let Some(ref idx) = layer.self_attn.indexer {
            let k16k = mlx_rs::random::normal::<f32>(&[16384, 128], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let w32 = mlx_rs::random::normal::<f32>(&[1, 32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let q32 = q_idx.reshape(&[1, 32, 128])?;
            mlx_rs::transforms::eval([&k16k, &w32, &q32])?;
            bench("idx wq_b (FP8 QMV)", &|| fp8.linear(&qr, &idx.wq_b))?;
            bench("idx NAX score (ctx=16384)", &|| Ok(idx_kernel.scores(&q32, &w32, &k16k, 16383)?.unwrap()))?;
        }
    }

    // 4. Optional real 24-layer BF16 Vision Tower latency check (if visual.safetensors exists)
    let vis_path = Path::new(&model_dir).join("visual.safetensors");
    if let (Some(ref vcfg), true) = (&cfg.vision, vis_path.exists()) {
        println!("\n=== Real 24L BF16 Vision Tower Benchmark (448x448 -> 1024 patches -> 256 tokens) ===");
        let t_vl = Instant::now();
        let vis = Glm54VisionModel::load_from_safetensors(vcfg, &vis_path, "model.visual.")?;
        println!("  Loaded 24L Vision Tower in {:.2}s", t_vl.elapsed().as_secs_f64());
        let pv = mlx_rs::random::normal::<f32>(&[1024, 3 * 2 * 14 * 14], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        pv.eval()?;
        let grid = [[1i32, 32, 32]];
        let w = vis.forward(&pv, &grid)?;
        w.eval()?;
        let t0 = Instant::now();
        for _ in 0..5 {
            let y = vis.forward(&pv, &grid)?;
            y.eval()?;
        }
        let ms_v = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
        println!("  448x448 Vision Encode (256 merged tokens): {ms_v:.2} ms");
    }

    Ok(())
}
