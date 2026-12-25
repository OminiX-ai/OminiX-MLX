//! Comprehensive numerical parity test suite for GLM-5.4 (`GlmLoopForConditionalGeneration`):
//!   1. FP8 E4M3 [128,128] QMV & NAX GEMM parity
//!   2. FP8 MoE Fused Decode (M=1,4) & Grouped NAX Prefill (M=32) parity
//!   3. Full Synthetic GlmLoopForConditionalGeneration parity against Python ground truth:
//!      - 26->2 prelude + 28->2 loop x 2 cycles (with loop_region_gate_1_{0,1}) + 24->2 coda = 8 eff layers
//!      - Interleaved MRoPE + 128-dim WHT Lightning Indexer (> index_topk!)
//!      - Dual-Bank Cycle-1 Attention (Bank A Cycle-0 top-k + Bank B Cycle-1 SWA window, overlapping softmax!)
//!      - Prefill (L > swa_window && L > index_topk) + 8-step Decode (absorb dual-bank!)
//!      - Layer 78 MTP speculative decoding exact greedy parity (spec_k=0 == spec_k=3!)
//!      - 2-layer Vision Tower + 3-axis Multimodal MRoPE splice parity!

use std::path::Path;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use glm54_mlx::fp8::{Fp8Kernels, Fp8Linear, Fp8SwitchLinear};
use glm54_mlx::model::EncodedImageBatch;
use glm54_mlx::weights::load_unsharded;

fn max_abs_diff(a: &Array, b: &Array) -> Result<f32, Exception> {
    let diff = a
        .as_dtype(Dtype::Float32)?
        .subtract(&b.as_dtype(Dtype::Float32)?)?
        .abs()?
        .max(None)?;
    diff.eval()?;
    Ok(diff.item::<f32>())
}

fn cosine_sim(a: &Array, b: &Array) -> Result<f32, Exception> {
    let a32 = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    let b32 = b.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    let dot = a32.multiply(&b32)?.sum(None)?;
    let na = a32.multiply(&a32)?.sum(None)?.sqrt()?;
    let nb = b32.multiply(&b32)?.sum(None)?.sqrt()?;
    let cos = dot.divide(&na.multiply(&nb)?)?;
    cos.eval()?;
    Ok(cos.item::<f32>())
}

fn test_fp8_linear_kernels(fp8: &Fp8Kernels) -> Result<(), Exception> {
    println!("=== Test 1: FP8 E4M3 [128,128] QMV & NAX GEMM parity ===");
    for &(n, k) in &[(576i32, 640i32), (512, 1024)] {
        let raw_u8 = mlx_rs::random::randint::<_, u8>(0, 126, &[n, k], None)?;
        let sign = mlx_rs::random::randint::<_, u8>(0, 2, &[n, k], None)?;
        let w_u8 = raw_u8.add(sign.multiply(Array::from_int(128).as_dtype(Dtype::Uint8)?)?)?;
        let n_blk = (n + 127) / 128;
        let k_blk = k / 128;
        let scale_inv = mlx_rs::random::uniform::<_, f32>(0.05, 0.5, &[n_blk, k_blk], None)?;
        let lin = Fp8Linear {
            weight: w_u8,
            scale_inv,
        };
        let w_f32 = fp8.dequant_to_bf16(&lin)?.as_dtype(Dtype::Float32)?;

        for &m in &[1i32, 4, 8, 16, 37] {
            let x = mlx_rs::random::normal::<f32>(&[m, k], None, None, None)?
                .as_dtype(Dtype::Bfloat16)?;
            let got = fp8.linear(&x, &lin)?;
            let ref_y = mlx_rs::ops::matmul(&x.as_dtype(Dtype::Float32)?, &w_f32.t())?
                .as_dtype(Dtype::Bfloat16)?;
            let mad = max_abs_diff(&got, &ref_y)?;
            let cos = cosine_sim(&got, &ref_y)?;
            let path = if m <= 8 { "QMV" } else { "NAX" };
            println!("  [{path}] N={n:4} K={k:4} M={m:3}: cos={cos:.6}, max_abs={mad:.5}");
            assert!(cos > 0.9999, "cosine too low ({cos}) for N={n} K={k} M={m}");
        }
    }
    Ok(())
}

fn test_fp8_moe_kernels(fp8: &Fp8Kernels) -> Result<(), Exception> {
    println!("=== Test 2: FP8 MoE Fused Decode (M=1,4) & Grouped NAX Prefill (M=32) ===");
    let (e, hidden, inter, ek) = (16i32, 512i32, 256i32, 8i32);
    let make_sw = |out_d: i32, in_d: i32| -> Result<Fp8SwitchLinear, Exception> {
        let w = mlx_rs::random::randint::<_, u8>(0, 110, &[e, out_d, in_d], None)?;
        let s = mlx_rs::random::uniform::<_, f32>(0.02, 0.2, &[e, (out_d + 127) / 128, in_d / 128], None)?;
        Ok(Fp8SwitchLinear { weight: w, scale_inv: s })
    };
    let make_lin = |out_d: i32, in_d: i32| -> Result<Fp8Linear, Exception> {
        let w = mlx_rs::random::randint::<_, u8>(0, 110, &[out_d, in_d], None)?;
        let s = mlx_rs::random::uniform::<_, f32>(0.02, 0.2, &[(out_d + 127) / 128, in_d / 128], None)?;
        Ok(Fp8Linear { weight: w, scale_inv: s })
    };
    let (sw_g, sw_u, sw_d) = (make_sw(inter, hidden)?, make_sw(inter, hidden)?, make_sw(hidden, inter)?);
    let (sh_g, sh_u, sh_d) = (make_lin(inter, hidden)?, make_lin(inter, hidden)?, make_lin(hidden, inter)?);

    let mut wg_ref = Vec::new();
    let mut wu_ref = Vec::new();
    let mut wd_ref = Vec::new();
    for ei in 0..e {
        let lg = Fp8Linear { weight: sw_g.weight.index((ei, .., ..)), scale_inv: sw_g.scale_inv.index((ei, .., ..)) };
        let lu = Fp8Linear { weight: sw_u.weight.index((ei, .., ..)), scale_inv: sw_u.scale_inv.index((ei, .., ..)) };
        let ld = Fp8Linear { weight: sw_d.weight.index((ei, .., ..)), scale_inv: sw_d.scale_inv.index((ei, .., ..)) };
        wg_ref.push(fp8.dequant_to_bf16(&lg)?.as_dtype(Dtype::Float32)?);
        wu_ref.push(fp8.dequant_to_bf16(&lu)?.as_dtype(Dtype::Float32)?);
        wd_ref.push(fp8.dequant_to_bf16(&ld)?.as_dtype(Dtype::Float32)?);
    }
    let sh_g_f = fp8.dequant_to_bf16(&sh_g)?.as_dtype(Dtype::Float32)?;
    let sh_u_f = fp8.dequant_to_bf16(&sh_u)?.as_dtype(Dtype::Float32)?;
    let sh_d_f = fp8.dequant_to_bf16(&sh_d)?.as_dtype(Dtype::Float32)?;

    for &m in &[1i32, 4, 32] {
        let x = mlx_rs::random::normal::<f32>(&[m, hidden], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let mut ind_vec = Vec::new();
        for tok in 0..m {
            for k in 0..ek {
                ind_vec.push((tok * 3 + k * 2) % e);
            }
        }
        let inds = Array::from_slice(&ind_vec, &[m, ek]);
        let scores = mlx_rs::random::uniform::<_, f32>(0.1, 0.5, &[m, ek], None)?;
        let got = fp8.moe_forward(&x, &inds, &scores, &sw_g, &sw_u, &sw_d, &sh_g, &sh_u, &sh_d)?;

        let mut ref_rows = Vec::new();
        let x32 = x.as_dtype(Dtype::Float32)?;
        scores.eval()?;
        let sc_slice = scores.as_slice::<f32>();
        for tok in 0..m {
            let xt = x32.index((tok..tok + 1, ..));
            let sg = mlx_rs::ops::matmul(&xt, &sh_g_f.t())?;
            let su = mlx_rs::ops::matmul(&xt, &sh_u_f.t())?;
            let sact = sg.multiply(mlx_rs::ops::sigmoid(&sg)?)?.multiply(&su)?;
            let mut acc = mlx_rs::ops::matmul(&sact, &sh_d_f.t())?;
            for slot in 0..ek {
                let ei = ind_vec[(tok * ek + slot) as usize] as usize;
                let w_sc = sc_slice[(tok * ek + slot) as usize];
                let g = mlx_rs::ops::matmul(&xt, &wg_ref[ei].t())?;
                let u = mlx_rs::ops::matmul(&xt, &wu_ref[ei].t())?;
                let act = g.multiply(mlx_rs::ops::sigmoid(&g)?)?.multiply(&u)?;
                let d = mlx_rs::ops::matmul(&act, &wd_ref[ei].t())?;
                acc = acc.add(d.multiply(Array::from_f32(w_sc))?)?;
            }
            ref_rows.push(acc);
        }
        let refs: Vec<&Array> = ref_rows.iter().collect();
        let ref_y = mlx_rs::ops::concatenate_axis(&refs, 0)?.as_dtype(Dtype::Bfloat16)?;
        let mad = max_abs_diff(&got, &ref_y)?;
        let cos = cosine_sim(&got, &ref_y)?;
        println!("  [{}] M={m:2}: cos={cos:.6}, max_abs={mad:.5}", if m <= 8 { "FUSED_DEC" } else { "GROUPED_NAX" });
        assert!(cos > 0.9998, "MoE cosine too low ({cos}) for M={m}");
    }
    Ok(())
}

fn test_full_glm54_parity(dir: &Path) -> Result<(), Exception> {
    println!("=== Test 3: Full Synthetic GLM-5.4 Loop + WHT + Dual-Bank SWA + MTP + Vision Parity ===");
    let model = load_unsharded(dir, "model.safetensors", true, true)?;
    let ref_map = Array::load_safetensors(dir.join("ref_outputs.safetensors"))
        .map_err(|e| Exception::custom(e.to_string()))?;

    // 3A. Text-only Prefill (> index_topk && > loop_swa_window) + 8-step Decode parity
    let prompt_arr = ref_map.get("prompt_ids").expect("prompt_ids");
    let ref_prefill = ref_map.get("prefill_logits").expect("prefill_logits");
    let ref_decode = ref_map.get("decode_logits").expect("decode_logits");
    prompt_arr.eval()?;
    let prompt_ids: Vec<i32> = prompt_arr.as_slice::<i32>().to_vec();
    let p_len = prompt_ids.len() as i32;

    let mut cache = model.new_cache();
    let p_in = Array::from_slice(&prompt_ids, &[1, p_len]);
    let got_prefill = model.forward(&p_in, &mut cache, None)?;
    let cos_p = cosine_sim(&got_prefill, ref_prefill)?;
    let mad_p = max_abs_diff(&got_prefill, ref_prefill)?;
    println!(
        "  [Text Prefill] L={p_len} (topk={}, swa={}): cos={cos_p:.6}, max_abs={mad_p:.5}",
        model.config.text.index_topk, model.config.text.loop_swa_window
    );
    assert!(cos_p > 0.9995, "text prefill cosine too low: {cos_p}");

    // Verify chunked prefill matches monolithic prefill (tests SwaLayerCache cross-chunk window!)
    let mut cache_chunk = model.new_cache();
    let mid = p_len / 2;
    let c1 = model.forward(&Array::from_slice(&prompt_ids[..mid as usize], &[1, mid]), &mut cache_chunk, None)?;
    let c2 = model.forward(&Array::from_slice(&prompt_ids[mid as usize..], &[1, p_len - mid]), &mut cache_chunk, None)?;
    let got_chunked = mlx_rs::ops::concatenate_axis(&[&c1, &c2], 1)?;
    let cos_chk = cosine_sim(&got_chunked, &got_prefill)?;
    let mad_chk = max_abs_diff(&got_chunked, &got_prefill)?;
    println!("  [Chunked vs Monolithic Prefill] cos={cos_chk:.6}, max_abs={mad_chk:.5}");
    assert!(cos_chk > 0.9998, "chunked prefill mismatch: {cos_chk}");

    // 8-step teacher-forced decode (exercises absorb dual-bank SWA + sparse gather!)
    let ref_dec_toks = mlx_rs::ops::indexing::argmax_axis(ref_decode, -1, false)?.as_dtype(Dtype::Int32)?;
    ref_dec_toks.eval()?;
    let ref_seq: Vec<i32> = ref_dec_toks.as_slice::<i32>().to_vec();
    let mut cur_tok = {
        let last = ref_prefill.index((0, p_len - 1, ..));
        let idx = mlx_rs::ops::indexing::argmax_axis(&last, -1, false)?.as_dtype(Dtype::Int32)?;
        idx.eval()?;
        idx.item::<i32>()
    };
    let mut dec_parts = Vec::new();
    for &next_ref in &ref_seq {
        let inp = Array::from_slice(&[cur_tok], &[1, 1]);
        let lg = model.forward(&inp, &mut cache, None)?;
        dec_parts.push(lg);
        cur_tok = next_ref;
    }
    let refs: Vec<&Array> = dec_parts.iter().collect();
    let got_decode = mlx_rs::ops::concatenate_axis(&refs, 1)?;
    let cos_d = cosine_sim(&got_decode, ref_decode)?;
    let mad_d = max_abs_diff(&got_decode, ref_decode)?;
    let got_toks = mlx_rs::ops::indexing::argmax_axis(&got_decode, -1, false)?.as_dtype(Dtype::Int32)?;
    got_toks.eval()?;
    println!("  [Text Decode 8-step] cos={cos_d:.6}, max_abs={mad_d:.5}");
    println!("    got={:?} vs ref={:?}", got_toks.as_slice::<i32>(), ref_seq);
    assert!(cos_d > 0.9990, "text decode parity failed: {cos_d}");

    // 3B. Exact greedy equivalence between spec_k=0 and spec_k=3 (Dual-Bank + SWA O(1) rollback!)
    let st0 = model.generate_greedy(&prompt_ids, None, 18, 0, 16, true, None)?;
    let st3 = model.generate_greedy(&prompt_ids, None, 18, 3, 16, true, None)?;
    println!("  [MTP Greedy Equivalence] spec_k=0: {:?}", st0.tokens);
    println!("  [MTP Greedy Equivalence] spec_k=3: {:?}", st3.tokens);
    assert_eq!(st0.tokens, st3.tokens, "MTP spec_k=3 MUST be 100% greedy-identical to spec_k=0!");

    // 3C. Vision Tower + Multimodal 3-Axis MRoPE Splice Parity!
    if let (Some(ref vis), Some(pv), Some(grid), Some(ref_vis), Some(mm_ids), Some(ref_mm_logits)) = (
        &model.vision,
        ref_map.get("pixel_values"),
        ref_map.get("image_grid_thw"),
        ref_map.get("vision_pooler_output"),
        ref_map.get("mm_prompt_ids"),
        ref_map.get("mm_prefill_logits"),
    ) {
        grid.eval()?;
        let g_slice = grid.as_slice::<i32>();
        let grids: Vec<[i32; 3]> = g_slice.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let got_vis = vis.forward(pv, &grids)?;
        let cos_v = cosine_sim(&got_vis, ref_vis)?;
        let mad_v = max_abs_diff(&got_vis, ref_vis)?;
        println!("  [Vision Tower] cos={cos_v:.6}, max_abs={mad_v:.5}");
        assert!(cos_v > 0.9995, "vision tower parity failed: {cos_v}");

        mm_ids.eval()?;
        let mm_vec: Vec<i32> = mm_ids.as_slice::<i32>().to_vec();
        let batch = EncodedImageBatch {
            embeds: got_vis,
            grid_thw: grids,
        };
        let (emb, pos, delta) = model.build_multimodal_inputs(&mm_vec, &batch)?;
        let mut mm_cache = model.new_cache();
        mm_cache.rope_delta = delta;
        let mm_h = model.forward_hidden_embeds(&emb, &pos, &mut mm_cache, None)?;
        let got_mm_logits = model.lm_head_logits(&mm_h, None)?;
        let cos_mm = cosine_sim(&got_mm_logits, ref_mm_logits)?;
        let mad_mm = max_abs_diff(&got_mm_logits, ref_mm_logits)?;
        println!("  [Multimodal Prefill (3D MRoPE, delta={delta})] cos={cos_mm:.6}, max_abs={mad_mm:.5}");
        assert!(cos_mm > 0.9995, "multimodal prefill parity failed: {cos_mm}");

        // Also check 3 incremental text decode steps AFTER multimodal prefill (verifies rope_delta!)
        if let Some(ref_mm_dec) = ref_map.get("mm_decode_logits") {
            let ref_m_toks = mlx_rs::ops::indexing::argmax_axis(ref_mm_dec, -1, false)?.as_dtype(Dtype::Int32)?;
            ref_m_toks.eval()?;
            let m_seq: Vec<i32> = ref_m_toks.as_slice::<i32>().to_vec();
            let mut tok = {
                let last = ref_mm_logits.index((0, mm_vec.len() as i32 - 1, ..));
                let idx = mlx_rs::ops::indexing::argmax_axis(&last, -1, false)?.as_dtype(Dtype::Int32)?;
                idx.eval()?;
                idx.item::<i32>()
            };
            let mut parts = Vec::new();
            for &nxt in &m_seq {
                let lg = model.forward(&Array::from_slice(&[tok], &[1, 1]), &mut mm_cache, None)?;
                parts.push(lg);
                tok = nxt;
            }
            let refs: Vec<&Array> = parts.iter().collect();
            let got_m_dec = mlx_rs::ops::concatenate_axis(&refs, 1)?;
            let cos_md = cosine_sim(&got_m_dec, ref_mm_dec)?;
            let mad_md = max_abs_diff(&got_m_dec, ref_mm_dec)?;
            println!("  [Multimodal Incremental Decode (rope_delta={delta})] cos={cos_md:.6}, max_abs={mad_md:.5}");
            assert!(cos_md > 0.9990, "multimodal incremental decode parity failed: {cos_md}");
        }
    }

    println!("  PASS: ALL GLM-5.4 Loop / WHT / Dual-Bank SWA / MTP / Vision parity checks passed!");
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let fp8 = Fp8Kernels::new()?;
    test_fp8_linear_kernels(&fp8)?;
    test_fp8_moe_kernels(&fp8)?;
    if let Some(dir) = args.get(1) {
        test_full_glm54_parity(Path::new(dir))?;
    }
    println!("ALL GLM-5.4 PARITY TESTS PASSED!");
    Ok(())
}
