//! # `qwen4-vision`
//!
//! Standalone Apple Silicon MLX implementation of the Qwen4-MoE (`qwen4_moe_vision`)
//! 27-layer Vision Transformer encoder, `Qwen2VLImageProcessorFast`-compatible preprocessing,
//! and 3D interleaved M-RoPE (`mrope_interleaved=true`, `mrope_section=[11, 11, 10]`).
//!
//! Matches the exact `vision_tower.*` safetensors layout of
//! `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (333 unquantized BF16 tensors).

pub mod config;
pub mod error;
pub mod mrope;
pub mod preprocess;
pub mod vision;

pub use config::{MropeConfig, PreprocessorConfig, PreprocessorSize, VisionConfig};
pub use error::{Error, Result};
pub use mrope::{
    apply_partial_mrope, compute_mrope_cos_sin, decode_step_position_ids, get_rope_index,
    infer_mm_token_type_ids, mrope_axis_schedule, recompose_mrope_frequencies, rotate_half,
    RopeIndexOutput,
};
pub use preprocess::{
    preprocess_image_bytes, preprocess_image_rgb, preprocess_video_rgb_frames, smart_resize,
    PreprocessedVision,
};
pub use vision::{
    apply_rotary_pos_emb_vision, compute_vision_cu_seqlens, expected_tensor_keys, PatchEmbed,
    PatchMerger, Qwen4VisionTower, VisionAttention, VisionBlock, VisionLayerNorm, VisionLinear,
    VisionMlp, VisionOutput, VisionRotaryEmbedding, VISION_PREFIX,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Once;

    use mlx_rs::{transforms::eval, Array, Device, Dtype};

    use super::*;

    static INIT_CPU: Once = Once::new();

    /// Pin all unit tests to MLX CPU stream so we NEVER touch or contend with
    /// the live GPU serving process (`dsv41-serve`) on this machine.
    fn use_cpu_for_tests() {
        INIT_CPU.call_once(|| {
            Device::set_default(&Device::cpu());
        });
    }

    fn tiny_vision_config() -> VisionConfig {
        VisionConfig {
            model_type: "qwen4_moe_vision".into(),
            depth: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4, // head_dim = 8 (divisible by 4)
            in_channels: 3,
            patch_size: 4,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 48,
            num_position_embeddings: 16, // 4 x 4 grid
            hidden_act: "gelu_pytorch_tanh".into(),
            deepstack_visual_indexes: vec![],
            layer_norm_eps: 1e-6,
            vision_rope_theta: 10_000.0,
        }
    }

    /// Deterministic small synthetic weights using a simple LCG (zero external RNG deps).
    fn det_array(shape: &[i32], seed: u64, scale: f32, dtype: Dtype) -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let mut s = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            vals.push(u * scale);
        }
        Array::from_slice(&vals, shape).as_dtype(dtype).unwrap()
    }

    fn build_synthetic_weights(
        cfg: &VisionConfig,
        dtype: Dtype,
        pytorch_patch_layout: bool,
    ) -> HashMap<String, Array> {
        let mut w = HashMap::new();
        let mut seed = 100u64;
        let mut next = |shape: &[i32], scale: f32| {
            seed += 17;
            det_array(shape, seed, scale, dtype)
        };
        let ones = |n: i32| Array::from_slice(&vec![1.0f32; n as usize], &[n]).as_dtype(dtype).unwrap();
        let zeros = |n: i32| Array::from_slice(&vec![0.0f32; n as usize], &[n]).as_dtype(dtype).unwrap();

        let patch_shape = if pytorch_patch_layout {
            [
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ]
        } else {
            [
                cfg.hidden_size,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
                cfg.in_channels,
            ]
        };
        w.insert(
            format!("{VISION_PREFIX}.patch_embed.proj.weight"),
            next(&patch_shape, 0.05),
        );
        w.insert(
            format!("{VISION_PREFIX}.patch_embed.proj.bias"),
            next(&[cfg.hidden_size], 0.01),
        );
        w.insert(
            format!("{VISION_PREFIX}.pos_embed.weight"),
            next(&[cfg.num_position_embeddings, cfg.hidden_size], 0.05),
        );

        for i in 0..cfg.depth {
            let p = format!("{VISION_PREFIX}.blocks.{i}");
            w.insert(format!("{p}.norm1.weight"), ones(cfg.hidden_size));
            w.insert(format!("{p}.norm1.bias"), zeros(cfg.hidden_size));
            w.insert(
                format!("{p}.attn.qkv.weight"),
                next(&[3 * cfg.hidden_size, cfg.hidden_size], 0.05),
            );
            w.insert(format!("{p}.attn.qkv.bias"), zeros(3 * cfg.hidden_size));
            w.insert(
                format!("{p}.attn.proj.weight"),
                next(&[cfg.hidden_size, cfg.hidden_size], 0.05),
            );
            w.insert(format!("{p}.attn.proj.bias"), zeros(cfg.hidden_size));
            w.insert(format!("{p}.norm2.weight"), ones(cfg.hidden_size));
            w.insert(format!("{p}.norm2.bias"), zeros(cfg.hidden_size));
            w.insert(
                format!("{p}.mlp.linear_fc1.weight"),
                next(&[cfg.intermediate_size, cfg.hidden_size], 0.05),
            );
            w.insert(
                format!("{p}.mlp.linear_fc1.bias"),
                zeros(cfg.intermediate_size),
            );
            w.insert(
                format!("{p}.mlp.linear_fc2.weight"),
                next(&[cfg.hidden_size, cfg.intermediate_size], 0.05),
            );
            w.insert(format!("{p}.mlp.linear_fc2.bias"), zeros(cfg.hidden_size));
        }

        let merged = cfg.merged_hidden_size();
        w.insert(format!("{VISION_PREFIX}.merger.norm.weight"), ones(cfg.hidden_size));
        w.insert(format!("{VISION_PREFIX}.merger.norm.bias"), zeros(cfg.hidden_size));
        w.insert(
            format!("{VISION_PREFIX}.merger.linear_fc1.weight"),
            next(&[merged, merged], 0.05),
        );
        w.insert(format!("{VISION_PREFIX}.merger.linear_fc1.bias"), zeros(merged));
        w.insert(
            format!("{VISION_PREFIX}.merger.linear_fc2.weight"),
            next(&[cfg.out_hidden_size, merged], 0.05),
        );
        w.insert(
            format!("{VISION_PREFIX}.merger.linear_fc2.bias"),
            zeros(cfg.out_hidden_size),
        );

        w
    }

    fn to_f32_vec(arr: &Array) -> Vec<f32> {
        let len: i32 = arr.shape().iter().product();
        let f = arr.as_dtype(Dtype::Float32).unwrap().reshape(&[len]).unwrap();
        eval([&f]).unwrap();
        f.as_slice::<f32>().to_vec()
    }

    fn to_i32_vec(arr: &Array) -> Vec<i32> {
        let len: i32 = arr.shape().iter().product();
        let a = arr.as_dtype(Dtype::Int32).unwrap().reshape(&[len]).unwrap();
        eval([&a]).unwrap();
        a.as_slice::<i32>().to_vec()
    }

    #[test]
    fn test_default_config_and_exact_333_keys() {
        let cfg = VisionConfig::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.model_type, "qwen4_moe_vision");
        assert_eq!(cfg.depth, 27);
        assert_eq!(cfg.hidden_size, 1152);
        assert_eq!(cfg.intermediate_size, 4304);
        assert_eq!(cfg.num_heads, 16);
        assert_eq!(cfg.head_dim(), 72);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.spatial_merge_size, 2);
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.out_hidden_size, 2048);
        assert_eq!(cfg.num_position_embeddings, 2304);
        assert_eq!(cfg.num_grid_per_side(), 48);
        assert_eq!(cfg.merged_hidden_size(), 4608);
        assert_eq!(cfg.patch_dim(), 1536);
        assert!(cfg.deepstack_visual_indexes.is_empty());

        let keys = expected_tensor_keys(&cfg);
        assert_eq!(keys.len(), 333);
        assert!(keys.contains(&"vision_tower.patch_embed.proj.weight".to_string()));
        assert!(keys.contains(&"vision_tower.pos_embed.weight".to_string()));
        assert!(keys.contains(&"vision_tower.blocks.0.attn.qkv.weight".to_string()));
        assert!(keys.contains(&"vision_tower.blocks.26.mlp.linear_fc2.bias".to_string()));
        assert!(keys.contains(&"vision_tower.merger.norm.weight".to_string()));
        assert!(keys.contains(&"vision_tower.merger.linear_fc2.weight".to_string()));
    }

    #[test]
    fn test_parse_qwen4_config_json() {
        let sample = r#"{
            "model_type": "qwen4_moe",
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                }
            },
            "vision_config": {
                "deepstack_visual_indexes": [],
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "intermediate_size": 4304,
                "model_type": "qwen4_moe_vision",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        }"#;

        let vcfg = VisionConfig::from_json_str(sample).unwrap();
        assert_eq!(vcfg, VisionConfig::default());

        let mcfg = MropeConfig::from_model_config_json(sample).unwrap();
        assert_eq!(mcfg, MropeConfig::default());
        assert_eq!(mcfg.rotary_dim(), 64);
        assert_eq!(mcfg.num_freq_pairs(), 32);
    }

    #[test]
    fn test_patch_embed_mlx_vs_pytorch_layout_equivalence() {
        use_cpu_for_tests();
        let cfg = tiny_vision_config();
        let mut w_mlx = build_synthetic_weights(&cfg, Dtype::Float32, false);
        let orig = w_mlx.get("vision_tower.patch_embed.proj.weight").unwrap().clone();
        let bias = w_mlx.get("vision_tower.patch_embed.proj.bias").unwrap().clone();

        // Transpose MLX [out, T_p, P, P, C] -> PyTorch [out, C, T_p, P, P]
        let mut w_pt = HashMap::new();
        w_pt.insert(
            "vision_tower.patch_embed.proj.weight".to_string(),
            orig.transpose_axes(&[0, 4, 1, 2, 3]).unwrap(),
        );
        w_pt.insert("vision_tower.patch_embed.proj.bias".to_string(), bias);

        let pe_mlx = PatchEmbed::from_weights(&mut w_mlx, "vision_tower.patch_embed", &cfg).unwrap();
        let pe_pt = PatchEmbed::from_weights(&mut w_pt, "vision_tower.patch_embed", &cfg).unwrap();

        let patches = det_array(&[4, cfg.patch_dim()], 777, 0.5, Dtype::Float32);
        let y_mlx = to_f32_vec(&pe_mlx.forward(&patches).unwrap());
        let y_pt = to_f32_vec(&pe_pt.forward(&patches).unwrap());

        assert_eq!(y_mlx.len(), 4 * cfg.hidden_size as usize);
        for (a, b) in y_mlx.iter().zip(y_pt.iter()) {
            assert!((a - b).abs() < 1e-6, "layout mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_pos_embed_bilinear_interpolation_exact_linear_ramp() {
        use_cpu_for_tests();
        // Build a 4x4 pos_embed table where entry (r, c) holds [r, c, 0, ...].
        // Exact align_corners=true bilinear interpolation of a linear ramp on ANY (h, w)
        // must reproduce linspace(0, 3, h) and linspace(0, 3, w) in spatial-merge-block order!
        let cfg = tiny_vision_config();
        let mut weights = build_synthetic_weights(&cfg, Dtype::Float32, false);

        let side = cfg.num_grid_per_side(); // 4
        let d = cfg.hidden_size as usize;
        let mut table = vec![0.0f32; (side * side) as usize * d];
        for r in 0..side {
            for c in 0..side {
                let idx = (r * side + c) as usize * d;
                table[idx] = r as f32;
                table[idx + 1] = c as f32;
            }
        }
        weights.insert(
            format!("{VISION_PREFIX}.pos_embed.weight"),
            Array::from_slice(&table, &[side * side, cfg.hidden_size]),
        );

        let tower = Qwen4VisionTower::from_weights(&mut weights, cfg).unwrap();
        let interp = tower.fast_pos_embed_interpolate(&[[2, 4, 6]]).unwrap();
        assert_eq!(interp.shape(), &[2 * 4 * 6, 32]);
        let vals = to_f32_vec(&interp);

        // Verify every token in spatial-merge-block order (t=2, bh=2, bw=3, mh=2, mw=2).
        let mut tok = 0usize;
        for _gt in 0..2 {
            for bh in 0..2 {
                for bw in 0..3 {
                    for mh in 0..2 {
                        let row = bh * 2 + mh;
                        let expected_r = (row as f32) * 3.0 / 3.0;
                        for mw in 0..2 {
                            let col = bw * 2 + mw;
                            let expected_c = (col as f32) * 3.0 / 5.0;
                            let got_r = vals[tok * d];
                            let got_c = vals[tok * d + 1];
                            assert!(
                                (got_r - expected_r).abs() < 1e-5,
                                "tok {tok} row: {got_r} vs {expected_r}"
                            );
                            assert!(
                                (got_c - expected_c).abs() < 1e-5,
                                "tok {tok} col: {got_c} vs {expected_c}"
                            );
                            tok += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_vision_rope_norm_preservation_and_relative_invariance() {
        use_cpu_for_tests();
        let rope = VisionRotaryEmbedding::new(8, 10_000.0).unwrap();
        let (cos, sin) = rope.compute_cos_sin(&[[1, 4, 4]], 2).unwrap();
        assert_eq!(cos.shape(), &[16, 1, 8]);
        assert_eq!(sin.shape(), &[16, 1, 8]);

        // Constant vector at every position -> rotated norm preserved, and dot product depends
        // only on coordinate difference (row_i - row_j, col_i - col_j).
        let base_q = det_array(&[1, 2, 8], 42, 1.0, Dtype::Float32);
        let q = mlx_rs::ops::broadcast_to(&base_q, &[16, 2, 8]).unwrap();
        let k = q.clone();
        let (q_rot, k_rot) = apply_rotary_pos_emb_vision(&q, &k, &cos, &sin).unwrap();

        let q_in = to_f32_vec(&q);
        let q_out = to_f32_vec(&q_rot);
        let k_out = to_f32_vec(&k_rot);

        // Norm preservation
        for pos in 0..16 {
            let n_in: f32 = (0..8).map(|i| q_in[pos * 16 + i].powi(2)).sum();
            let n_out: f32 = (0..8).map(|i| q_out[pos * 16 + i].powi(2)).sum();
            assert!((n_in - n_out).abs() < 1e-4, "norm drift at pos {pos}: {n_in} vs {n_out}");
        }

        // In 4x4 merge=2 block order:
        // pos 0 = (0,0), pos 1 = (0,1), pos 4 = (0,2), pos 5 = (0,3)
        // delta(pos 0, pos 1) = (0, -1) == delta(pos 4, pos 5) = (0, -1)
        let dot = |a: usize, b: usize| -> f32 {
            (0..8)
                .map(|i| q_out[a * 16 + i] * k_out[b * 16 + i])
                .sum()
        };
        assert!((dot(0, 1) - dot(4, 5)).abs() < 1e-5);
        assert!((dot(0, 2) - dot(4, 6)).abs() < 1e-5);
    }

    #[test]
    fn test_vision_forward_bf16_and_cu_seqlens_frame_isolation() {
        use_cpu_for_tests();
        let cfg = tiny_vision_config();
        let mut weights = build_synthetic_weights(&cfg, Dtype::Bfloat16, false);
        assert_eq!(weights.len(), expected_tensor_keys(&cfg).len());

        let tower = Qwen4VisionTower::from_weights(&mut weights, cfg.clone()).unwrap();
        assert!(weights.is_empty(), "all vision_tower.* keys must be consumed");

        // Multi-image batch: image A = [1, 4, 4] (16 patches -> 4 tokens),
        //                    image B = [1, 2, 6] (12 patches -> 3 tokens).
        let grid = [[1, 4, 4], [1, 2, 6]];
        let img_a = det_array(&[16, cfg.patch_dim()], 10, 0.5, Dtype::Float32);
        let img_b1 = det_array(&[12, cfg.patch_dim()], 20, 0.5, Dtype::Float32);
        let img_b2 = det_array(&[12, cfg.patch_dim()], 99, 1.5, Dtype::Float32);

        let batch1 = mlx_rs::ops::concatenate_axis(&[&img_a, &img_b1], 0).unwrap();
        let batch2 = mlx_rs::ops::concatenate_axis(&[&img_a, &img_b2], 0).unwrap();

        let out1 = tower.forward_with_hidden(&batch1, &grid).unwrap();
        let out2 = tower.forward_with_hidden(&batch2, &grid).unwrap();

        assert_eq!(out1.last_hidden_state.shape(), &[28, cfg.hidden_size]);
        assert_eq!(out1.pooler_output.shape(), &[7, cfg.out_hidden_size]);
        assert_eq!(out1.pooler_output.dtype(), Dtype::Bfloat16);
        assert_eq!(out1.split_sizes, vec![4, 3]);

        // Image A's 4 output tokens must be identical regardless of Image B (strict cu_seqlens isolation).
        let v1 = to_f32_vec(&out1.pooler_output);
        let v2 = to_f32_vec(&out2.pooler_output);
        let a_elems = 4 * cfg.out_hidden_size as usize;
        for i in 0..a_elems {
            assert!(
                (v1[i] - v2[i]).abs() < 1e-6,
                "cross-image leakage at elem {i}: {} vs {}",
                v1[i],
                v2[i]
            );
        }
        // Image B's tokens should differ when B's input changes.
        let b_diff: f32 = (a_elems..v1.len()).map(|i| (v1[i] - v2[i]).abs()).sum();
        assert!(b_diff > 1e-3, "image B output unexpectedly unchanged");
    }

    #[test]
    fn test_sharded_load_from_dir_skips_non_vision_shards() {
        use_cpu_for_tests();
        let cfg = tiny_vision_config();
        let weights = build_synthetic_weights(&cfg, Dtype::Bfloat16, false);

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();

        // Write config.json with nested vision_config
        let config_json = serde_json::json!({
            "model_type": "qwen4_moe",
            "vision_config": cfg,
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config_json).unwrap(),
        )
        .unwrap();

        // Split vision weights across two shards + reference a non-existent shard for language_model
        // to prove load_from_dir NEVER opens non-vision shards!
        let mut shard_a = HashMap::new();
        let mut shard_b = HashMap::new();
        let mut weight_map = serde_json::Map::new();
        weight_map.insert(
            "language_model.model.embed_tokens.weight".into(),
            serde_json::Value::String("nonexistent-lm-shard.safetensors".into()),
        );
        for (idx, (k, v)) in weights.into_iter().enumerate() {
            if idx % 2 == 0 {
                weight_map.insert(k.clone(), serde_json::Value::String("shard_a.safetensors".into()));
                shard_a.insert(k, v);
            } else {
                weight_map.insert(k.clone(), serde_json::Value::String("shard_b.safetensors".into()));
                shard_b.insert(k, v);
            }
        }
        Array::save_safetensors(shard_a, None, dir.join("shard_a.safetensors")).unwrap();
        Array::save_safetensors(shard_b, None, dir.join("shard_b.safetensors")).unwrap();
        let index_json = serde_json::json!({ "weight_map": weight_map });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json).unwrap(),
        )
        .unwrap();

        let tower = Qwen4VisionTower::load_from_dir(dir).unwrap();
        let patches = det_array(&[16, cfg.patch_dim()], 5, 0.25, Dtype::Float32);
        let out = tower.forward(&patches, &[[1, 4, 4]]).unwrap();
        assert_eq!(out.shape(), &[4, cfg.out_hidden_size]);
    }

    #[test]
    fn test_interleaved_mrope_schedule_and_partial_application() {
        use_cpu_for_tests();
        let cfg = MropeConfig::default(); // mrope_interleaved=true, section=[11, 11, 10], rotary_dim=64
        let sched = mrope_axis_schedule(cfg.mrope_section, cfg.mrope_interleaved);
        assert_eq!(sched.len(), 32);
        assert_eq!(sched.iter().filter(|&&a| a == 0).count(), 11); // T
        assert_eq!(sched.iter().filter(|&&a| a == 1).count(), 11); // H
        assert_eq!(sched.iter().filter(|&&a| a == 2).count(), 10); // W
        // Check exact interleaved positions: [T, H, W, T, H, W, ..., T, H, W, T, H]
        for i in 0..30 {
            assert_eq!(sched[i], i % 3, "mismatch at slot {i}");
        }
        assert_eq!(sched[30], 0); // 11th T
        assert_eq!(sched[31], 1); // 11th H

        // Pure text sequence (T == H == W) must match standard 1D RoPE and leave dims 64..256 untouched.
        let pos_1d = Array::from_slice(&[0i32, 1, 2, 3], &[1, 4]);
        let (cos, sin) = compute_mrope_cos_sin(&pos_1d, &cfg).unwrap();
        assert_eq!(cos.shape(), &[1, 4, 64]);

        let q = det_array(&[1, 2, 4, 256], 123, 0.5, Dtype::Float32);
        let k = det_array(&[1, 2, 4, 256], 456, 0.5, Dtype::Float32);
        let (q_rot, k_rot) = apply_partial_mrope(&q, Some(&k), &cos, &sin).unwrap();
        let k_rot = k_rot.unwrap();
        assert_eq!(q_rot.shape(), &[1, 2, 4, 256]);
        assert_eq!(k_rot.shape(), &[1, 2, 4, 256]);

        let q_orig = to_f32_vec(&q);
        let q_after = to_f32_vec(&q_rot);
        // Pass-through dims [64..256] must be exact identity
        for h in 0..2 {
            for s in 0..4 {
                let base = (h * 4 + s) * 256;
                for d in 64..256 {
                    assert_eq!(q_orig[base + d], q_after[base + d]);
                }
            }
        }
    }

    #[test]
    fn test_get_rope_index_image_and_video_and_decode_step() {
        use_cpu_for_tests();
        let cfg = MropeConfig::default();
        let img_tok = cfg.image_token_id;
        let vid_tok = cfg.video_token_id;

        // Sequence: [text0, text1, <img x 6> (grid 1,4,6 -> llm 1x2x3), text_after]
        // Expected positions:
        //   text:  T=[0,1], H=[0,1], W=[0,1]
        //   image: T=[2,2,2,2,2,2], H=[2,2,2,3,3,3], W=[2,3,4,2,3,4], current_pos += max(4,6)/2 = 3 -> 5
        //   text:  T=[5], H=[5], W=[5]
        //   max_pos = 5, seq_len = 9 -> delta = 5 + 1 - 9 = -3
        let seq = vec![10, 11, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 12];
        let out = get_rope_index(&[seq], None, &[[1, 4, 6]], &[], None, &cfg).unwrap();
        assert_eq!(out.position_ids.shape(), &[3, 1, 9]);
        assert_eq!(out.mrope_position_deltas.shape(), &[1, 1]);

        let p = to_i32_vec(&out.position_ids);
        assert_eq!(&p[0..9], &[0, 1, 2, 2, 2, 2, 2, 2, 5]); // T
        assert_eq!(&p[9..18], &[0, 1, 2, 2, 2, 3, 3, 3, 5]); // H
        assert_eq!(&p[18..27], &[0, 1, 2, 3, 4, 2, 3, 4, 5]); // W
        assert_eq!(to_i32_vec(&out.mrope_position_deltas), vec![-3]);

        // Decode step at cache_offset=9 (first generated token) -> position = 9 + (-3) = 6!
        let next_pos = decode_step_position_ids(9, 1, &out.mrope_position_deltas).unwrap();
        assert_eq!(to_i32_vec(&next_pos), vec![6, 6, 6]);

        // Video with t=2 frames of (4x4 -> 2x2=4 tokens each), separated by timestamp text token:
        // [ts0, vid x 4, ts1, vid x 4]
        let vseq = vec![100, vid_tok, vid_tok, vid_tok, vid_tok, 101, vid_tok, vid_tok, vid_tok, vid_tok];
        let vout = get_rope_index(&[vseq], None, &[], &[[2, 4, 4]], None, &cfg).unwrap();
        let vp = to_i32_vec(&vout.position_ids);
        assert_eq!(&vp[0..10], &[0, 1, 1, 1, 1, 3, 4, 4, 4, 4]); // T
        assert_eq!(&vp[10..20], &[0, 1, 1, 2, 2, 3, 4, 4, 5, 5]); // H
        assert_eq!(&vp[20..30], &[0, 1, 2, 1, 2, 3, 4, 5, 4, 5]); // W
    }

    #[test]
    fn test_preprocess_smart_resize_and_patchify() {
        use_cpu_for_tests();
        let cfg = PreprocessorConfig::default();
        assert_eq!(cfg.factor(), 32);

        let (h, w) = smart_resize(480, 640, 32, 65_536, 16_777_216).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w >= 65_536 && h * w <= 16_777_216);

        // Synthetic 16x16 image with tiny patch_size=4, merge_size=2 (factor=8)
        let small_cfg = PreprocessorConfig {
            size: PreprocessorSize {
                shortest_edge: 64,
                longest_edge: 4096,
            },
            patch_size: 4,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        };
        let rgb = vec![255u8; 16 * 16 * 3]; // all white -> normalized to +1.0
        let prep = preprocess_image_rgb(&rgb, 16, 16, &small_cfg, false).unwrap();
        assert_eq!(prep.grid_thw, [1, 4, 4]);
        assert_eq!(prep.num_vision_tokens, 4);
        assert_eq!(prep.pixel_values.shape(), &[16, 3 * 2 * 4 * 4]);
        let vals = to_f32_vec(&prep.pixel_values);
        assert!(vals.iter().all(|&x| (x - 1.0).abs() < 1e-6));

        // End-to-end tiny preprocess -> vision tower forward!
        let vcfg = tiny_vision_config();
        let mut weights = build_synthetic_weights(&vcfg, Dtype::Float32, false);
        let tower = Qwen4VisionTower::from_weights(&mut weights, vcfg.clone()).unwrap();
        let feats = tower.forward(&prep.pixel_values, &[prep.grid_thw]).unwrap();
        assert_eq!(feats.shape(), &[4, vcfg.out_hidden_size]);
    }

    #[test]
    fn test_interleaved_mrope_distinct_thw_axes_exact() {
        use_cpu_for_tests();
        let cfg = MropeConfig::default(); // section=[11, 11, 10], rotary_dim=64, theta=10_000_000
        // Single token with distinct (T=2, H=5, W=9)
        let pos = Array::from_slice(&[2i32, 5, 9], &[3, 1, 1]);
        let (cos, sin) = compute_mrope_cos_sin(&pos, &cfg).unwrap();
        assert_eq!(cos.shape(), &[1, 1, 64]);
        let cos_v = to_f32_vec(&cos);
        let sin_v = to_f32_vec(&sin);

        let coords = [2.0f64, 5.0f64, 9.0f64];
        let sched = mrope_axis_schedule(cfg.mrope_section, true);
        for i in 0..32 {
            let inv_freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / 64.0);
            let angle = (coords[sched[i]] * inv_freq) as f32;
            assert!((cos_v[i] - angle.cos()).abs() < 1e-6, "cos mismatch at {i}");
            assert!((sin_v[i] - angle.sin()).abs() < 1e-6, "sin mismatch at {i}");
            // Second half must duplicate first half for NeoX rotate_half
            assert!((cos_v[i + 32] - cos_v[i]).abs() < 1e-6);
            assert!((sin_v[i + 32] - sin_v[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_preprocess_image_bytes_png_roundtrip() {
        use_cpu_for_tests();
        let mut img = image::RgbImage::new(16, 16);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 16) as u8, (y * 16) as u8, 128]);
        }
        let mut png_bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut png_bytes, image::ImageFormat::Png)
            .unwrap();

        let small_cfg = PreprocessorConfig {
            size: PreprocessorSize {
                shortest_edge: 64,
                longest_edge: 4096,
            },
            patch_size: 4,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        };
        let prep = preprocess_image_bytes(png_bytes.get_ref(), &small_cfg).unwrap();
        assert_eq!(prep.grid_thw, [1, 4, 4]);
        assert_eq!(prep.num_vision_tokens, 4);

        let vcfg = tiny_vision_config();
        let mut weights = build_synthetic_weights(&vcfg, Dtype::Float32, false);
        let tower = Qwen4VisionTower::from_weights(&mut weights, vcfg.clone()).unwrap();
        let feats = tower.forward(&prep.pixel_values, &[prep.grid_thw]).unwrap();
        assert_eq!(feats.shape(), &[4, vcfg.out_hidden_size]);
        let v = to_f32_vec(&feats);
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_missing_weight_and_shape_mismatch_errors() {
        use_cpu_for_tests();
        let cfg = tiny_vision_config();

        // Missing weight error
        let mut w_missing = build_synthetic_weights(&cfg, Dtype::Float32, false);
        w_missing.remove("vision_tower.merger.linear_fc2.weight");
        let err = Qwen4VisionTower::from_weights(&mut w_missing, cfg.clone()).unwrap_err();
        assert!(matches!(err, Error::WeightNotFound(k) if k == "vision_tower.merger.linear_fc2.weight"));

        // Shape mismatch error
        let mut w_bad_shape = build_synthetic_weights(&cfg, Dtype::Float32, false);
        w_bad_shape.insert(
            "vision_tower.blocks.1.attn.qkv.weight".into(),
            Array::from_slice(&[0.0f32; 8], &[2, 4]),
        );
        let err = Qwen4VisionTower::from_weights(&mut w_bad_shape, cfg).unwrap_err();
        assert!(matches!(err, Error::ShapeMismatch { key, .. } if key == "vision_tower.blocks.1.attn.qkv.weight"));
    }

    /// JSON-only metadata parity check against the downloaded checkpoint when present on disk.
    /// Reads only `config.json`, `preprocessor_config.json`, and `model.safetensors.index.json`
    /// (zero tensor loads, zero GPU usage).
    #[test]
    fn test_real_checkpoint_metadata_key_parity_if_present() {
        let model_dir = std::path::Path::new("/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp");
        if !model_dir.join("config.json").exists() {
            return;
        }
        let vcfg = VisionConfig::from_model_dir(model_dir).unwrap();
        assert_eq!(vcfg, VisionConfig::default());

        let raw_cfg = std::fs::read_to_string(model_dir.join("config.json")).unwrap();
        let mcfg = MropeConfig::from_model_config_json(&raw_cfg).unwrap();
        assert_eq!(mcfg, MropeConfig::default());

        let pcfg = PreprocessorConfig::from_model_dir(model_dir).unwrap();
        assert_eq!(pcfg, PreprocessorConfig::default());

        let idx_raw =
            std::fs::read_to_string(model_dir.join("model.safetensors.index.json")).unwrap();
        let idx: serde_json::Value = serde_json::from_str(&idx_raw).unwrap();
        let mut actual_vision_keys: Vec<String> = idx["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with("vision_tower."))
            .cloned()
            .collect();
        actual_vision_keys.sort();

        assert_eq!(actual_vision_keys, expected_tensor_keys(&vcfg));
        assert_eq!(actual_vision_keys.len(), 333);
    }
}
