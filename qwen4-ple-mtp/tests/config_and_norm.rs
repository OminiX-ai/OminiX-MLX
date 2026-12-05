//! Config parsing and zero-centered grouped RMSNorm unit tests.

use mlx_rs::{transforms::eval, Array};
use qwen4_ple_mtp::{QuantSpec, Qwen4Config, Qwen4RmsNorm};

#[test]
fn parses_official_qwen4_35b_a3b_config() {
    let json = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "make_ngram_vocab_size_divisible_by": 512,
            "max_position_embeddings": 1048576,
            "moe_intermediate_size": 512,
            "mtp": {
                "hybrid": true,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": null,
                "num_hidden_layers": 1,
                "rope_theta": 10000000
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": false,
            "vocab_size": 248320
        }
    }"#;

    let cfg = Qwen4Config::from_json_str(json).unwrap();
    let tc = &cfg.text_config;
    assert_eq!(cfg.model_type, "qwen4_moe");
    assert!(!cfg.tie_word_embeddings);
    assert_eq!(tc.hidden_size, 2048);
    assert_eq!(tc.hc_count, 4);
    assert_eq!(tc.hc_lowrank, 256);
    assert_eq!(tc.rotary_dim(), 64);
    assert_eq!(tc.primary_eos_token_id(), 248_044);
    // 1-indexed ple_layer_ids = [2] maps to 0-indexed layer 1
    assert_eq!(tc.ple_layer_index_for(0), None);
    assert_eq!(tc.ple_layer_index_for(1), Some(0));
    assert_eq!(tc.ple_layer_index_for(2), None);
    assert_eq!(tc.ngram_size, 3);
    assert_eq!(tc.heads_per_ngram, 8);
    assert_eq!(tc.ngram_vocab_size_base, 10_000_000);
    assert_eq!(tc.split_ngram_parts, 128);
    assert_eq!(tc.ple_conv_kernel_size, 4);

    let mtp = tc.effective_mtp().unwrap();
    assert!(mtp.hybrid);
    assert_eq!(mtp.num_hidden_layers, 1);
    assert_eq!(mtp.layer_types, vec!["full_attention"]);
    assert_eq!(mtp.rope_theta, 10_000_000.0);
}

#[test]
fn parses_mlx_oq4e_quantization_overrides_and_rope_type_alias() {
    let json = r#"{
        "model_type": "qwen4_moe",
        "eos_token_id": [248046, 248044],
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "vocab_size": 248320,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        },
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.layers.1.ple.key_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0": {"bits": 4, "group_size": 32, "mode": "affine"},
            "mtp.fc_embedding": {"bits": 8, "group_size": 64, "mode": "affine"},
            "mtp.layers.0.mlp.shared_expert.gate_proj": {"bits": 8, "group_size": 128, "mode": "affine"}
        }
    }"#;

    let cfg = Qwen4Config::from_json_str(json).unwrap();
    assert_eq!(cfg.text_config.rope_parameters.rope_type, "default");
    assert_eq!(cfg.text_config.primary_eos_token_id(), 248_046);

    let q = cfg.quantization.unwrap();
    assert_eq!(q.num_overrides(), 4);
    assert_eq!(
        q.quant_for("language_model.model.layers.1.ple.key_proj"),
        QuantSpec { bits: 8, group_size: 64 }
    );
    assert_eq!(
        q.quant_for("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"),
        QuantSpec { bits: 4, group_size: 32 }
    );
    assert_eq!(
        q.quant_for("mtp.layers.0.mlp.shared_expert.gate_proj"),
        QuantSpec { bits: 8, group_size: 128 }
    );
    // Unlisted module falls back to default (4-bit, group_size 64)
    assert_eq!(
        q.quant_for("mtp.layers.0.mlp.switch_mlp.down_proj"),
        QuantSpec { bits: 4, group_size: 64 }
    );
}

#[test]
fn qwen4_rms_norm_zero_centered_and_grouped() {
    // Ungrouped: weight=0 -> scale=(1+0)=1.0
    let x = Array::from_slice(&[3.0f32, 4.0], &[1, 2]);
    let norm = Qwen4RmsNorm::zeros(2, None, 0.0).unwrap();
    let y = norm.forward(&x).unwrap();
    eval([&y]).unwrap();
    let vals = y.as_slice::<f32>();
    let rms = (12.5f32).sqrt();
    assert!((vals[0] - 3.0 / rms).abs() < 1e-5);
    assert!((vals[1] - 4.0 / rms).abs() < 1e-5);

    // Zero-centered non-zero weight: w=[0.5, -0.5] -> scale=[1.5, 0.5]
    let w = Array::from_slice(&[0.5f32, -0.5], &[2]);
    let norm_w = Qwen4RmsNorm::from_weight(w, None, 0.0).unwrap();
    let yw = norm_w.forward(&x).unwrap();
    eval([&yw]).unwrap();
    let vw = yw.as_slice::<f32>();
    assert!((vw[0] - 1.5 * (3.0 / rms)).abs() < 1e-5);
    assert!((vw[1] - 0.5 * (4.0 / rms)).abs() < 1e-5);

    // Grouped norm: 2 streams of width 2 -> each group normalized independently
    let xg = Array::from_slice(&[3.0f32, 4.0, 6.0, 8.0], &[1, 1, 4]);
    let wg = Array::from_slice(&[0.0f32, 1.0, 0.0, -0.5], &[4]);
    let norm_g = Qwen4RmsNorm::from_weight(wg, Some(2), 0.0).unwrap();
    let yg = norm_g.forward(&xg).unwrap();
    eval([&yg]).unwrap();
    let vg = yg.as_slice::<f32>();
    // Stream 0: [3, 4] / sqrt(12.5) * [1, 2]
    // Stream 1: [6, 8] / sqrt(50.0) * [1, 0.5]  (same unit direction [3,4]/sqrt(12.5)!)
    assert!((vg[0] - 1.0 * 3.0 / rms).abs() < 1e-5);
    assert!((vg[1] - 2.0 * 4.0 / rms).abs() < 1e-5);
    assert!((vg[2] - 1.0 * 3.0 / rms).abs() < 1e-5);
    assert!((vg[3] - 0.5 * 4.0 / rms).abs() < 1e-5);
}
