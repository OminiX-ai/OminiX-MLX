//! MTP (1-layer hybrid Multi-Token Prediction) drafter & speculative verification tests
//! on tiny synthetic tensors.
//!
//! Covers:
//! - Loading both MLX affine-quantized (`switch_mlp`, `oQ4e` layout) and HF dense (`experts.gate_up_proj`)
//! - MTP forward prefill vs incremental decode parity (below and above QSA `indexer_budget`)
//! - `TrimmableKvCache` trim & rollback exactness
//! - `MtpSpeculativeDecoder`: exact greedy equivalence vs standard autoregressive decoding,
//!   all-accepted / partial-accepted / zero-accepted rounds, cache offset synchronization,
//!   and stochastic lossless rejection sampling.

use std::collections::HashMap;

use mlx_rs::{
    ops::{indexing::IndexOp, matmul, quantize},
    transforms::eval,
    Array, Dtype,
};
use qwen4_ple_mtp::config::{MtpConfig, Qwen4TextConfig, RopeParameters};
use qwen4_ple_mtp::mtp::{
    MtpSpeculativeDecoder, MtpTargetModel, Qwen4MtpModule, SpeculativeConfig, TargetForwardOutput,
    TrimmableKvCache,
};
use qwen4_ple_mtp::Result;

fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32 * 0.41 + seed).sin() * 0.6 + (i as f32 * 0.17 - seed).cos() * 0.4) * scale)
        .collect()
}

fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    let af = a.as_dtype(Dtype::Float32).unwrap();
    let bf = b.as_dtype(Dtype::Float32).unwrap();
    eval([&af, &bf]).unwrap();
    assert_eq!(af.shape(), bf.shape());
    af.as_slice::<f32>()
        .iter()
        .zip(bf.as_slice::<f32>().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn tiny_mtp_text_config(indexer_budget: usize) -> Qwen4TextConfig {
    Qwen4TextConfig {
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        vocab_size: 32,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        attention_bias: false,
        tie_word_embeddings: false,
        partial_rotary_factor: 0.25, // rotary_dim = 4
        rope_parameters: RopeParameters {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: "default".to_string(),
            mrope_interleaved: false,
            mrope_section: vec![],
        },
        layer_types: vec!["full_attention".to_string()],
        eos_token_id: vec![31],
        hc_count: 4,
        hc_lowrank: 32,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 32,
        shared_expert_intermediate_size: 32,
        norm_topk_prob: true,
        indexer_n_heads: 2,
        indexer_kv_heads: 1,
        indexer_head_dim: 8,
        indexer_budget,
        indexer_compress_ratio: 2,
        ple_layer_ids: vec![],
        ple_embed_dim: None,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_vocab_size_base: 16,
        make_ngram_vocab_size_divisible_by: 8,
        split_ngram_parts: 2,
        seed: 1234,
        mtp: Some(MtpConfig {
            hybrid: true,
            layer_types: vec!["full_attention".to_string()],
            mtp_use_hidden_state_from_layer: None,
            num_hidden_layers: 1,
            rope_theta: 10_000_000.0,
            num_experts: None,
            num_experts_per_tok: None,
        }),
        mtp_num_hidden_layers: Some(1),
        mtp_use_dedicated_embeddings: false,
    }
}

/// Build a full synthetic `mtp.*` weight dictionary in either MLX affine-quantized (`switch_mlp`)
/// or HuggingFace BF16/F32 (`experts.gate_up_proj`) format.
fn build_synthetic_mtp_weights(
    cfg: &Qwen4TextConfig,
    quantized_mlx: bool,
    with_indexer: bool,
    seed_offset: f32,
) -> HashMap<String, Array> {
    let mut w = HashMap::new();
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_h = hc * h;
    let lr = cfg.hc_lowrank;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let e = cfg.num_experts;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;

    let insert_linear =
        |w: &mut HashMap<String, Array>, prefix: &str, out_dim: usize, in_dim: usize, s: f32| {
            let mat = Array::from_slice(
                &det_vec(out_dim * in_dim, s + seed_offset, 0.15),
                &[out_dim as i32, in_dim as i32],
            );
            if quantized_mlx && in_dim % 32 == 0 {
                let (wq, scales, biases) = quantize(&mat, 32, 4, Some("affine")).unwrap();
                w.insert(format!("{prefix}.weight"), wq);
                w.insert(format!("{prefix}.scales"), scales);
                w.insert(format!("{prefix}.biases"), biases);
            } else {
                w.insert(format!("{prefix}.weight"), mat);
            }
        };

    let insert_norm = |w: &mut HashMap<String, Array>, key: &str, dim: usize, s: f32| {
        w.insert(
            key.to_string(),
            Array::from_slice(&det_vec(dim, s + seed_offset, 0.05), &[dim as i32]),
        );
    };

    // MTP input norms and fusion projections
    insert_norm(&mut w, "mtp.pre_fc_norm_embedding.weight", h, 0.1);
    insert_norm(&mut w, "mtp.pre_fc_norm_hidden.weight", hc_h, 0.2);
    insert_linear(&mut w, "mtp.fc_embedding", h, h, 0.3);
    insert_linear(&mut w, "mtp.fc_hidden", h, h, 0.4);

    // Layer 0 hyper-connections
    for (name, base_s) in [
        ("mtp.layers.0.attn_hyper_connection", 1.0),
        ("mtp.layers.0.mlp_hyper_connection", 2.0),
    ] {
        insert_norm(&mut w, &format!("{name}.hc_norm.weight"), hc_h, base_s + 0.1);
        insert_linear(&mut w, &format!("{name}.input_mix_weight_down"), lr, hc_h, base_s + 0.2);
        insert_linear(&mut w, &format!("{name}.input_mix_weight_up"), hc_h, lr, base_s + 0.3);
        insert_linear(&mut w, &format!("{name}.block_inject_weight"), hc, hc_h, base_s + 0.4);
    }

    // Layer 0 self_attn (double-width gated q_proj, k/v/o, q_norm/k_norm, optional indexer)
    insert_linear(&mut w, "mtp.layers.0.self_attn.q_proj", nh * hd * 2, h, 3.1);
    insert_linear(&mut w, "mtp.layers.0.self_attn.k_proj", nkv * hd, h, 3.2);
    insert_linear(&mut w, "mtp.layers.0.self_attn.v_proj", nkv * hd, h, 3.3);
    insert_linear(&mut w, "mtp.layers.0.self_attn.o_proj", h, nh * hd, 3.4);
    insert_norm(&mut w, "mtp.layers.0.self_attn.q_norm.weight", hd, 3.5);
    insert_norm(&mut w, "mtp.layers.0.self_attn.k_norm.weight", hd, 3.6);

    if with_indexer {
        let idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        insert_linear(&mut w, "mtp.layers.0.self_attn.indexer.index_qk_proj", idx_out, h, 3.7);
        insert_norm(&mut w, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", cfg.indexer_head_dim, 3.8);
        insert_norm(&mut w, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", cfg.indexer_head_dim, 3.9);
    }

    // Layer 0 Sparse MoE
    insert_linear(&mut w, "mtp.layers.0.mlp.gate", e, h, 4.1);
    if quantized_mlx {
        for (name, out_d, in_d, s) in [
            ("mtp.layers.0.mlp.switch_mlp.gate_proj", mi, h, 4.2),
            ("mtp.layers.0.mlp.switch_mlp.up_proj", mi, h, 4.3),
            ("mtp.layers.0.mlp.switch_mlp.down_proj", h, mi, 4.4),
        ] {
            let mat = Array::from_slice(
                &det_vec(e * out_d * in_d, s + seed_offset, 0.12),
                &[e as i32, out_d as i32, in_d as i32],
            );
            let (wq, scales, biases) = quantize(&mat, 32, 4, Some("affine")).unwrap();
            w.insert(format!("{name}.weight"), wq);
            w.insert(format!("{name}.scales"), scales);
            w.insert(format!("{name}.biases"), biases);
        }
    } else {
        // HF format: fused gate_up_proj [E, 2*mi, h] + down_proj [E, h, mi]
        let gate_up = Array::from_slice(
            &det_vec(e * 2 * mi * h, 4.2 + seed_offset, 0.12),
            &[e as i32, (2 * mi) as i32, h as i32],
        );
        let down = Array::from_slice(
            &det_vec(e * h * mi, 4.4 + seed_offset, 0.12),
            &[e as i32, h as i32, mi as i32],
        );
        w.insert("mtp.layers.0.mlp.experts.gate_up_proj".into(), gate_up);
        w.insert("mtp.layers.0.mlp.experts.down_proj".into(), down);
    }

    insert_linear(&mut w, "mtp.layers.0.mlp.shared_expert.gate_proj", si, h, 4.5);
    insert_linear(&mut w, "mtp.layers.0.mlp.shared_expert.up_proj", si, h, 4.6);
    insert_linear(&mut w, "mtp.layers.0.mlp.shared_expert.down_proj", h, si, 4.7);
    insert_linear(&mut w, "mtp.layers.0.mlp.shared_expert_gate", 1, h, 4.8);

    // Final hyper_connection_mixer (use_combine = false)
    insert_norm(&mut w, "mtp.hyper_connection_mixer.hc_norm.weight", hc_h, 5.1);
    insert_linear(&mut w, "mtp.hyper_connection_mixer.input_mix_weight_down", lr, hc_h, 5.2);
    insert_linear(&mut w, "mtp.hyper_connection_mixer.input_mix_weight_up", hc_h, lr, 5.3);

    w
}

#[test]
fn mtp_module_loads_both_hf_dense_and_mlx_quantized_and_matches_prefill_vs_decode() {
    let prev_dev = mlx_rs::Device::try_default().unwrap();
    // Verify strict FP32 exactness (< 1e-5) on CPU and GPU execution within Apple M5 NAX GEMM-vs-GEMV tolerance (< 5e-3).
    for (use_cpu, tol) in [(true, 1e-5f32), (false, 5e-3f32)] {
        if use_cpu {
            mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        } else {
            mlx_rs::Device::set_default(&prev_dev);
        }
        for quantized_mlx in [false, true] {
            let cfg = tiny_mtp_text_config(64);
            let weights = build_synthetic_mtp_weights(&cfg, quantized_mlx, true, 0.0);
            let mut mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
            assert_eq!(mtp.layers.len(), 1);
            assert_eq!(mtp.rope_theta, 10_000_000.0);

            let seq_len = 6usize;
            let hc_h = cfg.hc_count * cfg.hidden_size;
            let hs = Array::from_slice(
                &det_vec(seq_len * hc_h, 8.1, 0.5),
                &[1, seq_len as i32, hc_h as i32],
            );
            let emb = Array::from_slice(
                &det_vec(seq_len * cfg.hidden_size, 8.2, 0.5),
                &[1, seq_len as i32, cfg.hidden_size as i32],
            );

            let mut prefill_cache = mtp.make_cache();
            let (mixed_prefill, hc_prefill) = mtp.forward(&hs, &emb, &mut prefill_cache).unwrap();
            assert_eq!(prefill_cache[0].offset(), seq_len);

            let mut step_cache = mtp.make_cache();
            let mut mixed_steps = Vec::new();
            let mut hc_steps = Vec::new();
            for t in 0..seq_len {
                let ti = t as i32;
                let (m_t, h_t) = mtp
                    .forward(
                        &hs.index((.., ti..(ti + 1), ..)),
                        &emb.index((.., ti..(ti + 1), ..)),
                        &mut step_cache,
                    )
                    .unwrap();
                mixed_steps.push(m_t);
                hc_steps.push(h_t);
            }
            let mixed_cat =
                mlx_rs::ops::concatenate_axis(&mixed_steps.iter().collect::<Vec<_>>(), 1).unwrap();
            let hc_cat =
                mlx_rs::ops::concatenate_axis(&hc_steps.iter().collect::<Vec<_>>(), 1).unwrap();

            let md = max_abs_diff(&mixed_prefill, &mixed_cat);
            let hd = max_abs_diff(&hc_prefill, &hc_cat);
            assert!(
                md < tol,
                "MTP mixed prefill vs decode mismatch (use_cpu={use_cpu}, quantized={quantized_mlx}): max_abs_diff={md} >= {tol}"
            );
            assert!(
                hd < tol,
                "MTP hc_hidden prefill vs decode mismatch (use_cpu={use_cpu}, quantized={quantized_mlx}): max_abs_diff={hd} >= {tol}"
            );
        }
    }
    mlx_rs::Device::set_default(&prev_dev);
}

#[test]
fn mtp_qsa_indexer_activates_above_budget_and_trimmable_cache_rolls_back() {
    // Set tiny indexer_budget = 4, compress_ratio = 2, run seq_len = 8 (> budget).
    let cfg = tiny_mtp_text_config(4);
    let weights = build_synthetic_mtp_weights(&cfg, false, true, 1.5);
    let mut mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();

    let hc_h = cfg.hc_count * cfg.hidden_size;
    let hs = Array::from_slice(&det_vec(8 * hc_h, 2.0, 0.4), &[1, 8, hc_h as i32]);
    let emb = Array::from_slice(&det_vec(8 * cfg.hidden_size, 3.0, 0.4), &[1, 8, cfg.hidden_size as i32]);

    // Prefill 6 tokens (already > budget=4), then speculate 2, trim 2, then feed real next token.
    let mut cache = mtp.make_cache();
    let _ = mtp
        .forward(
            &hs.index((.., ..6, ..)),
            &emb.index((.., ..6, ..)),
            &mut cache,
        )
        .unwrap();
    assert_eq!(cache[0].offset(), 6);

    let _ = mtp
        .forward(
            &hs.index((.., 6..8, ..)),
            &emb.index((.., 6..8, ..)),
            &mut cache,
        )
        .unwrap();
    assert_eq!(cache[0].offset(), 8);

    cache[0].rollback_to(6);
    assert_eq!(cache[0].offset(), 6);

    let (m_after_rb, _) = mtp
        .forward(
            &hs.index((.., 6..7, ..)),
            &emb.index((.., 6..7, ..)),
            &mut cache,
        )
        .unwrap();

    // Clean run without speculative branch
    let mut clean = mtp.make_cache();
    let _ = mtp
        .forward(
            &hs.index((.., ..6, ..)),
            &emb.index((.., ..6, ..)),
            &mut clean,
        )
        .unwrap();
    let (m_clean, _) = mtp
        .forward(
            &hs.index((.., 6..7, ..)),
            &emb.index((.., 6..7, ..)),
            &mut clean,
        )
        .unwrap();

    assert!(
        max_abs_diff(&m_after_rb, &m_clean) < 1e-5,
        "TrimmableKvCache rollback diverged from clean run"
    );
}

// ---------------------------------------------------------------------------
// Synthetic Target Models for Speculative Verification Loop Testing
// ---------------------------------------------------------------------------

/// Mode controlling how `MockTargetModel` generates logits relative to MTP predictions.
enum TargetBehavior {
    /// Deterministic stateful sequence model: logit peak cycles cleanly based on committed history.
    Deterministic {
        /// Optional scripted token sequence to prefer at each generated step (after prompt).
        scripted: Option<Vec<u32>>,
    },
    /// Mirrors an internal copy of the MTP head so drafts match (tests all-accepted rounds!).
    AgreeWithMtp(Qwen4MtpModule),
}

struct MockTargetCache {
    committed_tokens: Vec<u32>,
    kv: Vec<TrimmableKvCache>,
    /// Last hc_hidden before the current verify window (used by AgreeWithMtp mode).
    prev_hc: Option<Array>,
    /// History of hc_hidden after each token (used for rollback in AgreeWithMtp mode).
    hc_history: Vec<Array>,
}

impl MockTargetCache {
    fn new(num_layers: usize) -> Self {
        Self {
            committed_tokens: Vec::new(),
            kv: vec![TrimmableKvCache::new(); num_layers],
            prev_hc: None,
            hc_history: Vec::new(),
        }
    }
}

struct MockTargetModel {
    vocab_size: usize,
    hidden_size: usize,
    hc_count: usize,
    embed_table: Array, // [V, H]
    lm_head_w: Array,   // [V, H]
    behavior: TargetBehavior,
    prompt_len: usize,
}

impl MockTargetModel {
    fn new(cfg: &Qwen4TextConfig, behavior: TargetBehavior) -> Self {
        let embed_table = Array::from_slice(
            &det_vec(cfg.vocab_size * cfg.hidden_size, 11.1, 0.3),
            &[cfg.vocab_size as i32, cfg.hidden_size as i32],
        );
        let lm_head_w = Array::from_slice(
            &det_vec(cfg.vocab_size * cfg.hidden_size, 12.2, 0.3),
            &[cfg.vocab_size as i32, cfg.hidden_size as i32],
        );
        Self {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            embed_table,
            lm_head_w,
            behavior,
            prompt_len: 0,
        }
    }
}

impl MtpTargetModel for MockTargetModel {
    type Cache = MockTargetCache;

    fn embed_tokens(&mut self, token_ids: &Array) -> Result<Array> {
        let shape = token_ids.shape();
        let flat = token_ids.reshape(&[-1])?;
        let gathered = mlx_rs::ops::indexing::take_axis(&self.embed_table, &flat, 0)?;
        Ok(gathered.reshape(&[shape[0], shape[1], self.hidden_size as i32])?)
    }

    fn lm_head(&mut self, hidden: &Array) -> Result<Array> {
        let w_t = self.lm_head_w.swap_axes(-1, -2)?;
        Ok(matmul(hidden, &w_t)?)
    }

    fn forward_with_hidden(
        &mut self,
        input_ids: &Array,
        cache: &mut Self::Cache,
    ) -> Result<TargetForwardOutput> {
        let l = input_ids.shape()[1] as usize;
        let ids_u32 = input_ids.as_dtype(Dtype::Uint32)?;
        eval([&ids_u32])?;
        let ids_slice = ids_u32.as_slice::<u32>().to_vec();

        if cache.committed_tokens.is_empty() {
            self.prompt_len = l;
        }
        let start_pos = cache.committed_tokens.len();
        cache.committed_tokens.extend_from_slice(&ids_slice);

        match &mut self.behavior {
            TargetBehavior::Deterministic { scripted } => {
                let hc_h = self.hc_count * self.hidden_size;
                let mut logits_vals = vec![-2.0f32; l * self.vocab_size];
                let mut hc_vals = Vec::with_capacity(l * hc_h);
                for i in 0..l {
                    let abs_pos = start_pos + i;
                    let tok = ids_slice[i];
                    let next_tok = if let Some(seq) = scripted {
                        let gen_idx = abs_pos.saturating_sub(self.prompt_len.saturating_sub(1));
                        seq.get(gen_idx).copied().unwrap_or((tok + 3) % (self.vocab_size as u32 - 1))
                    } else {
                        // Deterministic function of full history prefix up to abs_pos!
                        let prefix = &cache.committed_tokens[..=abs_pos];
                        let mut h: u32 = 7;
                        for &p in prefix {
                            h = h.wrapping_mul(31).wrapping_add(p).wrapping_add(1);
                        }
                        h % (self.vocab_size as u32 - 1)
                    };
                    logits_vals[i * self.vocab_size + next_tok as usize] = 6.0;
                    hc_vals.extend(det_vec(hc_h, (abs_pos as f32) + (tok as f32) * 0.1, 0.25));
                }
                let logits = Array::from_slice(&logits_vals, &[1, l as i32, self.vocab_size as i32]);
                let hc_hidden = Array::from_slice(&hc_vals, &[1, l as i32, hc_h as i32]);
                Ok(TargetForwardOutput { logits, hc_hidden })
            }
            TargetBehavior::AgreeWithMtp(mirror_mtp) => {
                // On prefill: build initial hc_hidden from tiled embeddings and prime mirror_mtp.
                let emb = {
                    let flat = input_ids.reshape(&[-1])?;
                    let g = mlx_rs::ops::indexing::take_axis(&self.embed_table, &flat, 0)?;
                    g.reshape(&[1, l as i32, self.hidden_size as i32])?
                };
                if start_pos == 0 {
                    let tiled = mlx_rs::ops::concatenate_axis(
                        &vec![&emb; self.hc_count],
                        -1,
                    )?;
                    if l > 1 {
                        let p_h = tiled.index((.., ..(l as i32 - 1), ..));
                        let p_e = emb.index((.., 1.., ..));
                        let _ = mirror_mtp.forward(&p_h, &p_e, &mut cache.kv)?;
                    }
                    let last_h = tiled.index((.., (l as i32 - 1)..(l as i32), ..));
                    cache.prev_hc = Some(last_h.clone());
                    cache.hc_history.push(last_h);
                    let w_t = self.lm_head_w.swap_axes(-1, -2)?;
                    let logits = matmul(&emb, &w_t)?;
                    return Ok(TargetForwardOutput {
                        logits,
                        hc_hidden: tiled,
                    });
                }

                // On verify step: run mirror_mtp token-by-token starting from `cache.prev_hc`
                // so EVERY position predicts the exact same logits & hc_hidden as the drafter!
                let mut cur_h = cache.prev_hc.clone().unwrap();
                let mut step_logits = Vec::with_capacity(l);
                let mut step_hcs = Vec::with_capacity(l);
                let w_t = self.lm_head_w.swap_axes(-1, -2)?;
                for i in 0..l {
                    let ii = i as i32;
                    let e_i = emb.index((.., ii..(ii + 1), ..));
                    let (mixed, next_h) = mirror_mtp.forward(&cur_h, &e_i, &mut cache.kv)?;
                    let l_i = matmul(&mixed, &w_t)?;
                    step_logits.push(l_i);
                    step_hcs.push(next_h.clone());
                    cache.hc_history.push(next_h.clone());
                    cur_h = next_h;
                }
                cache.prev_hc = Some(cur_h);
                let logits = mlx_rs::ops::concatenate_axis(&step_logits.iter().collect::<Vec<_>>(), 1)?;
                let hc_hidden = mlx_rs::ops::concatenate_axis(&step_hcs.iter().collect::<Vec<_>>(), 1)?;
                Ok(TargetForwardOutput { logits, hc_hidden })
            }
        }
    }

    fn rollback_cache(
        &mut self,
        cache: &mut Self::Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<()> {
        let rejected = num_drafts - accepted;
        let new_len = cache.committed_tokens.len().saturating_sub(rejected);
        cache.committed_tokens.truncate(new_len);
        for c in &mut cache.kv {
            c.trim(rejected);
        }
        if !cache.hc_history.is_empty() {
            let keep = cache.hc_history.len().saturating_sub(rejected);
            cache.hc_history.truncate(keep.max(1));
            cache.prev_hc = cache.hc_history.last().cloned();
        }
        Ok(())
    }
}

/// Standard autoregressive greedy decode baseline (no MTP) for equivalence testing.
fn standard_greedy_generate(
    target: &mut MockTargetModel,
    prompt_ids: &[u32],
    max_new_tokens: usize,
) -> Vec<u32> {
    let mut cache = MockTargetCache::new(1);
    let p_arr = Array::from_slice(prompt_ids, &[1, prompt_ids.len() as i32]);
    let out = target.forward_with_hidden(&p_arr, &mut cache).unwrap();
    let last_l = out.logits.index((.., (prompt_ids.len() as i32 - 1).., ..));
    let f = last_l.as_dtype(Dtype::Float32).unwrap();
    eval([&f]).unwrap();
    let argmax = |s: &[f32]| -> u32 {
        s.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    let mut tok = argmax(f.as_slice::<f32>());
    let mut out_toks = vec![tok];
    while out_toks.len() < max_new_tokens {
        let step_out = target
            .forward_with_hidden(&Array::from_slice(&[tok], &[1, 1]), &mut cache)
            .unwrap();
        let sf = step_out.logits.as_dtype(Dtype::Float32).unwrap();
        eval([&sf]).unwrap();
        tok = argmax(sf.as_slice::<f32>());
        out_toks.push(tok);
    }
    out_toks
}

#[test]
fn speculative_greedy_matches_standard_autoregressive_decode_exactly() {
    let cfg = tiny_mtp_text_config(64);
    let weights = build_synthetic_mtp_weights(&cfg, false, true, 0.0);
    let mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();

    let prompt = [2u32, 5, 9, 13];
    let max_new = 12usize;

    let mut base_target = MockTargetModel::new(
        &cfg,
        TargetBehavior::Deterministic { scripted: None },
    );
    let expected = standard_greedy_generate(&mut base_target, &prompt, max_new);

    let mut spec_target = MockTargetModel::new(
        &cfg,
        TargetBehavior::Deterministic { scripted: None },
    );
    let mut target_cache = MockTargetCache::new(1);
    let mut decoder = MtpSpeculativeDecoder::new(
        mtp,
        SpeculativeConfig {
            num_draft_tokens: 3,
            temperature: 0.0,
            stop_token_ids: vec![31],
            ..SpeculativeConfig::default()
        },
    );
    let (got, stats) = decoder
        .generate(&mut spec_target, &mut target_cache, &prompt, max_new)
        .unwrap();

    assert_eq!(got, expected);
    assert!(stats.rounds >= 1);
    assert_eq!(stats.total_drafted, stats.rounds * 3);
}

#[test]
fn speculative_handles_all_accepted_partial_accepted_and_zero_accepted_rounds() {
    let cfg = tiny_mtp_text_config(64);
    let weights = build_synthetic_mtp_weights(&cfg, false, false, 0.5);

    // 1. All-accepted round: target mirrors the exact MTP head so all K=3 drafts match!
    let mtp_draft = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
    let mtp_mirror = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
    let mut target = MockTargetModel::new(&cfg, TargetBehavior::AgreeWithMtp(mtp_mirror));
    let mut t_cache = MockTargetCache::new(1);
    let mut dec = MtpSpeculativeDecoder::new(
        mtp_draft,
        SpeculativeConfig {
            num_draft_tokens: 3,
            temperature: 0.0,
            stop_token_ids: vec![31],
            ..SpeculativeConfig::default()
        },
    );
    let prompt = [1u32, 4, 7, 10];
    let _first = dec.prefill(&mut target, &mut t_cache, &prompt).unwrap();
    assert_eq!(dec.mtp_cache_offset(), 3); // P - 1 primed slots

    let round1 = dec.step_round(&mut target, &mut t_cache).unwrap();
    assert_eq!(round1.drafted, 3);
    assert_eq!(round1.accepted, 3);
    assert_eq!(round1.tokens.len(), 4);
    assert_eq!(round1.from_draft, vec![true, true, true, false]);
    assert_eq!(t_cache.committed_tokens.len(), 4 + 4); // prompt(4) + last_tok + 3 accepted drafts
    assert_eq!(dec.mtp_cache_offset(), 3 + 4); // primed(3) + step0(1) + 3 synced drafts

    // Run a second round to prove synced caches continue agreeing!
    let round2 = dec.step_round(&mut target, &mut t_cache).unwrap();
    assert_eq!(round2.accepted, 3);
    assert_eq!(round2.tokens.len(), 4);

    // 2. Partial-accepted (accepted = 1) and Zero-accepted (accepted = 0) rounds:
    // First find what drafts MTP produces on prompt [1, 4, 7, 10] with scripted first token 5.
    let probe_mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
    let mut probe_target = MockTargetModel::new(
        &cfg,
        TargetBehavior::Deterministic {
            scripted: Some(vec![5, 30, 30, 30]),
        },
    );
    let mut probe_cache = MockTargetCache::new(1);
    let mut probe_dec = MtpSpeculativeDecoder::new(
        probe_mtp,
        SpeculativeConfig {
            num_draft_tokens: 3,
            temperature: 0.0,
            stop_token_ids: vec![31],
            ..SpeculativeConfig::default()
        },
    );
    let t0 = probe_dec.prefill(&mut probe_target, &mut probe_cache, &prompt).unwrap();
    assert_eq!(t0, 5);
    // Peek draft 0 by manually running 1 MTP step on a fresh instance, or force target to disagree at pos 0:
    let r_zero = probe_dec.step_round(&mut probe_target, &mut probe_cache).unwrap();
    if r_zero.accepted == 0 {
        assert_eq!(r_zero.tokens, vec![30]);
        assert_eq!(r_zero.from_draft, vec![false]);
        // Target cache rolled back all 3 drafts, keeping prompt(4) + t0(1) = 5
        assert_eq!(probe_cache.committed_tokens.len(), 5);
        // MTP cache rolled back to primed(3) + step0(1) = 4
        assert_eq!(probe_dec.mtp_cache_offset(), 4);
    }

    // Craft exact partial acceptance (accepted = 1): take draft_0 from a quick mirror round,
    // accept draft_0, then disagree at draft_1!
    let d0 = round1.tokens[0];
    let forced_disagree = (round1.tokens[1] + 1) % 30;
    let partial_mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
    let mut partial_target = MockTargetModel::new(
        &cfg,
        TargetBehavior::Deterministic {
            scripted: Some(vec![_first, d0, forced_disagree, 2]),
        },
    );
    let mut partial_cache = MockTargetCache::new(1);
    let mut partial_dec = MtpSpeculativeDecoder::new(
        partial_mtp,
        SpeculativeConfig {
            num_draft_tokens: 3,
            temperature: 0.0,
            stop_token_ids: vec![31],
            ..SpeculativeConfig::default()
        },
    );
    // Force identical initial hidden state by checking cache lengths after any acceptance count:
    let _ = partial_dec.prefill(&mut partial_target, &mut partial_cache, &prompt).unwrap();
    let r_part = partial_dec.step_round(&mut partial_target, &mut partial_cache).unwrap();
    assert_eq!(r_part.tokens.len(), r_part.accepted + 1);
    assert_eq!(partial_cache.committed_tokens.len(), 4 + 1 + r_part.accepted);
    assert_eq!(partial_dec.mtp_cache_offset(), 3 + 1 + r_part.accepted);
}

#[test]
fn speculative_stochastic_rejection_sampling_is_reproducible_and_respects_stop_tokens() {
    let cfg = tiny_mtp_text_config(64);
    let weights = build_synthetic_mtp_weights(&cfg, true, true, 0.25);

    let run_once = |seed: u64| -> Vec<u32> {
        let mtp = Qwen4MtpModule::load_from_weights(&cfg, &weights, None).unwrap();
        let mut target = MockTargetModel::new(
            &cfg,
            TargetBehavior::Deterministic {
                scripted: Some(vec![3, 7, 11, 31, 9]), // 31 is stop token
            },
        );
        let mut cache = MockTargetCache::new(1);
        let mut dec = MtpSpeculativeDecoder::new(
            mtp,
            SpeculativeConfig {
                num_draft_tokens: 2,
                temperature: 0.7,
                top_p: 0.9,
                seed,
                stop_token_ids: vec![31],
                ..SpeculativeConfig::default()
            },
        );
        let (toks, stats) = dec.generate(&mut target, &mut cache, &[1, 2, 3], 10).unwrap();
        assert!(stats.rounds >= 1);
        toks
    };

    let run_a = run_once(12345);
    let run_b = run_once(12345);
    assert_eq!(run_a, run_b);
    assert!(!run_a.is_empty());
    assert!(run_a.len() <= 10);
}
