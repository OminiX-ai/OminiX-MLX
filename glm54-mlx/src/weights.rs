//! Fast per-rank TP=4 safetensors loader for `/Users/Shared/models/GLM-5.4-FP8-TP4/rank{r}/`
//! (+ `visual.safetensors`), single-layer loader for safe `glm54-kbench`, and unsharded
//! synthetic checkpoint loader for numerical parity tests.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use crate::attn::{make_indexer, MlaAttention, MropeTables};
use crate::config::Glm54Config;
use crate::fp8::{Fp8Kernels, Fp8Linear, Fp8SwitchLinear};
use crate::glm_loop_ops::{compute_mrope_axes, compute_rope_inv_freq, GlmLoopOps};
use crate::idx_score::IdxScoreKernel;
use crate::model::{DecoderLayer, Glm54Model, LoopDampGate, MtpLayer};
use crate::moe::{make_moe_gate, DenseMlp, MlpLayer, MoeMlp};
use crate::vision::Glm54VisionModel;

fn take_t(map: &mut HashMap<String, Array>, key: &str) -> Result<Array, Exception> {
    map.remove(key)
        .ok_or_else(|| Exception::custom(format!("missing tensor key: {key}")))
}

fn take_bf16(map: &mut HashMap<String, Array>, key: &str) -> Result<Array, Exception> {
    let a = take_t(map, key)?;
    if a.dtype() == Dtype::Bfloat16 {
        Ok(a)
    } else {
        a.as_dtype(Dtype::Bfloat16)
    }
}

fn take_fp8_linear(map: &mut HashMap<String, Array>, prefix: &str) -> Result<Fp8Linear, Exception> {
    let w = take_t(map, &format!("{prefix}.weight"))?;
    let s = take_t(map, &format!("{prefix}.weight_scale_inv"))?.as_dtype(Dtype::Float32)?;
    Ok(Fp8Linear {
        weight: w,
        scale_inv: s,
    })
}

fn take_fp8_switch(
    map: &mut HashMap<String, Array>,
    prefix: &str,
) -> Result<Fp8SwitchLinear, Exception> {
    let w = take_t(map, &format!("{prefix}.weight"))?;
    let s = take_t(map, &format!("{prefix}.weight_scale_inv"))?.as_dtype(Dtype::Float32)?;
    Ok(Fp8SwitchLinear {
        weight: w,
        scale_inv: s,
    })
}

pub fn build_mrope_tables(cfg: &Glm54Config) -> Result<MropeTables, Exception> {
    let rope_dim = cfg.text.qk_rope_head_dim;
    let inv_vec = compute_rope_inv_freq(rope_dim as usize, cfg.effective_rope_theta());
    let ax_vec = compute_mrope_axes(&cfg.mrope_section());
    let inv_freq = Array::from_slice(&inv_vec, &[(rope_dim / 2) as i32]);
    let axis_map = Array::from_slice(&ax_vec, &[(rope_dim / 2) as i32]);
    mlx_rs::transforms::eval([&inv_freq, &axis_map])?;
    Ok(MropeTables {
        inv_freq,
        axis_map,
        rope_dim,
    })
}

pub fn build_decoder_layer(
    cfg: &Glm54Config,
    layer_idx: usize,
    map: &mut HashMap<String, Array>,
    world_size: i32,
    fp8: &Fp8Kernels,
) -> Result<DecoderLayer, Exception> {
    let input_layernorm = take_bf16(map, "input_layernorm.weight")?;
    let post_attention_layernorm = take_bf16(map, "post_attention_layernorm.weight")?;

    let q_a_proj = take_fp8_linear(map, "self_attn.q_a_proj")?;
    let q_a_layernorm = take_bf16(map, "self_attn.q_a_layernorm.weight")?;
    let q_b_proj = take_fp8_linear(map, "self_attn.q_b_proj")?;
    let kv_a_proj_with_mqa = take_fp8_linear(map, "self_attn.kv_a_proj_with_mqa")?;
    let kv_a_layernorm = take_bf16(map, "self_attn.kv_a_layernorm.weight")?;
    let kv_b_raw = take_fp8_linear(map, "self_attn.kv_b_proj")?;
    let o_proj = take_fp8_linear(map, "self_attn.o_proj")?;

    let num_heads_local = cfg.text.num_attention_heads / world_size;
    let (embed_q, embed_q_t, unembed_out_t) = MlaAttention::unpack_kv_b(
        &kv_b_raw,
        num_heads_local,
        cfg.text.qk_nope_head_dim,
        cfg.text.v_head_dim,
        cfg.text.kv_lora_rank,
        fp8,
    )?;
    mlx_rs::transforms::eval([&embed_q, &embed_q_t, &unembed_out_t])?;

    let (indexer, wk_opt) = if cfg.is_full_indexer(layer_idx) {
        let wq_b = take_fp8_linear(map, "self_attn.indexer.wq_b")?;
        let wk = take_fp8_linear(map, "self_attn.indexer.wk")?;
        let k_norm_weight = take_t(map, "self_attn.indexer.k_norm.weight")?;
        let k_norm_bias = take_t(map, "self_attn.indexer.k_norm.bias")?;
        let weights_proj = take_t(map, "self_attn.indexer.weights_proj.weight")?;
        let idx = make_indexer(cfg, wq_b, k_norm_weight, k_norm_bias, weights_proj)?;
        (Some(idx), Some(wk))
    } else {
        (None, None)
    };

    let (qkv_a_proj, kv_a_padded_rows) =
        MlaAttention::fuse_qkv_a(q_a_proj, kv_a_proj_with_mqa, wk_opt)?;

    let self_attn = MlaAttention {
        qkv_a_proj,
        kv_a_padded_rows,
        q_a_layernorm,
        q_b_proj,
        kv_a_layernorm,
        embed_q,
        embed_q_t,
        unembed_out_t,
        o_proj,
        indexer,
        num_heads_local,
        q_lora_rank: cfg.text.q_lora_rank,
        kv_lora_rank: cfg.text.kv_lora_rank,
        qk_nope_head_dim: cfg.text.qk_nope_head_dim,
        qk_rope_head_dim: cfg.text.qk_rope_head_dim,
        v_head_dim: cfg.text.v_head_dim,
        scale: cfg.attention_scale(),
        rms_norm_eps: cfg.text.rms_norm_eps,
        loop_swa_window: cfg.text.loop_swa_window,
    };

    let mlp = if cfg.is_moe_layer(layer_idx) {
        let gate_w = take_t(map, "mlp.gate.weight")?;
        let gate_b = take_t(map, "mlp.gate.e_score_correction_bias")?;
        let gate = make_moe_gate(cfg, gate_w, gate_b)?;
        let switch_gate = take_fp8_switch(map, "mlp.switch_mlp.gate_proj")?;
        let switch_up = take_fp8_switch(map, "mlp.switch_mlp.up_proj")?;
        let switch_down = take_fp8_switch(map, "mlp.switch_mlp.down_proj")?;
        let shared_gate = take_fp8_linear(map, "mlp.shared_experts.gate_proj")?;
        let shared_up = take_fp8_linear(map, "mlp.shared_experts.up_proj")?;
        let shared_down = take_fp8_linear(map, "mlp.shared_experts.down_proj")?;
        MlpLayer::Moe(MoeMlp {
            gate,
            switch_gate,
            switch_up,
            switch_down,
            shared_gate,
            shared_up,
            shared_down,
        })
    } else {
        let gate_proj = take_fp8_linear(map, "mlp.gate_proj")?;
        let up_proj = take_fp8_linear(map, "mlp.up_proj")?;
        let down_proj = take_fp8_linear(map, "mlp.down_proj")?;
        MlpLayer::Dense(DenseMlp {
            gate_proj,
            up_proj,
            down_proj,
        })
    };

    Ok(DecoderLayer {
        input_layernorm,
        post_attention_layernorm,
        self_attn,
        mlp,
        rms_norm_eps: cfg.text.rms_norm_eps,
    })
}

fn eval_layer_weights(layer: &DecoderLayer) -> Result<(), Exception> {
    let mut arrs: Vec<&Array> = vec![
        &layer.input_layernorm,
        &layer.post_attention_layernorm,
        &layer.self_attn.qkv_a_proj.weight,
        &layer.self_attn.qkv_a_proj.scale_inv,
        &layer.self_attn.q_a_layernorm,
        &layer.self_attn.q_b_proj.weight,
        &layer.self_attn.q_b_proj.scale_inv,
        &layer.self_attn.kv_a_layernorm,
        &layer.self_attn.embed_q,
        &layer.self_attn.embed_q_t,
        &layer.self_attn.unembed_out_t,
        &layer.self_attn.o_proj.weight,
        &layer.self_attn.o_proj.scale_inv,
    ];
    if let Some(ref idx) = layer.self_attn.indexer {
        arrs.push(&idx.wq_b.weight);
        arrs.push(&idx.wq_b.scale_inv);
        arrs.push(&idx.k_norm_weight);
        arrs.push(&idx.k_norm_bias);
        arrs.push(&idx.weights_proj_t);
    }
    match &layer.mlp {
        MlpLayer::Dense(d) => {
            arrs.push(&d.gate_proj.weight);
            arrs.push(&d.gate_proj.scale_inv);
            arrs.push(&d.up_proj.weight);
            arrs.push(&d.up_proj.scale_inv);
            arrs.push(&d.down_proj.weight);
            arrs.push(&d.down_proj.scale_inv);
        }
        MlpLayer::Moe(m) => {
            arrs.push(&m.gate.weight_bf16);
            arrs.push(&m.gate.e_score_correction_bias);
            arrs.push(&m.switch_gate.weight);
            arrs.push(&m.switch_gate.scale_inv);
            arrs.push(&m.switch_up.weight);
            arrs.push(&m.switch_up.scale_inv);
            arrs.push(&m.switch_down.weight);
            arrs.push(&m.switch_down.scale_inv);
            arrs.push(&m.shared_gate.weight);
            arrs.push(&m.shared_gate.scale_inv);
            arrs.push(&m.shared_up.weight);
            arrs.push(&m.shared_up.scale_inv);
            arrs.push(&m.shared_down.weight);
            arrs.push(&m.shared_down.scale_inv);
        }
    }
    mlx_rs::transforms::eval(arrs)
}

/// Load a single pre-sharded layer (~2.5 GB RAM — safe for microbenchmarks alongside live workloads).
pub fn load_single_layer(
    model_dir: &Path,
    rank: i32,
    world_size: i32,
    layer_idx: usize,
) -> Result<
    (
        Glm54Config,
        DecoderLayer,
        MropeTables,
        Fp8Kernels,
        IdxScoreKernel,
        GlmLoopOps,
    ),
    Exception,
> {
    let cfg = Glm54Config::load_from_dir(model_dir).map_err(Exception::custom)?;
    let fp8 = Fp8Kernels::new()?;
    let idx_kernel = IdxScoreKernel::new()?;
    let loop_ops = GlmLoopOps::new()?;
    let mrope = build_mrope_tables(&cfg)?;
    let path = model_dir
        .join(format!("rank{rank}"))
        .join(format!("layer_{layer_idx:02}.safetensors"));
    let mut map = Array::load_safetensors(&path).map_err(|e| Exception::custom(e.to_string()))?;
    let layer = build_decoder_layer(&cfg, layer_idx, &mut map, world_size, &fp8)?;
    eval_layer_weights(&layer)?;
    Ok((cfg, layer, mrope, fp8, idx_kernel, loop_ops))
}

/// Load a single-file unsharded synthetic checkpoint (for `glm54-parity` ground-truth tests).
pub fn load_unsharded(
    model_dir: &Path,
    safetensors_file: &str,
    load_mtp: bool,
    load_vision: bool,
) -> Result<Glm54Model, Exception> {
    let cfg = Glm54Config::load_from_dir(model_dir).map_err(Exception::custom)?;
    let fp8 = Fp8Kernels::new()?;
    let idx_kernel = IdxScoreKernel::new()?;
    let loop_ops = GlmLoopOps::new()?;
    let mrope = build_mrope_tables(&cfg)?;

    let mut all = Array::load_safetensors(model_dir.join(safetensors_file))
        .map_err(|e| Exception::custom(e.to_string()))?;

    let embed_tokens = if all.contains_key("model.language_model.embed_tokens.weight") {
        take_bf16(&mut all, "model.language_model.embed_tokens.weight")?
    } else {
        take_bf16(&mut all, "model.embed_tokens.weight")?
    };
    let norm = if all.contains_key("model.language_model.norm.weight") {
        take_bf16(&mut all, "model.language_model.norm.weight")?
    } else {
        take_bf16(&mut all, "model.norm.weight")?
    };
    let lm_head = take_bf16(&mut all, "lm_head.weight")?;

    let mut loop_damp_gates = Vec::with_capacity(cfg.text.loop_cycles);
    for c in 0..cfg.text.loop_cycles {
        let w = take_bf16(&mut all, &format!("loop_region_gate_1_{c}.weight"))?;
        let b = take_bf16(&mut all, &format!("loop_region_gate_1_{c}.bias"))?;
        loop_damp_gates.push(LoopDampGate { weight: w, bias: b });
    }

    let extract_layer = |all: &mut HashMap<String, Array>, idx: usize| -> HashMap<String, Array> {
        let p1 = format!("model.language_model.layers.{idx}.");
        let p2 = format!("model.layers.{idx}.");
        let keys: Vec<String> = all
            .keys()
            .filter(|k| k.starts_with(&p1) || k.starts_with(&p2))
            .cloned()
            .collect();
        let mut sub = HashMap::with_capacity(keys.len());
        for k in keys {
            let v = all.remove(&k).unwrap();
            let short = k
                .strip_prefix(&p1)
                .or_else(|| k.strip_prefix(&p2))
                .unwrap()
                .to_string();
            sub.insert(short, v);
        }
        sub
    };

    let mut layers = Vec::with_capacity(cfg.text.num_hidden_layers);
    for l in 0..cfg.text.num_hidden_layers {
        let mut sub = extract_layer(&mut all, l);
        let layer = build_decoder_layer(&cfg, l, &mut sub, 1, &fp8)?;
        eval_layer_weights(&layer)?;
        layers.push(layer);
    }

    let mtp = if load_mtp && cfg.text.num_nextn_predict_layers > 0 {
        let mtp_idx = cfg.text.num_hidden_layers;
        let mut sub = extract_layer(&mut all, mtp_idx);
        if !sub.is_empty() {
            let enorm = take_bf16(&mut sub, "enorm.weight")?;
            let hnorm = take_bf16(&mut sub, "hnorm.weight")?;
            let eh_proj = take_bf16(&mut sub, "eh_proj.weight")?;
            let shared_head_norm = take_bf16(&mut sub, "shared_head.norm.weight")?;
            let block = build_decoder_layer(&cfg, mtp_idx, &mut sub, 1, &fp8)?;
            eval_layer_weights(&block)?;
            Some(MtpLayer {
                enorm,
                hnorm,
                eh_proj,
                block,
                shared_head_norm,
                rms_norm_eps: cfg.text.rms_norm_eps,
            })
        } else {
            None
        }
    } else {
        None
    };

    let vision = if load_vision {
        if let Some(ref vcfg) = cfg.vision {
            let vkeys: Vec<String> = all
                .keys()
                .filter(|k| k.starts_with("model.visual."))
                .cloned()
                .collect();
            if !vkeys.is_empty() {
                let mut vmap = HashMap::with_capacity(vkeys.len());
                for k in vkeys {
                    let v = all.remove(&k).unwrap();
                    vmap.insert(k.strip_prefix("model.visual.").unwrap().to_string(), v);
                }
                Some(Glm54VisionModel::from_tensor_map(vcfg, &mut vmap)?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(Glm54Model {
        config: cfg,
        embed_tokens,
        layers,
        loop_damp_gates,
        norm,
        lm_head,
        mtp,
        vision,
        mrope,
        fp8,
        idx_kernel,
        loop_ops,
        world_size: 1,
        rank: 0,
    })
}

/// Load full TP=4 pre-sharded GLM-5.4 (`global.safetensors` + `layer_00..77` + optional `layer_78` MTP + `visual.safetensors`).
pub fn load_model(
    model_dir: &Path,
    rank: i32,
    world_size: i32,
    load_mtp: bool,
    load_vision: bool,
) -> Result<Glm54Model, Exception> {
    let t0 = Instant::now();
    let cfg = Glm54Config::load_from_dir(model_dir).map_err(Exception::custom)?;
    let fp8 = Fp8Kernels::new()?;
    let idx_kernel = IdxScoreKernel::new()?;
    let loop_ops = GlmLoopOps::new()?;
    let mrope = build_mrope_tables(&cfg)?;
    let rank_dir = model_dir.join(format!("rank{rank}"));

    let cache_gb: usize = std::env::var("GLM54_CACHE_LIMIT_GB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    unsafe {
        let mut prev = 0usize;
        mlx_sys::mlx_set_cache_limit(&mut prev, cache_gb * 1024 * 1024 * 1024);
    }

    let mut gmap = Array::load_safetensors(rank_dir.join("global.safetensors"))
        .map_err(|e| Exception::custom(e.to_string()))?;
    let embed_tokens = take_bf16(&mut gmap, "model.embed_tokens.weight")?;
    let norm = take_bf16(&mut gmap, "model.norm.weight")?;
    let lm_head = take_bf16(&mut gmap, "lm_head.weight")?;

    let mut loop_damp_gates = Vec::with_capacity(cfg.text.loop_cycles);
    for c in 0..cfg.text.loop_cycles {
        let weight = take_bf16(&mut gmap, &format!("loop_region_gate_1_{c}.weight"))?;
        let bias = take_bf16(&mut gmap, &format!("loop_region_gate_1_{c}.bias"))?;
        mlx_rs::transforms::eval([&weight, &bias])?;
        loop_damp_gates.push(LoopDampGate { weight, bias });
    }
    mlx_rs::transforms::eval([&embed_tokens, &norm, &lm_head])?;

    let mut layers = Vec::with_capacity(cfg.text.num_hidden_layers);
    for l in 0..cfg.text.num_hidden_layers {
        let lp = rank_dir.join(format!("layer_{l:02}.safetensors"));
        let mut lmap = Array::load_safetensors(&lp).map_err(|e| Exception::custom(e.to_string()))?;
        let layer = build_decoder_layer(&cfg, l, &mut lmap, world_size, &fp8)?;
        eval_layer_weights(&layer)?;
        layers.push(layer);
        if rank == 0 && ((l + 1) % 16 == 0 || l + 1 == cfg.text.num_hidden_layers) {
            eprintln!(
                "[rank0] loaded {}/{} main layers ({:.1}s)",
                l + 1,
                cfg.text.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let mtp = if load_mtp && cfg.text.num_nextn_predict_layers > 0 {
        let mtp_idx = cfg.text.num_hidden_layers;
        let mp = rank_dir.join(format!("layer_{mtp_idx:02}.safetensors"));
        if mp.exists() {
            let mut mmap =
                Array::load_safetensors(&mp).map_err(|e| Exception::custom(e.to_string()))?;
            let enorm = take_bf16(&mut mmap, "enorm.weight")?;
            let hnorm = take_bf16(&mut mmap, "hnorm.weight")?;
            let eh_proj = take_bf16(&mut mmap, "eh_proj.weight")?;
            let shared_head_norm = take_bf16(&mut mmap, "shared_head.norm.weight")?;
            let block = build_decoder_layer(&cfg, mtp_idx, &mut mmap, world_size, &fp8)?;
            mlx_rs::transforms::eval([&enorm, &hnorm, &eh_proj, &shared_head_norm])?;
            eval_layer_weights(&block)?;
            if rank == 0 {
                eprintln!(
                    "[rank0] loaded Layer {mtp_idx} MTP ({:.1}s total)",
                    t0.elapsed().as_secs_f64()
                );
            }
            Some(MtpLayer {
                enorm,
                hnorm,
                eh_proj,
                block,
                shared_head_norm,
                rms_norm_eps: cfg.text.rms_norm_eps,
            })
        } else {
            None
        }
    } else {
        None
    };

    let vision = if load_vision {
        let vp = model_dir.join("visual.safetensors");
        if let (Some(ref vcfg), true) = (&cfg.vision, vp.exists()) {
            let v = Glm54VisionModel::load_from_safetensors(vcfg, &vp, "model.visual.")?;
            if rank == 0 {
                eprintln!(
                    "[rank0] loaded 24L Vision Tower ({:.1}s total)",
                    t0.elapsed().as_secs_f64()
                );
            }
            Some(v)
        } else {
            None
        }
    } else {
        None
    };

    // Wire loaded weights into Metal residency set with 16 GiB macOS headroom
    unsafe {
        let max_rec = mlx_sys::mlx_metal_device_info().max_recommended_working_set_size;
        let safe_max = if max_rec > (64usize << 30) {
            max_rec - (16usize << 30)
        } else {
            max_rec
        };
        if safe_max > 0 {
            let mut prev = 0usize;
            mlx_sys::mlx_clear_cache();
            mlx_sys::mlx_set_wired_limit(&mut prev, 0);
            mlx_sys::mlx_set_wired_limit(&mut prev, safe_max);
            if rank == 0 {
                eprintln!(
                    "[rank0] Metal residency wired limit set to {:.1} GiB (max_rec={:.1} GiB)",
                    safe_max as f64 / (1024.0 * 1024.0 * 1024.0),
                    max_rec as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
    }

    Ok(Glm54Model {
        config: cfg,
        embed_tokens,
        layers,
        loop_damp_gates,
        norm,
        lm_head,
        mtp,
        vision,
        mrope,
        fp8,
        idx_kernel,
        loop_ops,
        world_size,
        rank,
    })
}
