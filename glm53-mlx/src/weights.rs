//! Fast per-rank TP=4 safetensors weight loader for `/Users/Shared/models/GLM-5.3-FP8-TP4/rank{r}/`
//! and single-file unsharded test loader for numerical parity checks.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use crate::attn::{make_indexer, MlaAttention};
use crate::config::Glm53Config;
use crate::fp8::{Fp8Kernels, Fp8Linear, Fp8SwitchLinear};
use crate::idx_score::IdxScoreKernel;
use crate::model::{DecoderLayer, Glm53Model, MtpLayer};
use crate::moe::{make_moe_gate, DenseMlp, MlpLayer, MoeMlp};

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

fn take_fp8_switch(map: &mut HashMap<String, Array>, prefix: &str) -> Result<Fp8SwitchLinear, Exception> {
    let w = take_t(map, &format!("{prefix}.weight"))?;
    let s = take_t(map, &format!("{prefix}.weight_scale_inv"))?.as_dtype(Dtype::Float32)?;
    Ok(Fp8SwitchLinear {
        weight: w,
        scale_inv: s,
    })
}

fn build_decoder_layer(
    cfg: &Glm53Config,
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

    let num_heads_local = cfg.num_attention_heads / world_size;
    let (embed_q, embed_q_t, unembed_out_t) = MlaAttention::unpack_kv_b(
        &kv_b_raw,
        num_heads_local,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
        fp8,
    )?;
    embed_q.eval()?;
    embed_q_t.eval()?;
    unembed_out_t.eval()?;

    let (indexer, wk_opt) = if cfg.is_full_indexer(layer_idx) {
        let wq_b = take_fp8_linear(map, "self_attn.indexer.wq_b")?;
        let wk = take_fp8_linear(map, "self_attn.indexer.wk")?;
        let k_norm_weight = take_bf16(map, "self_attn.indexer.k_norm.weight")?;
        let k_norm_bias = take_bf16(map, "self_attn.indexer.k_norm.bias")?;
        let weights_proj = take_bf16(map, "self_attn.indexer.weights_proj.weight")?;
        let idx = make_indexer(cfg, wq_b, k_norm_weight, k_norm_bias, weights_proj)?;
        (Some(idx), Some(wk))
    } else {
        (None, None)
    };

    let (qkv_a_proj, kv_a_padded_rows) = MlaAttention::fuse_qkv_a(q_a_proj, kv_a_proj_with_mqa, wk_opt)?;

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
        q_lora_rank: cfg.q_lora_rank,
        kv_lora_rank: cfg.kv_lora_rank,
        qk_nope_head_dim: cfg.qk_nope_head_dim,
        qk_rope_head_dim: cfg.qk_rope_head_dim,
        v_head_dim: cfg.v_head_dim,
        scale: cfg.attention_scale(),
        rope_theta: cfg.effective_rope_theta(),
        rope_traditional: cfg.rope_interleave,
    };

    let is_moe = if layer_idx >= cfg.num_hidden_layers {
        cfg.n_routed_experts.is_some()
    } else {
        cfg.is_moe_layer(layer_idx)
    };

    let mlp = if is_moe {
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
        rms_norm_eps: cfg.rms_norm_eps,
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

/// Load a single pre-sharded layer (useful for single-layer microbenchmarks before all 79 layers arrive).
pub fn load_single_layer(
    model_dir: &Path,
    rank: i32,
    world_size: i32,
    layer_idx: usize,
) -> Result<(Glm53Config, DecoderLayer, Fp8Kernels, IdxScoreKernel), Exception> {
    let cfg = Glm53Config::load_from_dir(model_dir).map_err(Exception::custom)?;
    let fp8 = Fp8Kernels::new()?;
    let idx_kernel = IdxScoreKernel::new()?;
    let path = model_dir
        .join(format!("rank{rank}"))
        .join(format!("layer_{layer_idx:02}.safetensors"));
    let mut map = Array::load_safetensors(&path).map_err(|e| Exception::custom(e.to_string()))?;
    let layer = build_decoder_layer(&cfg, layer_idx, &mut map, world_size, &fp8)?;
    Ok((cfg, layer, fp8, idx_kernel))
}

/// Load the full GLM-5.3 TP-sharded model (`global.safetensors` + `layer_00..77` + optional `layer_78` MTP).
pub fn load_model(
    model_dir: &Path,
    rank: i32,
    world_size: i32,
    load_mtp: bool,
) -> Result<Glm53Model, Exception> {
    let t0 = Instant::now();
    let cfg = Glm53Config::load_from_dir(model_dir).map_err(Exception::custom)?;
    let fp8 = Fp8Kernels::new()?;
    let idx_kernel = IdxScoreKernel::new()?;
    let rank_dir = model_dir.join(format!("rank{rank}"));

    // Cap MLX recycle cache to 8 GiB (leaving ~55 GiB headroom on 240 GiB M5 Ultra GPU working set)
    let cache_gb: usize = std::env::var("GLM53_CACHE_LIMIT_GB")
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
    mlx_rs::transforms::eval([&embed_tokens, &norm, &lm_head])?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = rank_dir.join(format!("layer_{l:02}.safetensors"));
        let mut lmap = Array::load_safetensors(&lp).map_err(|e| Exception::custom(e.to_string()))?;
        let layer = build_decoder_layer(&cfg, l, &mut lmap, world_size, &fp8)?;
        // Eagerly fault layer weights into GPU RAM so zero SSD page-faults happen during decode!
        eval_layer_weights(&layer)?;
        layers.push(layer);
        if rank == 0 && ((l + 1) % 16 == 0 || l + 1 == cfg.num_hidden_layers) {
            eprintln!(
                "[rank0] loaded {}/{} main layers ({:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let mtp = if load_mtp && cfg.num_nextn_predict_layers > 0 {
        let mtp_idx = cfg.num_hidden_layers;
        let mp = rank_dir.join(format!("layer_{mtp_idx:02}.safetensors"));
        if mp.exists() {
            let mut mmap = Array::load_safetensors(&mp).map_err(|e| Exception::custom(e.to_string()))?;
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
                rms_norm_eps: cfg.rms_norm_eps,
            })
        } else {
            None
        }
    } else {
        None
    };

    // Wire all loaded model weights permanently into Metal's residency set (capped 16 GiB below
    // max_recommended_working_set_size = 224 GiB on 256 GiB M5 Ultra so macOS retains >= 32 GiB!).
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

    Ok(Glm53Model {
        config: cfg,
        embed_tokens,
        layers,
        norm,
        lm_head,
        mtp,
        fp8,
        idx_kernel,
        world_size,
        rank,
    })
}
