//! Zero-copy safetensors loader for TP=4 pre-sharded Mistral 5 Flash (`NemoChonk-Flash-422B-MXFP4-TP4`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{error::Exception, Array};

use crate::config::{FfnKind, Mistral5Config, MixerKind};
use crate::dsa::{DsaAttention, DsaIndexer};
use crate::gdp::GdpAttention;
use crate::model::{DecoderBlock, FfnLayer, Mistral5Model, MixerLayer, MtpLayer};
use crate::moe::{DenseFfn, LatentMoe};
use crate::mxfp4::{DenseQuantMode, LinearWeight, Mistral5Kernels};
use crate::wide_res::{WideResidualConn, WideResidualReadout};

#[derive(Clone, Copy)]
enum WeightQuant {
    Bf16,
    Mxfp8,
    AffineQ8,
    AffineQ4,
}

fn wrap_linear(arr: Array, q: WeightQuant) -> Result<LinearWeight, Exception> {
    match q {
        WeightQuant::Bf16 => Ok(LinearWeight::from_bf16(arr)),
        WeightQuant::Mxfp8 => LinearWeight::quantize_mxfp8(&arr),
        WeightQuant::AffineQ8 => LinearWeight::quantize_affine_q8(&arr),
        WeightQuant::AffineQ4 => LinearWeight::quantize_affine_q4(&arr),
    }
}

fn load_st_map(path: &Path) -> Result<HashMap<String, Array>, Exception> {
    Array::load_safetensors(path).map_err(|e| {
        Exception::custom(format!("failed to load safetensors {}: {e}", path.display()))
    })
}

fn take(map: &mut HashMap<String, Array>, key: &str) -> Result<Array, Exception> {
    map.remove(key)
        .ok_or_else(|| Exception::custom(format!("missing tensor key: {key}")))
}

fn load_dsa(
    map: &mut HashMap<String, Array>,
    prefix: &str,
    cfg: &Mistral5Config,
    world_size: i32,
    has_indexer: bool,
    q: WeightQuant,
) -> Result<DsaAttention, Exception> {
    let mut qkv_proj = take(map, &format!("{prefix}.qkv_proj.weight"))?;
    let wo = take(map, &format!("{prefix}.wo.weight"))?;
    let indexer = if has_indexer {
        let wk_weights = take(map, &format!("{prefix}.indexer.wk_weights.weight"))?;
        qkv_proj = mlx_rs::ops::concatenate_axis(&[&qkv_proj, &wk_weights], 0)?;
        Some(DsaIndexer {
            q_input_norm_w: take(map, &format!("{prefix}.indexer.q_input_norm.weight"))?,
            q_input_norm_b: take(map, &format!("{prefix}.indexer.q_input_norm.bias"))?,
            wq_b: wrap_linear(take(map, &format!("{prefix}.indexer.wq_b.weight"))?, q)?,
            k_norm_w: take(map, &format!("{prefix}.indexer.k_norm.weight"))?,
            k_norm_b: take(map, &format!("{prefix}.indexer.k_norm.bias"))?,
            n_heads: cfg.params.dsa.n_heads,
            head_dim: cfg.params.dsa.head_dim,
            topk: cfg.params.dsa.topk,
            norm_eps: cfg.params.dsa.norm_eps,
        })
    } else {
        None
    };
    let head_dim = cfg.params.head_dim;
    Ok(DsaAttention {
        qkv_proj: wrap_linear(qkv_proj, q)?,
        wo: wrap_linear(wo, q)?,
        indexer,
        local_q_heads: cfg.params.n_heads / world_size,
        head_dim,
        scale: (head_dim as f32).powf(-0.5),
    })
}

fn load_moe(
    map: &mut HashMap<String, Array>,
    prefix: &str,
    has_shortcut: bool,
    cfg: &Mistral5Config,
    q: WeightQuant,
) -> Result<LatentMoe, Exception> {
    let (shortcut_norm, shortcut_read_logit) = if has_shortcut {
        (
            Some(take(map, &format!("{prefix}.shortcut_norm.weight"))?),
            Some(take(map, &format!("{prefix}.shortcut_read_logit"))?),
        )
    } else {
        (None, None)
    };
    let gate = take(map, &format!("{prefix}.gate.weight"))?;
    Ok(LatentMoe {
        shortcut_norm,
        shortcut_read_logit,
        gate,
        router_biases: take(map, &format!("{prefix}.router_biases"))?,
        down_proj: wrap_linear(take(map, &format!("{prefix}.down_proj.weight"))?, q)?,
        latent_norm: take(map, &format!("{prefix}.latent_norm.weight"))?,
        up_proj: wrap_linear(take(map, &format!("{prefix}.up_proj.weight"))?, q)?,
        shared_w1: wrap_linear(take(map, &format!("{prefix}.shared.w1.weight"))?, q)?,
        shared_w2: wrap_linear(take(map, &format!("{prefix}.shared.w2.weight"))?, q)?,
        experts_w1: take(map, &format!("{prefix}.experts.w1.weight"))?,
        experts_w1_scales: take(map, &format!("{prefix}.experts.w1.scales"))?,
        experts_w2: take(map, &format!("{prefix}.experts.w2.weight"))?,
        experts_w2_scales: take(map, &format!("{prefix}.experts.w2.scales"))?,
        num_experts: cfg.params.moe.num_experts,
        top_k: cfg.params.moe.num_experts_per_tok,
        routed_scale: cfg.params.moe.routed_scale,
        clamp_scale: cfg.params.squared_relu_tanh_clamp_scale,
        norm_eps: cfg.params.norm_eps,
        bias_on_logits: cfg.params.moe.router_bias_space == "logit",
    })
}

/// Load a pre-sharded TP=4 rank directory (e.g. `/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4/rank0`).
pub fn load_model(
    rank_dir: &Path,
    rank: i32,
    world_size: i32,
    load_mtp: bool,
) -> Result<Mistral5Model, Exception> {
    let t0 = Instant::now();
    let cfg = Mistral5Config::from_file(&rank_dir.join("params.json"))
        .map_err(|e| Exception::custom(e))?;
    let kernels = Mistral5Kernels::new()?;
    let dense_mode = DenseQuantMode::from_env();
    let mlp_q = match dense_mode {
        DenseQuantMode::Off => WeightQuant::Bf16,
        DenseQuantMode::Mxfp8Mlp | DenseQuantMode::Mxfp8All => WeightQuant::Mxfp8,
        DenseQuantMode::AffineQ8Mlp | DenseQuantMode::AffineQ8All => WeightQuant::AffineQ8,
        DenseQuantMode::Q4Hybrid | DenseQuantMode::AffineQ4All => WeightQuant::AffineQ4,
    };
    let mixer_q = match dense_mode {
        DenseQuantMode::Mxfp8All => WeightQuant::Mxfp8,
        DenseQuantMode::AffineQ8All | DenseQuantMode::Q4Hybrid => WeightQuant::AffineQ8,
        DenseQuantMode::AffineQ4All => WeightQuant::AffineQ4,
        DenseQuantMode::Off | DenseQuantMode::Mxfp8Mlp | DenseQuantMode::AffineQ8Mlp => {
            WeightQuant::Bf16
        }
    };
    let gdp_wo_q = match std::env::var("MISTRAL5_QUANT_GDP_WO")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "q8" | "1" | "true" => WeightQuant::AffineQ8,
        "q4" => WeightQuant::AffineQ4,
        _ => WeightQuant::Bf16,
    };
    // Draft-only Q4 affine quantization of `mtp.safetensors` projections (100% mathematically lossless
    // because target verify ALWAYS runs the main trunk + exact BF16->FP32 `lm_head`!).
    let use_q4_mtp = std::env::var("MISTRAL5_DRAFT_Q4_MTP")
        .map(|v| v != "0")
        .unwrap_or(true);
    let mtp_q = if use_q4_mtp {
        WeightQuant::AffineQ4
    } else {
        WeightQuant::Bf16
    };

    // 1. Global tensors
    let mut gmap = load_st_map(&rank_dir.join("global.safetensors"))?;
    let embed_tokens = take(&mut gmap, "tok_embeddings.weight")?;
    let norm = take(&mut gmap, "norm.weight")?;
    let wide_readout = WideResidualReadout {
        read_logit: take(&mut gmap, "wide_residual_readout.read_logit")?,
    };
    let lm_head = take(&mut gmap, "output.weight")?;
    drop(gmap);

    // 2. 52 Decoder blocks
    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    let local_gdp_heads = cfg.params.gdp.n_qk_heads / world_size;
    let decay_lb = cfg.params.gdp.decay.lower_bound.unwrap_or(-20.0);

    for spec in &cfg.blocks {
        let bpath = rank_dir.join(format!("block_{:02}.safetensors", spec.block_idx));
        let mut bmap = load_st_map(&bpath)?;
        let attn_norm = take(&mut bmap, "attn_norm.weight")?;
        let attn_conn = WideResidualConn {
            read_logit: take(&mut bmap, "attn_conn.read_logit")?,
            write_logit: take(&mut bmap, "attn_conn.write_logit")?,
            retention_logit: take(&mut bmap, "attn_conn.retention_logit")?,
        };

        let mixer = match spec.mixer {
            MixerKind::Gdp => {
                let wqkv_gate = take(&mut bmap, "gdp.wqkv_gate.weight")?;
                let w_decay_beta = take(&mut bmap, "gdp.w_decay_beta.weight")?;
                let wqkv_gate_db = mlx_rs::ops::concatenate_axis(&[&wqkv_gate, &w_decay_beta], 0)?;
                MixerLayer::Gdp(GdpAttention {
                    wqkv_gate_db: wrap_linear(wqkv_gate_db, mixer_q)?,
                    conv1d_weight: take(&mut bmap, "gdp.conv1d.weight")?,
                    a_log: take(&mut bmap, "gdp.a_log")?,
                    dt_bias: take(&mut bmap, "gdp.dt_bias")?,
                    o_norm_weight: take(&mut bmap, "gdp.o_norm.weight")?,
                    // `gdp.wo` ([5632, 640], 7.2 MB/layer): default exact BF16, or Q8/Q4 via MISTRAL5_QUANT_GDP_WO
                    wo: wrap_linear(take(&mut bmap, "gdp.wo.weight")?, gdp_wo_q)?,
                    local_heads: local_gdp_heads,
                    head_k_dim: cfg.params.gdp.qk_head_dim,
                    head_v_dim: cfg.params.gdp.v_head_dim,
                    num_householder: cfg.params.gdp.num_householder,
                    decay_lower_bound: decay_lb,
                    norm_eps: cfg.params.norm_eps,
                })
            }
            MixerKind::Dsa => MixerLayer::Dsa(load_dsa(
                &mut bmap,
                "dsa",
                &cfg,
                world_size,
                spec.has_indexer,
                mixer_q,
            )?),
        };

        let (ffn_norm, ffn_conn, ffn) = match spec.ffn {
            FfnKind::None => (None, None, FfnLayer::None),
            FfnKind::Dense => {
                let fn_w = take(&mut bmap, "ffn_norm.weight")?;
                let fc = WideResidualConn {
                    read_logit: take(&mut bmap, "ffn_conn.read_logit")?,
                    write_logit: take(&mut bmap, "ffn_conn.write_logit")?,
                    retention_logit: take(&mut bmap, "ffn_conn.retention_logit")?,
                };
                let dense = DenseFfn {
                    w1: wrap_linear(take(&mut bmap, "ffn.w1.weight")?, mlp_q)?,
                    w2: wrap_linear(take(&mut bmap, "ffn.w2.weight")?, mlp_q)?,
                    clamp_scale: cfg.params.squared_relu_tanh_clamp_scale,
                };
                (Some(fn_w), Some(fc), FfnLayer::Dense(dense))
            }
            FfnKind::Moe => {
                let fn_w = take(&mut bmap, "ffn_norm.weight")?;
                let fc = WideResidualConn {
                    read_logit: take(&mut bmap, "ffn_conn.read_logit")?,
                    write_logit: take(&mut bmap, "ffn_conn.write_logit")?,
                    retention_logit: take(&mut bmap, "ffn_conn.retention_logit")?,
                };
                let moe = load_moe(&mut bmap, "moe", true, &cfg, mlp_q)?;
                (Some(fn_w), Some(fc), FfnLayer::Moe(moe))
            }
        };

        blocks.push(DecoderBlock {
            attn_norm,
            attn_conn,
            mixer,
            ffn_norm,
            ffn_conn,
            ffn,
            norm_eps: cfg.params.norm_eps,
        });
    }

    // 3. Optional Sequential Depth-3 MTP layer
    let mtp = if load_mtp && rank_dir.join("mtp.safetensors").exists() {
        let mut mmap = load_st_map(&rank_dir.join("mtp.safetensors"))?;
        let depth = cfg.params.mtp.as_ref().map_or(3, |m| m.depth as usize);
        let dsa = load_dsa(&mut mmap, "mtp.dsa", &cfg, world_size, true, mtp_q)?;
        let moe = load_moe(&mut mmap, "mtp.moe", false, &cfg, mtp_q)?;
        Some(MtpLayer {
            norm_e: take(&mut mmap, "mtp.norm_e.weight")?,
            norm_h: take(&mut mmap, "mtp.norm_h.weight")?,
            linear: wrap_linear(take(&mut mmap, "mtp.linear.weight")?, mtp_q)?,
            norm: take(&mut mmap, "mtp.norm.weight")?,
            attn_norm: take(&mut mmap, "mtp.attn_norm.weight")?,
            ffn_norm: take(&mut mmap, "mtp.ffn_norm.weight")?,
            dsa,
            moe,
            norm_eps: cfg.params.norm_eps,
            depth,
        })
    } else {
        None
    };

    // Optional lossless draft-only Q4 shadow of lm_head for 4x faster MTP draft proposals!
    // Target verification ALWAYS uses exact BF16->FP32 `lm_head`, so output is 100% lossless.
    let use_q4_draft_head = std::env::var("MISTRAL5_DRAFT_Q4_HEAD")
        .map(|v| v != "0")
        .unwrap_or(true);
    let lm_head_draft_q4 = if mtp.is_some() && use_q4_draft_head {
        let (qw, qs, qb) = mlx_rs::ops::quantize(&lm_head, Some(64), Some(4), Some("affine"))?;
        qw.eval()?;
        qs.eval()?;
        qb.eval()?;
        Some((qw, qs, qb))
    } else {
        None
    };

    // Clear temporary BF16 quantization staging buffers immediately
    if dense_mode != DenseQuantMode::Off || (mtp.is_some() && use_q4_mtp) {
        unsafe {
            mlx_sys::mlx_clear_cache();
        }
    }

    if rank == 0 {
        let gdp_wo_str = match gdp_wo_q {
            WeightQuant::AffineQ8 => "q8",
            WeightQuant::AffineQ4 => "q4",
            WeightQuant::Mxfp8 => "mxfp8",
            WeightQuant::Bf16 => "bf16",
        };
        eprintln!(
            "[mistral5] rank {rank}/{world_size} loaded {} blocks (mtp={}, draft_q4_mtp={}, draft_q4_head={}, dense_mxfp8={}, gdp_wo={}) from {} in {:.2}s",
            blocks.len(),
            mtp.is_some(),
            mtp.is_some() && use_q4_mtp,
            lm_head_draft_q4.is_some(),
            dense_mode.as_str(),
            gdp_wo_str,
            rank_dir.display(),
            t0.elapsed().as_secs_f64()
        );
    }

    Ok(Mistral5Model {
        config: cfg,
        embed_tokens,
        blocks,
        wide_readout,
        norm,
        lm_head,
        lm_head_draft_q4,
        mtp,
        kernels,
        world_size,
        rank,
    })
}
