//! Native 36-layer `Qwen3-VL-8B` Text Encoder for `Qwen-Image-2.1`.
//!
//! Runs strictly on Rank 0, returning pre-norm `hidden_states[-1][drop_idx..]` `[L_txt, 4096]` BF16
//! (exact match with `QwenImage21Pipeline` and `OminiX-Ascend/tools/qwen_image21`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    fast::ScaledDotProductAttentionMask,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype,
};

const N_LAYERS: usize = 36;
const D: i32 = 4096;
const N_HEADS: i32 = 32;
const N_KV: i32 = 8;
const HD: i32 = 128;
const ROPE_THETA: f32 = 5_000_000.0;
const EPS: f32 = 1e-6;

struct Q8Linear {
    w: Array,
    scales: Array,
    biases: Array,
}

impl Q8Linear {
    fn from_bf16_nk(w_nk: &Array) -> Result<Self, Exception> {
        let (w, scales, biases) = mlx_rs::ops::quantize(w_nk, 64, 8, None)?;
        mlx_rs::transforms::eval([&w, &scales, &biases])?;
        Ok(Self { w, scales, biases })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        mlx_rs::ops::quantized_matmul(x, &self.w, &self.scales, &self.biases, true, 64, 8, None)
    }
}

struct TeLayer {
    in_ln_w: Array,
    post_ln_w: Array,
    q_norm_w: Array,
    k_norm_w: Array,
    qkv: Q8Linear,
    o: Q8Linear,
    gu: Q8Linear,
    dn: Q8Linear,
}

pub struct Qwen3VLTextEncoder {
    tokenizer: tokenizers::Tokenizer,
    drop_idx: usize,
    embed_tokens: Array, // [vocab, 4096] BF16
    layers: Vec<TeLayer>,
}

fn load_te_weights(dir: &Path) -> Result<HashMap<String, Array>, Exception> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Array::load_safetensors(&single)
            .map_err(|e| Exception::custom(format!("load {}: {e}", single.display())));
    }
    let idx_path = dir.join("model.safetensors.index.json");
    let raw = std::fs::read_to_string(&idx_path)
        .map_err(|e| Exception::custom(format!("read {}: {e}", idx_path.display())))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| Exception::custom(format!("parse index: {e}")))?;
    let wm = val["weight_map"]
        .as_object()
        .ok_or_else(|| Exception::custom("missing weight_map"))?;
    let mut files: Vec<String> = wm
        .values()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    files.sort();
    files.dedup();
    let mut all = HashMap::new();
    for f in files {
        let p = dir.join(&f);
        let m = Array::load_safetensors(&p)
            .map_err(|e| Exception::custom(format!("load {}: {e}", p.display())))?;
        all.extend(m);
    }
    Ok(all)
}

fn get_bf16(weights: &HashMap<String, Array>, k: &str) -> Result<Array, Exception> {
    let a = weights
        .get(k)
        .ok_or_else(|| Exception::custom(format!("missing text_encoder weight: {k}")))?;
    if a.dtype() == Dtype::Bfloat16 {
        Ok(a.clone())
    } else {
        a.as_dtype(Dtype::Bfloat16)
    }
}

impl Qwen3VLTextEncoder {
    pub fn load(model_dir: &Path) -> Result<Self, Exception> {
        let t0 = Instant::now();
        let tok_path = model_dir.join("processor/tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| Exception::custom(format!("load tokenizer {}: {e}", tok_path.display())))?;

        let sys_prefix = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
        let drop_idx = tokenizer
            .encode(sys_prefix, false)
            .map_err(|e| Exception::custom(format!("encode sys_prefix: {e}")))?
            .len();

        let weights = load_te_weights(&model_dir.join("text_encoder"))?;
        let embed_tokens = get_bf16(&weights, "model.language_model.embed_tokens.weight")?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for il in 0..N_LAYERS {
            let p = format!("model.language_model.layers.{il}");
            let q = get_bf16(&weights, &format!("{p}.self_attn.q_proj.weight"))?;
            let k = get_bf16(&weights, &format!("{p}.self_attn.k_proj.weight"))?;
            let v = get_bf16(&weights, &format!("{p}.self_attn.v_proj.weight"))?;
            let qkv_nk = concatenate_axis(&[&q, &k, &v], 0)?;
            let qkv = Q8Linear::from_bf16_nk(&qkv_nk)?;
            let o = Q8Linear::from_bf16_nk(&get_bf16(
                &weights,
                &format!("{p}.self_attn.o_proj.weight"),
            )?)?;

            let g = get_bf16(&weights, &format!("{p}.mlp.gate_proj.weight"))?;
            let u = get_bf16(&weights, &format!("{p}.mlp.up_proj.weight"))?;
            let gu_nk = concatenate_axis(&[&g, &u], 0)?;
            let gu = Q8Linear::from_bf16_nk(&gu_nk)?;
            let dn = Q8Linear::from_bf16_nk(&get_bf16(
                &weights,
                &format!("{p}.mlp.down_proj.weight"),
            )?)?;

            let in_ln_w = get_bf16(&weights, &format!("{p}.input_layernorm.weight"))?;
            let post_ln_w = get_bf16(&weights, &format!("{p}.post_attention_layernorm.weight"))?;
            let q_norm_w = get_bf16(&weights, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm_w = get_bf16(&weights, &format!("{p}.self_attn.k_norm.weight"))?;

            mlx_rs::transforms::eval([&in_ln_w, &post_ln_w, &q_norm_w, &k_norm_w])?;
            layers.push(TeLayer {
                in_ln_w,
                post_ln_w,
                q_norm_w,
                k_norm_w,
                qkv,
                o,
                gu,
                dn,
            });
            if (il + 1) % 12 == 0 {
                unsafe { mlx_sys::mlx_clear_cache() };
            }
        }
        mlx_rs::transforms::eval([&embed_tokens])?;
        drop(weights);
        unsafe { mlx_sys::mlx_clear_cache() };
        eprintln!(
            "[qwen3_vl_te] loaded 36L Qwen3-VL-8B Q8 (drop_idx={drop_idx}) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            tokenizer,
            drop_idx,
            embed_tokens,
            layers,
        })
    }

    /// Encode prompt -> `[L_txt, 4096]` BF16 (pre-norm `hidden_states[-1][drop_idx..]`).
    pub fn encode_prompt(&self, prompt: &str) -> Result<Array, Exception> {
        let t0 = Instant::now();
        let clean_p = if prompt.is_empty() { " " } else { prompt };
        let formatted = format!(
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{clean_p}<|im_end|>\n<|im_start|>assistant\n"
        );
        let enc = self
            .tokenizer
            .encode(formatted.as_str(), false)
            .map_err(|e| Exception::custom(format!("tokenize prompt: {e}")))?;
        let ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        let s = ids.len();
        if s <= self.drop_idx {
            return Err(Exception::custom(format!(
                "prompt too short ({s} <= drop_idx={})",
                self.drop_idx
            )));
        }

        let ids_arr = Array::from_slice(&ids, &[s as i32]);
        let mut h = self.embed_tokens.index(&ids_arr).reshape(&[1, s as i32, D])?;
        let scale = (HD as f32).sqrt().recip();

        let mut normed = mlx_rs::fast::rms_norm(&h, &self.layers[0].in_ln_w, EPS)?;
        for i in 0..N_LAYERS {
            let l = &self.layers[i];
            let qkv = l.qkv.forward(&normed)?;
            let (q, k, v) = mlx_rs_core::fused_qkv_qknorm_rope(
                &qkv,
                &l.q_norm_w,
                &l.k_norm_w,
                N_HEADS,
                N_KV,
                HD,
                0,
                ROPE_THETA,
                EPS,
            )?;
            let attn_out = mlx_rs::fast::scaled_dot_product_attention(
                q,
                k,
                v,
                scale,
                ScaledDotProductAttentionMask::Causal,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, s as i32, D])?;
            let o_out = l.o.forward(&attn_out)?;

            let (h_mid, post_normed) =
                mlx_rs_core::fused_residual_rmsnorm(&o_out, &h, &l.post_ln_w, EPS)?;
            let gu = l.gu.forward(&post_normed)?;
            let act = mlx_rs_core::fused_swiglu_split(&gu)?;
            let mlp_out = l.dn.forward(&act)?;

            if i + 1 < N_LAYERS {
                let (next_h, next_normed) = mlx_rs_core::fused_residual_rmsnorm(
                    &mlp_out,
                    &h_mid,
                    &self.layers[i + 1].in_ln_w,
                    EPS,
                )?;
                h = next_h;
                normed = next_normed;
            } else {
                // Qwen-Image-2.1 uses PRE-NORM hidden_states[-1] (no final RMSNorm!)
                h = h_mid.add(&mlp_out)?;
            }
        }

        let out = h
            .index((0, self.drop_idx as i32.., ..))
            .contiguous()?;
        out.eval()?;
        eprintln!(
            "[qwen3_vl_te] encoded prompt -> L_txt={} (total={s}, dropped={}) in {:.1} ms",
            out.shape()[0],
            self.drop_idx,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(out)
    }
}
