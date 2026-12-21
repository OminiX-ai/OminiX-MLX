//! MiniMax-H3 Text Encoder: Qwen3-VL-32B truncated to 50 layers with 4-Mac TP=4 sharding.
//!
//! MiniMax-H3 conditions on the **unnormalized** hidden state after decoder layer 50
//! (`hidden_states[50]`), skipping layers 50..63 and `lm_head`. With TP=4 across 4 Macs,
//! each Mac loads only ~12.5 GB of BF16 weights and runs Q/K/V/O + SwiGLU sharded 4 ways!

use std::path::Path;

use mlx_rs::{
    error::Exception,
    fast::{rms_norm, rope, scaled_dot_product_attention, ScaledDotProductAttentionMask},
    nn::silu,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype,
};

fn apply_mrope_qk(x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
    let orig_dtype = x.dtype();
    let xf = x.as_dtype(Dtype::Float32)?;
    let half = xf.shape()[3] / 2;
    let x1 = xf.index((.., .., .., ..half));
    let x2 = xf.index((.., .., .., half..));
    let neg_x2 = x2.multiply(Array::from_f32(-1.0))?;
    let rot = concatenate_axis(&[&neg_x2, &x1], -1)?;
    let out = xf.multiply(cos)?.add(&rot.multiply(sin)?)?;
    out.as_dtype(orig_dtype)
}

use crate::{
    dist::Dist,
    dit::{LinearT, ShardedCheckpoint},
};

struct Qwen3Layer {
    input_ln: Array,
    post_ln: Array,
    q_proj: LinearT,
    k_proj: LinearT,
    v_proj: LinearT,
    o_proj: LinearT,
    q_norm: Array,
    k_norm: Array,
    gate_proj: LinearT,
    up_proj: LinearT,
    down_proj: LinearT,
    local_q_heads: i32,
    local_kv_heads: i32,
    head_dim: i32,
    rms_eps: f32,
    rope_theta: f32,
    attn_scale: f32,
}

impl Qwen3Layer {
    fn forward(&self, x: &Array, dist: &Dist) -> Result<Array, Exception> {
        self.forward_opt_mrope(x, None, dist)
    }

    fn forward_opt_mrope(
        &self,
        x: &Array,
        mrope: Option<(&Array, &Array)>,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let sh = x.shape();
        let [b, seq, _] = [sh[0], sh[1], sh[2]];

        let h = rms_norm(x, &self.input_ln, self.rms_eps)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape(&[b, seq, self.local_q_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape(&[b, seq, self.local_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape(&[b, seq, self.local_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let q = rms_norm(&q, &self.q_norm, self.rms_eps)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = rms_norm(&k, &self.k_norm, self.rms_eps)?.transpose_axes(&[0, 2, 1, 3])?;

        let (q, k) = if let Some((cos, sin)) = mrope {
            (apply_mrope_qk(&q, cos, sin)?, apply_mrope_qk(&k, cos, sin)?)
        } else {
            (
                rope(&q, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?,
                rope(&k, self.head_dim, false, Some(self.rope_theta), 1.0, 0, None)?,
            )
        };

        let mask = if seq > 1 {
            Some(ScaledDotProductAttentionMask::Causal)
        } else {
            None
        };
        let attn = scaled_dot_product_attention(q, k, v, self.attn_scale, mask)?;
        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, seq, self.local_q_heads * self.head_dim])?;
        let o_part = self.o_proj.forward(&attn_flat)?;
        let o = dist.all_sum(&o_part)?;
        let x = x.add(&o)?;

        let h2 = rms_norm(&x, &self.post_ln, self.rms_eps)?;
        let g = silu(&self.gate_proj.forward(&h2)?)?;
        let u = self.up_proj.forward(&h2)?;
        let d_part = self.down_proj.forward(&g.multiply(&u)?)?;
        let d = dist.all_sum(&d_part)?;
        x.add(&d)
    }
}

pub struct Qwen3VLTextEncoder {
    embed_tokens: Array,
    layers: Vec<Qwen3Layer>,
    tokenizer: tokenizers::Tokenizer,
}

impl Qwen3VLTextEncoder {
    /// Load ONLY layers `0..num_layers` (default 50 of 64) sharded TP=`dist.world()`.
    pub fn load(model_dir: impl AsRef<Path>, num_layers: usize, dist: &Dist) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| Exception::custom(format!("read text_encoder config: {e}")))?,
        )
        .map_err(|e| Exception::custom(format!("parse text_encoder config: {e}")))?;
        let tc = &cfg["text_config"];
        let q_heads = tc["num_attention_heads"].as_u64().unwrap_or(64) as usize;
        let kv_heads = tc["num_key_value_heads"].as_u64().unwrap_or(8) as usize;
        let head_dim = tc["head_dim"].as_u64().unwrap_or(128) as usize;
        let inter = tc["intermediate_size"].as_u64().unwrap_or(25600) as usize;
        let rms_eps = tc["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = tc["rope_theta"].as_f64().unwrap_or(5_000_000.0) as f32;

        let rank = dist.rank();
        let world = dist.world();
        assert_eq!(q_heads % world, 0);
        assert_eq!(kv_heads % world, 0);
        assert_eq!(inter % world, 0);

        let lq = q_heads / world;
        let lkv = kv_heads / world;
        let linter = inter / world;

        let mut ckpt = ShardedCheckpoint::open(dir)?;
        let embed_tokens = ckpt.tensor("model.language_model.embed_tokens.weight")?;
        embed_tokens.eval()?;

        // Track last layer reading each shard so every shard is read from SSD ONCE!
        let mut last_use_shard: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for i in 0..num_layers {
            let p = format!("model.language_model.layers.{i}");
            for suffix in &[
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                if let Some(sh) = ckpt.shard_of(&format!("{p}.{suffix}")) {
                    last_use_shard.insert(sh.to_string(), i);
                }
            }
        }

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("model.language_model.layers.{i}");
            let q_lo = (rank * lq * head_dim) as i32;
            let q_hi = ((rank + 1) * lq * head_dim) as i32;
            let kv_lo = (rank * lkv * head_dim) as i32;
            let kv_hi = ((rank + 1) * lkv * head_dim) as i32;
            let m_lo = (rank * linter) as i32;
            let m_hi = ((rank + 1) * linter) as i32;

            let qw = ckpt.tensor(&format!("{p}.self_attn.q_proj.weight"))?.index(q_lo..q_hi);
            let kw = ckpt.tensor(&format!("{p}.self_attn.k_proj.weight"))?.index(kv_lo..kv_hi);
            let vw = ckpt.tensor(&format!("{p}.self_attn.v_proj.weight"))?.index(kv_lo..kv_hi);
            let ow = ckpt.tensor(&format!("{p}.self_attn.o_proj.weight"))?.index((.., q_lo..q_hi));
            let gw = ckpt.tensor(&format!("{p}.mlp.gate_proj.weight"))?.index(m_lo..m_hi);
            let uw = ckpt.tensor(&format!("{p}.mlp.up_proj.weight"))?.index(m_lo..m_hi);
            let dw = ckpt.tensor(&format!("{p}.mlp.down_proj.weight"))?.index((.., m_lo..m_hi));

            let layer = Qwen3Layer {
                input_ln: ckpt.tensor(&format!("{p}.input_layernorm.weight"))?,
                post_ln: ckpt.tensor(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: LinearT::from_weight_bias(qw, None, None)?,
                k_proj: LinearT::from_weight_bias(kw, None, None)?,
                v_proj: LinearT::from_weight_bias(vw, None, None)?,
                o_proj: LinearT::from_weight_bias(ow, None, None)?,
                q_norm: ckpt.tensor(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: ckpt.tensor(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: LinearT::from_weight_bias(gw, None, None)?,
                up_proj: LinearT::from_weight_bias(uw, None, None)?,
                down_proj: LinearT::from_weight_bias(dw, None, None)?,
                local_q_heads: lq as i32,
                local_kv_heads: lkv as i32,
                head_dim: head_dim as i32,
                rms_eps,
                rope_theta,
                attn_scale: (head_dim as f32).powf(-0.5),
            };
            mlx_rs::transforms::eval([
                &layer.q_proj.w_t,
                &layer.k_proj.w_t,
                &layer.v_proj.w_t,
                &layer.o_proj.w_t,
                &layer.gate_proj.w_t,
                &layer.up_proj.w_t,
                &layer.down_proj.w_t,
            ])?;
            layers.push(layer);
            let done_shards: Vec<String> = last_use_shard
                .iter()
                .filter_map(|(sh, &last)| if last == i { Some(sh.clone()) } else { None })
                .collect();
            for sh in done_shards {
                ckpt.evict_shard(&sh);
            }
        }
        ckpt.clear_cache();

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| Exception::custom(format!("load tokenizer {}: {e}", tok_path.display())))?;

        Ok(Self { embed_tokens, layers, tokenizer })
    }

    /// Encode text prompt verbatim (no special tokens, matching MiniMax-H3) -> `[L, 5120]` BF16 unnormalized.
    pub fn encode_prompt(&self, prompt: &str, dist: &Dist) -> Result<(Array, Vec<i32>), Exception> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Exception::custom(format!("tokenize failed: {e}")))?;
        let ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
        let len = ids.len();
        let ids_arr = Array::from_slice(&ids, &[len as i32]);
        let mut h = self.embed_tokens.take_axis(&ids_arr, 0)?.reshape(&[1, len as i32, -1])?;
        for layer in &self.layers {
            h = layer.forward(&h, dist)?;
        }
        let out = h.reshape(&[len as i32, -1])?;
        out.eval()?;
        let tags = vec![crate::packing::TAG_TEXT; len];
        Ok((out, tags))
    }

    /// Encode a multimodal FL2VA request (text + pre-encoded Qwen3-VL vision embeddings +
    /// 3-layer DeepStack residuals + exact interleaved 3D M-RoPE) across all TP ranks -> `[L, 5120]` BF16.
    pub fn encode_multimodal(
        &self,
        input_ids: &Array,
        visual_mask: &Array,
        vision_scattered: &Array,
        deepstack: &[Array],
        mrope_cos: &Array,
        mrope_sin: &Array,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let seq = input_ids.shape()[0];
        let base_emb = self.embed_tokens.take_axis(input_ids, 0)?; // [seq, 5120] bf16
        let vis_f = visual_mask.as_dtype(Dtype::Float32)?.reshape(&[seq, 1])?;
        let keep_text = Array::from_f32(1.0)
            .subtract(&vis_f)?
            .as_dtype(base_emb.dtype())?;
        let mut h = base_emb
            .multiply(&keep_text)?
            .add(&vision_scattered.as_dtype(base_emb.dtype())?)?
            .reshape(&[1, seq, -1])?;
        for (idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward_opt_mrope(&h, Some((mrope_cos, mrope_sin)), dist)?;
            if idx < deepstack.len() {
                let ds = deepstack[idx]
                    .as_dtype(h.dtype())?
                    .reshape(&[1, seq, -1])?;
                h = h.add(&ds)?;
            }
            if (idx + 1) % 5 == 0 {
                h.eval()?;
            }
        }
        let out = h.reshape(&[seq, -1])?;
        out.eval()?;
        Ok(out)
    }
}
