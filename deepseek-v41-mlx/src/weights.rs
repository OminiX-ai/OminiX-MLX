//! Finding tensors in the sharded checkpoint (`model.safetensors.index.json` + `model-*.safetensors`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use mlx_rs::{error::Exception, Array, Dtype};

use crate::{
    attn::{Compressor, Indexer, Rope, SparseAttention, WindowAttention},
    block::{FfnHalf, WindowBlock},
    hc::HyperConnection,
    moe::{MoeLayer, Packed},
};

pub struct Checkpoint {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, HashMap<String, Array>>,
}

fn err(what: impl Into<String>) -> Exception {
    Exception::custom(what.into())
}

impl Checkpoint {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Exception> {
        let dir = dir.as_ref().to_path_buf();
        let index = std::fs::read_to_string(dir.join("model.safetensors.index.json"))
            .map_err(|e| err(format!("cannot read the weight index: {e}")))?;
        let index: serde_json::Value = serde_json::from_str(&index).map_err(|e| err(format!("bad weight index: {e}")))?;
        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| err("weight index has no weight_map"))?
            .iter()
            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
            .collect();
        Ok(Self { dir, weight_map, shards: HashMap::new() })
    }

    /// The tensor as stored. Shards are opened lazily; MLX reads a tensor's bytes when it is first evaluated.
    pub fn tensor(&mut self, name: &str) -> Result<Array, Exception> {
        let shard = self.weight_map.get(name).ok_or_else(|| err(format!("no tensor named {name}")))?.clone();
        if !self.shards.contains_key(&shard) {
            let loaded = Array::load_safetensors(self.dir.join(&shard)).map_err(|e| err(format!("cannot open {shard}: {e:?}")))?;
            self.shards.insert(shard.clone(), loaded);
        }
        self.shards[&shard].get(name).cloned().ok_or_else(|| err(format!("{name} is not in {shard}")))
    }

    pub fn packed(&mut self, prefix: &str, mxfp4: bool) -> Result<Packed, Exception> {
        let weight = self.tensor(&format!("{prefix}.weight"))?;
        let scales = self.tensor(&format!("{prefix}.scales"))?;
        Ok(if mxfp4 { Packed::mxfp4(weight, scales) } else { Packed::mxfp8(weight, scales) })
    }

    /// The mixture-of-experts sublayer of trunk layer `layer`, in the formats the checkpoint ships:
    /// routed experts MXFP4, shared expert MXFP8, router BF16 (widened to float32 as the reference does).
    pub fn moe_layer(&mut self, layer: usize, top_k: i32, route_scale: f32, swiglu_limit: f32) -> Result<MoeLayer, Exception> {
        self.moe_layer_at(&format!("language_model.layers.{layer}.ffn"), top_k, route_scale, swiglu_limit)
    }

    /// `moe_layer` of the sublayer named `p` (a DSpark stage's: 128 experts, top 3).
    pub fn moe_layer_at(&mut self, p: &str, top_k: i32, route_scale: f32, swiglu_limit: f32) -> Result<MoeLayer, Exception> {
        let gate_wt = self.tensor(&format!("{p}.gate.weight"))?.as_dtype(Dtype::Float32)?.t();
        let gate_bias = self.tensor(&format!("{p}.gate.bias"))?.as_dtype(Dtype::Float32)?;
        let routed = [
            self.packed(&format!("{p}.experts.w1"), true)?,
            self.packed(&format!("{p}.experts.w3"), true)?,
            self.packed(&format!("{p}.experts.w2"), true)?,
        ];
        let shared = [
            self.packed(&format!("{p}.shared_experts.w1"), false)?,
            self.packed(&format!("{p}.shared_experts.w3"), false)?,
            self.packed(&format!("{p}.shared_experts.w2"), false)?,
        ];
        Ok(MoeLayer { gate_wt, gate_bias, routed, shared, top_k, route_scale, swiglu_limit })
    }

    /// The second half of trunk block `layer`: hyper-connection mixes, norm, mixture of experts.
    pub fn ffn_half(&mut self, layer: usize) -> Result<FfnHalf, Exception> {
        self.ffn_half_at(&format!("language_model.layers.{layer}"), 6)
    }

    /// `ffn_half` of the layer named `p` with `top_k` experts a token.
    pub fn ffn_half_at(&mut self, p: &str, top_k: i32) -> Result<FfnHalf, Exception> {
        let hc = HyperConnection {
            fn_t: self.tensor(&format!("{p}.hc_ffn_fn"))?.as_dtype(Dtype::Float32)?.t(),
            scale: self.tensor(&format!("{p}.hc_ffn_scale"))?.as_dtype(Dtype::Float32)?,
            base: self.tensor(&format!("{p}.hc_ffn_base"))?.as_dtype(Dtype::Float32)?,
            n: 4,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        };
        Ok(FfnHalf {
            hc,
            norm_weight: self.tensor(&format!("{p}.ffn_norm.weight"))?,
            norm_eps: 1e-20,
            moe: self.moe_layer_at(&format!("{p}.ffn"), top_k, 1.5, 10.0)?,
        })
    }

    /// The n-gram lookup of trunk layer `layer` (1 or 14 in the Flash model): its table stays on disk (or preloads
    /// 1/4 per rank into RAM when `world_size >= 4` and `DSV41_ENGRAM_RAM != 0`).
    pub fn engram(&mut self, layer: usize) -> Result<crate::engram::Engram, Exception> {
        self.engram_for(layer, 1)
    }

    pub fn engram_for(&mut self, layer: usize, world_size: i32) -> Result<crate::engram::Engram, Exception> {
        let p = format!("language_model.layers.{layer}.engram");
        let weight_key = format!("{p}.embed.weight");
        let shard = self.weight_map.get(&weight_key).ok_or_else(|| err(format!("layer {layer} has no Engram table")))?.clone();
        let wkv = self.packed(&format!("{p}.wkv"), false)?;
        let weight = self.tensor(&format!("{p}.q_weight"))?.as_dtype(Dtype::Float32)?.multiply(self.tensor(&format!("{p}.k_weight"))?.as_dtype(Dtype::Float32)?)?;
        let scale_key = format!("{p}.embed.scales");
        // The row-store reader (it holds the table's scales, about 3 GiB, in memory; a decode step's rows each on a
        // thread of their own): the default since 2026-11-27, when it made decoding new text 41% faster than one
        // `pread` a row through the page cache. DSV41_ENGRAM_READER=store[:threads[:store MiB]] sets its options,
        // =pread keeps the first port's reader.
        let choice = std::env::var("DSV41_ENGRAM_READER").unwrap_or_else(|_| "store".to_string());
        let reader = match Ok::<String, ()>(choice) {
            Ok(v) if v.starts_with("store") => {
                let mut parts = v.split(':').skip(1);
                let mut opts = crate::engram_store::ReaderOptions::default();
                if world_size >= 4 && crate::engram_store::ram_on() {
                    opts.store_mb = 0;
                }
                if let Some(t) = parts.next().and_then(|t| t.parse().ok()) {
                    opts.threads = t;
                }
                if let Some(mb) = parts.next().and_then(|t| t.parse().ok()) {
                    opts.store_mb = mb;
                }
                Some(crate::engram_store::RowReader::open(self.dir.join(&shard), &weight_key, &scale_key, opts)?)
            }
            _ => None,
        };
        Ok(crate::engram::Engram {
            table: crate::engram::TableFile::open(self.dir.join(&shard))?,
            reader,
            weight_key,
            scale_key,
            wkv,
            weight,
            dim: 5120,
            copies: 4,
            norm_eps: 1e-20,
        })
    }

    /// The trunk's two ends: the embedding, the final norm and the output head (the head widened to float32 once).
    pub fn ends(&mut self) -> Result<crate::ends::Ends, Exception> {
        let stored = self.tensor("language_model.head.weight")?;
        let head_f32 = stored.as_dtype(Dtype::Float32)?;
        head_f32.eval()?;
        // The head as stored, for the decode-width launch that reads it in bf16 and sums in float32.
        let head16 = if stored.dtype() == Dtype::Bfloat16 {
            let w = stored.contiguous()?;
            w.eval()?;
            Some((crate::fastk::MetalKernel::new("dsv41_gate", &["x", "w"], &["logits"], include_str!("kernels/gate.metal"), "")?, w))
        } else {
            None
        };
        let head_rows = if head16.is_some() { Some(crate::fastk::MetalKernel::new("dsv41_head_rows", &["x", "w"], &["logits"], include_str!("kernels/head_rows.metal"), "")?) } else { None };
        let head_nax = if head16.is_some() { Some(crate::ends::head_nax_kernel()?) } else { None };
        let head_nax_sk = if head16.is_some() { Some(crate::ends::head_nax_sk_kernel()?) } else { None };
        Ok(crate::ends::Ends {
            head16,
            head_rows,
            head_nax,
            head_nax_sk,
            head_fp8: std::sync::OnceLock::new(),
            vocab_lo: 0,
            vocab_shards: 1,
            embed: self.tensor("language_model.embed.weight")?,
            norm_weight: self.tensor("language_model.norm.weight")?,
            head_f32,
            norm_eps: 1e-20,
            copies: 4,
        })
    }

    /// A whole sliding-window block (layer 0 of the Flash model; layer 1 also needs its n-gram lookup).
    pub fn window_block(&mut self, layer: usize) -> Result<WindowBlock, Exception> {
        self.window_block_at(&format!("language_model.layers.{layer}"), 6)
    }

    /// `window_block` of the layer named `p` (a trunk layer, or a DSpark stage `language_model.mtp.{k}`, whose
    /// attention is a window layer's and whose experts are 128, top 3).
    pub fn window_block_at(&mut self, p: &str, top_k: i32) -> Result<WindowBlock, Exception> {
        let attn_hc = HyperConnection {
            fn_t: self.tensor(&format!("{p}.hc_attn_fn"))?.as_dtype(Dtype::Float32)?.t(),
            scale: self.tensor(&format!("{p}.hc_attn_scale"))?.as_dtype(Dtype::Float32)?,
            base: self.tensor(&format!("{p}.hc_attn_base"))?.as_dtype(Dtype::Float32)?,
            n: 4,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        };
        Ok(WindowBlock {
            attn_hc,
            attn_norm_weight: self.tensor(&format!("{p}.attn_norm.weight"))?,
            attn: self.window_attention_at(&format!("{p}.attn"))?,
            ffn: self.ffn_half_at(p, top_k)?,
        })
    }

    /// A whole block of a layer with compressed keys (layers 2 to 39 of the Flash model).
    pub fn sparse_block(&mut self, layer: usize) -> Result<crate::block::SparseBlock, Exception> {
        let p = format!("language_model.layers.{layer}");
        let attn_hc = HyperConnection {
            fn_t: self.tensor(&format!("{p}.hc_attn_fn"))?.as_dtype(Dtype::Float32)?.t(),
            scale: self.tensor(&format!("{p}.hc_attn_scale"))?.as_dtype(Dtype::Float32)?,
            base: self.tensor(&format!("{p}.hc_attn_base"))?.as_dtype(Dtype::Float32)?,
            n: 4,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        };
        Ok(crate::block::SparseBlock {
            attn_hc,
            attn_norm_weight: self.tensor(&format!("{p}.attn_norm.weight"))?,
            attn: self.sparse_attention(layer)?,
            ffn: self.ffn_half(layer)?,
        })
    }

    /// The attention sublayer of a sliding-window layer (compress ratio 0: layers 0 and 1 of the Flash model).
    /// Sizes are the Flash model's: 64 heads of 512, 8 output groups, window 128, 64 rotated values per vector.
    pub fn window_attention(&mut self, layer: usize) -> Result<WindowAttention, Exception> {
        self.window_attention_at(&format!("language_model.layers.{layer}.attn"))
    }

    /// `window_attention` of the sublayer named `p`.
    pub fn window_attention_at(&mut self, p: &str) -> Result<WindowAttention, Exception> {
        let (heads, head_dim, groups) = (64, 512, 8);
        let wo_a = self.tensor(&format!("{p}.wo_a.weight"))?; // [groups * rank, heads * head_dim / groups]
        let rank = wo_a.shape()[0] / groups;
        let wo_a_t = wo_a.as_dtype(Dtype::Float32)?.reshape(&[groups, rank, -1])?.swap_axes(1, 2)?;
        Ok(WindowAttention {
            wq_a: self.packed(&format!("{p}.wq_a"), false)?,
            wq_b: self.packed(&format!("{p}.wq_b"), false)?,
            wkv: self.packed(&format!("{p}.wkv"), false)?,
            wo_b: self.packed(&format!("{p}.wo_b"), false)?,
            wo_a_t,
            wo_a16: { let w = wo_a.as_dtype(Dtype::Bfloat16)?.contiguous()?; w.eval()?; w },
            wo_a8: None,
            inv_periods: None,
            q_norm: self.tensor(&format!("{p}.q_norm.weight"))?,
            kv_norm: self.tensor(&format!("{p}.kv_norm.weight"))?,
            sink: self.tensor(&format!("{p}.attn_sink"))?.as_dtype(Dtype::Float32)?,
            n_heads: heads,
            head_dim,
            o_groups: groups,
            window: 128,
            norm_eps: 1e-20,
            rope: Rope::new(64, 10000.0),
            shards: 1,
        })
    }

    /// The compressor of a key-source layer (2, 8, 14: ratio 2 with a gate; 20: ratio 1).
    pub fn compressor(&mut self, layer: usize, ratio: i32) -> Result<Compressor, Exception> {
        let p = format!("language_model.layers.{layer}.attn.compressor");
        // ratio 1 multiplies in the stream's dtype (bf16), ratio 2 in float32, as the reference does
        let wkv = self.tensor(&format!("{p}.wkv.weight"))?;
        let (wkv_t, wgate_t) = if ratio == 1 {
            (wkv.t(), None)
        } else {
            (wkv.as_dtype(Dtype::Float32)?.t(), Some(self.tensor(&format!("{p}.wgate.weight"))?.as_dtype(Dtype::Float32)?.t()))
        };
        Ok(Compressor { wkv_t, wgate_t, norm_weight: self.tensor(&format!("{p}.norm.weight"))?, ratio, norm_eps: 1e-20 })
    }

    /// The attention sublayer of a compressed-key layer of the Flash model (layers 2-39).
    /// Key sources: 2, 8, 14 (ratio 2) and 20 (ratio 1); index sources: those and 24, 28, 32, 36.
    pub fn sparse_attention(&mut self, layer: usize) -> Result<SparseAttention, Exception> {
        let ratio = if layer < 20 { 2 } else { 1 };
        let mut base = self.window_attention(layer)?;
        // these layers rotate with the long-context variant: theta 160000, original length 65536, factor 16
        base.rope = Rope::new_yarn(64, 160000.0, 65536.0, 16.0, 32.0, 1.0);
        let key_source = [2, 8, 14, 20].contains(&layer);
        let compressor = if key_source { Some(self.compressor(layer, ratio)?) } else { None };
        let indexer = if [2, 8, 14, 20, 24, 28, 32, 36].contains(&layer) {
            let p = format!("language_model.layers.{layer}.attn.indexer");
            Some(Indexer {
                wq_b: self.packed(&format!("{p}.wq_b"), false)?,
                weights_proj_t: self.tensor(&format!("{p}.weights_proj.weight"))?.t(),
                wk_t: if key_source { Some(self.tensor(&format!("{p}.wk.weight"))?.t()) } else { None },
                k_norm: if key_source { Some(self.tensor(&format!("{p}.k_norm.weight"))?) } else { None },
                heads: 32,
                dim: 128,
            })
        } else {
            None
        };
        // the Flash model's candidate blocks (`candidate_source_layer_id` 20, blocks of 8, 2,048 kept)
        let candidate = (layer >= 20 && indexer.is_some()).then_some(crate::attn::Candidate { block: 8, topk_blocks: 2048, source: layer == 20 });
        Ok(SparseAttention { base, compressor, indexer, ratio, index_topk: 512, candidate })
    }
}
