//! Mistral 5 DSA Sparse MQA Attention (`32` Q heads -> `8`/rank, `1` KV head, `head_dim=256`, NoPE)
//! + Lightning Indexer (`8` heads, `head_dim=128`, `topk=2048`, LayerNorm).
//! Optimizations:
//!   - Fused `qkv_idx_proj = [wq_local, wk, wv, idx_wk, idx_weights]` -> single GEMM when indexer is present!
//!   - Native FlashAttention (`fast_sdpa`) for sparse MQA when `p0 >= topk` (zero score materialization!).

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::DsaCache;
use crate::dist::{maybe_all_sum, Group};
use crate::fastk::Launch;
use crate::mxfp4::{fast_layer_norm, fast_sdpa, LinearWeight, Mistral5Kernels};

pub struct DsaIndexer {
    pub q_input_norm_w: Array, // [D] BF16
    pub q_input_norm_b: Array, // [D] BF16
    pub wq_b: LinearWeight,    // [1024, D] (8 * 128)
    pub k_norm_w: Array,       // [128] BF16
    pub k_norm_b: Array,       // [128] BF16
    pub n_heads: i32,          // 8
    pub head_dim: i32,         // 128
    pub topk: i32,             // 2048
    pub norm_eps: f32,         // 1e-6
}

impl DsaIndexer {
    /// Update indexer K cache using pre-projected `(k_raw [T, 128], w_raw [T, 8])` and compute
    /// top-k causal indices `[T, topk]` when `total_len > topk`.
    pub fn forward_with_kw(
        &self,
        hidden_states: &Array,
        k_raw: &Array,
        w_raw: &Array,
        cache: &mut DsaCache,
        kernels: &Mistral5Kernels,
    ) -> Result<Option<Array>, Exception> {
        let t = hidden_states.shape()[0];
        let p0 = cache.offset;

        let k_normed = fast_layer_norm(k_raw, &self.k_norm_w, &self.k_norm_b, self.norm_eps)?;
        cache.append_indexer_k(&k_normed)?;
        let n_keys = cache.offset + t;

        if n_keys <= self.topk {
            return Ok(None);
        }

        // Project Q (only needed when n_keys > topk!)
        let q_in = fast_layer_norm(
            hidden_states,
            &self.q_input_norm_w,
            &self.q_input_norm_b,
            self.norm_eps,
        )?;
        let q = mlx_rs::ops::contiguous(
            &self
                .wq_b
                .matmul(&q_in)?
                .reshape(&[t, self.n_heads, self.head_dim])?,
        )?;
        let keys = mlx_rs::ops::contiguous(&cache.indexer_k_slice(n_keys)?)?;
        let w_c = mlx_rs::ops::contiguous(w_raw)?;

        // Fused Metal Lightning Indexer scoring -> [T, n_keys] F32
        let meta = Array::from_slice(&[p0], &[1]);
        let n_grid = ((n_keys + 3) / 4) * 4;
        let outs = kernels.dsa_indexer.apply(
            &[&q, &keys, &w_c, &meta],
            &Launch {
                outputs: &[(&[t, n_keys], Dtype::Float32)],
                grid: [32, n_grid, t],
                threadgroup: [32, 4, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let scores = &outs[0]; // [T, n_keys] F32

        // Select top-k highest-scoring key positions
        let neg_scores = scores.negative()?;
        let part = mlx_rs::ops::argpartition_axis(&neg_scores, self.topk - 1, -1)?;
        let topk_idx = mlx_rs::ops::contiguous(&part.index((.., ..self.topk)))?;
        Ok(Some(topk_idx))
    }
}

pub struct DsaAttention {
    /// Fused `[wq_local, wk, wv]` (or `[wq_local, wk, wv, idx_wk, idx_weights]` when `indexer.is_some()`).
    pub qkv_proj: LinearWeight,
    /// `[D, local_q_heads * 256]`
    pub wo: LinearWeight,
    pub indexer: Option<DsaIndexer>,
    pub local_q_heads: i32, // 8
    pub head_dim: i32,      // 256
    pub scale: f32,         // 1 / sqrt(256) = 0.0625
}

impl DsaAttention {
    /// Per-slot stateful attention core on pre-projected `proj: [T, qkv_idx_dim]`,
    /// returning `attn_out: [T, local_q_heads * head_dim]` BF16.
    fn forward_core(
        &self,
        hidden_states: &Array,
        proj: &Array,
        cache: &mut DsaCache,
        kernels: &Mistral5Kernels,
    ) -> Result<Array, Exception> {
        let t = hidden_states.shape()[0];
        let q_dim = self.local_q_heads * self.head_dim;
        let kv_dim = self.head_dim;
        let qkv_end = q_dim + 2 * kv_dim;
        let p0 = cache.offset;

        let q = proj
            .index((.., ..q_dim))
            .reshape(&[t, self.local_q_heads, self.head_dim])?;
        let k = proj.index((.., q_dim..q_dim + kv_dim)); // [T, 256]
        let v = proj.index((.., q_dim + kv_dim..qkv_end)); // [T, 256]

        // 2. Indexer (updates indexer K cache and returns top-k indices if seq_len > 2048)
        let topk_opt = if let Some(idx) = &self.indexer {
            let k_idx_raw = proj.index((.., qkv_end..qkv_end + idx.head_dim));
            let w_idx_raw =
                proj.index((.., qkv_end + idx.head_dim..qkv_end + idx.head_dim + idx.n_heads));
            idx.forward_with_kw(hidden_states, &k_idx_raw, &w_idx_raw, cache, kernels)?
        } else {
            None
        };

        // 3. Append K, V to cache
        let (k_all, v_all) = cache.append_kv(&k, &v)?; // [N, 256] each; advances cache.offset by t
        let n_keys = cache.offset;

        // 4. Attention
        if let Some(topk_idx) = topk_opt {
            // Sparse MQA over top-k selected keys!
            let topk_val = topk_idx.shape()[1];
            const Q_CHUNK: i32 = 64;
            let mut parts: Vec<Array> = Vec::new();
            let mut start = 0i32;
            while start < t {
                let end = (start + Q_CHUNK).min(t);
                let chunk_t = end - start;
                let q_c = q.index((start..end, .., ..)); // [C, H, 256]
                let idx_c = topk_idx.index((start..end, ..)); // [C, K_top]
                let flat_idx = idx_c.reshape(&[chunk_t * topk_val])?;
                let k_sel = k_all
                    .take_axis(&flat_idx, 0)?
                    .reshape(&[chunk_t, topk_val, self.head_dim])?;
                let v_sel = v_all
                    .take_axis(&flat_idx, 0)?
                    .reshape(&[chunk_t, topk_val, self.head_dim])?;

                let p0_chunk = p0 + start;
                let out_c = if p0_chunk >= topk_val {
                    let q4 = q_c.reshape(&[chunk_t, self.local_q_heads, 1, self.head_dim])?;
                    let k4 = k_sel.reshape(&[chunk_t, 1, topk_val, self.head_dim])?;
                    let v4 = v_sel.reshape(&[chunk_t, 1, topk_val, self.head_dim])?;
                    fast_sdpa(&q4, &k4, &v4, self.scale, false)?
                        .reshape(&[chunk_t, self.local_q_heads, self.head_dim])?
                } else {
                    let q_pos = mlx_rs::ops::arange::<_, i32>(p0_chunk, p0_chunk + chunk_t, 1)?
                        .reshape(&[chunk_t, 1, 1])?;
                    let k_pos = idx_c
                        .as_dtype(Dtype::Int32)?
                        .reshape(&[chunk_t, 1, topk_val])?;
                    let valid = k_pos.le(&q_pos)?;

                    let scores = mlx_rs::ops::matmul(
                        &q_c.as_dtype(Dtype::Float32)?,
                        &k_sel
                            .transpose_axes(&[0, 2, 1])?
                            .as_dtype(Dtype::Float32)?,
                    )?
                    .multiply(Array::from_f32(self.scale))?;
                    let neg_inf = Array::from_f32(f32::NEG_INFINITY);
                    let masked = mlx_rs::ops::r#where(&valid, &scores, &neg_inf)?;
                    let probs = mlx_rs::ops::softmax_axis(&masked, -1, Some(true))?
                        .as_dtype(Dtype::Bfloat16)?;
                    mlx_rs::ops::matmul(&probs, &v_sel)?
                };
                parts.push(out_c);
                start = end;
            }
            if parts.len() == 1 {
                parts.pop().unwrap().reshape(&[t, q_dim])
            } else {
                let refs: Vec<&Array> = parts.iter().collect();
                mlx_rs::ops::concatenate_axis(&refs, 0)?.reshape(&[t, q_dim])
            }
        } else {
            let q4 = q
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[1, self.local_q_heads, t, self.head_dim])?;
            let k4 = k_all.reshape(&[1, 1, n_keys, self.head_dim])?;
            let v4 = v_all.reshape(&[1, 1, n_keys, self.head_dim])?;
            let out4 = fast_sdpa(&q4, &k4, &v4, self.scale, t > 1)?; // [1, H, T, 256]
            out4.reshape(&[self.local_q_heads, t, self.head_dim])?
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[t, q_dim])
        }
    }

    pub fn forward(
        &self,
        hidden_states: &Array,
        cache: &mut DsaCache,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let proj = self.qkv_proj.matmul(hidden_states)?;
        let attn_out = self.forward_core(hidden_states, &proj, cache, kernels)?;
        let out = self.wo.matmul(&attn_out)?;
        maybe_all_sum(group, out)
    }

    /// Continuous-batching forward for `B` concurrent slots packed along axis 0 (`x_packed: [sum(t_i), D]`).
    /// Streams `qkv_proj` and `wo` weights ONCE for all `B` slots and shares ONE TP all-sum!
    pub fn forward_batch(
        &self,
        x_packed: &Array,
        caches: &mut [&mut DsaCache],
        token_counts: &[i32],
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        if caches.len() == 1 {
            return self.forward(x_packed, caches[0], kernels, group);
        }
        let proj_all = self.qkv_proj.matmul(x_packed)?;
        let mut outs = Vec::with_capacity(caches.len());
        let mut off = 0i32;
        for (i, c) in caches.iter_mut().enumerate() {
            let ti = token_counts[i];
            let h_sub = x_packed.index((off..off + ti, ..));
            let p_sub = proj_all.index((off..off + ti, ..));
            outs.push(self.forward_core(&h_sub, &p_sub, c, kernels)?);
            off += ti;
        }
        let refs: Vec<&Array> = outs.iter().collect();
        let attn_all = mlx_rs::ops::concatenate_axis(&refs, 0)?;
        let out = self.wo.matmul(&attn_all)?;
        maybe_all_sum(group, out)
    }
}
