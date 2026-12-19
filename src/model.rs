//! Full GLM-5.3 (`GlmMoeDsaForCausalLM`) model + Layer 78 Multi-Token Prediction (MTP)
//! speculative decoding engine.

use std::time::Instant;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::attn::{fast_rms_norm, MlaAttention};
use crate::cache::ModelCache;
use crate::config::Glm53Config;
use crate::dist::{maybe_all_gather, Group};
use crate::fp8::Fp8Kernels;
use crate::idx_score::IdxScoreKernel;
use crate::moe::MlpLayer;

pub struct DecoderLayer {
    pub input_layernorm: Array,
    pub post_attention_layernorm: Array,
    pub self_attn: MlaAttention,
    pub mlp: MlpLayer,
    pub rms_norm_eps: f32,
}

impl DecoderLayer {
    pub fn forward(
        &self,
        x: &Array,
        cache: &mut crate::cache::LayerCache,
        prev_topk: Option<&Array>,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let normed = fast_rms_norm(x, &self.input_layernorm, self.rms_norm_eps)?;
        let (r, topk_out) = self.self_attn.forward(
            &normed,
            cache,
            prev_topk,
            reuse_topk_override,
            fp8,
            idx_kernel,
            group,
        )?;
        let h = x.add(&r)?;
        let post = fast_rms_norm(&h, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let m = self.mlp.forward(&post, fp8, group)?;
        Ok((h.add(&m)?, topk_out))
    }
}

/// Official GLM-5.3 Layer 78 Multi-Token Prediction (MTP) drafter.
pub struct MtpLayer {
    pub enorm: Array,            // [hidden_size] BF16
    pub hnorm: Array,            // [hidden_size] BF16
    pub eh_proj: Array,          // [hidden_size, 2 * hidden_size] BF16
    pub block: DecoderLayer,     // Full Layer 78 MLA + Indexer + MoE
    pub shared_head_norm: Array, // [hidden_size] BF16
    pub rms_norm_eps: f32,
}

impl MtpLayer {
    /// Forward MTP Layer 78 on `(input_ids [1, L], prev_hidden [1, L, D])`.
    /// Follows official GLM MTP contract:
    ///   eh = eh_proj(cat([enorm(embed(input_ids)), hnorm(prev_hidden)], dim=-1))
    ///   out = shared_head.norm(block(eh))
    /// Returns `(h_mtp_normed [1, L, D], topk_out)` — recycled directly into both `lm_head`
    /// and the next speculative draft step!
    pub fn forward(
        &self,
        embed_tokens: &Array,
        input_ids: &Array,   // [1, L] Int32
        prev_hidden: &Array, // [1, L, D] BF16 (post-norm hidden from main model or prior MTP step)
        mask_pos0: bool,
        cache: &mut crate::cache::LayerCache,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let mut emb = embed_tokens.take_axis(input_ids, 0)?; // [1, L, D]
        if mask_pos0 && cache.offset == 0 {
            let l = input_ids.shape()[1];
            let pos = mlx_rs::ops::arange::<_, i32>(0, l, 1)?.reshape(&[1, l, 1])?;
            let is_nz = pos.ne(Array::from_int(0))?;
            let zero = Array::from_f32(0.0).as_dtype(emb.dtype())?;
            emb = mlx_rs::ops::r#where(&is_nz, &emb, &zero)?;
        }
        let e_n = fast_rms_norm(&emb, &self.enorm, self.rms_norm_eps)?;
        let h_n = fast_rms_norm(prev_hidden, &self.hnorm, self.rms_norm_eps)?;
        let cat = mlx_rs::ops::concatenate_axis(&[&e_n, &h_n], -1)?; // [1, L, 2*D]
        let eh = mlx_rs::ops::matmul(&cat, &self.eh_proj.t())?; // [1, L, D]
        let (h_out, topk) = self.block.forward(
            &eh,
            cache,
            None,
            reuse_topk_override,
            fp8,
            idx_kernel,
            group,
        )?;
        let h_normed = fast_rms_norm(&h_out, &self.shared_head_norm, self.rms_norm_eps)?;
        Ok((h_normed, topk))
    }
}

pub struct Glm53Model {
    pub config: Glm53Config,
    pub embed_tokens: Array, // [vocab_size, hidden_size] BF16
    pub layers: Vec<DecoderLayer>,
    pub norm: Array,         // [hidden_size] BF16
    /// Vocab-sharded `lm_head`: `[vocab_local, hidden_size]` BF16
    pub lm_head: Array,
    pub mtp: Option<MtpLayer>,
    pub fp8: Fp8Kernels,
    pub idx_kernel: IdxScoreKernel,
    pub world_size: i32,
    pub rank: i32,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted_drafts: usize,
    pub mtp_valid_len: usize,
    pub hit_eos: bool,
    pub tokens: Vec<i32>,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        let new_toks = self.prompt_tokens.saturating_sub(self.cached_prompt_tokens);
        if self.prefill_secs > 0.0 {
            new_toks as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    pub fn decode_tps(&self) -> f64 {
        if self.decode_secs > 0.0 && self.generated_tokens > 1 {
            (self.generated_tokens - 1) as f64 / self.decode_secs
        } else {
            0.0
        }
    }

    pub fn mean_accept_len(&self) -> f64 {
        if self.verify_steps > 0 {
            self.generated_tokens.saturating_sub(1) as f64 / self.verify_steps as f64
        } else {
            1.0
        }
    }

    pub fn draft_accept_rate(&self) -> f64 {
        if self.total_drafted > 0 {
            self.total_accepted_drafts as f64 / self.total_drafted as f64
        } else {
            0.0
        }
    }
}

impl Glm53Model {
    pub fn new_cache(&self) -> ModelCache {
        let flags: Vec<bool> = self.layers.iter().map(|l| l.self_attn.indexer.is_some()).collect();
        ModelCache::new(&flags, self.mtp.is_some())
    }

    /// Forward main trunk Layers `0..num_hidden_layers` + final `model.norm`.
    /// Returns post-norm hidden states `[B, L, hidden_size]` (BF16).
    pub fn forward_hidden(
        &self,
        input_ids: &Array, // [B, L] Int32
        cache: &mut ModelCache,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let mut h = self.embed_tokens.take_axis(input_ids, 0)?; // [B, L, D]
        let mut prev_topk: Option<Array> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let (next_h, topk) = layer.forward(
                &h,
                &mut cache.layers[i],
                prev_topk.as_ref(),
                None,
                &self.fp8,
                &self.idx_kernel,
                group,
            )?;
            h = next_h;
            prev_topk = topk;
        }
        fast_rms_norm(&h, &self.norm, self.config.rms_norm_eps)
    }

    /// Compute full-vocab logits `[B, L, vocab_size]` from vocab-sharded `lm_head`.
    pub fn lm_head_logits(
        &self,
        hidden: &Array, // [B, L, D]
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let sh = hidden.shape();
        let b = sh[0];
        let l = sh[1];
        let d = sh[2];
        let m = b * l;
        let h2d = hidden.reshape(&[m, d])?;
        let local_logits = mlx_rs::ops::matmul(&h2d, &self.lm_head.t())?; // [M, V_local]
        let full = if let Some(g) = group {
            if g.size() > 1 {
                if m == 1 {
                    let flat = local_logits.reshape(&[local_logits.shape()[1]])?;
                    let gathered = maybe_all_gather(Some(g), flat)?; // [V]
                    gathered.reshape(&[1, self.config.vocab_size])?
                } else {
                    // Transpose to [V_local, M] so all_gather concatenates along vocab axis 0
                    let t = mlx_rs::ops::contiguous(&local_logits.t())?;
                    let gathered = maybe_all_gather(Some(g), t)?; // [V, M]
                    gathered.t()
                }
            } else {
                local_logits
            }
        } else {
            local_logits
        };
        full.reshape(&[b, l, self.config.vocab_size])
    }

    /// Fast distributed greedy argmax over vocab-sharded `lm_head`, optionally piggybacking
    /// lazy `idx_k` cache evaluations into the EXACT SAME single GPU/RDMA eval (zero extra sync!).
    pub fn lm_head_argmax_with_extras(
        &self,
        hidden: &Array, // [1, L, D]
        extras: &[&Array],
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        let l = hidden.shape()[1];
        let d = hidden.shape()[2];
        let h2d = hidden.reshape(&[l, d])?;
        let local_logits = mlx_rs::ops::matmul(&h2d, &self.lm_head.t())?; // [L, V_local]
        let v_local = self.lm_head.shape()[0];
        let local_ids = mlx_rs::ops::indexing::argmax_axis(&local_logits, -1, false)?
            .as_dtype(Dtype::Int32)?; // [L]
        let local_vals = local_logits
            .take_along_axis(&local_ids.reshape(&[l, 1])?, -1)?
            .reshape(&[l])?
            .as_dtype(Dtype::Float32)?; // [L]

        let out_ids = if let Some(g) = group {
            if g.size() > 1 {
                let global_ids = local_ids.add(Array::from_int(self.rank * v_local))?;
                let all_vals = g.all_gather(&local_vals)?.reshape(&[g.size(), l])?;
                let all_ids = g.all_gather(&global_ids)?.reshape(&[g.size(), l])?;
                let win_rank = mlx_rs::ops::indexing::argmax_axis(&all_vals, 0, false)?; // [L]
                all_ids
                    .take_along_axis(&win_rank.reshape(&[1, l])?, 0)?
                    .reshape(&[l])?
            } else {
                local_ids
            }
        } else {
            local_ids
        };
        let mut to_eval: Vec<&Array> = Vec::with_capacity(1 + extras.len());
        to_eval.push(&out_ids);
        to_eval.extend_from_slice(extras);
        mlx_rs::transforms::eval(to_eval)?;
        Ok(out_ids.as_slice::<i32>().to_vec())
    }

    pub fn lm_head_argmax(
        &self,
        hidden: &Array,
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        self.lm_head_argmax_with_extras(hidden, &[], group)
    }

    /// Forward full model returning logits `[B, L, vocab_size]`.
    pub fn forward(
        &self,
        input_ids: &Array,
        cache: &mut ModelCache,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let h = self.forward_hidden(input_ids, cache, group)?;
        self.lm_head_logits(&h, group)
    }

    /// Prefill prompt (chunked for long prompts >= 1024 to bound peak activation memory),
    /// returning `(first_token, last_hidden [1, 1, D])`.
    pub fn prefill(
        &self,
        prompt: &[i32],
        cache: &mut ModelCache,
        chunk_size: usize,
        need_mtp_prefill: bool,
        group: Option<&Group>,
    ) -> Result<(i32, Array), Exception> {
        self.prefill_suffix(prompt, 0, cache, chunk_size, need_mtp_prefill, group)
    }

    /// Prefill only the uncached suffix `prompt[cached_prefix_len..]` on top of a prefix-valid `cache`.
    /// Requires `cached_prefix_len < prompt.len()`, `cache.offset() >= cached_prefix_len`, and
    /// (when `need_mtp_prefill`) `cache.mtp_offset() >= cached_prefix_len` with exact alignment.
    pub fn prefill_suffix(
        &self,
        prompt: &[i32],
        cached_prefix_len: usize,
        cache: &mut ModelCache,
        chunk_size: usize,
        need_mtp_prefill: bool,
        group: Option<&Group>,
    ) -> Result<(i32, Array), Exception> {
        let n = prompt.len();
        assert!(n > 0 && cached_prefix_len < n);
        cache.truncate_main(cached_prefix_len as i32);
        if need_mtp_prefill {
            cache.truncate_mtp(cached_prefix_len as i32);
        }

        let mut last_h: Option<Array> = None;
        let mut mtp_h_chunks: Vec<Array> = Vec::new();

        let mut pos = cached_prefix_len;
        while pos < n {
            let end = (pos + chunk_size).min(n);
            let chunk = Array::from_slice(&prompt[pos..end], &[1, (end - pos) as i32]);
            let h = self.forward_hidden(&chunk, cache, group)?;
            // Piggyback lazy idx_k caches into the same eval so graphs never accumulate!
            let mut to_eval: Vec<&Array> = Vec::with_capacity(24);
            to_eval.push(&h);
            for c in &cache.layers {
                if let Some(ref ik) = c.idx_k {
                    to_eval.push(ik);
                }
            }
            mlx_rs::transforms::eval(to_eval)?;
            if need_mtp_prefill {
                mtp_h_chunks.push(h.clone());
            }
            let c_len = (end - pos) as i32;
            last_h = Some(h.index((.., (c_len - 1)..c_len, ..)));
            pos = end;
        }

        let last_h = last_h.unwrap();
        let first_tok = self.lm_head_argmax(&last_h, group)?[0];

        // Prefill Layer 78 MTP KV cache for the newly prefilled suffix if MTP is enabled
        if need_mtp_prefill {
            if let (Some(ref mtp), Some(ref mut mtp_cache)) = (&self.mtp, &mut cache.mtp_layer) {
                let suffix_len = n - cached_prefix_len;
                let all_h = if mtp_h_chunks.len() == 1 {
                    mtp_h_chunks.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&Array> = mtp_h_chunks.iter().collect();
                    mlx_rs::ops::concatenate_axis(&refs, 1)?
                };
                // Pair shifted tokens [prompt[cached+1..n], first_tok] with h[cached..n]
                let mut mtp_ids = Vec::with_capacity(suffix_len);
                if cached_prefix_len + 1 < n {
                    mtp_ids.extend_from_slice(&prompt[(cached_prefix_len + 1)..]);
                }
                mtp_ids.push(first_tok);
                let mask_pos0 = std::env::var("GLM53_MTP_MASK_POS0")
                    .map(|v| v == "1")
                    .unwrap_or(false);
                let mut mpos = 0;
                while mpos < suffix_len {
                    let mend = (mpos + chunk_size).min(suffix_len);
                    let m_chunk =
                        Array::from_slice(&mtp_ids[mpos..mend], &[1, (mend - mpos) as i32]);
                    let h_slice = all_h.index((.., mpos as i32..mend as i32, ..));
                    let (mh, _) = mtp.forward(
                        &self.embed_tokens,
                        &m_chunk,
                        &h_slice,
                        mask_pos0 && cached_prefix_len == 0 && mpos == 0,
                        mtp_cache,
                        None,
                        &self.fp8,
                        &self.idx_kernel,
                        group,
                    )?;
                    if let Some(ref ik) = mtp_cache.idx_k {
                        mlx_rs::transforms::eval([&mh, ik])?;
                    } else {
                        mh.eval()?;
                    }
                    mpos = mend;
                }
            }
        }

        Ok((first_tok, last_h))
    }

    /// Start a preemptible decode session (runs prefill suffix + emits first token immediately).
    /// Enables fair round-robin quantum time-slicing across concurrent agent slots with zero HoL stall!
    #[allow(clippy::too_many_arguments)]
    pub fn start_decode_session(
        &self,
        prompt: &[i32],
        mut cache: ModelCache,
        cached_prefix_len: usize,
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        ignore_eos: bool,
        group: Option<&Group>,
    ) -> Result<(DecodeSession, Vec<i32>), Exception> {
        let eos_ids = self.config.eos_token_ids();
        let use_mtp = spec_k > 0 && self.mtp.is_some();

        let t0 = Instant::now();
        let (cur_tok, cur_h) = self.prefill_suffix(
            prompt,
            cached_prefix_len,
            &mut cache,
            chunk_size,
            use_mtp,
            group,
        )?;
        let prefill_secs = t0.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens.min(4096));
        let first_is_eos = !ignore_eos && eos_ids.contains(&cur_tok);
        generated.push(cur_tok);
        let first_stream = if !first_is_eos { vec![cur_tok] } else { Vec::new() };

        let mtp_valid_len = if use_mtp {
            let v = prompt.len().saturating_sub(1);
            cache.truncate_mtp(v as i32);
            v
        } else {
            0
        };
        let finished = first_is_eos || generated.len() >= max_new_tokens;

        Ok((
            DecodeSession {
                cache,
                prompt_len: prompt.len(),
                cached_prompt_tokens: cached_prefix_len,
                max_new_tokens,
                spec_k,
                use_mtp,
                ignore_eos,
                eos_ids,
                cur_tok,
                cur_h,
                generated,
                prefill_secs,
                decode_secs: 0.0,
                verify_steps: 0,
                total_drafted: 0,
                total_accepted_drafts: 0,
                draft_secs_acc: 0.0,
                verify_secs_acc: 0.0,
                mtp_valid_len,
                hit_eos: first_is_eos,
                finished,
                mtp_lazy_pending: false,
            },
            first_stream,
        ))
    }

    /// Generate up to `max_new_tokens` tokens using a fresh cache.
    pub fn generate_greedy(
        &self,
        prompt: &[i32],
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        ignore_eos: bool,
        group: Option<&Group>,
    ) -> Result<GenStats, Exception> {
        let mut cache = self.new_cache();
        self.generate_greedy_with_cache(
            prompt,
            &mut cache,
            0,
            max_new_tokens,
            spec_k,
            chunk_size,
            ignore_eos,
            group,
            |_| {},
        )
    }

    /// Generate up to `max_new_tokens` tokens reusing `cached_prefix_len` tokens already in `cache`,
    /// invoking `on_tokens` with every newly accepted batch of non-EOS tokens for real-time streaming.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_with_cache<F>(
        &self,
        prompt: &[i32],
        cache: &mut ModelCache,
        cached_prefix_len: usize,
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        ignore_eos: bool,
        group: Option<&Group>,
        mut on_tokens: F,
    ) -> Result<GenStats, Exception>
    where
        F: FnMut(&[i32]),
    {
        let owned_cache = std::mem::replace(cache, self.new_cache());
        let (mut sess, first) = self.start_decode_session(
            prompt,
            owned_cache,
            cached_prefix_len,
            max_new_tokens,
            spec_k,
            chunk_size,
            ignore_eos,
            group,
        )?;
        if !first.is_empty() {
            on_tokens(&first);
        }
        while !sess.finished {
            sess.step_quantum(self, usize::MAX, group, &mut on_tokens)?;
        }
        let (ret_cache, stats) = sess.finish_into_stats(self.rank);
        *cache = ret_cache;
        Ok(stats)
    }
}

/// Preemptible decode session owning a `ModelCache` so the server can fairly time-slice
/// concurrent agent streams (`~24` MTP verify steps / `~1.2s` quantum) with zero HoL starvation.
pub struct DecodeSession {
    pub cache: ModelCache,
    prompt_len: usize,
    cached_prompt_tokens: usize,
    max_new_tokens: usize,
    spec_k: usize,
    use_mtp: bool,
    ignore_eos: bool,
    eos_ids: Vec<i32>,
    cur_tok: i32,
    cur_h: Array,
    pub generated: Vec<i32>,
    prefill_secs: f64,
    decode_secs: f64,
    verify_steps: usize,
    total_drafted: usize,
    total_accepted_drafts: usize,
    draft_secs_acc: f64,
    verify_secs_acc: f64,
    pub mtp_valid_len: usize,
    pub hit_eos: bool,
    pub finished: bool,
    mtp_lazy_pending: bool,
}

impl DecodeSession {
    /// Advance at most `max_steps` decode/verify steps, emitting non-EOS tokens via `on_tokens`.
    /// Returns `Ok(true)` once the session is finished (EOS or `max_new_tokens`).
    pub fn step_quantum<F>(
        &mut self,
        model: &Glm53Model,
        max_steps: usize,
        group: Option<&Group>,
        mut on_tokens: F,
    ) -> Result<bool, Exception>
    where
        F: FnMut(&[i32]),
    {
        if self.finished || max_steps == 0 {
            return Ok(self.finished);
        }
        let t_q = Instant::now();
        let mut steps_done = 0usize;

        if !self.use_mtp {
            while !self.finished && steps_done < max_steps && self.generated.len() < self.max_new_tokens {
                let inp = Array::from_slice(&[self.cur_tok], &[1, 1]);
                let h = model.forward_hidden(&inp, &mut self.cache, group)?;
                let idx_refs: Vec<&Array> = self
                    .cache
                    .layers
                    .iter()
                    .filter_map(|c| c.idx_k.as_ref())
                    .collect();
                let next_tok = model.lm_head_argmax_with_extras(&h, &idx_refs, group)?[0];
                let is_eos = !self.ignore_eos && self.eos_ids.contains(&next_tok);
                self.generated.push(next_tok);
                self.verify_steps += 1;
                steps_done += 1;
                if !is_eos {
                    on_tokens(&[next_tok]);
                }
                self.cur_tok = next_tok;
                if is_eos || self.generated.len() >= self.max_new_tokens {
                    self.hit_eos = is_eos;
                    self.finished = true;
                    break;
                }
            }
        } else {
            let mtp = model.mtp.as_ref().unwrap();
            while !self.finished && steps_done < max_steps && self.generated.len() < self.max_new_tokens {
                let rem = self.max_new_tokens - self.generated.len();
                let k = self.spec_k.min(rem);
                let base_main_off = self.cache.offset();
                let base_mtp_off = self.cache.mtp_offset();

                // 1. Draft K tokens with Layer 78 MTP
                let td0 = Instant::now();
                let mut drafts = Vec::with_capacity(k);
                let mut draft_tok = self.cur_tok;
                let mut draft_h = self.cur_h.clone();
                let mut shared_mtp_topk: Option<Array> = None;

                for step in 0..k {
                    let d_inp = Array::from_slice(&[draft_tok], &[1, 1]);
                    let reuse = if step > 0 && model.config.index_share_for_mtp_iteration {
                        shared_mtp_topk.as_ref()
                    } else {
                        None
                    };
                    let (mh, mtopk) = mtp.forward(
                        &model.embed_tokens,
                        &d_inp,
                        &draft_h,
                        false,
                        self.cache.mtp_layer.as_mut().unwrap(),
                        reuse,
                        &model.fp8,
                        &model.idx_kernel,
                        group,
                    )?;
                    if step == 0 {
                        shared_mtp_topk = mtopk;
                    }
                    let mtp_ik: Vec<&Array> = self
                        .cache
                        .mtp_layer
                        .as_ref()
                        .and_then(|c| c.idx_k.as_ref())
                        .into_iter()
                        .collect();
                    let pred = model.lm_head_argmax_with_extras(&mh, &mtp_ik, group)?[0];
                    drafts.push(pred);
                    draft_tok = pred;
                    draft_h = mh;
                }
                self.mtp_lazy_pending = false;
                self.total_drafted += k;
                self.draft_secs_acc += td0.elapsed().as_secs_f64();

                // 2. Target Verify: feed [cur_tok, d_1, ..., d_K] in ONE batched forward pass!
                let tv0 = Instant::now();
                let mut verify_ids = Vec::with_capacity(k + 1);
                verify_ids.push(self.cur_tok);
                verify_ids.extend_from_slice(&drafts);
                let v_inp = Array::from_slice(&verify_ids, &[1, (k + 1) as i32]);
                let v_h = model.forward_hidden(&v_inp, &mut self.cache, group)?;
                let idx_refs: Vec<&Array> = self
                    .cache
                    .layers
                    .iter()
                    .filter_map(|c| c.idx_k.as_ref())
                    .collect();
                let target_preds = model.lm_head_argmax_with_extras(&v_h, &idx_refs, group)?;
                self.verify_secs_acc += tv0.elapsed().as_secs_f64();
                self.verify_steps += 1;
                steps_done += 1;

                // 3. Exact greedy acceptance check
                let mut accepted = 0usize;
                for i in 0..k {
                    if target_preds[i] == drafts[i] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                self.total_accepted_drafts += accepted;

                let mut hit_eos = false;
                let mut stream_batch = Vec::with_capacity(accepted + 1);
                for i in 0..accepted {
                    let t = drafts[i];
                    self.generated.push(t);
                    if !self.ignore_eos && self.eos_ids.contains(&t) {
                        hit_eos = true;
                        break;
                    }
                    stream_batch.push(t);
                    if self.generated.len() >= self.max_new_tokens {
                        break;
                    }
                }
                let bonus_tok = target_preds[accepted];
                if !hit_eos && self.generated.len() < self.max_new_tokens {
                    self.generated.push(bonus_tok);
                    if !self.ignore_eos && self.eos_ids.contains(&bonus_tok) {
                        hit_eos = true;
                    } else {
                        stream_batch.push(bonus_tok);
                    }
                }
                if !stream_batch.is_empty() {
                    on_tokens(&stream_batch);
                }

                // 4. O(1) KV cache rollback to exact accepted prefix
                let max_valid_main = (self.prompt_len + self.generated.len() - 1) as i32;
                let new_main_off = (base_main_off + (accepted as i32) + 1).min(max_valid_main);
                self.cache.truncate_main(new_main_off);

                if hit_eos || self.generated.len() >= self.max_new_tokens {
                    self.hit_eos = hit_eos;
                    self.finished = true;
                    let exact_mtp = (base_mtp_off + 1).min(new_main_off.saturating_sub(1)).max(0);
                    self.cache.truncate_mtp(exact_mtp);
                    self.mtp_valid_len = exact_mtp as usize;
                    break;
                }

                // 5. Sync Layer 78 MTP KV cache with true main-model hidden states
                if accepted == 0 {
                    self.cache.truncate_mtp(base_mtp_off + 1);
                    self.mtp_valid_len = (base_mtp_off + 1) as usize;
                    self.mtp_lazy_pending = false;
                } else {
                    self.cache.truncate_mtp(base_mtp_off + 1);
                    let sync_ids = Array::from_slice(&drafts[..accepted], &[1, accepted as i32]);
                    let sync_h = v_h.index((.., ..accepted as i32, ..));
                    let (_sh, _) = mtp.forward(
                        &model.embed_tokens,
                        &sync_ids,
                        &sync_h,
                        false,
                        self.cache.mtp_layer.as_mut().unwrap(),
                        None,
                        &model.fp8,
                        &model.idx_kernel,
                        group,
                    )?;
                    self.mtp_valid_len = (base_mtp_off + 1 + accepted as i32) as usize;
                    self.mtp_lazy_pending = true;
                }

                self.cur_tok = bonus_tok;
                self.cur_h = v_h.index((.., accepted as i32..(accepted as i32 + 1), ..));
            }
        }

        // Materialize pending lazy MTP sync before yielding the GPU to another active slot
        if !self.finished && self.mtp_lazy_pending {
            let mut refs: Vec<&Array> = vec![&self.cur_h];
            if let Some(ref m) = self.cache.mtp_layer {
                if let Some(ref a) = m.kv_latent {
                    refs.push(a);
                }
                if let Some(ref a) = m.k_pe {
                    refs.push(a);
                }
                if let Some(ref a) = m.idx_k {
                    refs.push(a);
                }
            }
            mlx_rs::transforms::eval(refs)?;
            self.mtp_lazy_pending = false;
        }

        self.decode_secs += t_q.elapsed().as_secs_f64();
        Ok(self.finished)
    }

    /// Consume the session and return `(cache, GenStats)`.
    pub fn finish_into_stats(self, rank: i32) -> (ModelCache, GenStats) {
        if rank == 0 && self.use_mtp && self.verify_steps > 0 {
            eprintln!(
                "  [MTP breakdown spec_k={}] steps={}, draft={:.2}ms/step, verify={:.2}ms/step, other={:.2}ms/step",
                self.spec_k,
                self.verify_steps,
                self.draft_secs_acc * 1e3 / self.verify_steps as f64,
                self.verify_secs_acc * 1e3 / self.verify_steps as f64,
                (self.decode_secs - self.draft_secs_acc - self.verify_secs_acc) * 1e3
                    / self.verify_steps as f64,
            );
        }
        let stats = GenStats {
            prompt_tokens: self.prompt_len,
            cached_prompt_tokens: self.cached_prompt_tokens,
            generated_tokens: self.generated.len(),
            prefill_secs: self.prefill_secs,
            decode_secs: self.decode_secs,
            verify_steps: self.verify_steps,
            total_drafted: self.total_drafted,
            total_accepted_drafts: self.total_accepted_drafts,
            mtp_valid_len: self.mtp_valid_len,
            hit_eos: self.hit_eos,
            tokens: self.generated,
        };
        (self.cache, stats)
    }
}
