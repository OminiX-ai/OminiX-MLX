//! Full GLM-5.4 (`GlmLoopForConditionalGeneration`) 106-effective-slot Loop Transformer,
//! multimodal Vision splice + MRoPE delta tracking, and Layer 78 MTP speculative decoding engine.

use std::time::Instant;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::attn::{fast_rms_norm, Cycle0KvHandoff, MlaAttention, MropeTables};
use crate::cache::{LayerCache, ModelCache, SwaLayerCache};
use crate::config::Glm54Config;
use crate::dist::{maybe_all_gather, Group};
use crate::fp8::Fp8Kernels;
use crate::glm_loop_ops::{GlmLoopOps, BF16_FINFO_EPS};
use crate::idx_score::IdxScoreKernel;
use crate::moe::MlpLayer;
use crate::vision::{compute_mrope_positions, text_mrope_positions, Glm54VisionModel};

pub struct LoopDampGate {
    pub weight: Array, // [1, hidden_size] BF16
    pub bias: Array,   // [1] BF16
}

pub struct DecoderLayer {
    pub input_layernorm: Array,
    pub post_attention_layernorm: Array,
    pub self_attn: MlaAttention,
    pub mlp: MlpLayer,
    pub rms_norm_eps: f32,
}

impl DecoderLayer {
    /// Single-bank forward (Prelude, Loop Cycle 0, Coda, and Layer 78 MTP).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full(
        &self,
        x: &Array,
        pos_ids: &Array,
        mrope: &MropeTables,
        cache: &mut LayerCache,
        prev_topk: Option<&Array>,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        loop_ops: &GlmLoopOps,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>, Cycle0KvHandoff), Exception> {
        let normed = fast_rms_norm(x, &self.input_layernorm, self.rms_norm_eps)?;
        let (r, topk_out, kv_bank) = self.self_attn.forward_full(
            &normed,
            pos_ids,
            mrope,
            cache,
            prev_topk,
            reuse_topk_override,
            fp8,
            idx_kernel,
            loop_ops,
            group,
        )?;
        let h = x.add(&r)?;
        let post = fast_rms_norm(&h, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let m = self.mlp.forward(&post, fp8, group)?;
        Ok((h.add(&m)?, topk_out, kv_bank))
    }

    /// Dual-bank forward (Loop Cycle 1+): skips indexer, writes compact SWA cache, attends
    /// over single concatenated softmax of `[Cycle-0 Bank A (top-k), Cycle-1 Bank B (SWA)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dual_bank(
        &self,
        x: &Array,
        pos_ids: &Array,
        mrope: &MropeTables,
        swa_cache: &mut SwaLayerCache,
        prefix_handoff: &Cycle0KvHandoff,
        prefix_topk: Option<&Array>,
        fp8: &Fp8Kernels,
        loop_ops: &GlmLoopOps,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let normed = fast_rms_norm(x, &self.input_layernorm, self.rms_norm_eps)?;
        let r = self.self_attn.forward_dual_bank(
            &normed,
            pos_ids,
            mrope,
            swa_cache,
            prefix_handoff,
            prefix_topk,
            fp8,
            loop_ops,
            group,
        )?;
        let h = x.add(&r)?;
        let post = fast_rms_norm(&h, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let m = self.mlp.forward(&post, fp8, group)?;
        h.add(&m)
    }
}

/// Official GLM-5.4 Layer 78 Multi-Token Prediction (MTP) drafter (single non-looped pass).
pub struct MtpLayer {
    pub enorm: Array,            // [hidden_size] BF16
    pub hnorm: Array,            // [hidden_size] BF16
    pub eh_proj: Array,          // [hidden_size, 2 * hidden_size] BF16
    pub block: DecoderLayer,     // Full Layer 78 MLA + WHT Indexer + MoE
    pub shared_head_norm: Array, // [hidden_size] BF16
    pub rms_norm_eps: f32,
}

impl MtpLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        embed_tokens: &Array,
        input_ids: &Array,     // [1, L] Int32
        inputs_embeds_override: Option<&Array>, // Optional multimodal embeddings [1, L, D]
        prev_hidden: &Array,   // [1, L, D] BF16
        pos_ids: &Array,       // [3, L] Int32
        mrope: &MropeTables,
        cache: &mut LayerCache,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        loop_ops: &GlmLoopOps,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let emb = match inputs_embeds_override {
            Some(e) => e.clone(),
            None => embed_tokens.take_axis(input_ids, 0)?,
        };
        let e_n = fast_rms_norm(&emb, &self.enorm, self.rms_norm_eps)?;
        let h_n = fast_rms_norm(prev_hidden, &self.hnorm, self.rms_norm_eps)?;
        let cat = mlx_rs::ops::concatenate_axis(&[&e_n, &h_n], -1)?;
        let eh = mlx_rs::ops::matmul(&cat, &self.eh_proj.t())?;
        let (h_out, topk, _) = self.block.forward_full(
            &eh,
            pos_ids,
            mrope,
            cache,
            None,
            reuse_topk_override,
            fp8,
            idx_kernel,
            loop_ops,
            group,
        )?;
        let h_normed = fast_rms_norm(&h_out, &self.shared_head_norm, self.rms_norm_eps)?;
        Ok((h_normed, topk))
    }
}

/// Optional multimodal image attachment already encoded by `Glm54VisionModel`.
pub struct EncodedImageBatch {
    /// Concatenated merged visual embeddings `[total_img_tokens, hidden_size]` BF16.
    pub embeds: Array,
    /// Per-image `[t, h, w]` grids matching the image spans in `prompt`.
    pub grid_thw: Vec<[i32; 3]>,
}

pub struct Glm54Model {
    pub config: Glm54Config,
    pub embed_tokens: Array, // [vocab_size, hidden_size] BF16
    pub layers: Vec<DecoderLayer>,
    /// Global damp gates `loop_region_gate_1_{0..loop_cycles}` (both cycle 0 and cycle 1!).
    pub loop_damp_gates: Vec<LoopDampGate>,
    pub norm: Array,         // [hidden_size] BF16
    /// Vocab-sharded `lm_head`: `[vocab_local, hidden_size]` BF16.
    pub lm_head: Array,
    pub mtp: Option<MtpLayer>,
    pub vision: Option<Glm54VisionModel>,
    pub mrope: MropeTables,
    pub fp8: Fp8Kernels,
    pub idx_kernel: IdxScoreKernel,
    pub loop_ops: GlmLoopOps,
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

impl Glm54Model {
    pub fn new_cache(&self) -> ModelCache {
        let flags: Vec<bool> = self
            .layers
            .iter()
            .map(|l| l.self_attn.indexer.is_some())
            .collect();
        let num_swa = self.config.text.loop_cycles.saturating_sub(1) * self.config.text.loop_layers;
        ModelCache::new(
            &flags,
            num_swa,
            self.config.text.loop_swa_window,
            self.mtp.is_some(),
        )
    }

    /// Forward full 106-effective-slot Loop Transformer trunk from `inputs_embeds [B, L, D]`
    /// and explicit 3-axis MRoPE `pos_ids [3, L]`.
    pub fn forward_hidden_embeds(
        &self,
        inputs_embeds: &Array,
        pos_ids: &Array,
        cache: &mut ModelCache,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let prelude_end = self.config.text.loop_prelude_layers;
        let loop_layers = self.config.text.loop_layers;
        let loop_end = prelude_end + loop_layers;
        let loop_cycles = self.config.text.loop_cycles;

        let mut h = inputs_embeds.clone();
        let mut prev_topk: Option<Array> = None;

        // 1. Prelude: physical layers 0 .. loop_prelude_layers (26 layers)
        for i in 0..prelude_end {
            let (next_h, topk, _) = self.layers[i].forward_full(
                &h,
                pos_ids,
                &self.mrope,
                &mut cache.full_layers[i],
                prev_topk.as_ref(),
                None,
                &self.fp8,
                &self.idx_kernel,
                &self.loop_ops,
                group,
            )?;
            h = next_h;
            prev_topk = topk;
        }

        // 2. Loop region: physical layers prelude_end .. loop_end (28 layers x 2 cycles = 56 slots)
        let mut first_cycle_topk: Vec<Option<Array>> = Vec::with_capacity(loop_layers);
        let mut first_cycle_kv: Vec<Cycle0KvHandoff> = Vec::with_capacity(loop_layers);

        for cycle in 0..loop_cycles {
            let cycle_input = h.clone();
            let gate = &self.loop_damp_gates[cycle];
            let beta = self.loop_ops.loop_damp_beta(
                &cycle_input,
                &gate.weight,
                &gate.bias,
                BF16_FINFO_EPS,
            )?;

            for (offset, layer_idx) in (prelude_end..loop_end).enumerate() {
                if cycle == 0 {
                    let (next_h, cur_topk, kv_handoff) = self.layers[layer_idx].forward_full(
                        &h,
                        pos_ids,
                        &self.mrope,
                        &mut cache.full_layers[layer_idx],
                        prev_topk.as_ref(),
                        None,
                        &self.fp8,
                        &self.idx_kernel,
                        &self.loop_ops,
                        group,
                    )?;
                    h = next_h;
                    prev_topk = cur_topk.clone();
                    first_cycle_topk.push(cur_topk);
                    first_cycle_kv.push(kv_handoff);
                } else {
                    let swa_idx = (cycle - 1) * loop_layers + offset;
                    h = self.layers[layer_idx].forward_dual_bank(
                        &h,
                        pos_ids,
                        &self.mrope,
                        &mut cache.swa_layers[swa_idx],
                        &first_cycle_kv[offset],
                        first_cycle_topk[offset].as_ref(),
                        &self.fp8,
                        &self.loop_ops,
                        group,
                    )?;
                }
            }

            // Damp residual blend: cycle_input + beta * (h - cycle_input)
            h = self.loop_ops.loop_damp_blend(&cycle_input, &h, &beta)?;
        }

        // 3. Coda: physical layers loop_end .. num_hidden_layers (24 layers),
        //    resuming Cycle 0's final top-k sharing chain!
        for i in loop_end..self.layers.len() {
            let (next_h, topk, _) = self.layers[i].forward_full(
                &h,
                pos_ids,
                &self.mrope,
                &mut cache.full_layers[i],
                prev_topk.as_ref(),
                None,
                &self.fp8,
                &self.idx_kernel,
                &self.loop_ops,
                group,
            )?;
            h = next_h;
            prev_topk = topk;
        }

        fast_rms_norm(&h, &self.norm, self.config.text.rms_norm_eps)
    }

    /// Text-only convenience wrapper (uses `cache.offset() + cache.rope_delta` sequential MRoPE positions).
    pub fn forward_hidden(
        &self,
        input_ids: &Array,
        cache: &mut ModelCache,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let l = input_ids.shape()[1];
        let start_pos = cache.offset() + cache.rope_delta;
        let pos_ids = text_mrope_positions(start_pos, l);
        let embeds = self.embed_tokens.take_axis(input_ids, 0)?;
        self.forward_hidden_embeds(&embeds, &pos_ids, cache, group)
    }

    /// Compute full-vocab logits `[B, L, vocab_size]` from vocab-sharded `lm_head`.
    pub fn lm_head_logits(
        &self,
        hidden: &Array,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let sh = hidden.shape();
        let (b, l, d) = (sh[0], sh[1], sh[2]);
        let m = b * l;
        let h2d = hidden.reshape(&[m, d])?;
        let local_logits = mlx_rs::ops::matmul(&h2d, &self.lm_head.t())?;
        let full = if let Some(g) = group {
            if g.size() > 1 {
                if m == 1 {
                    let flat = local_logits.reshape(&[local_logits.shape()[1]])?;
                    let gathered = maybe_all_gather(Some(g), flat)?;
                    gathered.reshape(&[1, self.config.text.vocab_size])?
                } else {
                    let t = mlx_rs::ops::contiguous(&local_logits.t())?;
                    let gathered = maybe_all_gather(Some(g), t)?;
                    gathered.t()
                }
            } else {
                local_logits
            }
        } else {
            local_logits
        };
        full.reshape(&[b, l, self.config.text.vocab_size])
    }

    /// Distributed greedy argmax over vocab-sharded `lm_head`, piggybacking lazy cache arrays.
    pub fn lm_head_argmax_with_extras(
        &self,
        hidden: &Array,
        extras: &[&Array],
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        let l = hidden.shape()[1];
        let d = hidden.shape()[2];
        let h2d = hidden.reshape(&[l, d])?;
        let local_logits = mlx_rs::ops::matmul(&h2d, &self.lm_head.t())?;
        let v_local = self.lm_head.shape()[0];
        let local_ids = mlx_rs::ops::indexing::argmax_axis(&local_logits, -1, false)?
            .as_dtype(Dtype::Int32)?;
        let local_vals = local_logits
            .take_along_axis(&local_ids.reshape(&[l, 1])?, -1)?
            .reshape(&[l])?
            .as_dtype(Dtype::Float32)?;

        let out_ids = if let Some(g) = group {
            if g.size() > 1 {
                let global_ids = local_ids.add(Array::from_int(self.rank * v_local))?;
                let all_vals = g.all_gather(&local_vals)?.reshape(&[g.size(), l])?;
                let all_ids = g.all_gather(&global_ids)?.reshape(&[g.size(), l])?;
                let win_rank = mlx_rs::ops::indexing::argmax_axis(&all_vals, 0, false)?;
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

    /// Forward full text-only model returning logits `[B, L, vocab_size]`.
    pub fn forward(
        &self,
        input_ids: &Array,
        cache: &mut ModelCache,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let h = self.forward_hidden(input_ids, cache, group)?;
        self.lm_head_logits(&h, group)
    }

    /// Splice encoded image embeddings into token embeddings at `image_token_id` positions and
    /// compute exact 3-axis MRoPE `position_ids [3, N]` + `rope_delta`.
    pub fn build_multimodal_inputs(
        &self,
        prompt: &[i32],
        images: &EncodedImageBatch,
    ) -> Result<(Array, Array, i32), Exception> {
        let n = prompt.len();
        let img_tok = self.config.image_token_id;
        let vid_start = self.config.video_start_token_id;
        let vid_end = self.config.video_end_token_id;
        let merge_size = self
            .config
            .vision
            .as_ref()
            .map_or(2, |v| v.spatial_merge_size);

        let mut mm_types = vec![0u8; n];
        let mut in_video = false;
        let mut img_positions: Vec<usize> = Vec::new();
        for (i, &tid) in prompt.iter().enumerate() {
            if tid == vid_start {
                in_video = true;
            } else if tid == vid_end {
                in_video = false;
            } else if tid == img_tok {
                mm_types[i] = if in_video { 2 } else { 1 };
                img_positions.push(i);
            }
        }
        let n_vis = images.embeds.shape()[0] as usize;
        if img_positions.len() != n_vis {
            return Err(Exception::custom(format!(
                "image placeholder count ({}) != vision features ({n_vis})",
                img_positions.len()
            )));
        }

        let (pos_ids, rope_delta) =
            compute_mrope_positions(&mm_types, &images.grid_thw, merge_size)
                .map_err(Exception::custom)?;

        // Build spliced [1, N, D] embeddings cleanly by concatenating text & image segments
        let ids_arr = Array::from_slice(prompt, &[1, n as i32]);
        let base_emb = self.embed_tokens.take_axis(&ids_arr, 0)?; // [1, N, D]
        let vis_bf = if images.embeds.dtype() == Dtype::Bfloat16 {
            images.embeds.clone()
        } else {
            images.embeds.as_dtype(Dtype::Bfloat16)?
        };
        let mut segs: Vec<Array> = Vec::new();
        let mut cur = 0usize;
        let mut vis_cur = 0i32;
        let mut i = 0usize;
        while i < n {
            if mm_types[i] != 0 {
                if i > cur {
                    segs.push(base_emb.index((.., cur as i32..i as i32, ..)));
                }
                let mut j = i + 1;
                while j < n && mm_types[j] != 0 {
                    j += 1;
                }
                let span = (j - i) as i32;
                segs.push(
                    vis_bf
                        .index((vis_cur..vis_cur + span, ..))
                        .reshape(&[1, span, self.config.text.hidden_size])?,
                );
                vis_cur += span;
                cur = j;
                i = j;
            } else {
                i += 1;
            }
        }
        if cur < n {
            segs.push(base_emb.index((.., cur as i32..n as i32, ..)));
        }
        let refs: Vec<&Array> = segs.iter().collect();
        let full_emb = mlx_rs::ops::concatenate_axis(&refs, 1)?;
        Ok((full_emb, pos_ids, rope_delta))
    }

    /// Prefill prompt (text-only or multimodal), chunked for long prompts.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_suffix(
        &self,
        prompt: &[i32],
        images: Option<&EncodedImageBatch>,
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

        let mm_prepared = if let Some(img_batch) = images {
            if cached_prefix_len != 0 {
                return Err(Exception::custom(
                    "multimodal prefill requires cached_prefix_len == 0",
                ));
            }
            let (emb, pos, delta) = self.build_multimodal_inputs(prompt, img_batch)?;
            cache.rope_delta = delta;
            Some((emb, pos))
        } else {
            if cached_prefix_len == 0 {
                cache.rope_delta = 0;
            }
            None
        };

        let mut last_h: Option<Array> = None;
        let mut mtp_h_chunks: Vec<Array> = Vec::new();

        let mut pos = cached_prefix_len;
        while pos < n {
            let end = (pos + chunk_size).min(n);
            let c_len = (end - pos) as i32;
            let h = if let Some((ref full_emb, ref full_pos)) = mm_prepared {
                let emb_c = full_emb.index((.., pos as i32..end as i32, ..));
                let pos_c = full_pos.index((.., pos as i32..end as i32));
                self.forward_hidden_embeds(&emb_c, &pos_c, cache, group)?
            } else {
                let chunk = Array::from_slice(&prompt[pos..end], &[1, c_len]);
                self.forward_hidden(&chunk, cache, group)?
            };

            let mut to_eval: Vec<&Array> = Vec::with_capacity(56);
            to_eval.push(&h);
            for c in &cache.full_layers {
                if let Some(ref ik) = c.idx_k {
                    to_eval.push(ik);
                }
            }
            for c in &cache.swa_layers {
                if let Some(ref a) = c.kv_latent {
                    to_eval.push(a);
                }
                if let Some(ref a) = c.k_pe {
                    to_eval.push(a);
                }
            }
            mlx_rs::transforms::eval(to_eval)?;

            if need_mtp_prefill {
                mtp_h_chunks.push(h.clone());
            }
            last_h = Some(h.index((.., (c_len - 1)..c_len, ..)));
            pos = end;
        }

        let last_h = last_h.unwrap();
        let first_tok = self.lm_head_argmax(&last_h, group)?[0];

        if need_mtp_prefill && cached_prefix_len + 1 < n {
            if let (Some(ref mtp), Some(ref mut mtp_cache)) = (&self.mtp, &mut cache.mtp_layer) {
                let mtp_len = n - 1 - cached_prefix_len;
                let all_h = if mtp_h_chunks.len() == 1 {
                    mtp_h_chunks.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&Array> = mtp_h_chunks.iter().collect();
                    mlx_rs::ops::concatenate_axis(&refs, 1)?
                };
                let mtp_ids = &prompt[(cached_prefix_len + 1)..n];
                let mut mpos = 0usize;
                while mpos < mtp_len {
                    let mend = (mpos + chunk_size).min(mtp_len);
                    let m_len = (mend - mpos) as i32;
                    let m_chunk = Array::from_slice(&mtp_ids[mpos..mend], &[1, m_len]);
                    let h_slice = all_h.index((.., mpos as i32..mend as i32, ..));
                    let (emb_ov, pos_c) = if let Some((ref full_emb, ref full_pos)) = mm_prepared {
                        let e = full_emb.index((.., (mpos + 1) as i32..(mend + 1) as i32, ..));
                        let p = full_pos.index((.., mpos as i32..mend as i32));
                        (Some(e), p)
                    } else {
                        let p = text_mrope_positions(
                            (cached_prefix_len + mpos) as i32 + cache.rope_delta,
                            m_len,
                        );
                        (None, p)
                    };
                    let (mh, _) = mtp.forward(
                        &self.embed_tokens,
                        &m_chunk,
                        emb_ov.as_ref(),
                        &h_slice,
                        &pos_c,
                        &self.mrope,
                        mtp_cache,
                        None,
                        &self.fp8,
                        &self.idx_kernel,
                        &self.loop_ops,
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

    /// Start a preemptible session supporting both chunked preemptive prefill (`prefill_quantum`
    /// tokens per scheduling slice) and preemptive decode (`step_quantum`).
    /// When the uncached prompt suffix fits within `prefill_quantum`, prefill completes
    /// immediately and the first generated token is emitted in the returned `Vec<i32>`.
    #[allow(clippy::too_many_arguments)]
    pub fn start_preemptible_session(
        &self,
        prompt: &[i32],
        images: Option<&EncodedImageBatch>,
        mut cache: ModelCache,
        cached_prefix_len: usize,
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        prefill_quantum: usize,
        ignore_eos: bool,
        group: Option<&Group>,
    ) -> Result<(DecodeSession, Vec<i32>), Exception> {
        let n = prompt.len();
        assert!(n > 0 && cached_prefix_len < n);
        let eos_ids = self.config.eos_token_ids();
        let use_mtp = spec_k > 0 && self.mtp.is_some();

        cache.truncate_main(cached_prefix_len as i32);
        if use_mtp {
            cache.truncate_mtp(cached_prefix_len as i32);
        }

        let mm_prepared = if let Some(img_batch) = images {
            if cached_prefix_len != 0 {
                return Err(Exception::custom(
                    "multimodal prefill requires cached_prefix_len == 0",
                ));
            }
            let (emb, pos, delta) = self.build_multimodal_inputs(prompt, img_batch)?;
            cache.rope_delta = delta;
            Some((emb, pos))
        } else {
            if cached_prefix_len == 0 {
                cache.rope_delta = 0;
            }
            None
        };

        let mut sess = DecodeSession {
            cache,
            prompt_len: n,
            cached_prompt_tokens: cached_prefix_len,
            max_new_tokens,
            spec_k,
            use_mtp,
            ignore_eos,
            eos_ids,
            cur_tok: 0,
            cur_h: None,
            prefill: Some(PrefillProgress {
                prompt: prompt.to_vec(),
                mm_prepared,
                pos: cached_prefix_len,
                chunk_size: chunk_size.max(1),
                prev_last_h: None,
            }),
            generated: Vec::with_capacity(max_new_tokens.min(4096)),
            prefill_secs: 0.0,
            decode_secs: 0.0,
            verify_steps: 0,
            total_drafted: 0,
            total_accepted_drafts: 0,
            draft_secs_acc: 0.0,
            verify_secs_acc: 0.0,
            mtp_valid_len: 0,
            hit_eos: false,
            finished: false,
            mtp_lazy_pending: false,
        };

        let mut first_stream = Vec::new();
        sess.step_prefill_quantum(self, prefill_quantum, group, |toks| {
            first_stream.extend_from_slice(toks);
        })?;
        Ok((sess, first_stream))
    }

    /// Start a preemptible decode session (runs full prefill suffix + emits first token immediately).
    #[allow(clippy::too_many_arguments)]
    pub fn start_decode_session(
        &self,
        prompt: &[i32],
        images: Option<&EncodedImageBatch>,
        cache: ModelCache,
        cached_prefix_len: usize,
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        ignore_eos: bool,
        group: Option<&Group>,
    ) -> Result<(DecodeSession, Vec<i32>), Exception> {
        self.start_preemptible_session(
            prompt,
            images,
            cache,
            cached_prefix_len,
            max_new_tokens,
            spec_k,
            chunk_size,
            usize::MAX,
            ignore_eos,
            group,
        )
    }

    pub fn generate_greedy(
        &self,
        prompt: &[i32],
        images: Option<&EncodedImageBatch>,
        max_new_tokens: usize,
        spec_k: usize,
        chunk_size: usize,
        ignore_eos: bool,
        group: Option<&Group>,
    ) -> Result<GenStats, Exception> {
        let mut cache = self.new_cache();
        self.generate_greedy_with_cache(
            prompt,
            images,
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

    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_with_cache<F>(
        &self,
        prompt: &[i32],
        images: Option<&EncodedImageBatch>,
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
            images,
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

/// Incremental prefill state allowing long prompts to be time-sliced across scheduling quanta
/// with streaming per-chunk Layer 78 MTP prefill (zero multi-chunk hidden-state accumulation!).
struct PrefillProgress {
    prompt: Vec<i32>,
    mm_prepared: Option<(Array, Array)>,
    pos: usize,
    chunk_size: usize,
    prev_last_h: Option<Array>,
}

/// Preemptible decode session owning a Dual-Bank `ModelCache`.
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
    cur_h: Option<Array>,
    prefill: Option<PrefillProgress>,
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
    pub fn is_prefilling(&self) -> bool {
        self.prefill.is_some()
    }

    /// Advance prefill by up to `max_tokens` prompt tokens (in `chunk_size` chunks),
    /// running Layer 78 MTP incrementally per chunk. When the final prompt token is
    /// prefilled, emits the first generated token via `on_tokens` and transitions to decode.
    pub fn step_prefill_quantum<F>(
        &mut self,
        model: &Glm54Model,
        max_tokens: usize,
        group: Option<&Group>,
        mut on_tokens: F,
    ) -> Result<bool, Exception>
    where
        F: FnMut(&[i32]),
    {
        if self.finished || max_tokens == 0 {
            return Ok(self.finished);
        }
        let Some(mut pf) = self.prefill.take() else {
            return Ok(self.finished);
        };
        let t0 = Instant::now();
        let n = pf.prompt.len();
        let target_end = pf.pos.saturating_add(max_tokens).min(n);

        while pf.pos < target_end {
            let end = (pf.pos + pf.chunk_size).min(target_end);
            let c_len = (end - pf.pos) as i32;
            let h = if let Some((ref full_emb, ref full_pos)) = pf.mm_prepared {
                let emb_c = full_emb.index((.., pf.pos as i32..end as i32, ..));
                let pos_c = full_pos.index((.., pf.pos as i32..end as i32));
                model.forward_hidden_embeds(&emb_c, &pos_c, &mut self.cache, group)?
            } else {
                let chunk = Array::from_slice(&pf.prompt[pf.pos..end], &[1, c_len]);
                model.forward_hidden(&chunk, &mut self.cache, group)?
            };

            let mut to_eval: Vec<&Array> = Vec::with_capacity(56);
            to_eval.push(&h);
            for c in &self.cache.full_layers {
                if let Some(ref ik) = c.idx_k {
                    to_eval.push(ik);
                }
            }
            for c in &self.cache.swa_layers {
                if let Some(ref a) = c.kv_latent {
                    to_eval.push(a);
                }
                if let Some(ref a) = c.k_pe {
                    to_eval.push(a);
                }
            }
            mlx_rs::transforms::eval(to_eval)?;

            // Incremental Layer 78 MTP prefill on this chunk (zero cross-chunk hidden retention!)
            if self.use_mtp {
                if let (Some(ref mtp), Some(ref mut mtp_cache)) =
                    (&model.mtp, &mut self.cache.mtp_layer)
                {
                    let mtp_pair: Option<(Array, usize)> = match pf.prev_last_h.take() {
                        Some(ph) => {
                            if c_len > 1 {
                                let head = h.index((.., ..(c_len - 1), ..));
                                let cat = mlx_rs::ops::concatenate_axis(&[&ph, &head], 1)?;
                                Some((cat, pf.pos - 1))
                            } else {
                                Some((ph, pf.pos - 1))
                            }
                        }
                        None => {
                            if c_len > 1 {
                                Some((h.index((.., ..(c_len - 1), ..)), pf.pos))
                            } else {
                                None
                            }
                        }
                    };
                    if let Some((mtp_h, mtp_start)) = mtp_pair {
                        let m_len = (end - 1 - mtp_start) as i32;
                        let mtp_ids = &pf.prompt[(mtp_start + 1)..end];
                        let m_chunk = Array::from_slice(mtp_ids, &[1, m_len]);
                        let (emb_ov, pos_c) =
                            if let Some((ref full_emb, ref full_pos)) = pf.mm_prepared {
                                let e = full_emb.index((
                                    ..,
                                    (mtp_start + 1) as i32..end as i32,
                                    ..,
                                ));
                                let p = full_pos.index((
                                    ..,
                                    mtp_start as i32..(end - 1) as i32,
                                ));
                                (Some(e), p)
                            } else {
                                let p = text_mrope_positions(
                                    mtp_start as i32 + self.cache.rope_delta,
                                    m_len,
                                );
                                (None, p)
                            };
                        let (mh, _) = mtp.forward(
                            &model.embed_tokens,
                            &m_chunk,
                            emb_ov.as_ref(),
                            &mtp_h,
                            &pos_c,
                            &model.mrope,
                            mtp_cache,
                            None,
                            &model.fp8,
                            &model.idx_kernel,
                            &model.loop_ops,
                            group,
                        )?;
                        if let Some(ref ik) = mtp_cache.idx_k {
                            mlx_rs::transforms::eval([&mh, ik])?;
                        } else {
                            mh.eval()?;
                        }
                    }
                }
            }

            pf.prev_last_h = Some(h.index((.., (c_len - 1)..c_len, ..)));
            pf.pos = end;
        }

        self.prefill_secs += t0.elapsed().as_secs_f64();

        if pf.pos < n {
            // More prompt tokens remain; yield back to scheduler!
            self.prefill = Some(pf);
            return Ok(false);
        }

        // Prefill complete: compute first token and transition into decode phase!
        let last_h = pf.prev_last_h.take().unwrap();
        let first_tok = model.lm_head_argmax(&last_h, group)?[0];
        let first_is_eos = !self.ignore_eos && self.eos_ids.contains(&first_tok);
        self.generated.push(first_tok);
        self.cur_tok = first_tok;
        self.cur_h = Some(last_h);
        if self.use_mtp {
            let v = self.prompt_len.saturating_sub(1);
            self.cache.truncate_mtp(v as i32);
            self.mtp_valid_len = v;
        }
        self.hit_eos = first_is_eos;
        self.finished = first_is_eos || self.generated.len() >= self.max_new_tokens;
        if !first_is_eos {
            on_tokens(&[first_tok]);
        }
        Ok(self.finished)
    }

    pub fn step_quantum_with_prefill<F>(
        &mut self,
        model: &Glm54Model,
        max_steps: usize,
        prefill_quantum: usize,
        group: Option<&Group>,
        on_tokens: F,
    ) -> Result<bool, Exception>
    where
        F: FnMut(&[i32]),
    {
        if self.prefill.is_some() {
            return self.step_prefill_quantum(model, prefill_quantum, group, on_tokens);
        }
        self.step_quantum(model, max_steps, group, on_tokens)
    }

    pub fn step_quantum<F>(
        &mut self,
        model: &Glm54Model,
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
        if self.prefill.is_some() {
            return self.step_prefill_quantum(model, usize::MAX, group, on_tokens);
        }
        let t_q = Instant::now();
        let mut steps_done = 0usize;

        if !self.use_mtp {
            while !self.finished && steps_done < max_steps && self.generated.len() < self.max_new_tokens {
                let inp = Array::from_slice(&[self.cur_tok], &[1, 1]);
                let h = model.forward_hidden(&inp, &mut self.cache, group)?;
                let mut extras: Vec<&Array> = Vec::with_capacity(80);
                for c in &self.cache.full_layers {
                    if let Some(ref ik) = c.idx_k {
                        extras.push(ik);
                    }
                }
                for c in &self.cache.swa_layers {
                    if let Some(ref a) = c.kv_latent {
                        extras.push(a);
                    }
                    if let Some(ref a) = c.k_pe {
                        extras.push(a);
                    }
                }
                let next_tok = model.lm_head_argmax_with_extras(&h, &extras, group)?[0];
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
                let rope_delta = self.cache.rope_delta;

                // 1. Draft K tokens with Layer 78 MTP
                let td0 = Instant::now();
                let mut drafts = Vec::with_capacity(k);
                let mut draft_tok = self.cur_tok;
                let mut draft_h = self.cur_h.as_ref().expect("cur_h ready after prefill").clone();
                let mut shared_mtp_topk: Option<Array> = None;

                for step in 0..k {
                    let d_inp = Array::from_slice(&[draft_tok], &[1, 1]);
                    let m_pos = text_mrope_positions(
                        self.cache.mtp_offset() + rope_delta,
                        1,
                    );
                    let reuse = if step > 0 && model.config.text.index_share_for_mtp_iteration {
                        shared_mtp_topk.as_ref()
                    } else {
                        None
                    };
                    let (mh, mtopk) = mtp.forward(
                        &model.embed_tokens,
                        &d_inp,
                        None,
                        &draft_h,
                        &m_pos,
                        &model.mrope,
                        self.cache.mtp_layer.as_mut().unwrap(),
                        reuse,
                        &model.fp8,
                        &model.idx_kernel,
                        &model.loop_ops,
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

                // 2. Target Verify: feed [cur_tok, d_1, ..., d_K] in ONE batched 106-slot forward pass!
                let tv0 = Instant::now();
                let mut verify_ids = Vec::with_capacity(k + 1);
                verify_ids.push(self.cur_tok);
                verify_ids.extend_from_slice(&drafts);
                let v_inp = Array::from_slice(&verify_ids, &[1, (k + 1) as i32]);
                let v_h = model.forward_hidden(&v_inp, &mut self.cache, group)?;
                let mut extras: Vec<&Array> = Vec::with_capacity(80);
                for c in &self.cache.full_layers {
                    if let Some(ref ik) = c.idx_k {
                        extras.push(ik);
                    }
                }
                for c in &self.cache.swa_layers {
                    if let Some(ref a) = c.kv_latent {
                        extras.push(a);
                    }
                    if let Some(ref a) = c.k_pe {
                        extras.push(a);
                    }
                }
                let target_preds = model.lm_head_argmax_with_extras(&v_h, &extras, group)?;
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

                // 4. O(1) lossless Dual-Bank + SWA rollback to exact accepted prefix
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
                    let sync_pos = text_mrope_positions(
                        self.cache.mtp_offset() + rope_delta,
                        accepted as i32,
                    );
                    let (_sh, _) = mtp.forward(
                        &model.embed_tokens,
                        &sync_ids,
                        None,
                        &sync_h,
                        &sync_pos,
                        &model.mrope,
                        self.cache.mtp_layer.as_mut().unwrap(),
                        None,
                        &model.fp8,
                        &model.idx_kernel,
                        &model.loop_ops,
                        group,
                    )?;
                    self.mtp_valid_len = (base_mtp_off + 1 + accepted as i32) as usize;
                    self.mtp_lazy_pending = true;
                }

                self.cur_tok = bonus_tok;
                self.cur_h = Some(v_h.index((.., accepted as i32..(accepted as i32 + 1), ..)));
            }
        }

        if !self.finished && self.mtp_lazy_pending {
            let mut refs: Vec<&Array> = Vec::with_capacity(4);
            if let Some(ref ch) = self.cur_h {
                refs.push(ch);
            }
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

    pub fn finish_into_stats(self, rank: i32) -> (ModelCache, GenStats) {
        if rank == 0 && self.use_mtp && self.verify_steps > 0 {
            eprintln!(
                "  [GLM-5.4 MTP breakdown spec_k={}] steps={}, draft={:.2}ms/step, verify={:.2}ms/step, other={:.2}ms/step",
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
