//! Full Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) model + Sequential Depth-3 MTP
//! speculative decoding engine.

use std::time::Instant;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::{BlockCache, ModelCache};
use crate::config::Mistral5Config;
use crate::dist::{maybe_all_gather, Group};
use crate::dsa::DsaAttention;
use crate::gdp::GdpAttention;
use crate::moe::{DenseFfn, LatentMoe};
use crate::mxfp4::{fast_rms_norm, Mistral5Kernels};
use crate::wide_res::{
    init_wide_streams, wide_dual_read_rms_norm, wide_read_rms_norm, wide_write_and_dual_read,
    wide_write_and_read, WideResidualConn, WideResidualReadout,
};

pub enum MixerLayer {
    Gdp(GdpAttention),
    Dsa(DsaAttention),
}

pub enum FfnLayer {
    None,
    Dense(DenseFfn),
    Moe(LatentMoe),
}

pub struct DecoderBlock {
    pub attn_norm: Array, // [D] BF16
    pub attn_conn: WideResidualConn,
    pub mixer: MixerLayer,
    pub ffn_norm: Option<Array>, // [D] BF16
    pub ffn_conn: Option<WideResidualConn>,
    pub ffn: FfnLayer,
    pub norm_eps: f32,
}

impl DecoderBlock {
    pub fn shortcut_read(&self) -> Option<(&Array, &Array)> {
        match &self.ffn {
            FfnLayer::Moe(m) => match (&m.shortcut_read_logit, &m.shortcut_norm) {
                (Some(rl), Some(sn)) => Some((rl, sn)),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Sequential Depth-3 Multi-Token Prediction (MTP) drafter (single residual stream, DSA + LatentMoE).
pub struct MtpLayer {
    pub norm_e: Array,     // [D] BF16
    pub norm_h: Array,     // [D] BF16
    pub linear: Array,     // [D, 2*D] BF16 (replicated -> zero all-reduce!)
    pub norm: Array,       // [D] BF16
    pub attn_norm: Array,  // [D] BF16
    pub ffn_norm: Array,   // [D] BF16
    pub dsa: DsaAttention, // Full DSA + Lightning Indexer
    pub moe: LatentMoe,    // LatentMoE (no shortcut, uses post-attention normed state)
    pub norm_eps: f32,
    pub depth: usize, // 3
}

impl MtpLayer {
    /// Forward sequential MTP block on `(input_ids [L], prev_hidden [L, D])`.
    /// Matches `MistralLarge5MTPModel.forward`:
    ///   e = norm_e(embed_tokens(input_ids))
    ///   h = norm_h(prev_hidden)
    ///   x = linear(concat([e, h], dim=-1))
    ///   attn_out = dsa(attn_norm(x))
    ///   res = x + attn_out
    ///   ffn_in = ffn_norm(res)
    ///   (routed, shared) = moe(ffn_in, ffn_in)
    ///   out = norm(res + routed + shared)
    pub fn forward(
        &self,
        embed_tokens: &Array,
        input_ids: &Array,   // [L] I32
        prev_hidden: &Array, // [L, D] BF16
        cache: &mut crate::cache::DsaCache,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let emb = embed_tokens.take_axis(input_ids, 0)?; // [L, D] BF16
        let e_n = fast_rms_norm(&emb, &self.norm_e, self.norm_eps)?;
        let h_n = fast_rms_norm(prev_hidden, &self.norm_h, self.norm_eps)?;
        let cat = mlx_rs::ops::concatenate_axis(&[&e_n, &h_n], -1)?; // [L, 2*D]
        let x = mlx_rs::ops::matmul(&cat, &self.linear.t())?; // [L, D]

        let normed_attn = fast_rms_norm(&x, &self.attn_norm, self.norm_eps)?;
        let attn_out = self.dsa.forward(&normed_attn, cache, kernels, group)?;
        let res = x.add(&attn_out)?;

        let normed_ffn = fast_rms_norm(&res, &self.ffn_norm, self.norm_eps)?;
        let (routed, shared) = self.moe.forward(&normed_ffn, &normed_ffn, kernels, group)?;
        let out = res.add(&routed)?.add(&shared)?;
        fast_rms_norm(&out, &self.norm, self.norm_eps)
    }
}

pub struct Mistral5Model {
    pub config: Mistral5Config,
    pub embed_tokens: Array, // [vocab_size, D] BF16
    pub blocks: Vec<DecoderBlock>,
    pub wide_readout: WideResidualReadout,
    pub norm: Array,    // [D] BF16
    pub lm_head: Array, // [vocab_local, D] BF16 (row-sharded across TP ranks; ALWAYS used for target verify!)
    /// Optional lossless draft-only Q4 affine shadow `(w, scales, biases)` of `lm_head` (196 MB/rank -> 4x faster MTP drafts!)
    pub lm_head_draft_q4: Option<(Array, Array, Array)>,
    pub mtp: Option<MtpLayer>,
    pub kernels: Mistral5Kernels,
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

/// Sampling parameters (Mistral 5 recommended defaults: temperature=1.0, top_p=1.0, min_p=0.005;
/// greedy when temperature <= 0.0).
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
        }
    }
}

impl Mistral5Model {
    pub fn new_cache(&self) -> Result<ModelCache, Exception> {
        ModelCache::new(&self.config, self.world_size, self.mtp.is_some())
    }

    /// Forward main 52-block wide-residual trunk on `input_ids: [T]` I32 (or `inputs_embeds: [T, D]`).
    /// Returns post-`wide_residual_readout` + post-`self.norm` hidden states `[T, D]` BF16.
    pub fn forward_hidden_embeds(
        &self,
        embeds: &Array, // [T, D] BF16
        cache: &mut ModelCache,
        save_spec_snaps: bool,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let t = embeds.shape()[0];
        let num_streams = self.config.num_residual_streams();
        let max_forget = self.config.wide_residual_max_forget();
        let eps = self.config.params.norm_eps;

        let mut streams = init_wide_streams(embeds, num_streams)?; // [T, 3, D]
        let n_blocks = self.blocks.len();
        if n_blocks == 0 {
            return wide_read_rms_norm(
                &streams,
                &self.wide_readout.read_logit,
                &self.norm,
                eps,
                &self.kernels,
            );
        }

        // Initial read(s) for block 0
        let (mut cur_attn_in, mut cur_shortcut_in) = match self.blocks[0].shortcut_read() {
            Some((s_rl, s_w)) => {
                let (a, s) = wide_dual_read_rms_norm(
                    &streams,
                    &self.blocks[0].attn_conn.read_logit,
                    &self.blocks[0].attn_norm,
                    s_rl,
                    s_w,
                    eps,
                    &self.kernels,
                )?;
                (a, Some(s))
            }
            None => (
                wide_read_rms_norm(
                    &streams,
                    &self.blocks[0].attn_conn.read_logit,
                    &self.blocks[0].attn_norm,
                    eps,
                    &self.kernels,
                )?,
                None,
            ),
        };

        for idx in 0..n_blocks {
            let blk = &self.blocks[idx];

            // 1. Mixer (GDP or DSA)
            let mixer_out = match (&blk.mixer, &mut cache.blocks[idx]) {
                (MixerLayer::Gdp(gdp), BlockCache::Gdp(st)) => {
                    gdp.forward(&cur_attn_in, st, save_spec_snaps, &self.kernels, group)?
                }
                (MixerLayer::Dsa(dsa), BlockCache::Dsa(c)) => {
                    dsa.forward(&cur_attn_in, c, &self.kernels, group)?
                }
                _ => return Err(Exception::custom("block mixer / cache kind mismatch")),
            };

            // 2. Optional FFN / MoE + fused cross-sublayer / cross-block wide residual write+read!
            let (final_conn, final_u1, final_u2): (&WideResidualConn, Array, Option<Array>) =
                match &blk.ffn {
                    FfnLayer::None => (&blk.attn_conn, mixer_out, None),
                    FfnLayer::Dense(ffn) => {
                        let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                        let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                        let (ns, ffn_in) = wide_write_and_read(
                            &streams,
                            &blk.attn_conn,
                            &mixer_out,
                            None,
                            &ffn_conn.read_logit,
                            ffn_norm,
                            max_forget,
                            eps,
                            &self.kernels,
                        )?;
                        streams = ns;
                        let ffn_out = ffn.forward(&ffn_in, &self.kernels, group)?;
                        (ffn_conn, ffn_out, None)
                    }
                    FfnLayer::Moe(moe) => {
                        let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                        let ffn_norm = blk.ffn_norm.as_ref().unwrap();
                        let (ns, ffn_in) = wide_write_and_read(
                            &streams,
                            &blk.attn_conn,
                            &mixer_out,
                            None,
                            &ffn_conn.read_logit,
                            ffn_norm,
                            max_forget,
                            eps,
                            &self.kernels,
                        )?;
                        streams = ns;
                        let shortcut = cur_shortcut_in
                            .as_ref()
                            .expect("MoE block missing shortcut read");
                        let (routed, shared) =
                            moe.forward(&ffn_in, shortcut, &self.kernels, group)?;
                        (ffn_conn, routed, Some(shared))
                    }
                };

            // 3. Fused write of this block + read of next block (or final readout on last block!)
            if idx + 1 < n_blocks {
                let next_blk = &self.blocks[idx + 1];
                match next_blk.shortcut_read() {
                    Some((s_rl, s_w)) => {
                        let (ns, a_in, s_in) = wide_write_and_dual_read(
                            &streams,
                            final_conn,
                            &final_u1,
                            final_u2.as_ref(),
                            &next_blk.attn_conn.read_logit,
                            &next_blk.attn_norm,
                            s_rl,
                            s_w,
                            max_forget,
                            eps,
                            &self.kernels,
                        )?;
                        streams = ns;
                        cur_attn_in = a_in;
                        cur_shortcut_in = Some(s_in);
                    }
                    None => {
                        let (ns, a_in) = wide_write_and_read(
                            &streams,
                            final_conn,
                            &final_u1,
                            final_u2.as_ref(),
                            &next_blk.attn_conn.read_logit,
                            &next_blk.attn_norm,
                            max_forget,
                            eps,
                            &self.kernels,
                        )?;
                        streams = ns;
                        cur_attn_in = a_in;
                        cur_shortcut_in = None;
                    }
                }
            } else {
                // Last block: fuse final write + final wide_residual_readout + self.norm!
                let (ns, final_hidden) = wide_write_and_read(
                    &streams,
                    final_conn,
                    &final_u1,
                    final_u2.as_ref(),
                    &self.wide_readout.read_logit,
                    &self.norm,
                    max_forget,
                    eps,
                    &self.kernels,
                )?;
                let _ = ns;
                cache.offset += t;
                return Ok(final_hidden);
            }
        }
        unreachable!()
    }

    pub fn forward_hidden(
        &self,
        input_ids: &Array, // [T] I32
        cache: &mut ModelCache,
        save_spec_snaps: bool,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let embeds = self.embed_tokens.take_axis(input_ids, 0)?;
        self.forward_hidden_embeds(&embeds, cache, save_spec_snaps, group)
    }

    /// Compute exact FP32 vocab-sharded logits `[T, V_local]` F32.
    pub fn lm_head_local_fp32(&self, h: &Array) -> Result<Array, Exception> {
        self.kernels.apply_lm_head_fp32(h, &self.lm_head)
    }

    /// Exact distributed greedy argmax across vocab-sharded logits (`[T, V_local]` -> `Vec<i32>` of len `T`).
    fn greedy_from_local_logits(&self, logits: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let t = logits.shape()[0];
        let v_local = logits.shape()[1];
        let local_idx = mlx_rs::ops::indexing::argmax_axis(logits, -1, false)?; // [T] U32
        let local_val = logits
            .take_along_axis(&local_idx.reshape(&[t, 1])?, -1)?
            .reshape(&[t])?
            .as_dtype(Dtype::Float32)?; // [T] F32

        if self.world_size <= 1 || group.is_none() {
            let idx_i32 = local_idx.as_dtype(Dtype::Int32)?;
            idx_i32.eval()?;
            return Ok(idx_i32.as_slice::<i32>().to_vec());
        }

        let g = group.unwrap();
        // Pack [local_val (F32), local_idx (exact F32 since v_local=65536 << 2^24)] into ONE single all_gather!
        let pair = mlx_rs::ops::concatenate_axis(
            &[
                &local_val.reshape(&[1, t])?,
                &local_idx.as_dtype(Dtype::Float32)?.reshape(&[1, t])?,
            ],
            -1,
        )?; // [1, 2*T] F32
        let gathered = g.all_gather(&pair)?; // [W, 2*T] F32
        gathered.eval()?;
        let data = gathered.as_slice::<f32>();
        let w = self.world_size as usize;
        let tu = t as usize;
        let mut out = Vec::with_capacity(tu);
        for ti in 0..tu {
            let mut best_r = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for r in 0..w {
                let v = data[r * (2 * tu) + ti];
                if v > best_v {
                    best_v = v;
                    best_r = r;
                }
            }
            let local = data[best_r * (2 * tu) + tu + ti] as i32;
            out.push((best_r as i32) * v_local + local);
        }
        Ok(out)
    }

    /// Exact distributed greedy argmax across vocab-sharded FP32 logits (`[T, V_local]` -> `Vec<i32>`).
    pub fn greedy_tokens(&self, h: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let logits = self.lm_head_local_fp32(h)?; // [T, V_local] F32
        self.greedy_from_local_logits(&logits, group)
    }

    /// Ultra-fast draft-only greedy proposal (uses Q4 shadow `lm_head` when available -> 4x faster MTP drafting,
    /// while target verification ALWAYS uses exact BF16->FP32 `lm_head` so output is 100% lossless!).
    pub fn greedy_draft_tokens(&self, h: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        if let Some((qw, qs, qb)) = &self.lm_head_draft_q4 {
            let logits = mlx_rs::ops::quantized_matmul(
                h,
                qw,
                qs,
                qb,
                Some(true),
                Some(64),
                Some(4),
                Some("affine"),
            )?;
            return self.greedy_from_local_logits(&logits, group);
        }
        self.greedy_tokens(h, group)
    }

    /// Gather full FP32 logits `[T, V_total]` for temperature/min_p/top_p sampling or parity checks.
    pub fn full_logits_fp32(&self, h: &Array, group: Option<&Group>) -> Result<Array, Exception> {
        let local = self.lm_head_local_fp32(h)?; // [T, V_local] F32
        if self.world_size <= 1 || group.is_none() {
            return Ok(local);
        }
        let t = local.shape()[0];
        let v_local = local.shape()[1];
        let gathered = maybe_all_gather(group, local.reshape(&[1, t, v_local])?)?; // [W, T, V_local]
        gathered
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[t, self.world_size * v_local])
    }

    /// Sample one token per row from `h: [T, D]` using `SamplingParams` (exact greedy fast path when temp <= 0).
    pub fn sample_tokens(
        &self,
        h: &Array,
        params: &SamplingParams,
        rng_state: &mut u64,
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        if params.temperature <= 0.0 {
            return self.greedy_tokens(h, group);
        }
        // Full FP32 logits sampling with temperature + min_p + top_p (identical RNG state across all ranks!)
        let logits = self.full_logits_fp32(h, group)?; // [T, V] F32
        logits.eval()?;
        let t = logits.shape()[0] as usize;
        let v = logits.shape()[1] as usize;
        let data = logits.as_slice::<f32>();
        let inv_temp = 1.0f32 / params.temperature.max(1e-6);
        let mut out = Vec::with_capacity(t);

        for row in 0..t {
            let row_slice = &data[row * v..(row + 1) * v];
            let mut max_l = f32::NEG_INFINITY;
            for &x in row_slice {
                let s = x * inv_temp;
                if s > max_l {
                    max_l = s;
                }
            }
            // Compute unnormalized exp probabilities & filter by min_p
            let min_p_thresh = if params.min_p > 0.0 {
                params.min_p
            } else {
                0.0
            };
            // Since exp(max_l - max_l) = 1.0, p_i / p_max = exp(s_i - max_l) >= min_p!
            let log_min_p = if min_p_thresh > 0.0 {
                min_p_thresh.ln()
            } else {
                f32::NEG_INFINITY
            };
            let mut cands: Vec<(i32, f32)> = Vec::new();
            let mut sum = 0.0f64;
            for (idx, &x) in row_slice.iter().enumerate() {
                let d = x * inv_temp - max_l;
                if d >= log_min_p && d > -40.0 {
                    let p = d.exp();
                    cands.push((idx as i32, p));
                    sum += p as f64;
                }
            }
            if cands.is_empty() {
                // Fallback to argmax
                let best = row_slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as i32)
                    .unwrap_or(0);
                out.push(best);
                continue;
            }
            if params.top_p < 1.0 && cands.len() > 1 {
                cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let cutoff = params.top_p as f64 * sum;
                let mut cum = 0.0f64;
                let mut keep = 0usize;
                for &(_, p) in &cands {
                    cum += p as f64;
                    keep += 1;
                    if cum >= cutoff {
                        break;
                    }
                }
                cands.truncate(keep);
                sum = cum;
            }
            // Deterministic SplitMix64 draw (identical across all 4 TP ranks!)
            *rng_state = rng_state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = *rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let target = u * sum;
            let mut acc = 0.0f64;
            let mut chosen = cands[0].0;
            for &(idx, p) in &cands {
                acc += p as f64;
                if acc >= target {
                    chosen = idx;
                    break;
                }
            }
            out.push(chosen);
        }
        Ok(out)
    }

    /// Prefill prompt suffix starting from `cached_len` (chunked to keep peak Metal memory low!).
    /// Automatically saves a GDP checkpoint at `checkpoint_pos` (e.g. `[/MODEL_SETTINGS]` boundary)
    /// if it falls inside the prefilled suffix, plus periodic checkpoints every 2048 tokens!
    pub fn prefill_suffix(
        &self,
        prompt_ids: &[i32],
        cached_len: usize,
        checkpoint_pos: Option<usize>,
        cache: &mut ModelCache,
        use_mtp: bool,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        group: Option<&Group>,
    ) -> Result<(i32, Array, usize), Exception> {
        let total = prompt_ids.len();
        assert!(cached_len < total, "cached_len must be < prompt len");
        let chunk_size: usize = std::env::var("MISTRAL5_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);

        let mut pos = cached_len;
        let mut last_h: Option<Array> = None;
        let mut last_chunk_start = pos;

        // Bridge MTP cache from `cached_len - 1` -> `cached_len` using saved `last_hidden`!
        if use_mtp && cached_len > 0 {
            if let (Some(mtp), Some(mtp_cache)) = (&self.mtp, cache.mtp_dsa.as_mut()) {
                if mtp_cache.offset as usize + 1 == cached_len {
                    if let Some(prev_h) = cache.last_hidden.as_ref() {
                        let next_arr = Array::from_slice(&[prompt_ids[cached_len]], &[1]);
                        let m_bridge = mtp.forward(
                            &self.embed_tokens,
                            &next_arr,
                            prev_h,
                            mtp_cache,
                            &self.kernels,
                            group,
                        )?;
                        m_bridge.eval()?;
                    }
                }
            }
        }

        while pos < total {
            let mut end = (pos + chunk_size).min(total);
            // Align chunk boundary cleanly to system/tools/model-settings checkpoint so we save an exact GDP snapshot there!
            if let Some(cp) = checkpoint_pos {
                if cp > pos && cp < end {
                    end = cp;
                }
            }
            let slice = &prompt_ids[pos..end];
            let ids = Array::from_slice(slice, &[slice.len() as i32]);
            let h = self.forward_hidden(&ids, cache, false, group)?; // [L, D]

            // Sync MTP cache on prompt tokens shifted by 1:
            // MTP at index i predicts prompt[i+1] from (embed(prompt[i+1]), hidden(prompt[i])).
            // Wait: during prefill of prompt[0..total-1], MTP predicts prompt[1..total] ->
            // At chunk [pos..end], we can feed MTP for tokens up to `total - 1` using `prompt[pos+1..=end]`
            // and `h[0..chunk_len]`, leaving MTP ready right at the last prompt token!
            if use_mtp {
                if let Some(mtp) = &self.mtp {
                    let mtp_cache = cache.mtp_dsa.as_mut().unwrap();
                    let cur_mtp_len = mtp_cache.offset as usize;
                    // MTP position `i` corresponds to target position `i`, taking `(embed(prompt[i+1]), hidden[i])`!
                    // For tokens `p` in `pos..end` where `p + 1 < total`:
                    let feed_start = pos.max(cur_mtp_len);
                    let feed_end = end.min(total - 1);
                    if feed_end > feed_start {
                        let rel_s = (feed_start - pos) as i32;
                        let rel_e = (feed_end - pos) as i32;
                        let next_toks = &prompt_ids[feed_start + 1..feed_end + 1];
                        let next_arr = Array::from_slice(next_toks, &[next_toks.len() as i32]);
                        let h_sub = mlx_rs::ops::contiguous(&h.index((rel_s..rel_e, ..)))?;
                        let mtp_out =
                            mtp.forward(&self.embed_tokens, &next_arr, &h_sub, mtp_cache, &self.kernels, group)?;
                        mtp_out.eval()?;
                    }
                }
            }

            let h_last = mlx_rs::ops::contiguous(&h.index(((slice.len() as i32) - 1, ..)))?
                .reshape(&[1, self.config.params.dim])?;
            h_last.eval()?;
            last_h = Some(h_last);
            last_chunk_start = pos;
            pos = end;

            // Save GDP checkpoint at the exact system/tools/settings boundary (for Turn-1 95% prefix sharing!)
            if let Some(cp) = checkpoint_pos {
                if pos == cp {
                    cache.save_checkpoint(8, last_h.clone())?;
                }
            }
        }
        let _ = last_chunk_start;

        let h_final = last_h.unwrap();
        cache.last_hidden = Some(h_final.clone());
        let first_tok = self.sample_tokens(&h_final, sampling, rng_state, group)?[0];
        let mtp_valid_len = cache.mtp_offset() as usize;
        Ok((first_tok, h_final, mtp_valid_len))
    }

    /// Prefill with optional multimodal image embeddings merged into `[IMG]` token slots.
    pub fn prefill_with_embeds(
        &self,
        prompt_ids: &[i32],
        custom_embeds: Option<&Array>, // [total, D] BF16 when images are present
        cached_len: usize,
        checkpoint_pos: Option<usize>,
        cache: &mut ModelCache,
        use_mtp: bool,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        group: Option<&Group>,
    ) -> Result<(i32, Array, usize), Exception> {
        let Some(full_embeds) = custom_embeds else {
            return self.prefill_suffix(
                prompt_ids,
                cached_len,
                checkpoint_pos,
                cache,
                use_mtp,
                sampling,
                rng_state,
                group,
            );
        };
        let total = prompt_ids.len();
        let chunk_size: usize = 512;
        let mut pos = cached_len;
        let mut last_h: Option<Array> = None;

        while pos < total {
            let end = (pos + chunk_size).min(total);
            let emb_chunk = mlx_rs::ops::contiguous(&full_embeds.index((pos as i32..end as i32, ..)))?;
            let h = self.forward_hidden_embeds(&emb_chunk, cache, false, group)?;
            if use_mtp {
                if let Some(mtp) = &self.mtp {
                    let mtp_cache = cache.mtp_dsa.as_mut().unwrap();
                    let cur_mtp_len = mtp_cache.offset as usize;
                    let feed_start = pos.max(cur_mtp_len);
                    let feed_end = end.min(total - 1);
                    if feed_end > feed_start {
                        let rel_s = (feed_start - pos) as i32;
                        let rel_e = (feed_end - pos) as i32;
                        let next_toks = &prompt_ids[feed_start + 1..feed_end + 1];
                        let next_arr = Array::from_slice(next_toks, &[next_toks.len() as i32]);
                        let h_sub = mlx_rs::ops::contiguous(&h.index((rel_s..rel_e, ..)))?;
                        let mtp_out =
                            mtp.forward(&self.embed_tokens, &next_arr, &h_sub, mtp_cache, &self.kernels, group)?;
                        mtp_out.eval()?;
                    }
                }
            }
            let h_last = mlx_rs::ops::contiguous(&h.index(((end - pos) as i32 - 1, ..)))?
                .reshape(&[1, self.config.params.dim])?;
            h_last.eval()?;
            last_h = Some(h_last);
            pos = end;
        }
        let h_final = last_h.unwrap();
        cache.last_hidden = Some(h_final.clone());
        let first_tok = self.sample_tokens(&h_final, sampling, rng_state, group)?[0];
        let mtp_valid_len = cache.mtp_offset() as usize;
        Ok((first_tok, h_final, mtp_valid_len))
    }
}

/// Resumable, quantum-preemptible decode session (with interleaved chunked prefill
/// and sequential depth-k MTP speculative decoding!).
pub struct DecodeSession {
    pub cache: ModelCache,
    pub eos_ids: Vec<i32>,
    pub max_tokens: usize,
    pub spec_k: usize,
    pub sampling: SamplingParams,
    pub rng_state: u64,
    pub last_tok: i32,
    pub last_h: Option<Array>, // [1, D] BF16 once prefill completes
    pub generated: Vec<i32>,
    pub prompt_len: usize,
    pub cached_len: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted_drafts: usize,
    pub hit_eos: bool,
    pub finished: bool,
    // Resumable chunked prefill state (freed immediately when `prefill_done` becomes true)
    pub prefill_done: bool,
    prefill_prompt: Vec<i32>,
    prefill_embeds: Option<Array>,
    prefill_pos: usize,
    prefill_checkpoint_pos: Option<usize>,
    prefill_chunk_size: usize,
}

impl DecodeSession {
    /// Initialize a session ready for resumable interleaved chunked prefill.
    pub fn begin_prefill(
        model: &Mistral5Model,
        prompt_ids: &[i32],
        custom_embeds: Option<Array>,
        eos_ids: &[i32],
        max_tokens: usize,
        spec_k: usize,
        sampling: SamplingParams,
        checkpoint_pos: Option<usize>,
        mut cache: ModelCache,
        cached_len: usize,
        prefill_chunk_size: usize,
        group: Option<&Group>,
    ) -> Result<Self, Exception> {
        let total = prompt_ids.len();
        assert!(cached_len < total, "cached_len must be < prompt len");
        let use_mtp = spec_k > 0 && model.mtp.is_some();
        let t0 = Instant::now();

        // Bridge MTP cache from `cached_len - 1` -> `cached_len` using saved `last_hidden`!
        if use_mtp && cached_len > 0 {
            if let (Some(mtp), Some(mtp_cache)) = (&model.mtp, cache.mtp_dsa.as_mut()) {
                if mtp_cache.offset as usize + 1 == cached_len {
                    if let Some(prev_h) = cache.last_hidden.as_ref() {
                        let next_arr = Array::from_slice(&[prompt_ids[cached_len]], &[1]);
                        let m_bridge = mtp.forward(
                            &model.embed_tokens,
                            &next_arr,
                            prev_h,
                            mtp_cache,
                            &model.kernels,
                            group,
                        )?;
                        m_bridge.eval()?;
                    }
                }
            }
        }
        let bridge_secs = t0.elapsed().as_secs_f64();

        Ok(Self {
            cache,
            eos_ids: eos_ids.to_vec(),
            max_tokens,
            spec_k: if use_mtp { spec_k.min(6) } else { 0 },
            sampling,
            rng_state: sampling.seed,
            last_tok: 0,
            last_h: None,
            generated: Vec::new(),
            prompt_len: total,
            cached_len,
            prefill_secs: bridge_secs,
            decode_secs: 0.0,
            verify_steps: 0,
            total_drafted: 0,
            total_accepted_drafts: 0,
            hit_eos: false,
            finished: false,
            prefill_done: false,
            prefill_prompt: prompt_ids.to_vec(),
            prefill_embeds: custom_embeds,
            prefill_pos: cached_len,
            prefill_checkpoint_pos: checkpoint_pos,
            prefill_chunk_size: prefill_chunk_size.max(64),
        })
    }

    /// Execute ONE chunk of prefill (so concurrent decode slots can interleave every ~0.9s!).
    /// Returns `(tokens_done, tokens_total, first_tokens_if_prefill_finished)`.
    pub fn step_prefill_chunk(
        &mut self,
        model: &Mistral5Model,
        group: Option<&Group>,
    ) -> Result<(usize, usize, Option<Vec<i32>>), Exception> {
        if self.prefill_done {
            return Ok((self.prompt_len, self.prompt_len, None));
        }
        let t0 = Instant::now();
        let total = self.prompt_len;
        let pos = self.prefill_pos;
        let mut end = (pos + self.prefill_chunk_size).min(total);
        if let Some(cp) = self.prefill_checkpoint_pos {
            if cp > pos && cp < end {
                end = cp;
            }
        }

        let is_multimodal = self.prefill_embeds.is_some();
        let h = if let Some(ref full_embeds) = self.prefill_embeds {
            let emb_chunk =
                mlx_rs::ops::contiguous(&full_embeds.index((pos as i32..end as i32, ..)))?;
            model.forward_hidden_embeds(&emb_chunk, &mut self.cache, false, group)?
        } else {
            let slice = &self.prefill_prompt[pos..end];
            let ids = Array::from_slice(slice, &[slice.len() as i32]);
            model.forward_hidden(&ids, &mut self.cache, false, group)?
        };

        if self.spec_k > 0 {
            if let Some(mtp) = &model.mtp {
                let mtp_cache = self.cache.mtp_dsa.as_mut().unwrap();
                let cur_mtp_len = mtp_cache.offset as usize;
                let feed_start = pos.max(cur_mtp_len);
                let feed_end = end.min(total - 1);
                if feed_end > feed_start {
                    let rel_s = (feed_start - pos) as i32;
                    let rel_e = (feed_end - pos) as i32;
                    let next_toks = &self.prefill_prompt[feed_start + 1..feed_end + 1];
                    let next_arr = Array::from_slice(next_toks, &[next_toks.len() as i32]);
                    let h_sub = mlx_rs::ops::contiguous(&h.index((rel_s..rel_e, ..)))?;
                    let mtp_out = mtp.forward(
                        &model.embed_tokens,
                        &next_arr,
                        &h_sub,
                        mtp_cache,
                        &model.kernels,
                        group,
                    )?;
                    mtp_out.eval()?;
                }
            }
        }

        let h_last = mlx_rs::ops::contiguous(&h.index(((end - pos) as i32 - 1, ..)))?
            .reshape(&[1, model.config.params.dim])?;
        h_last.eval()?;
        self.prefill_pos = end;

        if !is_multimodal {
            if let Some(cp) = self.prefill_checkpoint_pos {
                if self.prefill_pos == cp {
                    self.cache.save_checkpoint(8, Some(h_last.clone()))?;
                }
            }
        }

        if self.prefill_pos >= total {
            self.prefill_done = true;
            self.prefill_embeds = None;
            self.prefill_prompt.clear();
            self.prefill_prompt.shrink_to_fit();
            self.cache.last_hidden = Some(h_last.clone());
            let first_tok =
                model.sample_tokens(&h_last, &self.sampling, &mut self.rng_state, group)?[0];
            self.prefill_secs += t0.elapsed().as_secs_f64();
            self.last_tok = first_tok;
            self.last_h = Some(h_last);
            self.hit_eos = self.eos_ids.contains(&first_tok);
            self.generated.push(first_tok);
            self.finished = self.max_tokens <= 1 || self.hit_eos;
            Ok((total, total, Some(vec![first_tok])))
        } else {
            self.prefill_secs += t0.elapsed().as_secs_f64();
            Ok((self.prefill_pos, total, None))
        }
    }

    pub fn start(
        model: &Mistral5Model,
        prompt_ids: &[i32],
        custom_embeds: Option<&Array>,
        eos_ids: &[i32],
        max_tokens: usize,
        spec_k: usize,
        sampling: SamplingParams,
        checkpoint_pos: Option<usize>,
        cache: ModelCache,
        cached_len: usize,
        group: Option<&Group>,
    ) -> Result<(Self, Vec<i32>), Exception> {
        let chunk_size: usize = std::env::var("MISTRAL5_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let mut sess = Self::begin_prefill(
            model,
            prompt_ids,
            custom_embeds.cloned(),
            eos_ids,
            max_tokens,
            spec_k,
            sampling,
            checkpoint_pos,
            cache,
            cached_len,
            chunk_size,
            group,
        )?;
        loop {
            if let (_, _, Some(first_toks)) = sess.step_prefill_chunk(model, group)? {
                return Ok((sess, first_toks));
            }
        }
    }

    /// Run up to `quantum_steps` decode/verify iterations and return newly emitted tokens.
    pub fn step_quantum(
        &mut self,
        model: &Mistral5Model,
        quantum_steps: usize,
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        let mut emitted = Vec::new();
        if self.finished {
            return Ok(emitted);
        }
        let t0 = Instant::now();

        for _ in 0..quantum_steps {
            if self.finished {
                break;
            }
            let remaining = self.max_tokens.saturating_sub(self.generated.len());
            if remaining == 0 {
                self.finished = true;
                break;
            }

            let k = if self.spec_k > 0 && model.mtp.is_some() && remaining > 1 {
                self.spec_k.min(remaining - 1)
            } else {
                0
            };

            if k == 0 {
                // Standard 1-token autoregressive decode step
                let id_arr = Array::from_slice(&[self.last_tok], &[1]);
                let h = model.forward_hidden(&id_arr, &mut self.cache, false, group)?;
                let next_tok =
                    model.sample_tokens(&h, &self.sampling, &mut self.rng_state, group)?[0];
                // Keep MTP cache synced if MTP is enabled (for multi-turn prefix reuse)
                if self.spec_k > 0 {
                    if let (Some(mtp), Some(mtp_cache), Some(prev_h)) = (
                        &model.mtp,
                        self.cache.mtp_dsa.as_mut(),
                        self.last_h.as_ref(),
                    ) {
                        let m_out = mtp.forward(
                            &model.embed_tokens,
                            &id_arr,
                            prev_h,
                            mtp_cache,
                            &model.kernels,
                            group,
                        )?;
                        m_out.eval()?;
                    }
                }
                self.verify_steps += 1;
                self.last_tok = next_tok;
                self.cache.last_hidden = Some(h.clone());
                self.last_h = Some(h);
                self.generated.push(next_tok);
                emitted.push(next_tok);
                if self.eos_ids.contains(&next_tok) {
                    self.hit_eos = true;
                    self.finished = true;
                    break;
                }
                if self.generated.len() >= self.max_tokens {
                    self.finished = true;
                    break;
                }
            } else {
                // Sequential depth-k MTP speculative draft + exact target verification + GDP rollback!
                let mtp = model.mtp.as_ref().unwrap();
                let base_main_off = self.cache.main_offset();
                let base_mtp_off = self.cache.mtp_offset();

                // 1. Draft `k` speculative tokens sequentially through the single MTP layer
                let mut drafts: Vec<i32> = Vec::with_capacity(k);
                let mut d_tok = self.last_tok;
                let mut d_h = self
                    .last_h
                    .as_ref()
                    .expect("last_h set before decode")
                    .clone();
                for _ in 0..k {
                    let inp = Array::from_slice(&[d_tok], &[1]);
                    let mtp_cache = self.cache.mtp_dsa.as_mut().unwrap();
                    let next_h = mtp.forward(
                        &model.embed_tokens,
                        &inp,
                        &d_h,
                        mtp_cache,
                        &model.kernels,
                        group,
                    )?;
                    // Draft greedily via 4x faster Q4 shadow head (target verify ALWAYS uses exact BF16->FP32!)
                    let draft_id = model.greedy_draft_tokens(&next_h, group)?[0];
                    drafts.push(draft_id);
                    d_tok = draft_id;
                    d_h = next_h;
                }
                // Position 0 (`verify_ids[0]`, `self.last_h`) is ALWAYS exact & ALWAYS accepted (`n_commit >= 1`)!
                // Truncate to `base_mtp_off + 1` so we NEVER recompute position 0!
                self.cache.truncate_mtp(base_mtp_off + 1);

                // 2. Verify `[last_tok, d_0, d_1, ..., d_{k-1}]` (`k + 1` tokens) in ONE forward pass
                //    with `save_spec_snaps = true` so all 40 GDP layers record exact states at 0..=k!
                let mut verify_ids = Vec::with_capacity(k + 1);
                verify_ids.push(self.last_tok);
                verify_ids.extend_from_slice(&drafts);
                let v_arr = Array::from_slice(&verify_ids, &[(k + 1) as i32]);
                let h_all = model.forward_hidden(&v_arr, &mut self.cache, true, group)?; // [k+1, D]

                // Target proposals for all k+1 positions
                let target_toks =
                    model.sample_tokens(&h_all, &self.sampling, &mut self.rng_state, group)?;

                // Compare drafts[i] against target_toks[i]
                let mut n_accepted_drafts = 0usize;
                for i in 0..k {
                    if target_toks[i] == drafts[i] {
                        n_accepted_drafts += 1;
                    } else {
                        break;
                    }
                }
                // Determine exact tokens to emit & commit (clamped at EOS or max_tokens so main_offset,
                // mtp_offset, generated, and last_h remain 100% in lockstep for multi-turn cache reuse!)
                let max_emit = n_accepted_drafts + 1;
                let mut emit_count = 0usize;
                let mut hit_eos_now = false;
                let mut hit_max_now = false;
                for i in 0..max_emit {
                    emit_count += 1;
                    let tok = target_toks[i];
                    if self.eos_ids.contains(&tok) {
                        hit_eos_now = true;
                        break;
                    }
                    if self.generated.len() + emit_count >= self.max_tokens {
                        hit_max_now = true;
                        break;
                    }
                }
                let n_commit = emit_count as i32; // in 1..=(k+1)

                // 3. Exact O(1) rollback across ALL 40 GDP recurrent/conv states and 12 DSA KV caches!
                self.cache.commit_spec_accept(base_main_off, n_commit)?;

                // 4. Sync MTP cache ONLY for positions `1..n_commit` (position 0 is already exact at `base_mtp_off`!).
                //    Skip blocking `.eval()` so MLX pipelines it seamlessly into Draft 0 of the next step!
                if n_commit > 1 {
                    let mtp_cache = self.cache.mtp_dsa.as_mut().unwrap();
                    let h_prev_slice =
                        mlx_rs::ops::contiguous(&h_all.index((..(n_commit - 1), ..)))?;
                    let committed_in =
                        Array::from_slice(&verify_ids[1..n_commit as usize], &[n_commit - 1]);
                    let _m_sync = mtp.forward(
                        &model.embed_tokens,
                        &committed_in,
                        &h_prev_slice,
                        mtp_cache,
                        &model.kernels,
                        group,
                    )?;
                }

                // 5. Emit committed tokens & check EOS
                self.verify_steps += 1;
                self.total_drafted += k;
                self.total_accepted_drafts += emit_count.saturating_sub(1);

                for i in 0..emit_count {
                    let tok = target_toks[i];
                    self.generated.push(tok);
                    emitted.push(tok);
                    self.last_tok = tok;
                }
                if hit_eos_now {
                    self.hit_eos = true;
                    self.finished = true;
                } else if hit_max_now {
                    self.finished = true;
                }
                let last_idx_used = (emit_count - 1) as i32;
                let new_last_h =
                    mlx_rs::ops::contiguous(&h_all.index((last_idx_used, ..)))?
                        .reshape(&[1, model.config.params.dim])?;
                self.cache.last_hidden = Some(new_last_h.clone());
                self.last_h = Some(new_last_h);
            }
        }

        self.decode_secs += t0.elapsed().as_secs_f64();
        Ok(emitted)
    }

    pub fn into_stats_and_cache(mut self) -> (GenStats, ModelCache) {
        if let Some(h) = self.last_h {
            self.cache.last_hidden = Some(h);
        }
        let stats = GenStats {
            prompt_tokens: self.prompt_len,
            cached_prompt_tokens: self.cached_len,
            generated_tokens: self.generated.len(),
            prefill_secs: self.prefill_secs,
            decode_secs: self.decode_secs,
            verify_steps: self.verify_steps,
            total_drafted: self.total_drafted,
            total_accepted_drafts: self.total_accepted_drafts,
            mtp_valid_len: self.cache.mtp_offset() as usize,
            hit_eos: self.hit_eos,
            tokens: self.generated,
        };
        (stats, self.cache)
    }
}
