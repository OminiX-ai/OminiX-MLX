//! Full Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) model + Sequential Depth-3 MTP
//! speculative decoding engine.

use std::time::Instant;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::{BlockCache, DsaCache, GdpState, ModelCache};
use crate::config::Mistral5Config;
use crate::dist::{maybe_all_gather, Group};
use crate::dsa::DsaAttention;
use crate::gdp::GdpAttention;
use crate::moe::{DenseFfn, LatentMoe};
use crate::mxfp4::{fast_rms_norm, LinearWeight, Mistral5Kernels};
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
    pub norm_e: Array,        // [D] BF16
    pub norm_h: Array,        // [D] BF16
    pub linear: LinearWeight, // [D, 2*D] (replicated -> zero all-reduce!; Q4 affine when draft_q4_mtp=1)
    pub norm: Array,          // [D] BF16
    pub attn_norm: Array,     // [D] BF16
    pub ffn_norm: Array,      // [D] BF16
    pub dsa: DsaAttention,    // Full DSA + Lightning Indexer
    pub moe: LatentMoe,       // LatentMoE (no shortcut, uses post-attention normed state)
    pub norm_eps: f32,
    pub depth: usize, // 3
}

impl MtpLayer {
    /// Forward sequential MTP block on `(input_ids [L], prev_hidden [L, D])`.
    pub fn forward(
        &self,
        embed_tokens: &Array,
        input_ids: &Array,   // [L] I32
        prev_hidden: &Array, // [L, D] BF16
        cache: &mut DsaCache,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let emb = embed_tokens.take_axis(input_ids, 0)?; // [L, D] BF16
        let e_n = fast_rms_norm(&emb, &self.norm_e, self.norm_eps)?;
        let h_n = fast_rms_norm(prev_hidden, &self.norm_h, self.norm_eps)?;
        let cat = mlx_rs::ops::concatenate_axis(&[&e_n, &h_n], -1)?; // [L, 2*D]
        let x = self.linear.matmul(&cat)?; // [L, D]

        let normed_attn = fast_rms_norm(&x, &self.attn_norm, self.norm_eps)?;
        let attn_out = self.dsa.forward(&normed_attn, cache, kernels, group)?;
        let res = x.add(&attn_out)?;

        let normed_ffn = fast_rms_norm(&res, &self.ffn_norm, self.norm_eps)?;
        let (routed, shared) = self.moe.forward(&normed_ffn, &normed_ffn, kernels, group)?;
        let out = res.add(&routed)?.add(&shared)?;
        fast_rms_norm(&out, &self.norm, self.norm_eps)
    }

    /// Continuous-batching MTP forward for `B` slots packed along axis 0.
    /// Reads `linear`, `dsa`, and `moe` weights ONCE for all `B` slots!
    pub fn forward_batch(
        &self,
        embed_tokens: &Array,
        input_ids_packed: &Array,   // [T_tot] I32
        prev_hidden_packed: &Array, // [T_tot, D] BF16
        caches: &mut [&mut DsaCache],
        token_counts: &[i32],
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        if caches.len() == 1 {
            return self.forward(
                embed_tokens,
                input_ids_packed,
                prev_hidden_packed,
                caches[0],
                kernels,
                group,
            );
        }
        let emb = embed_tokens.take_axis(input_ids_packed, 0)?;
        let e_n = fast_rms_norm(&emb, &self.norm_e, self.norm_eps)?;
        let h_n = fast_rms_norm(prev_hidden_packed, &self.norm_h, self.norm_eps)?;
        let cat = mlx_rs::ops::concatenate_axis(&[&e_n, &h_n], -1)?;
        let x = self.linear.matmul(&cat)?;

        let normed_attn = fast_rms_norm(&x, &self.attn_norm, self.norm_eps)?;
        let attn_out =
            self.dsa
                .forward_batch(&normed_attn, caches, token_counts, kernels, group)?;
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
    pub ngram_steps: usize,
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
                if t > 4 {
                    static PREFILL_EVAL_EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    let every = *PREFILL_EVAL_EVERY.get_or_init(|| {
                        std::env::var("MISTRAL5_PREFILL_EVAL_EVERY")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0)
                    });
                    if every > 0 && (idx + 1) % every == 0 {
                        if let Some(ref sc) = cur_shortcut_in {
                            mlx_rs::transforms::eval([&streams, &cur_attn_in, sc])?;
                        } else {
                            mlx_rs::transforms::eval([&streams, &cur_attn_in])?;
                        }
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

    /// True continuous-batching 52-block forward across `B` concurrent slots packed along axis 0!
    /// Streams all dense/shared/GDP/DSA projection weights ONCE and executes the 91 TB5 RDMA
    /// barriers ONCE across all `B` concurrent requests!
    pub fn forward_hidden_batch(
        &self,
        input_ids_packed: &Array, // [sum(token_counts)] I32
        caches: &mut [&mut ModelCache],
        token_counts: &[i32],
        save_spec_snaps: &[bool],
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        if caches.len() == 1 {
            return self.forward_hidden(input_ids_packed, caches[0], save_spec_snaps[0], group);
        }
        let embeds = self.embed_tokens.take_axis(input_ids_packed, 0)?; // [T_tot, D] BF16
        let num_streams = self.config.num_residual_streams();
        let max_forget = self.config.wide_residual_max_forget();
        let eps = self.config.params.norm_eps;

        let mut streams = init_wide_streams(&embeds, num_streams)?; // [T_tot, 3, D]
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

            // 1. Batched Mixer (shared weights & single TP all-sum across all B slots!)
            let mixer_out = match &blk.mixer {
                MixerLayer::Gdp(gdp) => {
                    let mut st_refs: Vec<&mut GdpState> = Vec::with_capacity(caches.len());
                    for c in caches.iter_mut() {
                        match &mut c.blocks[idx] {
                            BlockCache::Gdp(st) => st_refs.push(st),
                            _ => return Err(Exception::custom("block mixer / cache kind mismatch")),
                        }
                    }
                    gdp.forward_batch(
                        &cur_attn_in,
                        &mut st_refs,
                        token_counts,
                        save_spec_snaps,
                        &self.kernels,
                        group,
                    )?
                }
                MixerLayer::Dsa(dsa) => {
                    let mut c_refs: Vec<&mut DsaCache> = Vec::with_capacity(caches.len());
                    for c in caches.iter_mut() {
                        match &mut c.blocks[idx] {
                            BlockCache::Dsa(dc) => c_refs.push(dc),
                            _ => return Err(Exception::custom("block mixer / cache kind mismatch")),
                        }
                    }
                    dsa.forward_batch(&cur_attn_in, &mut c_refs, token_counts, &self.kernels, group)?
                }
            };

            // 2. Token-independent FFN / MoE (automatically batched across T_tot!)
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

            // 3. Fused write + next-block read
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
                if embeds.shape()[0] > 4 {
                    static PREFILL_EVAL_EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    let every = *PREFILL_EVAL_EVERY.get_or_init(|| {
                        std::env::var("MISTRAL5_PREFILL_EVAL_EVERY")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0)
                    });
                    if every > 0 && (idx + 1) % every == 0 {
                        if let Some(ref sc) = cur_shortcut_in {
                            mlx_rs::transforms::eval([&streams, &cur_attn_in, sc])?;
                        } else {
                            mlx_rs::transforms::eval([&streams, &cur_attn_in])?;
                        }
                    }
                }
            } else {
                let (_ns, final_hidden) = wide_write_and_read(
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
                for (c, &ti) in caches.iter_mut().zip(token_counts) {
                    c.offset += ti;
                }
                return Ok(final_hidden);
            }
        }
        unreachable!()
    }

    /// Compute exact FP32 vocab-sharded logits `[T, V_local]` F32.
    pub fn lm_head_local_fp32(&self, h: &Array) -> Result<Array, Exception> {
        self.kernels.apply_lm_head_fp32(h, &self.lm_head)
    }

    /// Exact distributed greedy argmax staying 100% on GPU (`[T]` F32 val, `[T]` U32 idx -> `[T]` I32 GPU Array).
    /// Zero CPU-GPU sync so Depth-k MTP drafting + 52-block verify chain in ONE Metal command queue!
    fn greedy_from_local_val_idx_gpu(
        &self,
        local_val: &Array,
        local_idx: &Array,
        v_local: i32,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let t = local_val.shape()[0];
        if self.world_size <= 1 || group.is_none() {
            return local_idx.as_dtype(Dtype::Int32);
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
        let vals = gathered.index((.., ..t)); // [W, T] F32
        let idxs = gathered.index((.., t..)); // [W, T] F32
        let best_rank = mlx_rs::ops::indexing::argmax_axis(&vals, 0, false)?; // [T] U32
        let best_local = idxs
            .take_along_axis(&best_rank.reshape(&[1, t])?, 0)?
            .reshape(&[t])?
            .as_dtype(Dtype::Int32)?; // [T] I32
        best_rank
            .as_dtype(Dtype::Int32)?
            .multiply(Array::from_int(v_local))?
            .add(&best_local)
    }

    /// Exact distributed greedy argmax on GPU using fused `bf16_lm_head_argmax` (`[T, D] -> [T]` I32).
    pub fn greedy_tokens_gpu(&self, h: &Array, group: Option<&Group>) -> Result<Array, Exception> {
        let (local_val, local_idx) = self.kernels.apply_lm_head_local_argmax(h, &self.lm_head)?;
        self.greedy_from_local_val_idx_gpu(&local_val, &local_idx, self.lm_head.shape()[0], group)
    }

    /// Exact distributed greedy argmax across vocab-sharded FP32 logits (`[T, V_local]` -> `Vec<i32>`).
    pub fn greedy_tokens(&self, h: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let arr = self.greedy_tokens_gpu(h, group)?;
        arr.eval()?;
        Ok(arr.as_slice::<i32>().to_vec())
    }

    /// Ultra-fast draft-only greedy proposal staying 100% on GPU (`[T, D] -> [T]` I32, zero `.eval()`!).
    /// Uses Q4 shadow `lm_head` when available -> 4x faster MTP drafting, while target verification
    /// ALWAYS uses exact BF16->FP32 `lm_head` so output is 100% lossless!
    pub fn greedy_draft_tokens_gpu(&self, h: &Array, group: Option<&Group>) -> Result<Array, Exception> {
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
            let t = logits.shape()[0];
            let local_idx = mlx_rs::ops::indexing::argmax_axis(&logits, -1, false)?;
            let local_val = logits
                .take_along_axis(&local_idx.reshape(&[t, 1])?, -1)?
                .reshape(&[t])?
                .as_dtype(Dtype::Float32)?;
            return self.greedy_from_local_val_idx_gpu(
                &local_val,
                &local_idx,
                self.lm_head.shape()[0],
                group,
            );
        }
        self.greedy_tokens_gpu(h, group)
    }

    pub fn greedy_draft_tokens(&self, h: &Array, group: Option<&Group>) -> Result<Vec<i32>, Exception> {
        let arr = self.greedy_draft_tokens_gpu(h, group)?;
        arr.eval()?;
        Ok(arr.as_slice::<i32>().to_vec())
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

    /// Sample a single token from a materialized FP32 logit row (deterministic across all TP ranks).
    fn sample_row_from_logits(
        row_slice: &[f32],
        params: &SamplingParams,
        rng_state: &mut u64,
    ) -> i32 {
        if params.temperature <= 0.0 {
            return row_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i32)
                .unwrap_or(0);
        }
        let inv_temp = 1.0f32 / params.temperature.max(1e-6);
        let mut max_l = f32::NEG_INFINITY;
        for &x in row_slice {
            let s = x * inv_temp;
            if s > max_l {
                max_l = s;
            }
        }
        let log_min_p = if params.min_p > 0.0 {
            params.min_p.ln()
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
            return row_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i32)
                .unwrap_or(0);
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
        chosen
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
        let mut out = Vec::with_capacity(t);
        for row in 0..t {
            let row_slice = &data[row * v..(row + 1) * v];
            out.push(Self::sample_row_from_logits(row_slice, params, rng_state));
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

/// Deterministic prompt + history N-gram speculative drafter (0 ms GPU cost, 100% lossless!).
/// Searches backward over the most recent 32K tokens for the most recent exact suffix match
/// of length down to `min_match` (clamped to `[3, 6]`), and returns up to `max_k` following tokens.
pub fn ngram_draft_with_min(history: &[i32], max_k: usize, min_match: usize) -> Vec<i32> {
    let n = history.len();
    let min_m = min_match.clamp(3, 6);
    if max_k == 0 || n <= min_m + 1 {
        return Vec::new();
    }
    let window_start = n.saturating_sub(32_768);
    for n_match in (min_m..=6).rev() {
        if n <= n_match + 1 {
            continue;
        }
        let needle = &history[n - n_match..n];
        let last_start = n - n_match - 1;
        let mut pos = last_start;
        loop {
            if &history[pos..pos + n_match] == needle {
                let start = pos + n_match;
                let end = (start + max_k).min(n);
                if end > start {
                    return history[start..end].to_vec();
                }
            }
            if pos == window_start {
                break;
            }
            pos -= 1;
        }
    }
    Vec::new()
}

pub fn ngram_draft(history: &[i32], max_k: usize) -> Vec<i32> {
    ngram_draft_with_min(history, max_k, 3)
}

/// Resumable, quantum-preemptible decode session (with interleaved chunked prefill,
/// hybrid N-gram + Q4 Depth-k MTP speculative decoding, and continuous batching!).
pub struct DecodeSession {
    pub cache: ModelCache,
    pub eos_ids: Vec<i32>,
    pub max_tokens: usize,
    pub spec_k: usize,
    pub ngram_k: usize,
    pub sampling: SamplingParams,
    pub rng_state: u64,
    pub last_tok: i32,
    pub last_h: Option<Array>, // [1, D] BF16 once prefill completes
    pub generated: Vec<i32>,
    pub history: Vec<i32>, // Recent prompt + generated tokens for N-gram drafting
    pub prompt_len: usize,
    pub cached_len: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted_drafts: usize,
    pub ngram_steps: usize,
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
        let default_ngram_k: usize = std::env::var("MISTRAL5_NGRAM_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6);
        let ngram_k = if spec_k > 0 {
            default_ngram_k.min(6)
        } else {
            0
        };
        let hist_start = prompt_ids.len().saturating_sub(32_768);
        let history = prompt_ids[hist_start..].to_vec();

        Ok(Self {
            cache,
            eos_ids: eos_ids.to_vec(),
            max_tokens,
            spec_k: if use_mtp { spec_k.min(6) } else { 0 },
            ngram_k,
            sampling,
            rng_state: sampling.seed,
            last_tok: 0,
            last_h: None,
            generated: Vec::new(),
            history,
            prompt_len: total,
            cached_len,
            prefill_secs: bridge_secs,
            decode_secs: 0.0,
            verify_steps: 0,
            total_drafted: 0,
            total_accepted_drafts: 0,
            ngram_steps: 0,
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
            self.history.push(first_tok);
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

    /// Run up to `quantum_steps` decode/verify iterations for a single session.
    pub fn step_quantum(
        &mut self,
        model: &Mistral5Model,
        quantum_steps: usize,
        group: Option<&Group>,
    ) -> Result<Vec<i32>, Exception> {
        let mut out = step_continuous_batch(model, &mut [self], quantum_steps, group)?;
        Ok(out.pop().unwrap_or_default())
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
            ngram_steps: self.ngram_steps,
            mtp_valid_len: self.cache.mtp_offset() as usize,
            hit_eos: self.hit_eos,
            tokens: self.generated,
        };
        (stats, self.cache)
    }
}

/// True Continuous Batching across `B = 1..=N` concurrent decoding sessions!
/// - Streams all dense/shared/GDP/DSA/lm_head weights ONCE and executes the 91 TB5 RDMA
///   barriers ONCE across all `B` concurrent slots.
/// - Combines per-slot zero-cost Prompt N-gram drafting with batched Q4 MTP drafting
///   (and exact per-slot O(1) GDP + DSA rollback + exact MTP cache synchronization).
/// - Stops the quantum early if any slot finishes so the caller can emit `Done` immediately.
pub fn step_continuous_batch(
    model: &Mistral5Model,
    sessions: &mut [&mut DecodeSession],
    quantum_steps: usize,
    group: Option<&Group>,
) -> Result<Vec<Vec<i32>>, Exception> {
    let b = sessions.len();
    let mut emitted_all: Vec<Vec<i32>> = (0..b).map(|_| Vec::new()).collect();
    if b == 0 {
        return Ok(emitted_all);
    }

    let t0 = Instant::now();
    for _ in 0..quantum_steps {
        let mut any_done = false;
        for s in sessions.iter_mut() {
            if s.finished {
                any_done = true;
                break;
            }
            if s.generated.len() >= s.max_tokens {
                s.finished = true;
                any_done = true;
                break;
            }
        }
        if any_done {
            break;
        }

        // Empirical batch-adaptive speculative depth cap on 4x M5 Ultra:
        //   B=1:    k<=6 (MTP spec_k=3 + N-gram up to 6 -> peak single-stream latency)
        //   B=2..4: k<=2 (T_tot <= 12 -> +5% faster than k=3 on MoE expert bandwidth!)
        //   B=5..8: k<=1 (T_tot <= 16 -> single-pass bf16_lm_head_fp32, peak 287 tok/s!)
        //   B>=9:   k=0  (T_tot = B   -> zero draft overhead, peak 354 tok/s @ B=16!)
        let (ngram_cap, mtp_cap) = match b {
            1 => (6usize, 6usize),
            2..=4 => (2usize, 2usize),
            5..=8 => (1usize, 1usize),
            _ => (0usize, 0usize),
        };

        let mut drafts: Vec<Vec<i32>> = vec![Vec::new(); b];
        let mut used_mtp_draft: Vec<bool> = vec![false; b];
        let mut mtp_k_need: Vec<usize> = vec![0; b];
        let mut base_mtp_offs: Vec<i32> = vec![0; b];
        let mut base_main_offs: Vec<i32> = vec![0; b];
        let mut prev_last_h: Vec<Array> = Vec::with_capacity(b);

        for i in 0..b {
            base_main_offs[i] = sessions[i].cache.main_offset();
            base_mtp_offs[i] = sessions[i].cache.mtp_offset();
            prev_last_h.push(
                sessions[i]
                    .last_h
                    .as_ref()
                    .expect("last_h must be set before decode")
                    .clone(),
            );
            let remaining = sessions[i].max_tokens.saturating_sub(sessions[i].generated.len());
            if remaining <= 1 {
                continue;
            }
            let has_mtp = sessions[i].spec_k > 0 && model.mtp.is_some();
            let max_ng = sessions[i].ngram_k.min(ngram_cap).min(remaining - 1);
            if max_ng > 0 {
                // Require >=4-token exact suffix match when overriding trained Q4 MTP so short
                // coincidental 3-token code matches never steal high-hit steps from MTP!
                let min_match = if has_mtp { 4 } else { 3 };
                let ng = ngram_draft_with_min(&sessions[i].history, max_ng, min_match);
                let min_trigger = if has_mtp { max_ng.min(3) } else { 1 };
                if ng.len() >= min_trigger {
                    drafts[i] = ng;
                    sessions[i].ngram_steps += 1;
                    continue;
                }
            }
            if has_mtp {
                mtp_k_need[i] = sessions[i].spec_k.min(mtp_cap).min(remaining - 1);
                if mtp_k_need[i] > 0 {
                    used_mtp_draft[i] = true;
                }
            }
        }

        // Zero-sync GPU-resident batched Q4 MTP drafting: chains all `max_mtp_k` draft steps +
        // 52-block target verify into ONE pipelined Metal graph with ZERO intermediate `.eval()` stalls!
        let max_mtp_k = mtp_k_need.iter().copied().max().unwrap_or(0);
        let mut mtp_draft_arrs: Vec<Vec<Array>> = (0..b).map(|_| Vec::new()).collect();
        if max_mtp_k > 0 {
            let mtp = model.mtp.as_ref().unwrap();
            let mut d_tok_arrs: Vec<Array> = sessions
                .iter()
                .map(|s| Array::from_slice(&[s.last_tok], &[1]))
                .collect();
            let mut d_hs: Vec<Array> = prev_last_h.clone();

            for step in 0..max_mtp_k {
                let active_idxs: Vec<usize> = (0..b).filter(|&i| step < mtp_k_need[i]).collect();
                let tok_refs: Vec<&Array> = active_idxs.iter().map(|&i| &d_tok_arrs[i]).collect();
                let inp_arr = if tok_refs.len() == 1 {
                    tok_refs[0].clone()
                } else {
                    mlx_rs::ops::concatenate_axis(&tok_refs, 0)?
                };
                let h_refs: Vec<&Array> = active_idxs.iter().map(|&i| &d_hs[i]).collect();
                let h_packed = if h_refs.len() == 1 {
                    h_refs[0].clone()
                } else {
                    mlx_rs::ops::concatenate_axis(&h_refs, 0)?
                };
                let tcounts: Vec<i32> = vec![1; active_idxs.len()];

                let next_h_packed = {
                    let mut mtp_caches: Vec<&mut DsaCache> = Vec::with_capacity(active_idxs.len());
                    for (slot_idx, sess) in sessions.iter_mut().enumerate() {
                        if step < mtp_k_need[slot_idx] {
                            mtp_caches.push(sess.cache.mtp_dsa.as_mut().unwrap());
                        }
                    }
                    mtp.forward_batch(
                        &model.embed_tokens,
                        &inp_arr,
                        &h_packed,
                        &mut mtp_caches,
                        &tcounts,
                        &model.kernels,
                        group,
                    )?
                };

                let proposed_arr = model.greedy_draft_tokens_gpu(&next_h_packed, group)?; // [n_act] I32 on GPU!
                let dim = model.config.params.dim;
                for (pos_in_batch, &slot_idx) in active_idxs.iter().enumerate() {
                    let tok_1 = if active_idxs.len() == 1 {
                        proposed_arr.clone()
                    } else {
                        proposed_arr.index(pos_in_batch as i32..pos_in_batch as i32 + 1)
                    };
                    mtp_draft_arrs[slot_idx].push(tok_1.clone());
                    d_tok_arrs[slot_idx] = tok_1;
                    d_hs[slot_idx] = if active_idxs.len() == 1 {
                        next_h_packed.clone()
                    } else {
                        mlx_rs::ops::contiguous(&next_h_packed.index((pos_in_batch as i32, ..)))?
                            .reshape(&[1, dim])?
                    };
                }
            }
            for i in 0..b {
                if used_mtp_draft[i] {
                    sessions[i].cache.truncate_mtp(base_mtp_offs[i] + 1);
                }
            }
        }

        // Pack all B slots' verify windows `[last_tok, d_0..d_{k-1}]` PURELY ON GPU into ONE 52-block pass!
        let mut v_parts: Vec<Array> = Vec::new();
        let mut token_counts: Vec<i32> = Vec::with_capacity(b);
        let mut save_snaps: Vec<bool> = Vec::with_capacity(b);
        let mut total_verify_toks: usize = 0;
        for i in 0..b {
            let k_len = if used_mtp_draft[i] {
                mtp_draft_arrs[i].len()
            } else {
                drafts[i].len()
            };
            token_counts.push(1 + k_len as i32);
            save_snaps.push(k_len > 0);
            total_verify_toks += 1 + k_len;
            v_parts.push(Array::from_slice(&[sessions[i].last_tok], &[1]));
            if used_mtp_draft[i] {
                for a in &mtp_draft_arrs[i] {
                    v_parts.push(a.clone());
                }
            } else if !drafts[i].is_empty() {
                v_parts.push(Array::from_slice(&drafts[i], &[drafts[i].len() as i32]));
            }
        }
        let v_arr = if v_parts.len() == 1 {
            v_parts[0].clone()
        } else {
            let v_refs: Vec<&Array> = v_parts.iter().collect();
            mlx_rs::ops::concatenate_axis(&v_refs, 0)?
        };
        let h_all = {
            let mut cache_refs: Vec<&mut ModelCache> =
                sessions.iter_mut().map(|s| &mut s.cache).collect();
            model.forward_hidden_batch(&v_arr, &mut cache_refs, &token_counts, &save_snaps, group)?
        };

        // Target proposals + SINGLE GPU->CPU `.eval()` reading BOTH drafts (`v_arr`) and targets!
        let all_greedy = sessions.iter().all(|s| s.sampling.temperature <= 0.0);
        let all_target_toks: Vec<i32> = if all_greedy {
            let target_arr = model.greedy_tokens_gpu(&h_all, group)?;
            mlx_rs::transforms::eval([&v_arr, &target_arr])?;
            target_arr.as_slice::<i32>().to_vec()
        } else {
            let logits = model.full_logits_fp32(&h_all, group)?; // [T_tot, V] F32 (ONE lm_head read!)
            mlx_rs::transforms::eval([&v_arr, &logits])?;
            let v = logits.shape()[1] as usize;
            let data = logits.as_slice::<f32>();
            let mut out = Vec::with_capacity(total_verify_toks);
            let mut row = 0usize;
            for i in 0..b {
                let ti = token_counts[i] as usize;
                let params = sessions[i].sampling;
                for _ in 0..ti {
                    let row_slice = &data[row * v..(row + 1) * v];
                    out.push(Mistral5Model::sample_row_from_logits(
                        row_slice,
                        &params,
                        &mut sessions[i].rng_state,
                    ));
                    row += 1;
                }
            }
            out
        };
        let verify_packed = v_arr.as_slice::<i32>();

        // Per-slot acceptance, O(1) GDP+DSA rollback, and prepare batched MTP sync
        let dim = model.config.params.dim;
        let mut sync_slot_flags: Vec<bool> = vec![false; b];
        let mut sync_toks_packed: Vec<i32> = Vec::new();
        let mut sync_h_parts: Vec<Array> = Vec::new();
        let mut sync_counts: Vec<i32> = Vec::new();

        let mut off = 0usize;
        for i in 0..b {
            let ti = token_counts[i] as usize;
            let verify_seq = &verify_packed[off..off + ti];
            let slot_drafts = &verify_seq[1..];
            let k = slot_drafts.len();
            let target_slice = &all_target_toks[off..off + ti];

            let mut n_accepted_drafts = 0usize;
            for j in 0..k {
                if target_slice[j] == slot_drafts[j] {
                    n_accepted_drafts += 1;
                } else {
                    break;
                }
            }
            let max_emit = n_accepted_drafts + 1;
            let mut emit_count = 0usize;
            let mut hit_eos_now = false;
            let mut hit_max_now = false;
            for j in 0..max_emit {
                emit_count += 1;
                let tok = target_slice[j];
                if sessions[i].eos_ids.contains(&tok) {
                    hit_eos_now = true;
                    break;
                }
                if sessions[i].generated.len() + emit_count >= sessions[i].max_tokens {
                    hit_max_now = true;
                    break;
                }
            }
            let n_commit = emit_count as i32;

            if save_snaps[i] {
                sessions[i]
                    .cache
                    .commit_spec_accept(base_main_offs[i], n_commit)?;
            }

            if sessions[i].spec_k > 0 && model.mtp.is_some() {
                if used_mtp_draft[i] {
                    if n_commit > 1 {
                        sync_slot_flags[i] = true;
                        sync_toks_packed.extend_from_slice(&verify_seq[1..n_commit as usize]);
                        let h_slice = mlx_rs::ops::contiguous(
                            &h_all.index((off as i32..(off as i32 + n_commit - 1), ..)),
                        )?;
                        sync_h_parts.push(h_slice);
                        sync_counts.push(n_commit - 1);
                    }
                } else {
                    sync_slot_flags[i] = true;
                    sync_toks_packed.extend_from_slice(&verify_seq[0..n_commit as usize]);
                    sync_h_parts.push(prev_last_h[i].clone());
                    if n_commit > 1 {
                        let h_slice = mlx_rs::ops::contiguous(
                            &h_all.index((off as i32..(off as i32 + n_commit - 1), ..)),
                        )?;
                        sync_h_parts.push(h_slice);
                    }
                    sync_counts.push(n_commit);
                }
            }

            sessions[i].verify_steps += 1;
            sessions[i].total_drafted += k;
            sessions[i].total_accepted_drafts += emit_count.saturating_sub(1);

            for j in 0..emit_count {
                let tok = target_slice[j];
                sessions[i].generated.push(tok);
                sessions[i].history.push(tok);
                emitted_all[i].push(tok);
                sessions[i].last_tok = tok;
            }
            if hit_eos_now {
                sessions[i].hit_eos = true;
                sessions[i].finished = true;
            } else if hit_max_now {
                sessions[i].finished = true;
            }

            let last_idx_used = (off + emit_count - 1) as i32;
            let new_last_h = mlx_rs::ops::contiguous(&h_all.index((last_idx_used, ..)))?
                .reshape(&[1, dim])?;
            sessions[i].cache.last_hidden = Some(new_last_h.clone());
            sessions[i].last_h = Some(new_last_h);

            off += ti;
        }

        // Batched MTP cache sync (pipelined without blocking `.eval()`!)
        if !sync_counts.is_empty() {
            if let Some(mtp) = &model.mtp {
                let sync_tok_arr =
                    Array::from_slice(&sync_toks_packed, &[sync_toks_packed.len() as i32]);
                let h_refs: Vec<&Array> = sync_h_parts.iter().collect();
                let sync_h_packed = if h_refs.len() == 1 {
                    h_refs[0].clone()
                } else {
                    mlx_rs::ops::concatenate_axis(&h_refs, 0)?
                };
                let mut mtp_caches: Vec<&mut DsaCache> = Vec::with_capacity(sync_counts.len());
                for (slot_idx, sess) in sessions.iter_mut().enumerate() {
                    if sync_slot_flags[slot_idx] {
                        mtp_caches.push(sess.cache.mtp_dsa.as_mut().unwrap());
                    }
                }
                let _m_sync = mtp.forward_batch(
                    &model.embed_tokens,
                    &sync_tok_arr,
                    &sync_h_packed,
                    &mut mtp_caches,
                    &sync_counts,
                    &model.kernels,
                    group,
                )?;
            }
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    for s in sessions.iter_mut() {
        s.decode_secs += dt;
    }
    Ok(emitted_all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_draft_most_recent_and_fallback() {
        let hist = vec![
            10, 20, 30, 40, 99, 98, 7, 8, 5, 10, 20, 30, 40, 1, 2, 3, 4, 77, 5, 10, 20, 30, 40,
        ];
        assert_eq!(ngram_draft(&hist, 6), vec![1, 2, 3, 4, 77, 5]);
        assert_eq!(ngram_draft(&hist, 3), vec![1, 2, 3]);

        let hist3 = vec![100, 101, 102, 200, 201, 202, 300, 100, 101, 102];
        assert_eq!(ngram_draft(&hist3, 4), vec![200, 201, 202, 300]);

        let no_match = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert!(ngram_draft(&no_match, 6).is_empty());
    }
}
