//! A DeepSeek-V4.1 trunk block: attention and the mixture of experts, each inside its hyper-connection
//! wiring. The residual stream is four copies; note the stagger: the attention input is mixed with the
//! `pre` weights of the PREVIOUS block's expert half, the expert input with this block's attention mix.
//!
//! Reference (oMLX `language.py`, `Block.__call__`):
//!   ap, ao, ac = hc_mixes(h, hc_attn_fn, hc_attn_scale, hc_attn_base)
//!   h = hc_post(attn(hc_pre_norm(h, pre, attn_norm.weight, eps)), h, ao, ac)
//!   fp, fo, fc = hc_mixes(h, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)
//!   h = hc_post(ffn(hc_pre_norm(h, ap, ffn_norm.weight, eps)), h, fo, fc)
//!   return h, fp
//! `WindowBlock` covers the sliding-window layers (0 and 1 of the Flash model; layer 1 also has an
//! n-gram table lookup that is not ported).

use mlx_rs::{error::Exception, Array};

use crate::{
    attn::{Slots, WindowAttention, WindowState},
    dist::Group,
    hc::{hc_post, hc_pre_norm, HyperConnection},
    moe::MoeLayer,
};

pub struct FfnHalf {
    pub hc: HyperConnection,
    pub norm_weight: Array,
    pub norm_eps: f32,
    pub moe: MoeLayer,
}

impl FfnHalf {
    /// `h`: the stream after the attention half, [rows, 4, dim]; `ap`: [rows, 4].
    /// Returns the stream after this block and the `pre` mix the next block's attention half uses.
    /// With `group`, the expert sublayer is tensor parallel over that group (this rank holding its shard).
    pub fn forward(&self, h: &Array, ap: &Array, expert_major: bool, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let mixes = self.hc.mixes(h)?;
        let x = hc_pre_norm(h, ap, &self.norm_weight, self.norm_eps)?;
        let gu = PROMPT_GU.with(|p| p.borrow().clone()).filter(|_| crate::attn::server_flavour() && x.shape()[0] > 16 && std::env::var("DSV41_PROMPT_MOE_STOCK").is_err());
        let y = match (group, gu) {
            // mlx-serve's prompt experts (`MoeLayer::partial_prompt`), the part summed in bf16
            (Some(g), Some(gu)) => g.sum(&self.moe.partial_prompt(&x, &gu)?)?,
            (None, Some(gu)) => {
                let y = self.moe.partial_prompt(&x, &gu)?;
                if std::env::var("DSV41_MOE_PROMPT_CHECK").is_ok() {
                    // against the stock expert-major path in the same flavour (it still rounds the activation to FP8)
                    let want = self.moe.partial(&x, true)?;
                    let d = y.as_dtype(mlx_rs::Dtype::Float32)?.subtract(&want)?.abs()?;
                    let (mx, mean, mag) = (d.max(None)?, d.mean(None)?, want.abs()?.mean(None)?);
                    mlx_rs::transforms::eval([&mx, &mean, &mag])?;
                    eprintln!("[moe-prompt-check] {} rows: largest difference {:.3e}, mean {:.3e} (mean |out| {:.3e})", x.shape()[0], mx.item::<f32>(), mean.item::<f32>(), mag.item::<f32>());
                }
                y
            }
            (group, None) => match group {
            // mlx-serve sums a prompt-width part in bf16 (its `tpSum`: as the activation dtype past the decode rows)
            Some(g) if crate::attn::server_flavour() && std::env::var("DSV41_PROMPT_SUM_F32").is_err() => self.moe.forward_tp_narrow(&x, expert_major, g)?,
            Some(g) => self.moe.forward_tp(&x, expert_major, g)?,
            None => self.moe.forward(&x, expert_major)?,
            },
        };
        Ok((hc_post(&y, h, &mixes.post, &mixes.comb)?, mixes.pre))
    }

    /// A prompt-width call's expert half in the server's flavour with the fused mixing launches (the input stage of
    /// `FusedMixes`, the one-launch write-back) and `MoeLayer::partial_prompt` on the fused gate/up bank.
    pub fn forward_prompt(&self, f: &FusedBlock, h: &Array, ap: &Array, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let mut t = prompt_profile_start(&[h, ap])?;
        let (x, mixes) = f.ffn_mix.input_stage(&self.hc, h, ap, &self.norm_weight, self.norm_eps)?;
        profiled(3, &[&x, &mixes.pre, &mixes.post, &mixes.comb], &mut t)?;
        self.forward_prompt_from(f, h, &x, mixes, group, t)
    }

    /// `forward_prompt` from its input stage's results (`x`, `mixes` of the stream `h`): the experts, their sum and
    /// the write-back.
    pub fn forward_prompt_from(&self, f: &FusedBlock, h: &Array, x: &Array, mixes: crate::hc::Mixes, group: Option<&Group>, mut t: std::time::Instant) -> Result<(Array, Array), Exception> {
        let part = self.moe.partial_prompt(x, f.moe.gu())?;
        profiled(4, &[&part], &mut t)?;
        let y = match group {
            Some(g) => g.sum(&part)?,
            None => part,
        };
        profiled(5, &[&y], &mut t)?;
        let out = post_fast(&y, h, &mixes.post, &mixes.comb)?;
        profiled(6, &[&out], &mut t)?;
        Ok((out, mixes.pre))
    }

    /// `forward` for 1 to 16 decode rows (the expert launch takes up to 32, the attention launch 16) on the fused launches (`moe_fused.rs`): the mixes, the norm and the router as
    /// above, then gate/up and down with the write back into the stream in two Metal launches.
    pub fn forward_fused(&self, fused: &crate::moe_fused::FusedMoe, fmix: Option<&crate::hc::FusedMixes>, h: &Array, ap: &Array) -> Result<(Array, Array), Exception> {
        self.forward_fused_tp(fused, fmix, h, ap, None, false)
    }

    /// `forward_fused` with the expert sublayer tensor parallel over `group`: this rank's shard on the two launches,
    /// its partial (rounded to bf16, as `MoeLayer::forward_tp_narrow`) summed over the group, then the write back.
    /// `fast`: the server-flavour write-back (`post_fast`) after a group's sum.
    pub fn forward_fused_tp(&self, fused: &crate::moe_fused::FusedMoe, fmix: Option<&crate::hc::FusedMixes>, h: &Array, ap: &Array, group: Option<&Group>, fast: bool) -> Result<(Array, Array), Exception> {
        let (x, mixes) = match fmix {
            Some(f) => f.input_stage(&self.hc, h, ap, &self.norm_weight, self.norm_eps)?,
            None => (hc_pre_norm(h, ap, &self.norm_weight, self.norm_eps)?, self.hc.mixes(h)?),
        };
        self.forward_fused_from(fused, h, &x, mixes, group, fast)
    }

    /// `forward_fused_tp` from its input stage's results (`x`, `mixes` of the stream `h`): the experts, their sum and
    /// the write-back.
    pub fn forward_fused_from(&self, fused: &crate::moe_fused::FusedMoe, h: &Array, x: &Array, mixes: crate::hc::Mixes, group: Option<&Group>, fast: bool) -> Result<(Array, Array), Exception> {
        let x = x.clone();
        if let Some(g) = group {
            let y = g.sum(&fused.forward(&self.moe, &x)?)?;
            let out = if fast { post_fast(&y, h, &mixes.post, &mixes.comb)? } else { hc_post(&y, h, &mixes.post, &mixes.comb)? };
            return Ok((out, mixes.pre));
        }
        Ok((fused.forward_post(&self.moe, &x, h, &mixes.post, &mixes.comb)?, mixes.pre))
    }
}

/// A decode-width layer's FFN half after its attention: the attention output `y` written back into the stream `h` and
/// the FFN side's input stage, then the experts, their sum and the write-back. In the server's flavour the first two
/// are mlx-serve's one stage launch and split (`FusedMixes::stage_x`); `DSV41_HC_STAGE_X_CHECK=1` compares them with
/// the write-back and the three-launch input stage.
fn ffn_after_attn(ffn: &FfnHalf, f: &FusedBlock, y: &Array, h: &Array, mixes: &crate::hc::Mixes, group: Option<&Group>) -> Result<(Array, Array), Exception> {
    // timing only (`DSV41_ABLATE=ffn`, values wrong): the attention's write-back without the expert half, on every path
    // that comes here (the batched decode steps too), so a step's time without it is the ceiling of faster experts
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SKIP.get_or_init(|| std::env::var("DSV41_ABLATE").map(|v| v == "ffn").unwrap_or(false)) {
        return Ok((post_fast(y, h, &mixes.post, &mixes.comb)?, mixes.pre.clone()));
    }
    // `DSV41_EXTRA_OPS=n` (a timing lab, values unchanged): n dependent multiplies by one on the attention's output in
    // every layer, so the step's growth per op is what one small dependent launch costs in the real flow
    static EXTRA: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let extra = *EXTRA.get_or_init(|| std::env::var("DSV41_EXTRA_OPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let y_extra;
    let y = if extra > 0 {
        let one = Array::from_f32(1.0).as_dtype(y.dtype())?;
        let mut t = y.clone();
        for _ in 0..extra {
            t = t.multiply(&one)?;
        }
        y_extra = t;
        &y_extra
    } else {
        y
    };
    if crate::hc::stage_x_on(h.shape()[0]) {
        let (h1, x, fm) = f.ffn_mix.stage_x(y, h, &mixes.post, &mixes.comb, &mixes.pre, &ffn.norm_weight)?;
        if std::env::var("DSV41_HC_STAGE_X_CHECK").is_ok() {
            let hb = post_fast(y, h, &mixes.post, &mixes.comb)?;
            let (xb, mb) = f.ffn_mix.input_stage(&ffn.hc, &hb, &mixes.pre, &ffn.norm_weight, ffn.norm_eps)?;
            let d = |a: &Array, b: &Array| -> Result<String, Exception> {
                let (a, b) = (a.as_dtype(mlx_rs::Dtype::Float32)?, b.as_dtype(mlx_rs::Dtype::Float32)?);
                let m = a.subtract(&b)?.abs()?.max(None)?;
                let sc = b.abs()?.max(None)?;
                let ne = a.ne(&b)?.as_dtype(mlx_rs::Dtype::Float32)?.mean(None)?;
                mlx_rs::transforms::eval([&m, &sc, &ne])?;
                Ok(format!("{:.1e} of {:.1e} ({:.0}% differ)", m.item::<f32>(), sc.item::<f32>(), 100.0 * ne.item::<f32>()))
            };
            eprintln!("[stage-x-check] {} rows: stream {} | ffn x {} | pre {} | post {} | comb {}", h.shape()[0], d(&h1, &hb)?, d(&x, &xb)?, d(&fm.pre, &mb.pre)?, d(&fm.post, &mb.post)?, d(&fm.comb, &mb.comb)?);
        }
        return ffn.forward_fused_from(&f.moe, &h1, &x, fm, group, true);
    }
    let h = post_fast(y, h, &mixes.post, &mixes.comb)?;
    ffn.forward_fused_tp(&f.moe, Some(&f.ffn_mix), &h, &mixes.pre, group, true)
}

/// A prompt layer's expert phase: the attention's write-back into the stream and the FFN side's input stage (the wide
/// launches from 64 rows), the experts, their sum and the write-back.
/// A prompt layer's expert phase up to its cross-rank sum: (the experts' sum, the stream after the attention's
/// write-back, the FFN side's mixes). The caller writes the sum back (`post_fast`) when it wants the new stream:
/// a row group hands only the sum to the streams, the write-back that waits for it staying lazy until the group's next
/// layer (mlx-serve's WIDE_HALVES: queued right behind the sum, the write-back held up the next group's work).
pub fn prompt_ffn_parts(ffn: &FfnHalf, f: &FusedBlock, h: &Array, y: &Array, mixes: crate::hc::Mixes, group: Option<&Group>) -> Result<(Array, Array, crate::hc::Mixes), Exception> {
    let (h2, xf, fm) = if crate::hc::wide_hc(h.shape()[0]) {
        f.ffn_mix.expand_input_wide(y, h, &mixes.post, &mixes.comb, &mixes.pre, &ffn.norm_weight)?
    } else {
        let h2 = post_fast(y, h, &mixes.post, &mixes.comb)?;
        let (xf, fm) = f.ffn_mix.input_stage(&ffn.hc, &h2, &mixes.pre, &ffn.norm_weight, ffn.norm_eps)?;
        (h2, xf, fm)
    };
    let part = ffn.moe.partial_prompt(&xf, f.moe.gu())?;
    let ysum = match group {
        Some(g) => g.sum(&part)?,
        None => part,
    };
    Ok((ysum, h2, fm))
}

/// The last step of `prompt_ffn_parts`: the experts' sum written back into the stream.
pub fn prompt_write_back(ysum: &Array, h2: &Array, fm: &crate::hc::Mixes) -> Result<Array, Exception> {
    post_fast(ysum, h2, &fm.post, &fm.comb)
}

fn prompt_ffn_of(ffn: &FfnHalf, f: &FusedBlock, h: &Array, y: &Array, mixes: crate::hc::Mixes, group: Option<&Group>) -> Result<(Array, Array), Exception> {
    if crate::hc::wide_hc(h.shape()[0]) {
        let (h2, xf, fm) = f.ffn_mix.expand_input_wide(y, h, &mixes.post, &mixes.comb, &mixes.pre, &ffn.norm_weight)?;
        return ffn.forward_prompt_from(f, &h2, &xf, fm, group, std::time::Instant::now());
    }
    let h = post_fast(y, h, &mixes.post, &mixes.comb)?;
    ffn.forward_prompt(f, &h, &mixes.pre, group)
}

/// `hc_post` for the server-flavour paths: one launch (`hc_post_launch`) in place of the op chain's five, the same
/// products summed in another order (the last bit of about 12% of values moves); `DSV41_HC_POST_OPS=1` keeps the chain.
fn post_fast(y: &Array, residual: &Array, post: &Array, comb: &Array) -> Result<Array, Exception> {
    static OPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OPS.get_or_init(|| std::env::var("DSV41_HC_POST_OPS").is_ok()) {
        return hc_post(y, residual, post, comb);
    }
    crate::hc::hc_post_launch(y, residual, post, comb)
}

thread_local! {
    /// The fused gate/up bank of the layer the prompt path is in (`set_prompt_gu`), for `MoeLayer::partial_prompt`.
    static PROMPT_GU: std::cell::RefCell<Option<(Array, Array)>> = const { std::cell::RefCell::new(None) };
}

/// The fused gate/up bank of the layer the next prompt-width call runs (None: the stock expert path).
pub fn set_prompt_gu(gu: Option<(Array, Array)>) {
    PROMPT_GU.with(|p| *p.borrow_mut() = gu);
}

/// `DSV41_ABLATE_PROMPT=attn|ffn|both`: timing ablations of the stock (prompt-width) block path; values are wrong.
/// `DSV41_PROMPT_PROFILE=1`: each prompt-width stage evaluated alone and timed (ns, summed): attention-side mixing,
/// attention, attention write-back, FFN-side mixing, router + experts, the expert sum, FFN write-back.
pub static PROMPT_STAGE_NS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

fn profiled(stage: usize, arrays: &[&Array], t: &mut std::time::Instant) -> Result<(), Exception> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DSV41_PROMPT_PROFILE").is_ok()) {
        return Ok(());
    }
    mlx_rs::transforms::eval(arrays.iter().copied())?;
    PROMPT_STAGE_NS[stage].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = std::time::Instant::now();
    Ok(())
}

pub fn prompt_profile_start(arrays: &[&Array]) -> Result<std::time::Instant, Exception> {
    if std::env::var("DSV41_PROMPT_PROFILE").is_ok() {
        mlx_rs::transforms::eval(arrays.iter().copied())?;
    }
    Ok(std::time::Instant::now())
}

fn prompt_ablate() -> String {
    std::env::var("DSV41_ABLATE_PROMPT").unwrap_or_default()
}

/// The attention sublayer's output `y` summed over `group` where this rank holds a share of the heads
/// (`WindowAttention::shard`); as it is otherwise (whole heads, or a timing run of a share with nobody to sum with).
fn attn_sum(y: Array, attn: &crate::attn::WindowAttention, group: Option<&Group>) -> Result<Array, Exception> {
    match group {
        Some(g) if attn.shards > 1 => g.sum(&y),
        _ => Ok(y),
    }
}

/// What a block's fused decode path holds beside the block itself: the two one-launch mixers and the fused MoE.
pub struct FusedBlock {
    pub attn_mix: crate::hc::FusedMixes,
    pub ffn_mix: crate::hc::FusedMixes,
    pub moe: crate::moe_fused::FusedMoe,
    /// The attention's scores, softmax and weighted sum in one launch pair; `None` (the default from `fused()`) keeps
    /// the reference's op chain.
    pub attn: Option<crate::attn_fused::FusedAttn>,
    /// mlx-serve's fused input launches (`in_proj`, `wq_b`) in place of the input stage and the projections' op
    /// chain: the server's bf16 flavour (no FP8 rounding in front of the projections). `None` by default; used only
    /// together with `attn`. See `SparseBlock::projections`.
    pub proj: Option<Projections>,
}

/// The two fused input launches of a layer, run over tiles of at most six rows (the kernels' limit), as the server does.
pub struct Projections {
    pub ip: crate::in_proj::InProj,
    pub wq: crate::wq_b::WqB,
}

/// `DSV41_BATCH_ROWCHECK=1`: for a batch of identical sessions, the largest difference of each row from row 0 (relative
/// to row 0's largest value), printed per stage: rows that see the same inputs must come out the same.
pub fn rowcheck(tag: &str, a: &Array) -> Result<(), Exception> {
    if std::env::var("DSV41_BATCH_ROWCHECK").is_err() || a.shape()[0] < 2 {
        return Ok(());
    }
    use mlx_rs::ops::indexing::IndexOp;
    let n = a.shape()[0];
    let f = a.as_dtype(mlx_rs::Dtype::Float32)?.reshape(&[n, -1])?;
    let r0 = f.index((0..1, ..));
    let d = f.subtract(&r0)?.abs()?.max_axis(1, false)?;
    let s = r0.abs()?.max(None)?;
    mlx_rs::transforms::eval([&d, &s])?;
    let scale = s.item::<f32>().max(1e-30);
    let v: Vec<String> = d.as_slice::<f32>().iter().map(|x| if *x == 0.0 { "0".into() } else { format!("{:.1e}", x / scale) }).collect();
    eprintln!("[rowcheck] {tag}: {}", v.join(" "));
    Ok(())
}

impl Projections {
    /// For stream `h` [rows, n, dim] at positions `start..`: the attention's inputs and this stage's mixes.
    pub fn run(&self, h: &Array, pre: &Array, start: i32) -> Result<(crate::attn::Projected, crate::hc::Mixes), Exception> {
        let pos: Vec<i32> = (start..start + h.shape()[0]).collect();
        self.run_at(h, pre, &pos)
    }

    /// `run` with each row at its own position (a batch of sessions' rows).
    pub fn run_at(&self, h: &Array, pre: &Array, positions: &[i32]) -> Result<(crate::attn::Projected, crate::hc::Mixes), Exception> {
        use mlx_rs::ops::{concatenate_axis, indexing::IndexOp};
        let rows = h.shape()[0];
        if crate::in_proj::use_nax(rows) || crate::wq_b::use_nax(rows) {
            let a = self.ip.run_any(h, pre)?;
            let w = self.wq.run_any(&a.qa, &a.kv, &a.z, positions)?;
            return Ok((
                crate::attn::Projected {
                    h: a.h,
                    q: w.q,
                    kv_new: w.kv_row,
                    q_idx: w.q_idx,
                    iw: a.iw,
                    comp: a.comp,
                },
                crate::hc::Mixes { pre: w.pre, post: w.post, comb: w.comb },
            ));
        }
        let tiles = (rows + crate::in_proj::max_rows() - 1) / crate::in_proj::max_rows();
        let mut parts: Vec<(crate::in_proj::Out, crate::wq_b::Out)> = Vec::with_capacity(tiles as usize);
        let mut lo = 0;
        for t in 0..tiles {
            let n = rows / tiles + i32::from(t < rows % tiles);
            let (ht, pt) = if tiles == 1 { (h.clone(), pre.clone()) } else { (h.index((lo..lo + n, .., ..)), pre.index((lo..lo + n, ..))) };
            let a = self.ip.run(&ht, &pt)?;
            let w = self.wq.run(&a.qa, &a.kv, &a.z, &positions[lo as usize..(lo + n) as usize])?;
            parts.push((a, w));
            lo += n;
        }
        let join = |f: &dyn Fn(&(crate::in_proj::Out, crate::wq_b::Out)) -> Array| -> Result<Array, Exception> {
            if parts.len() == 1 { Ok(f(&parts[0])) } else { concatenate_axis(&parts.iter().map(f).collect::<Vec<_>>(), 0) }
        };
        let opt = |f: &dyn Fn(&(crate::in_proj::Out, crate::wq_b::Out)) -> Option<Array>| -> Result<Option<Array>, Exception> {
            if f(&parts[0]).is_none() { Ok(None) } else { join(&|p| f(p).expect("every tile has it")).map(Some) }
        };
        Ok((
            crate::attn::Projected {
                h: join(&|p| p.0.h.clone())?,
                q: join(&|p| p.1.q.clone())?,
                kv_new: join(&|p| p.1.kv_row.clone())?,
                q_idx: opt(&|p| p.1.q_idx.clone())?,
                iw: opt(&|p| p.0.iw.clone())?,
                comp: opt(&|p| p.0.comp.clone())?,
            },
            crate::hc::Mixes { pre: join(&|p| p.1.pre.clone())?, post: join(&|p| p.1.post.clone())?, comb: join(&|p| p.1.comb.clone())? },
        ))
    }
}

/// A whole sliding-window block.
pub struct WindowBlock {
    pub attn_hc: HyperConnection,
    pub attn_norm_weight: Array,
    pub attn: WindowAttention,
    pub ffn: FfnHalf,
}

impl WindowBlock {
    /// `h`: the stream entering the block, [tokens, 4, dim], for positions `start..start + tokens`;
    /// `pre`: [tokens, 4], the mix handed over by the previous block (or the model's initial one).
    /// Returns the stream leaving the block and the mix for the next block.
    pub fn forward(&self, h: &Array, pre: &Array, start: i32, state: &mut WindowState, expert_major: bool) -> Result<(Array, Array), Exception> {
        let mixes = self.attn_hc.mixes(h)?;
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let h = hc_post(&self.attn.forward(&x, start, state)?, h, &mixes.post, &mixes.comb)?;
        self.ffn.forward(&h, &mixes.pre, expert_major, None)
    }

    /// `forward` with the expert sublayer tensor parallel over `group` (this rank holds its shard of the experts;
    /// the attention is whole on every rank and gives every rank the same rows).
    /// One decode row per session (`pos[s]`, `states[s]`) on the fused launches: the input launches, the batch's
    /// attention, the write-back and the expert half over all rows.
    pub fn forward_batch(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], states: &mut [&mut WindowState], group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        rowcheck("window q", &p.q)?;
        let a = self.attn.attend_batch(fa, &p, pos, states)?;
        rowcheck("window attn", &a)?;
        let y = attn_sum(a, &self.attn, group)?;
        let out = ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)?;
        rowcheck("window out", &out.0)?;
        Ok(out)
    }

    /// A DSpark stage over a draft block at `pos..` (`WindowAttention::attend_block` against the stage's ring `ring`):
    /// the stage's input launches, the attention and its sum over the group, the write-back and the stage's experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_draft(&self, f: &FusedBlock, h: &Array, pre: &Array, ring: &Array, slot: i32, cap: i32, pos: i32, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a stage needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a stage needs the attention launch"))?);
        let b = h.shape()[0];
        let positions: Vec<i32> = (pos..pos + b).collect();
        let (p, mixes) = pj.run_at(h, pre, &positions)?;
        let y = attn_sum(self.attn.attend_block(fa, &p, ring, slot, cap, pos)?, &self.attn, group)?;
        ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)
    }

    /// `forward_draft` for several slots' blocks in one pass (b rows a slot, slot after slot; `pos[k]` slot k's first
    /// position): the group round's one stage pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_drafts(&self, f: &FusedBlock, h: &Array, pre: &Array, ring: &Array, slots: &[i32], cap: i32, pos: &[i32], group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a stage needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a stage needs the attention launches"))?);
        let n = slots.len() as i32;
        let b = h.shape()[0] / n.max(1);
        let positions: Vec<i32> = pos.iter().flat_map(|&p0| p0..p0 + b).collect();
        let (p, mixes) = pj.run_at(h, pre, &positions)?;
        let y = attn_sum(self.attn.attend_blocks(fa, &p, ring, slots, cap, pos)?, &self.attn, group)?;
        ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)
    }

    /// `SparseBlock::prompt_attn` for a window layer.
    pub fn prompt_attn(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut WindowState, group: Option<&Group>) -> Result<(Array, crate::hc::Mixes), Exception> {
        let (x, mixes) = if crate::hc::wide_hc(h.shape()[0]) { f.attn_mix.input_stage_wide(h, pre, &self.attn_norm_weight)? } else { f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)? };
        let y = attn_sum(self.attn.forward(&x, start, state)?, &self.attn, group)?;
        Ok((y, mixes))
    }

    /// The FFN half (for `prompt_ffn_parts`).
    pub fn ffn_half(&self) -> &FfnHalf {
        &self.ffn
    }

    /// `SparseBlock::prompt_ffn` for a window layer.
    pub fn prompt_ffn(&self, f: &FusedBlock, h: &Array, y: &Array, mixes: crate::hc::Mixes, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        prompt_ffn_of(&self.ffn, f, h, y, mixes, group)
    }

    /// `forward_stacked` for sessions of several consecutive rows (`attn::SessionRows`; `pos` every row's position).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stacked_rows(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], sess: &[crate::attn::SessionRows], stack: &mut crate::attn::LayerStack, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        crate::model::RankModel::trace_sub(&p.q)?;
        crate::model::RankModel::trace_sub(&p.kv_new)?;
        let att = self.attn.attend_stacked_rows(fa, &p, sess, stack)?;
        crate::model::RankModel::trace_sub(&att)?;
        let y = attn_sum(att, &self.attn, group)?;
        let out = ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)?;
        crate::model::RankModel::trace_sub(&out.0)?;
        Ok(out)
    }

    /// `forward_batch` on the batch's stacked state (`WindowAttention::attend_stacked`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stacked(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], slot: &[i32], stack: &mut crate::attn::LayerStack, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        let y = attn_sum(self.attn.attend_stacked(fa, &p, pos, slot, stack)?, &self.attn, group)?;
        ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)
    }

    /// A prompt-width call in the server's flavour with the fused mixing launches and prompt experts (see
    /// `FfnHalf::forward_prompt`); the attention is `forward`'s (its wide path in that flavour).
    pub fn forward_prompt(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut WindowState, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let wide = crate::hc::wide_hc(h.shape()[0]);
        let (x, mixes) = if wide { f.attn_mix.input_stage_wide(h, pre, &self.attn_norm_weight)? } else { f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)? };
        let y = attn_sum(self.attn.forward(&x, start, state)?, &self.attn, group)?;
        if wide {
            let (h, xf, fm) = f.ffn_mix.expand_input_wide(&y, h, &mixes.post, &mixes.comb, &mixes.pre, &self.ffn.norm_weight)?;
            return self.ffn.forward_prompt_from(f, &h, &xf, fm, group, std::time::Instant::now());
        }
        let h = post_fast(&y, h, &mixes.post, &mixes.comb)?;
        self.ffn.forward_prompt(f, &h, &mixes.pre, group)
    }

    pub fn forward_tp(&self, h: &Array, pre: &Array, start: i32, state: &mut WindowState, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let mixes = self.attn_hc.mixes(h)?;
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let ablate = prompt_ablate();
        let y = if ablate == "attn" || ablate == "both" { x.clone() } else { attn_sum(self.attn.forward(&x, start, state)?, &self.attn, group)? };
        let h = hc_post(&y, h, &mixes.post, &mixes.comb)?;
        if ablate == "ffn" || ablate == "both" {
            return Ok((h, mixes.pre));
        }
        self.ffn.forward(&h, &mixes.pre, true, group)
    }
    pub fn fused(&self) -> Result<FusedBlock, Exception> {
        Ok(FusedBlock {
            attn_mix: crate::hc::FusedMixes::new(&self.attn_hc)?,
            ffn_mix: crate::hc::FusedMixes::new(&self.ffn.hc)?,
            moe: crate::moe_fused::FusedMoe::new(&self.ffn.moe)?,
            // Off by default: the launch is the exact weighted sum, but in this flavour it moves the sublayer's output
            // about 1% from the reference (see `dsv41-attn-check --stages`). Set it to opt in.
            attn: None,
            proj: None,
        })
    }

    /// The layer's fused input launches (for `FusedBlock::proj`).
    pub fn projections(&self) -> Result<Projections, Exception> {
        let b = &self.attn;
        Ok(Projections {
            ip: crate::in_proj::InProj::new(&b.wq_a, &b.wkv, &self.attn_hc, &self.attn_norm_weight, self.ffn.norm_eps, None, None, false)?,
            wq: crate::wq_b::WqB::new(&b.wq_b, &b.q_norm, &b.kv_norm, &b.rope, b.n_heads, b.head_dim, None, b.norm_eps, self.attn_hc.hc_eps, self.attn_hc.sinkhorn_iters as i32)?,
        })
    }

    /// `forward` for 1 to 16 decode rows (the expert launch takes up to 32, the attention launch 16) with the mixing weights, the attention's weighted sum (`f.attn`) and the expert
    /// half on fused launches; with `quant::set_fast(true)` the FP8 roundings are one launch each too.
    pub fn forward_fused(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut WindowState) -> Result<(Array, Array), Exception> {
        self.forward_fused_tp(f, h, pre, start, state, None)
    }

    /// `forward_fused` with the expert half tensor parallel over `group` (`f.moe` built from this rank's shard).
    pub fn forward_fused_tp(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut WindowState, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        if let (Some(pj), Some(fa)) = (&f.proj, &f.attn) {
            let (p, mixes) = pj.run(h, pre, start)?;
            let ablate = std::env::var("DSV41_ABLATE").unwrap_or_default();
            let y = if ablate == "attn" || ablate == "both" { p.h.clone() } else { attn_sum(self.attn.forward_fused_from(fa, &p.h, start, state, Some(&p))?, &self.attn, group)? };
            if ablate == "ffn" || ablate == "both" {
                return Ok((post_fast(&y, h, &mixes.post, &mixes.comb)?, mixes.pre));
            }
            return ffn_after_attn(&self.ffn, f, &y, h, &mixes, group);
        }
        let (x, mixes) = f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let ablate = std::env::var("DSV41_ABLATE").unwrap_or_default();
        let y = if ablate == "attn" || ablate == "both" {
            x.clone()
        } else {
            attn_sum(
                match &f.attn {
                    Some(fa) => self.attn.forward_fused(fa, &x, start, state)?,
                    None => self.attn.forward(&x, start, state)?,
                },
                &self.attn,
                group,
            )?
        };
        let h = hc_post(&y, h, &mixes.post, &mixes.comb)?;
        if ablate == "ffn" || ablate == "both" {
            return Ok((h, mixes.pre));
        }
        self.ffn.forward_fused_tp(&f.moe, Some(&f.ffn_mix), &h, &mixes.pre, group, false)
    }

    /// One call as pure array arithmetic (see `WindowAttention::core`): returns the stream, the mix for the
    /// next block and all key/value rows (old ++ new). Traceable, so a decode step can be compiled once.
    pub fn core(&self, h: &Array, pre: &Array, old: Option<&Array>, cos: &Array, sin: &Array, slots: &Slots, expert_major: bool) -> Result<(Array, Array, Array), Exception> {
        let mixes = self.attn_hc.mixes(h)?;
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let (y, kv_all, _) = self.attn.core(&x, old, cos, sin, slots)?;
        let h = hc_post(&y, h, &mixes.post, &mixes.comb)?;
        let (h_out, fp) = self.ffn.forward(&h, &mixes.pre, expert_major, None)?;
        Ok((h_out, fp, kv_all))
    }
}

/// A whole block of a layer with compressed keys (compress ratio 1 or 2): `WindowBlock`'s arithmetic around
/// `SparseAttention`, whose compressed rows and row choice travel between layers in `Shared`.
pub struct SparseBlock {
    pub attn_hc: HyperConnection,
    pub attn_norm_weight: Array,
    pub attn: crate::attn::SparseAttention,
    pub ffn: FfnHalf,
}

impl SparseBlock {
    /// `h`: the stream entering the block, [tokens, 4, dim], for positions `start..start + tokens`; `pre`: the mix
    /// the block before it left. Returns the stream and the mix for the next block.
    pub fn forward(&self, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared, expert_major: bool) -> Result<(Array, Array), Exception> {
        let mixes = self.attn_hc.mixes(h)?;
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let h = hc_post(&self.attn.forward(&x, start, state, shared)?, h, &mixes.post, &mixes.comb)?;
        self.ffn.forward(&h, &mixes.pre, expert_major, None)
    }

    /// `forward` with the expert sublayer tensor parallel over `group` (see `WindowBlock::forward_tp`).
    /// `WindowBlock::forward_batch` for a sparse layer (`shared[s]`: session s's hand-down between layers).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], states: &mut [&mut crate::attn::SparseState], shared: &mut [crate::attn::Shared], group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let t0 = std::time::Instant::now();
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        crate::attn::host_add(0, t0);
        rowcheck("sparse q", &p.q)?;
        rowcheck("sparse kv", &p.kv_new)?;
        let a = self.attn.attend_batch(fa, &p, pos, states, shared, group)?;
        rowcheck("sparse attn", &a)?;
        let y = attn_sum(a, &self.attn.base, group)?;
        let t5 = std::time::Instant::now();
        let out = ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)?;
        crate::attn::host_add(5, t5);
        rowcheck("sparse out", &out.0)?;
        Ok(out)
    }

    /// `forward_prompt`'s attention phase (the input stage, the attention and its sum over the group): the summed output
    /// and this stage's mixes, for `prompt_ffn`.
    #[allow(clippy::too_many_arguments)]
    pub fn prompt_attn(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared, group: Option<&Group>) -> Result<(Array, crate::hc::Mixes), Exception> {
        let (x, mixes) = if crate::hc::wide_hc(h.shape()[0]) { f.attn_mix.input_stage_wide(h, pre, &self.attn_norm_weight)? } else { f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)? };
        let y = attn_sum(self.attn.forward(&x, start, state, shared)?, &self.attn.base, group)?;
        Ok((y, mixes))
    }

    /// `forward_prompt`'s expert phase from `prompt_attn`'s output `y` and mixes over the stream `h`.
    pub fn prompt_ffn(&self, f: &FusedBlock, h: &Array, y: &Array, mixes: crate::hc::Mixes, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        prompt_ffn_of(&self.ffn, f, h, y, mixes, group)
    }

    /// `forward_stacked` for sessions of several consecutive rows (`attn::SessionRows`; `pos` every row's position).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stacked_rows(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], sess: &[crate::attn::SessionRows], stack: &mut crate::attn::LayerStack, states: &mut [&mut crate::attn::SparseState], shared: &mut [crate::attn::Shared], group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let t_half = std::time::Instant::now();
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        let y = attn_sum(self.attn.attend_stacked_rows(fa, &p, sess, stack, states, shared, group)?, &self.attn.base, group)?;
        if crate::model::layer_sync_level() >= 2 {
            mlx_rs::transforms::eval([&y])?;
            crate::model::ATTN_HALF_NS.fetch_add(t_half.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)
    }

    /// The FFN half (for `prompt_ffn_parts`).
    pub fn ffn_half(&self) -> &FfnHalf {
        &self.ffn
    }

    /// `WindowBlock::forward_stacked` for a sparse layer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stacked(&self, f: &FusedBlock, h: &Array, pre: &Array, pos: &[i32], slot: &[i32], stack: &mut crate::attn::LayerStack, states: &mut [&mut crate::attn::SparseState], shared: &mut [crate::attn::Shared], group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let (pj, fa) = (f.proj.as_ref().ok_or_else(|| Exception::custom("a batch needs the fused input launches"))?, f.attn.as_ref().ok_or_else(|| Exception::custom("a batch needs the attention launch"))?);
        let (p, mixes) = pj.run_at(h, pre, pos)?;
        let y = attn_sum(self.attn.attend_stacked(fa, &p, pos, slot, stack, states, shared, group)?, &self.attn.base, group)?;
        ffn_after_attn(&self.ffn, f, &y, h, &mixes, group)
    }

    /// `WindowBlock::forward_prompt` for a sparse layer.
    pub fn forward_prompt(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let mut t = prompt_profile_start(&[h, pre])?;
        let wide = crate::hc::wide_hc(h.shape()[0]);
        let (x, mixes) = if wide { f.attn_mix.input_stage_wide(h, pre, &self.attn_norm_weight)? } else { f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)? };
        profiled(0, &[&x, &mixes.pre, &mixes.post, &mixes.comb], &mut t)?;
        let y = attn_sum(self.attn.forward(&x, start, state, shared)?, &self.attn.base, group)?;
        profiled(1, &[&y], &mut t)?;
        if wide {
            let (h2, xf, fm) = f.ffn_mix.expand_input_wide(&y, h, &mixes.post, &mixes.comb, &mixes.pre, &self.ffn.norm_weight)?;
            if std::env::var("DSV41_HC_WIDE_CHECK").is_ok() {
                // the decode stages over the same inputs: attention side, then the write-back and the FFN side
                let (xa, ma) = f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
                let hb = post_fast(&y, h, &mixes.post, &mixes.comb)?;
                let (xb, mb) = f.ffn_mix.input_stage(&self.ffn.hc, &hb, &mixes.pre, &self.ffn.norm_weight, self.ffn.norm_eps)?;
                let d = |a: &Array, b: &Array| -> Result<String, Exception> {
                    let (a, b) = (a.as_dtype(mlx_rs::Dtype::Float32)?, b.as_dtype(mlx_rs::Dtype::Float32)?);
                    let m = a.subtract(&b)?.abs()?.max(None)?;
                    let sc = b.abs()?.max(None)?;
                    let ne = a.ne(&b)?.as_dtype(mlx_rs::Dtype::Float32)?.mean(None)?;
                    mlx_rs::transforms::eval([&m, &sc, &ne])?;
                    Ok(format!("{:.1e} of {:.1e} ({:.0}% differ)", m.item::<f32>(), sc.item::<f32>(), 100.0 * ne.item::<f32>()))
                };
                eprintln!("[hc-wide-check] {} rows: attn x {} | pre {} | post {} | comb {} || stream {} | ffn x {} | pre {} | post {} | comb {}", h.shape()[0], d(&x, &xa)?, d(&mixes.pre, &ma.pre)?, d(&mixes.post, &ma.post)?, d(&mixes.comb, &ma.comb)?, d(&h2, &hb)?, d(&xf, &xb)?, d(&fm.pre, &mb.pre)?, d(&fm.post, &mb.post)?, d(&fm.comb, &mb.comb)?);
            }
            profiled(3, &[&h2, &xf, &fm.pre, &fm.post, &fm.comb], &mut t)?;
            return self.ffn.forward_prompt_from(f, &h2, &xf, fm, group, t);
        }
        let h = post_fast(&y, h, &mixes.post, &mixes.comb)?;
        profiled(2, &[&h], &mut t)?;
        self.ffn.forward_prompt(f, &h, &mixes.pre, group)
    }

    pub fn forward_tp(&self, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        let mixes = self.attn_hc.mixes(h)?;
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        let ablate = prompt_ablate();
        let y = if ablate == "attn" || ablate == "both" { x.clone() } else { attn_sum(self.attn.forward(&x, start, state, shared)?, &self.attn.base, group)? };
        let h = hc_post(&y, h, &mixes.post, &mixes.comb)?;
        if ablate == "ffn" || ablate == "both" {
            return Ok((h, mixes.pre));
        }
        self.ffn.forward(&h, &mixes.pre, true, group)
    }

    pub fn fused(&self) -> Result<FusedBlock, Exception> {
        Ok(FusedBlock {
            attn_mix: crate::hc::FusedMixes::new(&self.attn_hc)?,
            ffn_mix: crate::hc::FusedMixes::new(&self.ffn.hc)?,
            moe: crate::moe_fused::FusedMoe::new(&self.ffn.moe)?,
            // Off by default: the launch is the exact weighted sum, but in this flavour it moves the sublayer's output
            // about 1% from the reference (see `dsv41-attn-check --stages`). Set it to opt in.
            attn: None,
            proj: None,
        })
    }

    /// CED (mlx-serve's `cedCompress`): the compressed rows and index keys of the stream `h` [rows, 4, dim] at
    /// positions `start..`, from this layer's attention input, without the layer itself.
    pub fn ced_compress(&self, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState) -> Result<(), Exception> {
        let x = hc_pre_norm(h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        self.attn.compress_rows(&x, start, state)
    }

    /// The layer's fused input launches (for `FusedBlock::proj`).
    pub fn projections(&self) -> Result<Projections, Exception> {
        use mlx_rs::ops::concatenate_axis;
        let (a, b) = (&self.attn, &self.attn.base);
        let wp = a.indexer.as_ref().map(|i| i.weights_proj_t.transpose_axes(&[1, 0])).transpose()?;
        let cw = match &a.compressor {
            Some(c) => Some(match &c.wgate_t {
                Some(g) => concatenate_axis(&[c.wkv_t.transpose_axes(&[1, 0])?, g.transpose_axes(&[1, 0])?], 0)?,
                None => c.wkv_t.transpose_axes(&[1, 0])?,
            }),
            None => None,
        };
        let idx = a.indexer.as_ref().map(|i| (&i.wq_b, i.heads, i.dim, &b.rope));
        Ok(Projections {
            ip: crate::in_proj::InProj::new(&b.wq_a, &b.wkv, &self.attn_hc, &self.attn_norm_weight, self.ffn.norm_eps, wp.as_ref(), cw.as_ref(), a.ratio > 1)?,
            wq: crate::wq_b::WqB::new(&b.wq_b, &b.q_norm, &b.kv_norm, &b.rope, b.n_heads, b.head_dim, idx, b.norm_eps, self.attn_hc.hc_eps, self.attn_hc.sinkhorn_iters as i32)?,
        })
    }

    /// `forward` for 1 to 16 decode rows (the expert launch takes up to 32, the attention launch 16) on the fused launches (mixes, weighted sum over window and picked rows when
    /// `f.attn` is set, expert half); the compressor, index keys and row choice are `forward`'s.
    pub fn forward_fused(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared) -> Result<(Array, Array), Exception> {
        self.forward_fused_tp(f, h, pre, start, state, shared, None)
    }

    /// `forward_fused` with the expert half tensor parallel over `group` (`f.moe` built from this rank's shard).
    pub fn forward_fused_tp(&self, f: &FusedBlock, h: &Array, pre: &Array, start: i32, state: &mut crate::attn::SparseState, shared: &mut crate::attn::Shared, group: Option<&Group>) -> Result<(Array, Array), Exception> {
        if let (Some(pj), Some(fa)) = (&f.proj, &f.attn) {
            let (p, mixes) = pj.run(h, pre, start)?;
            // Timing ablations (`DSV41_ABLATE`, values are then wrong), as on the path below.
            let ablate = std::env::var("DSV41_ABLATE").unwrap_or_default();
            let y = if ablate == "attn" || ablate == "both" { p.h.clone() } else { attn_sum(self.attn.forward_fused_from(fa, &p, start, state, shared, group)?, &self.attn.base, group)? };
            if ablate == "ffn" || ablate == "both" {
                return Ok((post_fast(&y, h, &mixes.post, &mixes.comb)?, mixes.pre));
            }
            return ffn_after_attn(&self.ffn, f, &y, h, &mixes, group);
        }
        let (x, mixes) = f.attn_mix.input_stage(&self.attn_hc, h, pre, &self.attn_norm_weight, self.ffn.norm_eps)?;
        // Timing ablations (`DSV41_ABLATE`, values are then wrong): "attn" passes the normed input through in place of
        // the attention sublayer, "ffn" returns before the expert half, "both" does both.
        let ablate = std::env::var("DSV41_ABLATE").unwrap_or_default();
        let y = if ablate == "attn" || ablate == "both" {
            x.clone()
        } else {
            attn_sum(
                match &f.attn {
                    Some(fa) => self.attn.forward_fused(fa, &x, start, state, shared)?,
                    None => self.attn.forward(&x, start, state, shared)?,
                },
                &self.attn.base,
                group,
            )?
        };
        let h = hc_post(&y, h, &mixes.post, &mixes.comb)?;
        if ablate == "ffn" || ablate == "both" {
            return Ok((h, mixes.pre));
        }
        self.ffn.forward_fused_tp(&f.moe, Some(&f.ffn_mix), &h, &mixes.pre, group, false)
    }
}
