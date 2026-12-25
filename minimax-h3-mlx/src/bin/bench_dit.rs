//! Benchmark & numerical parity verifier for MiniMax-H3 DiT in OminiX-MLX.
//!
//! Usage:
//!   h3-bench-dit --mode sp-tp --seq 37966 --warmup 2 --iters 5
//!   h3-bench-dit --mode ulysses --seq 37966 --warmup 2 --iters 5
//!   h3-bench-dit --mode sp-tp --real-dir /Users/Shared/models/MiniMax-H3/FL2VA/transformer --seconds 5 --steps 4

use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, zeros},
    Array, Dtype,
};

use minimax_h3_mlx::{
    dist::Dist,
    dit::{BlockModulation, DiTBlock, DiTConfig, MiniMaxH3DiT, ParallelMode},
    lora::LoRAStore,
    packing::{
        align_num_frames, audio_latent_num_frames, resolve_canvas_size, video_latent_num_frames,
        PackedSequence, TAG_TEXT,
    },
    scheduler::{MiniMaxH3Scheduler, ScheduleKind},
};

fn parse_mode(s: &str) -> ParallelMode {
    match s {
        "single" => ParallelMode::Single,
        "sp-tp" | "sptp" => ParallelMode::SpTp,
        "sp-tp-pipe" | "sptp-pipe" | "pipe" => ParallelMode::SpTpPipe,
        "ulysses" => ParallelMode::Ulysses,
        other => panic!("unknown mode: {other} (expected single|sp-tp|sp-tp-pipe|ulysses)"),
    }
}

fn run_synthetic_block_bench(
    dist: &Dist,
    mode: ParallelMode,
    seq: usize,
    warmup: usize,
    iters: usize,
    verify: bool,
    nax_group: Option<i32>,
    use_bf16_nax: bool,
) -> Result<(), Exception> {
    let cfg = DiTConfig::default();
    let world = dist.world();
    let rank = dist.rank();
    let d = cfg.hidden_size as i32;
    let rot_dim = cfg.rotary_dim() as i32;

    mlx_rs::random::seed(1234)?;
    let full_blk = DiTBlock::random(&cfg, ParallelMode::Single, 1, Dtype::Bfloat16)?;

    let mk_lin = |wt: Array| -> Result<minimax_h3_mlx::dit::LinearT, Exception> {
        if let Some(g) = nax_group {
            minimax_h3_mlx::dit::LinearT::from_weight_nax(wt.t().contiguous()?, None, None, Some(g), false)
        } else {
            Ok(minimax_h3_mlx::dit::LinearT { w_t: wt, bias: None, lora: None, nax: None, use_bf16_nax })
        }
    };

    // Build sharded block directly from `full_blk` so we can verify exact parity vs Single!
    let blk = match mode {
        ParallelMode::Single | ParallelMode::Ulysses => DiTBlock {
            norm1_w: full_blk.norm1_w.clone(),
            norm2_w: full_blk.norm2_w.clone(),
            qkv_proj: mk_lin(full_blk.qkv_proj.w_t.clone())?,
            q_norm_w: full_blk.q_norm_w.clone(),
            k_norm_w: full_blk.k_norm_w.clone(),
            out_proj: mk_lin(full_blk.out_proj.w_t.clone())?,
            fc1: mk_lin(full_blk.fc1.w_t.clone())?,
            fc2: mk_lin(full_blk.fc2.w_t.clone())?,
            local_heads: full_blk.local_heads,
            head_dim: full_blk.head_dim,
            rotary_dim: full_blk.rotary_dim,
            norm_eps: full_blk.norm_eps,
            qk_norm_eps: full_blk.qk_norm_eps,
            attn_scale: full_blk.attn_scale,
        },
        ParallelMode::SpTp | ParallelMode::SpTpPipe => {
            let lh = cfg.num_attention_heads / world;
            let qkv_cols = (lh * 3 * cfg.attention_head_dim) as i32;
            let q_lo = (rank as i32) * qkv_cols;
            let q_hi = q_lo + qkv_cols;

            let in_rows = (lh * cfg.attention_head_dim) as i32;
            let o_lo = (rank as i32) * in_rows;
            let o_hi = o_lo + in_rows;

            let ffn = cfg.ffn_hidden_size as i32;
            let ffn_l = (cfg.ffn_hidden_size / world) as i32;
            let g_lo = (rank as i32) * ffn_l;
            let g_hi = g_lo + ffn_l;

            let fc1_wt = concatenate_axis(
                &[
                    &full_blk.fc1.w_t.index((.., g_lo..g_hi)),
                    &full_blk.fc1.w_t.index((.., (ffn + g_lo)..(ffn + g_hi))),
                ],
                1,
            )?
            .contiguous()?;

            let b = DiTBlock {
                norm1_w: full_blk.norm1_w.clone(),
                norm2_w: full_blk.norm2_w.clone(),
                qkv_proj: mk_lin(full_blk.qkv_proj.w_t.index((.., q_lo..q_hi)).contiguous()?)?,
                q_norm_w: full_blk.q_norm_w.clone(),
                k_norm_w: full_blk.k_norm_w.clone(),
                out_proj: mk_lin(full_blk.out_proj.w_t.index((o_lo..o_hi, ..)).contiguous()?)?,
                fc1: mk_lin(fc1_wt)?,
                fc2: mk_lin(full_blk.fc2.w_t.index((g_lo..g_hi, ..)).contiguous()?)?,
                local_heads: lh as i32,
                head_dim: full_blk.head_dim,
                rotary_dim: full_blk.rotary_dim,
                norm_eps: full_blk.norm_eps,
                qk_norm_eps: full_blk.qk_norm_eps,
                attn_scale: full_blk.attn_scale,
            };
            b.eval_params()?;
            b
        }
    };

    // Identical deterministic inputs across all ranks
    mlx_rs::random::seed(5678)?;
    let seq_i32 = seq as i32;
    let x_full = mlx_rs::random::normal::<f32>(&[seq_i32, d], None, Some(0.5), None)?.as_dtype(Dtype::Bfloat16)?;
    let cos_full = mlx_rs::random::normal::<f32>(&[seq_i32, rot_dim], None, Some(1.0), None)?;
    let sin_full = mlx_rs::random::normal::<f32>(&[seq_i32, rot_dim], None, Some(1.0), None)?;
    let mod_b = BlockModulation {
        shift_msa: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
        scale_msa: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
        gate_msa: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
        shift_mlp: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
        scale_mlp: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
        gate_mlp: mlx_rs::random::normal::<f32>(&[3, d], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?,
    };
    let idx_vec: Vec<i32> = (0..seq).map(|i| (i % 3) as i32).collect();
    let idx_full = Array::from_slice(&idx_vec, &[seq_i32]);
    mlx_rs::transforms::eval([
        &x_full,
        &cos_full,
        &sin_full,
        &mod_b.shift_msa,
        &mod_b.scale_msa,
        &mod_b.gate_msa,
        &mod_b.shift_mlp,
        &mod_b.scale_mlp,
        &mod_b.gate_mlp,
        &idx_full,
    ])?;

    let w_i32 = world as i32;
    let local_align = if mode == ParallelMode::SpTpPipe { 128 } else { 64 };
    let s_local = (((seq_i32 + w_i32 - 1) / w_i32 + local_align - 1) / local_align) * local_align;
    let seq_pad = s_local * w_i32;
    let pad = seq_pad - seq_i32;
    let lo = (rank as i32) * s_local;
    let hi = lo + s_local;

    let x_local = if pad > 0 {
        let z = zeros::<f32>(&[pad, d])?.as_dtype(Dtype::Bfloat16)?;
        concatenate_axis(&[&x_full, &z], 0)?.index(lo..hi).contiguous()?
    } else {
        x_full.index(lo..hi).contiguous()?
    };
    let idx_local = if pad > 0 {
        let z = zeros::<i32>(&[pad])?;
        concatenate_axis(&[&idx_full, &z], 0)?.index(lo..hi).contiguous()?
    } else {
        idx_full.index(lo..hi).contiguous()?
    };
    let cos_local = if pad > 0 {
        let z = zeros::<f32>(&[pad, rot_dim])?;
        concatenate_axis(&[&cos_full, &z], 0)?.index(lo..hi).contiguous()?
    } else {
        cos_full.index(lo..hi).contiguous()?
    };
    let sin_local = if pad > 0 {
        let z = zeros::<f32>(&[pad, rot_dim])?;
        concatenate_axis(&[&sin_full, &z], 0)?.index(lo..hi).contiguous()?
    } else {
        sin_full.index(lo..hi).contiguous()?
    };
    mlx_rs::transforms::eval([&x_local, &idx_local, &cos_local, &sin_local])?;

    if verify && (mode != ParallelMode::Single || nax_group.is_some() || use_bf16_nax) {
        let y_ref = full_blk.forward_single(&x_full, &mod_b, &idx_full, &cos_full, &sin_full)?;
        let y_dist = match mode {
            ParallelMode::Single => blk.forward_single(&x_full, &mod_b, &idx_full, &cos_full, &sin_full)?,
            ParallelMode::SpTp => {
                let yl = blk.forward_sp_tp(
                    &x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist,
                )?;
                dist.all_gather(&yl)?.index(..seq_i32)
            }
            ParallelMode::SpTpPipe => {
                let yl = blk.forward_sp_tp_pipe(
                    &x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist,
                )?;
                dist.all_gather(&yl)?.index(..seq_i32)
            }
            ParallelMode::Ulysses => {
                let yl = blk.forward_ulysses(
                    &x_local, &mod_b, &idx_local, &cos_local, &sin_local, seq_i32, seq_pad, dist,
                )?;
                dist.all_gather(&yl)?.index(..seq_i32)
            }
        };
        let diff = y_ref.as_dtype(Dtype::Float32)?.subtract(&y_dist.as_dtype(Dtype::Float32)?)?.abs()?;
        let max_err = diff.max(None)?;
        let mean_err = diff.mean(None)?;
        let ref_rms = y_ref.as_dtype(Dtype::Float32)?.square()?.mean(None)?.sqrt()?;
        mlx_rs::transforms::eval([&max_err, &mean_err, &ref_rms])?;
        if rank == 0 {
            println!(
                "PARITY [{:?} world={} seq={} pad={} nax={:?} bf16_nax={}]: max_abs={:.6}, mean_abs={:.6}, ref_rms={:.6}",
                mode,
                world,
                seq,
                seq_pad,
                nax_group,
                use_bf16_nax,
                max_err.item::<f32>(),
                mean_err.item::<f32>(),
                ref_rms.item::<f32>(),
            );
        }
    }

    // Free full_blk before timing so memory reflects true sharded footprint
    drop(full_blk);
    dist.barrier()?;

    for _ in 0..warmup {
        match mode {
            ParallelMode::Single => { blk.forward_single(&x_full, &mod_b, &idx_full, &cos_full, &sin_full)?.eval()?; }
            ParallelMode::SpTp => {
                blk.forward_sp_tp(&x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist)?.eval()?;
            }
            ParallelMode::SpTpPipe => {
                blk.forward_sp_tp_pipe(&x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist)?.eval()?;
            }
            ParallelMode::Ulysses => {
                blk.forward_ulysses(&x_local, &mod_b, &idx_local, &cos_local, &sin_local, seq_i32, seq_pad, dist)?.eval()?;
            }
        }
    }
    dist.barrier()?;

    let t0 = Instant::now();
    for _ in 0..iters {
        match mode {
            ParallelMode::Single => { blk.forward_single(&x_full, &mod_b, &idx_full, &cos_full, &sin_full)?.eval()?; }
            ParallelMode::SpTp => {
                blk.forward_sp_tp(&x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist)?.eval()?;
            }
            ParallelMode::SpTpPipe => {
                blk.forward_sp_tp_pipe(&x_local, &mod_b, &idx_local, &cos_full, &sin_full, seq_i32, seq_pad, dist)?.eval()?;
            }
            ParallelMode::Ulysses => {
                blk.forward_ulysses(&x_local, &mod_b, &idx_local, &cos_local, &sin_local, seq_i32, seq_pad, dist)?.eval()?;
            }
        }
    }
    dist.barrier()?;
    let elapsed = t0.elapsed().as_secs_f64();
    let per_block_ms = (elapsed / iters as f64) * 1000.0;
    let per_step_s = (elapsed / iters as f64) * 50.0;

    if rank == 0 {
        let flops_per_block = 4.0 * (seq as f64).powi(2) * 56.0 * 128.0
            + 2.0 * (seq as f64) * (5376.0 * 21504.0 + 7168.0 * 5376.0 + 5376.0 * 28672.0 + 14336.0 * 5376.0);
        let tflops = flops_per_block / (elapsed / iters as f64) / 1e12;
        println!(
            "BENCH_BLOCK mode={:?} world={} seq={} nax={:?} bf16_nax={} block_ms={:.2} step_50blk_s={:.2} agg_tflops={:.2}",
            mode, world, seq, nax_group, use_bf16_nax, per_block_ms, per_step_s, tflops
        );
    }
    Ok(())
}

fn run_real_50block_bench(
    dist: &Dist,
    mode: ParallelMode,
    real_dir: &str,
    lora_path: Option<&str>,
    seconds: f64,
    text_tokens: usize,
    steps: usize,
    nax_group: Option<i32>,
    use_bf16_nax: bool,
) -> Result<(), Exception> {
    let rank = dist.rank();
    let (h, w) = resolve_canvas_size(16.0, 9.0);
    let frames = align_num_frames((seconds * 24.0).round() as usize);
    let lf = video_latent_num_frames(frames);
    let lh = h / 16;
    let lw = w / 16;
    let la = audio_latent_num_frames(frames);
    let text_tags = vec![TAG_TEXT; text_tokens];
    let layout = PackedSequence::build(&text_tags, lf, lh, lw, la, [1, 2, 2], &[])?;
    let (cos, sin) = layout.build_rope(16, 10000.0)?;

    let v_sched = MiniMaxH3Scheduler::new(12.0, steps, ScheduleKind::SimpleEuler);
    let a_sched = MiniMaxH3Scheduler::new(3.0, steps, ScheduleKind::SimpleEuler);
    let mut ts: Vec<f32> = Vec::new();
    for &v in &v_sched.timesteps {
        if !ts.contains(&v) {
            ts.push(v);
        }
    }
    for &a in &a_sched.timesteps {
        if !ts.contains(&a) {
            ts.push(a);
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let lora = match lora_path {
        Some(p) => Some(LoRAStore::load(p, 1.0)?),
        None => None,
    };

    dist.barrier()?;
    let t_load = Instant::now();
    let (dit, cache) = MiniMaxH3DiT::load_with_modulation_cache(
        real_dir, &ts, mode, dist, lora.as_ref(), nax_group, use_bf16_nax,
    )?;
    dist.barrier()?;
    let load_s = t_load.elapsed().as_secs_f64();

    mlx_rs::random::seed(42)?;
    let text_embeds = mlx_rs::random::normal::<f32>(&[text_tokens as i32, 5120], None, Some(0.1), None)?
        .as_dtype(Dtype::Bfloat16)?;
    let mut video_rows = mlx_rs::random::normal::<f32>(&[layout.num_target_video as i32, 96], None, Some(1.0), None)?;
    let mut audio_rows = mlx_rs::random::normal::<f32>(&[layout.num_audio as i32, 32], None, Some(1.0), None)?;
    mlx_rs::transforms::eval([&text_embeds, &video_rows, &audio_rows])?;

    let refined_text = dit.encode_text_tokens(&text_embeds)?;
    dist.barrier()?;

    let mut step_times = Vec::with_capacity(steps);
    let t_denoise = Instant::now();
    for s in 0..steps {
        let vt = v_sched.timesteps[s];
        let at = a_sched.timesteps[s];
        let vt_idx = ts.iter().position(|&x| x == vt).unwrap() as i32;
        let at_idx = ts.iter().position(|&x| x == at).unwrap() as i32;
        let (t_idx, adaln_idx) = layout.build_step_adaln_indices(vt_idx, at_idx, 0);

        let ts0 = Instant::now();
        let (v_vel, a_vel) = dit.forward_step(
            &refined_text,
            &video_rows,
            &audio_rows,
            &layout,
            &t_idx,
            &adaln_idx,
            &cos,
            &sin,
            &cache,
            dist,
        )?;
        video_rows = v_sched.step_euler(s, &v_vel, &video_rows)?;
        audio_rows = a_sched.step_euler(s, &a_vel, &audio_rows)?;
        mlx_rs::transforms::eval([&video_rows, &audio_rows])?;
        dist.barrier()?;
        let dt = ts0.elapsed().as_secs_f64();
        step_times.push(dt);
        if rank == 0 {
            println!("  step {}/{}: {:.2}s", s + 1, steps, dt);
        }
    }
    let denoise_s = t_denoise.elapsed().as_secs_f64();
    if rank == 0 {
        let avg = step_times.iter().sum::<f64>() / step_times.len() as f64;
        let warm_avg = if step_times.len() > 1 {
            step_times[1..].iter().sum::<f64>() / (step_times.len() - 1) as f64
        } else {
            avg
        };
        println!(
            "REAL_DIT mode={:?} world={} canvas={}x{} frames={} seq={} steps={} load_adaln_s={:.2} denoise_s={:.2} avg_step_s={:.2} warm_step_s={:.2}",
            mode, dist.world(), w, h, frames, layout.seq_len, steps, load_s, denoise_s, avg, warm_avg
        );
    }
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut mode_s = "sp-tp".to_string();
    let mut seq = 37966usize;
    let mut warmup = 1usize;
    let mut iters = 3usize;
    let mut verify = false;
    let mut real_dir: Option<String> = None;
    let mut lora_path: Option<String> = None;
    let mut seconds = 5.0f64;
    let mut text_tokens = 256usize;
    let mut steps = 4usize;
    let mut nax_group: Option<i32> = None;
    let mut use_bf16_nax = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => { i += 1; mode_s = args[i].clone(); }
            "--seq" => { i += 1; seq = args[i].parse().unwrap(); }
            "--warmup" => { i += 1; warmup = args[i].parse().unwrap(); }
            "--iters" => { i += 1; iters = args[i].parse().unwrap(); }
            "--verify" => { verify = true; }
            "--real-dir" => { i += 1; real_dir = Some(args[i].clone()); }
            "--lora" => { i += 1; lora_path = Some(args[i].clone()); }
            "--seconds" => { i += 1; seconds = args[i].parse().unwrap(); }
            "--text-tokens" => { i += 1; text_tokens = args[i].parse().unwrap(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--nax-group" => { i += 1; nax_group = Some(args[i].parse().unwrap()); }
            "--no-bf16-nax" => { use_bf16_nax = false; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let dist = Dist::from_env()?;
    let mode = if dist.world() == 1 {
        ParallelMode::Single
    } else {
        parse_mode(&mode_s)
    };

    if let Some(dir) = real_dir {
        run_real_50block_bench(&dist, mode, &dir, lora_path.as_deref(), seconds, text_tokens, steps, nax_group, use_bf16_nax)
    } else {
        run_synthetic_block_bench(&dist, mode, seq, warmup, iters, verify, nax_group, use_bf16_nax)
    }
}
