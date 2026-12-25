//! Benchmark & parity verifier for MiniMax-H3 4-Mac Distributed Video VAE & Audio VAE.

use std::time::Instant;

use mlx_rs::{error::Exception, Dtype};

use minimax_h3_mlx::{
    audio_vae::AudioVAEDecoder,
    dist::Dist,
    packing::{align_num_frames, audio_latent_num_frames, resolve_canvas_size, video_latent_num_frames},
    video_vae::VideoVAEDecoder,
};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_root = "/Users/Shared/models/MiniMax-H3/FL2VA".to_string();
    let mut seconds = 5.0f64;
    let mut dtype_s = "float16".to_string();
    let mut batch = 8usize;
    let mut skip_audio = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_root = args[i].clone(); }
            "--seconds" => { i += 1; seconds = args[i].parse().unwrap(); }
            "--dtype" => { i += 1; dtype_s = args[i].clone(); }
            "--batch" => { i += 1; batch = args[i].parse().unwrap(); }
            "--skip-audio" => { skip_audio = true; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let dtype = match dtype_s.as_str() {
        "float16" | "fp16" => Dtype::Float16,
        "bfloat16" | "bf16" => Dtype::Bfloat16,
        "float32" | "fp32" => Dtype::Float32,
        other => panic!("unknown dtype: {other}"),
    };

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let (h, w) = resolve_canvas_size(16.0, 9.0);
    let frames = align_num_frames((seconds * 24.0).round() as usize);
    let lf = video_latent_num_frames(frames);
    let lh = h / 16;
    let lw = w / 16;
    let la = audio_latent_num_frames(frames);

    dist.barrier()?;
    let t_load = Instant::now();
    let vvae = VideoVAEDecoder::load(format!("{model_root}/video_vae"), dtype, batch)?;
    dist.barrier()?;
    let v_load_s = t_load.elapsed().as_secs_f64();

    mlx_rs::random::seed(777)?;
    let z = mlx_rs::random::normal::<f32>(&[1, 24, lf as i32, lh as i32, lw as i32], None, Some(0.5), None)?;
    z.eval()?;

    // Warmup 1 tile batch via full decode or directly run timed decode
    dist.barrier()?;
    let t_dec = Instant::now();
    let out_opt = vvae.decode_distributed(&z, &dist)?;
    dist.barrier()?;
    let v_dec_s = t_dec.elapsed().as_secs_f64();

    if rank == 0 {
        let out = out_opt.unwrap();
        let mean_v = out.mean(None)?;
        mean_v.eval()?;
        println!(
            "VIDEO_VAE world={} dtype={} batch={} canvas={}x{} frames={} shape={:?} load_s={:.2} decode_s={:.2} mean={:.6}",
            dist.world(), dtype_s, batch, w, h, frames, out.shape(), v_load_s, v_dec_s, mean_v.item::<f32>()
        );
    }

    if !skip_audio && rank == 0 {
        let ta0 = Instant::now();
        let avae = AudioVAEDecoder::load(format!("{model_root}/audio_vae"))?;
        let a_load_s = ta0.elapsed().as_secs_f64();
        let az = mlx_rs::random::normal::<f32>(&[2, 32, la as i32], None, Some(0.5), None)?;
        az.eval()?;
        let ta1 = Instant::now();
        let wav = avae.decode(&az)?;
        let a_dec_s = ta1.elapsed().as_secs_f64();
        println!(
            "AUDIO_VAE shape={:?} load_s={:.2} decode_s={:.2}",
            wav.shape(), a_load_s, a_dec_s
        );
    }
    dist.barrier()?;
    Ok(())
}
