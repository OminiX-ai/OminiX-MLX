//! Standalone pure Rust MLX decoder (`magi2-decode`) for Sand.ai MAGI-2:
//!   `latents.safetensors` (`video_latent [48, T, H, W]`, `audio_latent [A, 64]`)
//!   -> `TurboVAED` (3D video decode) + `EAR_VAE` (44.1 kHz stereo audio decode)
//!   -> H.264 + AAC `.mp4` (and optional `.wav`).

use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use magi2_mlx::{
    ear_vae::EarVaeDecoder,
    pipeline::{decode_and_mux_with_opts, MuxPostOptions},
    turbo_vaed::TurboVAED,
};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MAGI-2-NVFP4".to_string();
    let mut latents_path = "/Users/Shared/models/MAGI-2-NVFP4/out_latents.safetensors".to_string();
    let mut out_mp4 = "/Users/Shared/models/MAGI-2-NVFP4/out.mp4".to_string();
    let mut out_wav: Option<String> = None;
    let mut fps = 25.0f64;
    let mut vae_dtype = Dtype::Bfloat16;
    let mut post_opts = MuxPostOptions::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--latents" => { i += 1; latents_path = args[i].clone(); }
            "--out" => { i += 1; out_mp4 = args[i].clone(); }
            "--wav" => { i += 1; out_wav = Some(args[i].clone()); }
            "--fps" => { i += 1; fps = args[i].parse().unwrap(); }
            "--upscale-ane" => { i += 1; post_opts.upscale_ane = args[i] != "0" && !args[i].eq_ignore_ascii_case("false"); }
            "--interp-fps" => { i += 1; post_opts.interp_fps = args[i].parse().unwrap(); }
            "--out-width" => { i += 1; post_opts.out_width = Some(args[i].parse().unwrap()); }
            "--out-height" => { i += 1; post_opts.out_height = Some(args[i].parse().unwrap()); }
            "--dtype" => {
                i += 1;
                vae_dtype = match args[i].as_str() {
                    "f32" | "fp32" => Dtype::Float32,
                    _ => Dtype::Bfloat16,
                };
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let cache_limit_gb: usize = std::env::var("MAGI2_MLX_CACHE_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    unsafe {
        let mut prev = 0usize;
        mlx_sys::mlx_set_cache_limit(&mut prev, cache_limit_gb << 30);
    }

    let latents = Array::load_safetensors(&latents_path)
        .map_err(|e| Exception::custom(format!("load {latents_path}: {e:?}")))?;
    let video_latent = latents
        .get("video_latent")
        .ok_or_else(|| Exception::custom("missing video_latent"))?;
    let audio_latent = latents
        .get("audio_latent")
        .ok_or_else(|| Exception::custom("missing audio_latent"))?;

    let mdir = PathBuf::from(&model_dir);
    let t0 = Instant::now();
    let turbo = TurboVAED::load(mdir.join("turbo_vae"), vae_dtype)?;
    let ear = EarVaeDecoder::load(
        mdir.join("ear_vae/ear_vae_44k.safetensors"),
        mdir.join("audio_latent_stats.safetensors"),
    )?;
    let dm = decode_and_mux_with_opts(
        &turbo,
        &ear,
        &mdir,
        video_latent,
        audio_latent,
        &out_mp4,
        out_wav.as_deref(),
        fps,
        &post_opts,
    )?;
    eprintln!(
        "[magi2-decode] WROTE {out_mp4} ({}x{} {}f {:.2}s | vdec={:.2}s avae={:.2}s mux={:.2}s total={:.2}s)",
        dm.width, dm.height, dm.frames, dm.clip_s, dm.vdec_s, dm.avae_s, dm.mux_s,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
