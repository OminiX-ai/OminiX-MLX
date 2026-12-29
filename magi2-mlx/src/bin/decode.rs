//! Standalone pure Rust MLX decoder (`magi2-decode`) for Sand.ai MAGI-2:
//!   `latents.safetensors` (`video_latent [48, T, H, W]`, `audio_latent [A, 64]`)
//!   -> `TurboVAED` (3D video decode) + `EAR_VAE` (44.1 kHz stereo audio decode)
//!   -> H.264 + AAC `.mp4` (and optional `.wav`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use magi2_mlx::{
    ear_vae::{write_wav_stereo_i16, EarVaeDecoder},
    turbo_vaed::TurboVAED,
};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MAGI-2-NVFP4".to_string();
    let mut latents_path = "/Users/Shared/models/MAGI-2-NVFP4/out_latents.safetensors".to_string();
    let mut out_mp4 = "/Users/Shared/models/MAGI-2-NVFP4/out.mp4".to_string();
    let mut out_wav: Option<String> = None;
    let mut fps = 12.5f64;
    let mut vae_dtype = Dtype::Bfloat16;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--latents" => { i += 1; latents_path = args[i].clone(); }
            "--out" => { i += 1; out_mp4 = args[i].clone(); }
            "--wav" => { i += 1; out_wav = Some(args[i].clone()); }
            "--fps" => { i += 1; fps = args[i].parse().unwrap(); }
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

    let latents = Array::load_safetensors(&latents_path)
        .map_err(|e| Exception::custom(format!("load {latents_path}: {e:?}")))?;
    let video_latent = latents
        .get("video_latent")
        .ok_or_else(|| Exception::custom("missing video_latent"))?;
    let audio_latent = latents
        .get("audio_latent")
        .ok_or_else(|| Exception::custom("missing audio_latent"))?;

    let mdir = PathBuf::from(&model_dir);

    // 1. Video decode (TurboVAED)
    let t0 = Instant::now();
    let turbo = TurboVAED::load(mdir.join("turbo_vae"), vae_dtype)?;
    let tail = if (fps - 25.0).abs() < 1e-6 { 1 } else { 0 };
    let (rgb_bytes, [n_frames, height, width]) = turbo.decode_rgb_u8(video_latent, tail)?;
    eprintln!(
        "[magi2-decode] TurboVAED decoded {:?} -> {}x{}x{} ({} bytes) in {:.2}s",
        video_latent.shape(), n_frames, height, width, rgb_bytes.len(), t0.elapsed().as_secs_f64()
    );
    drop(turbo);

    // 2. Audio decode (EAR_VAE 44.1 kHz stereo)
    let t1 = Instant::now();
    let ear = EarVaeDecoder::load(
        mdir.join("ear_vae/ear_vae_44k.safetensors"),
        mdir.join("audio_latent_stats.safetensors"),
    )?;
    let wav = ear.decode(audio_latent)?;
    wav.eval()?;
    let samples = wav.as_slice::<f32>();
    eprintln!(
        "[magi2-decode] EAR_VAE decoded {:?} -> {:?} ({:.2}s @ 44.1kHz) in {:.2}s",
        audio_latent.shape(),
        wav.shape(),
        wav.shape()[0] as f64 / EarVaeDecoder::SAMPLE_RATE as f64,
        t1.elapsed().as_secs_f64()
    );

    let wav_path = out_wav.clone().unwrap_or_else(|| format!("{out_mp4}.tmp.wav"));
    write_wav_stereo_i16(&wav_path, samples, EarVaeDecoder::SAMPLE_RATE)
        .map_err(|e| Exception::custom(format!("write wav {wav_path}: {e}")))?;

    // 3. Mux RGB24 + 44.1 kHz stereo WAV -> H.264 + AAC MP4
    // Prefer native Apple Silicon VideoToolbox hardware muxer (`mux_mp4_44k`), falling back to `ffmpeg`.
    let t2 = Instant::now();
    let mux_bin = mdir.join("bin/mux_mp4_44k");
    if mux_bin.exists() {
        let rgb_path = format!("{out_mp4}.tmp.rgb");
        std::fs::write(&rgb_path, &rgb_bytes)
            .map_err(|e| Exception::custom(format!("write {rgb_path}: {e}")))?;
        let status = Command::new(&mux_bin)
            .args([
                &rgb_path,
                &wav_path,
                &out_mp4,
                &width.to_string(),
                &height.to_string(),
                &format!("{fps}"),
            ])
            .status()
            .map_err(|e| Exception::custom(format!("spawn {}: {e}", mux_bin.display())))?;
        let _ = std::fs::remove_file(&rgb_path);
        if out_wav.is_none() {
            let _ = std::fs::remove_file(&wav_path);
        }
        if !status.success() {
            return Err(Exception::custom(format!("mux_mp4_44k exited with {status}")));
        }
    } else {
        let ffmpeg = if std::path::Path::new("/opt/homebrew/bin/ffmpeg").exists() {
            "/opt/homebrew/bin/ffmpeg"
        } else {
            "ffmpeg"
        };
        let mut child = Command::new(ffmpeg)
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{width}x{height}"),
                "-r",
                &format!("{fps}"),
                "-i",
                "pipe:0",
                "-i",
                &wav_path,
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-bf",
                "0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                &out_mp4,
            ])
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| Exception::custom(format!("spawn ffmpeg: {e}")))?;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&rgb_bytes)
            .map_err(|e| Exception::custom(format!("write ffmpeg stdin: {e}")))?;
        let status = child
            .wait()
            .map_err(|e| Exception::custom(format!("wait ffmpeg: {e}")))?;
        if out_wav.is_none() {
            let _ = std::fs::remove_file(&wav_path);
        }
        if !status.success() {
            return Err(Exception::custom(format!("ffmpeg exited with {status}")));
        }
    }
    eprintln!(
        "[magi2-decode] WROTE {out_mp4} (mux {:.2}s, total {:.2}s)",
        t2.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
