//! Pure Rust OminiX-MLX implementation of `εar-VAE` (`earlab/EAR_VAE`, 44.1 kHz stereo audio decoder).
//!
//! Matches `/Users/Shared/src/MAGI-2-ref/inference/model/ear_vae.py` verbatim:
//! - Latent denormalization from `audio_latent_stats.safetensors` (`mean`, `std` `[64]`)
//! - 2-layer `ContinuousTransformer` (`dim=64, 2 heads, dim_head=32`, RoPE `inv_freq [16]`,
//!   LayerNorm with `gamma`/`beta`, SwiGLU `x * silu(gate)`)
//! - `OobleckDecoder` (`channels=128, c_mults=[1,2,4,8,16], strides=[8,4,4,4,2]`, total 1024x upsampling,
//!   weight-norm folded `WNConv1d` / `WNConvTranspose1d`, fused Metal `SnakeBeta`).

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    fast::scaled_dot_product_attention,
    nn::silu,
    ops::{concatenate_axis, conv1d, conv_transpose1d, cos, exp, indexing::IndexOp, sin, sqrt},
    Array, Dtype,
};

use crate::kernels::fused_snake_beta_f32;

struct LinearF32 {
    weight_t: Array, // [in, out]
    bias: Option<Array>,
}

impl LinearF32 {
    fn load(w: &HashMap<String, Array>, prefix: &str, has_bias: bool) -> Result<Self, Exception> {
        let wk = format!("{prefix}.weight");
        let wt = w
            .get(&wk)
            .ok_or_else(|| Exception::custom(format!("missing {wk}")))?
            .as_dtype(Dtype::Float32)?
            .t()
            .contiguous()?;
        let bias = if has_bias {
            let bk = format!("{prefix}.bias");
            Some(
                w.get(&bk)
                    .ok_or_else(|| Exception::custom(format!("missing {bk}")))?
                    .as_dtype(Dtype::Float32)?
                    .contiguous()?,
            )
        } else {
            None
        };
        Ok(Self { weight_t: wt, bias })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = x.matmul(&self.weight_t)?;
        match self.bias {
            Some(ref b) => y.add(b),
            None => Ok(y),
        }
    }
}

struct EarLayerNorm {
    gamma: Array,
    beta: Array,
}

impl EarLayerNorm {
    fn load(w: &HashMap<String, Array>, prefix: &str) -> Result<Self, Exception> {
        let gk = format!("{prefix}.gamma");
        let bk = format!("{prefix}.beta");
        Ok(Self {
            gamma: w.get(&gk).ok_or_else(|| Exception::custom(format!("missing {gk}")))?.as_dtype(Dtype::Float32)?.contiguous()?,
            beta: w.get(&bk).ok_or_else(|| Exception::custom(format!("missing {bk}")))?.as_dtype(Dtype::Float32)?.contiguous()?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        mlx_rs::fast::layer_norm(x, Some(&self.gamma), Some(&self.beta), 1e-5)
    }
}

struct EarTransformerBlock {
    pre_norm: EarLayerNorm,
    to_qkv: LinearF32,
    to_out: LinearF32,
    ff_norm: EarLayerNorm,
    ff_proj: LinearF32,
    ff_out: LinearF32,
}

impl EarTransformerBlock {
    fn load(w: &HashMap<String, Array>, prefix: &str) -> Result<Self, Exception> {
        Ok(Self {
            pre_norm: EarLayerNorm::load(w, &format!("{prefix}.pre_norm"))?,
            to_qkv: LinearF32::load(w, &format!("{prefix}.self_attn.to_qkv"), false)?,
            to_out: LinearF32::load(w, &format!("{prefix}.self_attn.to_out"), false)?,
            ff_norm: EarLayerNorm::load(w, &format!("{prefix}.ff_norm"))?,
            ff_proj: LinearF32::load(w, &format!("{prefix}.ff.ff.0.proj"), true)?,
            ff_out: LinearF32::load(w, &format!("{prefix}.ff.ff.2"), true)?,
        })
    }

    fn apply_rope(t: &Array, cos_f: &Array, sin_f: &Array) -> Result<Array, Exception> {
        // t: [1, 2, A, 32], cos_f/sin_f: [1, 1, A, 32]
        let x1 = t.index((.., .., .., ..16));
        let x2 = t.index((.., .., .., 16..));
        let rot = concatenate_axis(&[&x2.negative()?, &x1], -1)?;
        t.multiply(cos_f)?.add(&rot.multiply(sin_f)?)
    }

    fn forward(&self, x: &Array, cos_f: &Array, sin_f: &Array) -> Result<Array, Exception> {
        let a = x.shape()[1];
        let h = self.pre_norm.forward(x)?;
        let qkv = self.to_qkv.forward(&h)?; // [1, A, 192]
        let q = qkv.index((.., .., ..64)).reshape(&[1, a, 2, 32])?.transpose_axes(&[0, 2, 1, 3])?;
        let k = qkv.index((.., .., 64..128)).reshape(&[1, a, 2, 32])?.transpose_axes(&[0, 2, 1, 3])?;
        let v = qkv.index((.., .., 128..)).reshape(&[1, a, 2, 32])?.transpose_axes(&[0, 2, 1, 3])?;
        let q = Self::apply_rope(&q, cos_f, sin_f)?;
        let k = Self::apply_rope(&k, cos_f, sin_f)?;
        let scale = (32.0f32).sqrt().recip();
        let attn = scaled_dot_product_attention(q, k, v, scale, None)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, a, 64])?;
        let x = x.add(&self.to_out.forward(&attn)?)?;

        let fh = self.ff_norm.forward(&x)?;
        let ug = self.ff_proj.forward(&fh)?; // [1, A, 512]
        let val = ug.index((.., .., ..256));
        let gate = ug.index((.., .., 256..));
        let glu = val.multiply(&silu(&gate)?)?;
        x.add(&self.ff_out.forward(&glu)?)
    }
}

struct SnakeBeta {
    exp_alpha: Array, // [C] FP32
    inv_beta: Array,  // [C] FP32 = 1 / (exp(beta) + 1e-9)
}

impl SnakeBeta {
    fn load(w: &HashMap<String, Array>, prefix: &str) -> Result<Self, Exception> {
        let ak = format!("{prefix}.alpha");
        let bk = format!("{prefix}.beta");
        let alpha = w.get(&ak).ok_or_else(|| Exception::custom(format!("missing {ak}")))?.as_dtype(Dtype::Float32)?;
        let beta = w.get(&bk).ok_or_else(|| Exception::custom(format!("missing {bk}")))?.as_dtype(Dtype::Float32)?;
        let exp_alpha = exp(&alpha)?.contiguous()?;
        let inv_beta = Array::from_f32(1.0)
            .divide(&exp(&beta)?.add(Array::from_f32(1e-9))?)?
            .contiguous()?;
        Ok(Self { exp_alpha, inv_beta })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        fused_snake_beta_f32(x, &self.exp_alpha, &self.inv_beta)
    }
}

fn fold_weight_norm(w: &HashMap<String, Array>, prefix: &str) -> Result<Array, Exception> {
    let gk = format!("{prefix}.weight_g");
    let vk = format!("{prefix}.weight_v");
    let wg = w.get(&gk).ok_or_else(|| Exception::custom(format!("missing {gk}")))?.as_dtype(Dtype::Float32)?;
    let wv = w.get(&vk).ok_or_else(|| Exception::custom(format!("missing {vk}")))?.as_dtype(Dtype::Float32)?;
    let norm = sqrt(&wv.square()?.sum_axes(&[1, 2], true)?)?;
    wg.multiply(&wv)?.divide(&norm)
}

struct WnConv1d {
    weight: Array, // [C_out, K, C_in]
    bias: Option<Array>,
    padding: i32,
    dilation: i32,
}

impl WnConv1d {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        padding: i32,
        dilation: i32,
        has_bias: bool,
    ) -> Result<Self, Exception> {
        // PyTorch [C_out, C_in, K] -> MLX [C_out, K, C_in]
        let weight = fold_weight_norm(w, prefix)?.transpose_axes(&[0, 2, 1])?.contiguous()?;
        let bias = if has_bias {
            let bk = format!("{prefix}.bias");
            Some(
                w.get(&bk)
                    .ok_or_else(|| Exception::custom(format!("missing {bk}")))?
                    .as_dtype(Dtype::Float32)?
                    .contiguous()?,
            )
        } else {
            None
        };
        Ok(Self { weight, bias, padding, dilation })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = conv1d(x, &self.weight, 1, self.padding, self.dilation, 1)?;
        match self.bias {
            Some(ref b) => y.add(b),
            None => Ok(y),
        }
    }
}

struct WnConvTranspose1d {
    weight: Array, // [C_out, K, C_in]
    bias: Array,
    stride: i32,
    padding: i32,
}

impl WnConvTranspose1d {
    fn load(w: &HashMap<String, Array>, prefix: &str, stride: i32) -> Result<Self, Exception> {
        // PyTorch [C_in, C_out, K] -> MLX [C_out, K, C_in] (no kernel flip!)
        let weight = fold_weight_norm(w, prefix)?.transpose_axes(&[1, 2, 0])?.contiguous()?;
        let bk = format!("{prefix}.bias");
        let bias = w
            .get(&bk)
            .ok_or_else(|| Exception::custom(format!("missing {bk}")))?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        let padding = (stride + 1) / 2; // ceil(stride / 2)
        Ok(Self { weight, bias, stride, padding })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = conv_transpose1d(x, &self.weight, self.stride, self.padding, 1, 0, 1)?;
        y.add(&self.bias)
    }
}

struct ResidualUnit {
    act1: SnakeBeta,
    conv1: WnConv1d,
    act2: SnakeBeta,
    conv2: WnConv1d,
}

impl ResidualUnit {
    fn load(w: &HashMap<String, Array>, prefix: &str, dilation: i32) -> Result<Self, Exception> {
        let pad = (dilation * (7 - 1)) / 2;
        Ok(Self {
            act1: SnakeBeta::load(w, &format!("{prefix}.layers.0"))?,
            conv1: WnConv1d::load(w, &format!("{prefix}.layers.1"), pad, dilation, true)?,
            act2: SnakeBeta::load(w, &format!("{prefix}.layers.2"))?,
            conv2: WnConv1d::load(w, &format!("{prefix}.layers.3"), 0, 1, true)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let h = self.act1.forward(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv2.forward(&h)?;
        x.add(&h)
    }
}

struct DecoderBlock {
    act: SnakeBeta,
    up: WnConvTranspose1d,
    res1: ResidualUnit,
    res3: ResidualUnit,
    res9: ResidualUnit,
}

impl DecoderBlock {
    fn load(w: &HashMap<String, Array>, prefix: &str, stride: i32) -> Result<Self, Exception> {
        Ok(Self {
            act: SnakeBeta::load(w, &format!("{prefix}.layers.0"))?,
            up: WnConvTranspose1d::load(w, &format!("{prefix}.layers.1"), stride)?,
            res1: ResidualUnit::load(w, &format!("{prefix}.layers.2"), 1)?,
            res3: ResidualUnit::load(w, &format!("{prefix}.layers.3"), 3)?,
            res9: ResidualUnit::load(w, &format!("{prefix}.layers.4"), 9)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let h = self.act.forward(x)?;
        let h = self.up.forward(&h)?;
        let h = self.res1.forward(&h)?;
        let h = self.res3.forward(&h)?;
        self.res9.forward(&h)
    }
}

pub struct EarVaeDecoder {
    mean: Array, // [1, 1, 64]
    std: Array,  // [1, 1, 64]
    inv_freq: Array, // [16]
    transformer_layers: Vec<EarTransformerBlock>,
    conv_in: WnConv1d,
    blocks: Vec<DecoderBlock>,
    act_out: SnakeBeta,
    conv_out: WnConv1d,
}

impl EarVaeDecoder {
    pub const SAMPLE_RATE: u32 = 44100;

    pub fn load<P1: AsRef<Path>, P2: AsRef<Path>>(
        weights_safetensors: P1,
        stats_safetensors: P2,
    ) -> Result<Self, Exception> {
        let w = Array::load_safetensors(weights_safetensors.as_ref())
            .map_err(|e| Exception::custom(format!("load ear_vae weights: {e:?}")))?;
        let stats = Array::load_safetensors(stats_safetensors.as_ref())
            .map_err(|e| Exception::custom(format!("load audio_latent_stats: {e:?}")))?;

        let mean = stats
            .get("mean")
            .ok_or_else(|| Exception::custom("missing audio mean"))?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, 1, 64])?;
        let std = stats
            .get("std")
            .ok_or_else(|| Exception::custom("missing audio std"))?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, 1, 64])?;

        let inv_freq = w
            .get("transformers.rotary_pos_emb.inv_freq")
            .ok_or_else(|| Exception::custom("missing transformers.rotary_pos_emb.inv_freq"))?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;

        let mut transformer_layers = Vec::with_capacity(2);
        for i in 0..2 {
            transformer_layers.push(EarTransformerBlock::load(&w, &format!("transformers.layers.{i}"))?);
        }

        let conv_in = WnConv1d::load(&w, "decoder.layers.0", 3, 1, true)?;
        let strides = [8i32, 4, 4, 4, 2];
        let mut blocks = Vec::with_capacity(strides.len());
        for (idx, &stride) in strides.iter().enumerate() {
            blocks.push(DecoderBlock::load(&w, &format!("decoder.layers.{}", idx + 1), stride)?);
        }
        let act_out = SnakeBeta::load(&w, "decoder.layers.6")?;
        let conv_out = WnConv1d::load(&w, "decoder.layers.7", 3, 1, false)?;

        Ok(Self {
            mean,
            std,
            inv_freq,
            transformer_layers,
            conv_in,
            blocks,
            act_out,
            conv_out,
        })
    }

    /// Decode normalized MAGI-2 audio latents `[A, 64]` -> `[A * 1024, 2]` FP32 stereo waveform @ 44.1 kHz.
    pub fn decode(&self, latents_a64: &Array) -> Result<Array, Exception> {
        let a = latents_a64.shape()[0];
        let mut z = latents_a64
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, a, 64])?
            .multiply(&self.std)?
            .add(&self.mean)?;

        // RotaryEmbedding(seq_len = A): freqs = outer(arange(A), inv_freq) -> concat([freqs, freqs])
        let pos_vec: Vec<f32> = (0..a).map(|i| i as f32).collect();
        let pos = Array::from_slice(&pos_vec, &[a, 1]);
        let freqs = pos.matmul(&self.inv_freq.reshape(&[1, 16])?)?; // [A, 16]
        let freqs2 = concatenate_axis(&[&freqs, &freqs], -1)?.reshape(&[1, 1, a, 32])?;
        let cos_f = cos(&freqs2)?;
        let sin_f = sin(&freqs2)?;

        for layer in &self.transformer_layers {
            z = layer.forward(&z, &cos_f, &sin_f)?;
        }

        let mut h = self.conv_in.forward(&z)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = self.act_out.forward(&h)?;
        let wav = self.conv_out.forward(&h)?; // [1, A * 1024, 2]
        let samples = wav.shape()[1];
        wav.reshape(&[samples, 2])
    }
}

/// Write `[S, 2]` stereo float32 waveform (clamped to `[-1, 1]`) as 16-bit PCM WAV @ 44.1 kHz.
pub fn write_wav_stereo_i16<P: AsRef<Path>>(path: P, samples_s2: &[f32], sample_rate: u32) -> std::io::Result<()> {
    use std::io::Write;
    let num_samples = samples_s2.len(); // S * 2
    let data_bytes = (num_samples * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let byte_rate = sample_rate * 2 * 2;
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&2u16.to_le_bytes())?; // stereo
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits per sample
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut pcm = Vec::with_capacity(num_samples * 2);
    for &v in samples_s2 {
        let clamped = v.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        pcm.extend_from_slice(&q.to_le_bytes());
    }
    f.write_all(&pcm)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_real_ear_vae_decode() -> Result<(), Exception> {
        let w_path = "/Users/Shared/models/MAGI-2-NVFP4/ear_vae/ear_vae_44k.safetensors";
        let s_path = "/Users/Shared/models/MAGI-2-NVFP4/audio_latent_stats.safetensors";
        if !Path::new(w_path).exists() || !Path::new(s_path).exists() {
            eprintln!("skipping real EAR_VAE test (weights absent)");
            return Ok(());
        }
        let t0 = Instant::now();
        let vae = EarVaeDecoder::load(w_path, s_path)?;
        eprintln!("EAR_VAE loaded in {:.2}s", t0.elapsed().as_secs_f64());

        mlx_rs::random::seed(77)?;
        let z = mlx_rs::random::normal::<f32>(&[16, 64], None, None, None)?;
        let t1 = Instant::now();
        let wav = vae.decode(&z)?;
        wav.eval()?;
        eprintln!("EAR_VAE decoded [16,64] -> {:?} in {:.2}s", wav.shape(), t1.elapsed().as_secs_f64());
        assert_eq!(wav.shape(), &[16 * 1024, 2]);
        let vals = wav.as_slice::<f32>();
        assert!(vals.iter().all(|v| v.is_finite()), "EAR_VAE produced non-finite values");
        let rms = (vals.iter().map(|v| v * v).sum::<f32>() / vals.len() as f32).sqrt();
        eprintln!("EAR_VAE output rms={rms:.4}");
        assert!(rms > 0.001 && rms < 10.0, "unexpected EAR_VAE rms={rms}");
        Ok(())
    }
}
