//! MiniMax-H3 Audio VAE: BigVGAN 32 kHz stereo decoder in native OminiX-MLX.
//!
//! Loads folded weight-norm weights and exact Kaiser-sinc anti-aliasing `.filter` buffers
//! directly from `audio_vae/model.safetensors`.

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    ops::{
        broadcast_to, clip, conv1d, conv_transpose1d, exp, indexing::IndexOp, pad, sin, square,
        PadMode,
    },
    Array, Dtype,
};

struct Conv1dLayer {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
    padding: i32,
    dilation: i32,
}

impl Conv1dLayer {
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let mut y = conv1d(x, &self.weight, self.stride, self.padding, self.dilation, 1)?;
        if let Some(ref b) = self.bias {
            y = y.add(b)?;
        }
        Ok(y)
    }
}

struct ConvT1dLayer {
    weight: Array,
    bias: Array,
    stride: i32,
    padding: i32,
}

impl ConvT1dLayer {
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        conv_transpose1d(x, &self.weight, self.stride, self.padding, 1, 0, 1)?.add(&self.bias)
    }
}

struct Activation1dLayer {
    alpha: Array,       // [1, 1, C] pre-exp'd
    inv_beta: Array,    // [1, 1, C] 1 / (exp(beta) + 1e-9)
    up_filter: Array,   // [C, k, 1]
    down_filter: Array, // [C, k, 1]
    up_pad: i32,
    up_pad_left: i32,
    up_pad_right: i32,
    down_pad_left: i32,
    down_pad_right: i32,
    channels: i32,
}

impl Activation1dLayer {
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let dtype = x.dtype();
        // Upsample 2x (alias-free Kaiser sinc)
        let x_up = pad(x, &[(0, 0), (self.up_pad, self.up_pad), (0, 0)][..], None, PadMode::Edge)?;
        let y_up = conv_transpose1d(&x_up, &self.up_filter, 2, 0, 1, 0, self.channels)?
            .multiply(Array::from_f32(2.0).as_dtype(dtype)?)?;
        let up_len = y_up.shape()[1];
        let y_up = y_up.index((.., self.up_pad_left..(up_len - self.up_pad_right), ..));

        // SnakeBeta in F32 (preserves exact harmonic precision!) -> cast back to conv dtype
        let y32 = y_up.as_dtype(Dtype::Float32)?;
        let s = square(&sin(&y32.multiply(&self.alpha)?)?)?;
        let y_act = y32.add(&s.multiply(&self.inv_beta)?)?.as_dtype(dtype)?;

        // Downsample 2x (alias-free Kaiser sinc)
        let y_dp = pad(
            &y_act,
            &[(0, 0), (self.down_pad_left, self.down_pad_right), (0, 0)][..],
            None,
            PadMode::Edge,
        )?;
        conv1d(&y_dp, &self.down_filter, 2, 0, 1, self.channels)
    }
}

struct AmpBlock {
    convs1: Vec<Conv1dLayer>,
    convs2: Vec<Conv1dLayer>,
    acts: Vec<Activation1dLayer>,
}

impl AmpBlock {
    fn forward(&self, mut x: Array) -> Result<Array, Exception> {
        for i in 0..self.convs1.len() {
            let h = self.acts[2 * i].forward(&x)?;
            let h = self.convs1[i].forward(&h)?;
            let h = self.acts[2 * i + 1].forward(&h)?;
            let h = self.convs2[i].forward(&h)?;
            x = x.add(&h)?;
        }
        Ok(x)
    }
}

pub struct AudioVAEDecoder {
    pub sample_rate: usize,
    pub latent_channels: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    dec_in_proj: Conv1dLayer,
    conv_pre: Conv1dLayer,
    ups: Vec<ConvT1dLayer>,
    resblocks: Vec<AmpBlock>,
    num_kernels: usize,
    act_post: Activation1dLayer,
    conv_post: Conv1dLayer,
    conv_dtype: Dtype,
}

impl AudioVAEDecoder {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, Exception> {
        Self::load_with_dtype(dir, Dtype::Float32)
    }

    pub fn load_with_dtype(dir: impl AsRef<Path>, conv_dtype: Dtype) -> Result<Self, Exception> {
        let dir = dir.as_ref();
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| Exception::custom(format!("read audio_vae config: {e}")))?,
        )
        .map_err(|e| Exception::custom(format!("parse audio_vae config: {e}")))?;
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("metadata.json"))
                .map_err(|e| Exception::custom(format!("read audio_vae metadata: {e}")))?,
        )
        .map_err(|e| Exception::custom(format!("parse audio_vae metadata: {e}")))?;

        let kw = &meta["metadata"]["kwargs"];
        let sample_rate = kw["sample_rate"].as_u64().unwrap_or(32000) as usize;
        let latent_channels = kw["vae_latent_channels"].as_u64().unwrap_or(32) as usize;
        let decoder_dim = kw["decoder_dim"].as_u64().unwrap_or(1024) as usize;
        let rates: Vec<i32> = kw["decoder_rates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let kernels_up = [9i32, 9, 4, 4, 4, 4, 4];
        let res_kernels = [3i32, 7, 11];
        let res_dilations = [1i32, 3, 5];

        let parse_vec = |k: &str| -> Vec<f32> {
            cfg[k]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
                .unwrap_or_default()
        };

        let raw: HashMap<String, Array> = Array::load_safetensors(dir.join("model.safetensors"))
            .map_err(|e| Exception::custom(format!("load audio_vae weights: {e:?}")))?;

        let fold_wn = |prefix: &str, transposed: bool| -> Result<Array, Exception> {
            let w = if let (Some(g), Some(v)) = (
                raw.get(&format!("{prefix}.weight_g")),
                raw.get(&format!("{prefix}.weight_v")),
            ) {
                let v32 = v.as_dtype(Dtype::Float32)?;
                let g32 = g.as_dtype(Dtype::Float32)?;
                let c0 = v32.shape()[0];
                let norm = square(&v32.reshape(&[c0, -1])?)?
                    .sum_axis(1, false)?
                    .sqrt()?
                    .reshape(&[c0, 1, 1])?;
                g32.multiply(&v32)?.divide(&norm)?
            } else {
                raw.get(&format!("{prefix}.weight"))
                    .ok_or_else(|| Exception::custom(format!("missing {prefix}.weight")))?
                    .as_dtype(Dtype::Float32)?
            };
            let w_mlx = if transposed {
                w.transpose_axes(&[1, 2, 0])?.as_dtype(conv_dtype)?.contiguous()?
            } else {
                w.transpose_axes(&[0, 2, 1])?.as_dtype(conv_dtype)?.contiguous()?
            };
            Ok(w_mlx)
        };

        let get_bias = |prefix: &str| -> Option<Array> {
            raw.get(&format!("{prefix}.bias"))
                .and_then(|b| b.as_dtype(conv_dtype).ok())
        };

        let load_act = |prefix: &str, ch: i32| -> Result<Activation1dLayer, Exception> {
            let alpha = exp(&raw
                .get(&format!("{prefix}.act.alpha"))
                .ok_or_else(|| Exception::custom(format!("missing {prefix}.act.alpha")))?
                .as_dtype(Dtype::Float32)?)?
            .reshape(&[1, 1, ch])?;
            let beta = exp(&raw
                .get(&format!("{prefix}.act.beta"))
                .ok_or_else(|| Exception::custom(format!("missing {prefix}.act.beta")))?
                .as_dtype(Dtype::Float32)?)?
            .reshape(&[1, 1, ch])?;
            let inv_beta = Array::from_f32(1.0).divide(&beta.add(Array::from_f32(1e-9))?)?;

            let uf = raw
                .get(&format!("{prefix}.upsample.filter"))
                .ok_or_else(|| Exception::custom(format!("missing {prefix}.upsample.filter")))?
                .as_dtype(Dtype::Float32)?;
            let uk = uf.shape()[uf.ndim() - 1];
            let up_filter = broadcast_to(&uf.reshape(&[1, uk, 1])?, &[ch, uk, 1])?.as_dtype(conv_dtype)?.contiguous()?;

            let df = raw
                .get(&format!("{prefix}.downsample.lowpass.filter"))
                .ok_or_else(|| Exception::custom(format!("missing {prefix}.downsample.lowpass.filter")))?
                .as_dtype(Dtype::Float32)?;
            let dk = df.shape()[df.ndim() - 1];
            let down_filter = broadcast_to(&df.reshape(&[1, dk, 1])?, &[ch, dk, 1])?.as_dtype(conv_dtype)?.contiguous()?;

            let up_pad = uk / 2 - 1;
            let up_pad_left = up_pad * 2 + (uk - 2) / 2;
            let up_pad_right = up_pad * 2 + (uk - 2 + 1) / 2;
            let down_even = if dk % 2 == 0 { 1 } else { 0 };
            let down_pad_left = dk / 2 - down_even;
            let down_pad_right = dk / 2;

            Ok(Activation1dLayer {
                alpha,
                inv_beta,
                up_filter,
                down_filter,
                up_pad,
                up_pad_left,
                up_pad_right,
                down_pad_left,
                down_pad_right,
                channels: ch,
            })
        };

        let dec_in_proj = Conv1dLayer {
            weight: fold_wn("dec_in_proj", false)?,
            bias: get_bias("dec_in_proj"),
            stride: 1,
            padding: 0,
            dilation: 1,
        };
        let conv_pre = Conv1dLayer {
            weight: fold_wn("decoder.conv_pre", false)?,
            bias: get_bias("decoder.conv_pre"),
            stride: 1,
            padding: 3,
            dilation: 1,
        };

        let mut ups = Vec::with_capacity(rates.len());
        let mut resblocks = Vec::with_capacity(rates.len() * res_kernels.len());
        let mut final_ch = decoder_dim as i32;

        for (i, (&rate, &k_up)) in rates.iter().zip(kernels_up.iter()).enumerate() {
            let p_up = format!("decoder.ups.{i}.0");
            ups.push(ConvT1dLayer {
                weight: fold_wn(&p_up, true)?,
                bias: get_bias(&p_up).unwrap(),
                stride: rate,
                padding: (k_up - rate) / 2,
            });
            let ch = (decoder_dim >> (i + 1)) as i32;
            final_ch = ch;
            for (j, &rk) in res_kernels.iter().enumerate() {
                let rb_idx = i * res_kernels.len() + j;
                let pr = format!("decoder.resblocks.{rb_idx}");
                let mut convs1 = Vec::with_capacity(res_dilations.len());
                let mut convs2 = Vec::with_capacity(res_dilations.len());
                for (di, &dil) in res_dilations.iter().enumerate() {
                    convs1.push(Conv1dLayer {
                        weight: fold_wn(&format!("{pr}.convs1.{di}"), false)?,
                        bias: get_bias(&format!("{pr}.convs1.{di}")),
                        stride: 1,
                        padding: (rk * dil - dil) / 2,
                        dilation: dil,
                    });
                    convs2.push(Conv1dLayer {
                        weight: fold_wn(&format!("{pr}.convs2.{di}"), false)?,
                        bias: get_bias(&format!("{pr}.convs2.{di}")),
                        stride: 1,
                        padding: (rk - 1) / 2,
                        dilation: 1,
                    });
                }
                let mut acts = Vec::with_capacity(2 * res_dilations.len());
                for ai in 0..(2 * res_dilations.len()) {
                    acts.push(load_act(&format!("{pr}.activations.{ai}"), ch)?);
                }
                resblocks.push(AmpBlock { convs1, convs2, acts });
            }
        }

        let act_post = load_act("decoder.activation_post", final_ch)?;
        let conv_post = Conv1dLayer {
            weight: fold_wn("decoder.conv_post", false)?,
            bias: get_bias("decoder.conv_post"),
            stride: 1,
            padding: 3,
            dilation: 1,
        };

        // Single batched GPU materialization across all 135 folded weight-norm convs + 127 activation
        // filters instead of ~262 serial per-tensor `eval()` roundtrips.
        let mut to_eval: Vec<&Array> = Vec::with_capacity(768);
        to_eval.push(&dec_in_proj.weight);
        if let Some(ref b) = dec_in_proj.bias { to_eval.push(b); }
        to_eval.push(&conv_pre.weight);
        if let Some(ref b) = conv_pre.bias { to_eval.push(b); }
        for u in &ups {
            to_eval.push(&u.weight);
            to_eval.push(&u.bias);
        }
        for rb in &resblocks {
            for c in &rb.convs1 {
                to_eval.push(&c.weight);
                if let Some(ref b) = c.bias { to_eval.push(b); }
            }
            for c in &rb.convs2 {
                to_eval.push(&c.weight);
                if let Some(ref b) = c.bias { to_eval.push(b); }
            }
            for a in &rb.acts {
                to_eval.extend([&a.alpha, &a.inv_beta, &a.up_filter, &a.down_filter]);
            }
        }
        to_eval.extend([&act_post.alpha, &act_post.inv_beta, &act_post.up_filter, &act_post.down_filter]);
        to_eval.push(&conv_post.weight);
        if let Some(ref b) = conv_post.bias { to_eval.push(b); }
        mlx_rs::transforms::eval(to_eval)?;

        Ok(Self {
            sample_rate,
            latent_channels,
            latents_mean: parse_vec("latents_mean"),
            latents_std: parse_vec("latents_std"),
            dec_in_proj,
            conv_pre,
            ups,
            resblocks,
            num_kernels: res_kernels.len(),
            act_post,
            conv_post,
            conv_dtype,
        })
    }

    /// Denormalize audio latents `(2, 32, A)`.
    pub fn denormalize(&self, z: &Array) -> Result<Array, Exception> {
        let c = self.latent_channels as i32;
        let mean = Array::from_slice(&self.latents_mean, &[1, c, 1]);
        let std = Array::from_slice(&self.latents_std, &[1, c, 1]);
        z.as_dtype(Dtype::Float32)?.multiply(&std)?.add(&mean)
    }

    /// Decode `(2, 32, A)` audio latents -> `(2, 1, A * 800)` waveform in `[-1, 1]`.
    pub fn decode(&self, latents: &Array) -> Result<Array, Exception> {
        let x = latents.transpose_axes(&[0, 2, 1])?.as_dtype(self.conv_dtype)?;
        let mut h = self.conv_pre.forward(&self.dec_in_proj.forward(&x)?)?;
        let inv_k = Array::from_f32(1.0 / (self.num_kernels as f32)).as_dtype(self.conv_dtype)?;
        for (i, up) in self.ups.iter().enumerate() {
            h = up.forward(&h)?;
            let mut acc: Option<Array> = None;
            for j in 0..self.num_kernels {
                let y = self.resblocks[i * self.num_kernels + j].forward(h.clone())?;
                acc = Some(match acc {
                    Some(prev) => prev.add(&y)?,
                    None => y,
                });
            }
            h = acc.unwrap().multiply(&inv_k)?;
            h.eval()?;
        }
        let h = self.conv_post.forward(&self.act_post.forward(&h)?)?.as_dtype(Dtype::Float32)?;
        let out = clip(&h, (-1.0f32, 1.0f32))?.transpose_axes(&[0, 2, 1])?;
        out.eval()?;
        Ok(out)
    }
}
