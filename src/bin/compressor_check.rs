//! Checks the Rust key compressor against a reference file written by `compressor_reference.py`.
//!
//!   dsv41-compressor-check <model_dir> <reference.safetensors> --layer N --ratio R [--cut K]
//!
//! The file holds x ([tokens, 5120] bf16), latent (one call) and latent_split (first `cut` tokens, then the rest).

use deepseek_v41_mlx::{attn::Carry, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

fn report(name: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?.reshape(&[-1])?, want.as_dtype(Dtype::Float32)?.reshape(&[-1])?);
    assert_eq!(g.size(), w.size(), "{name}: {} values against {}", g.size(), w.size());
    let diff = g.subtract(&w)?.abs()?;
    let mismatches = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    println!("  {name:40} max |diff| {:.3e}  mismatching {mismatches}/{}  (mean |reference| {:.3e})", diff.max(None)?.item::<f32>(), w.size(), w.abs()?.mean(None)?.item::<f32>());
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-compressor-check <model_dir> <reference.safetensors> --layer N --ratio R [--cut K]");
    let path = args.get(2).expect("reference file");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let layer: usize = opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(2);
    let ratio: i32 = opt("--ratio").map(|v| v.parse().unwrap()).unwrap_or(2);
    let cut: i32 = opt("--cut").map(|v| v.parse().unwrap()).unwrap_or(7);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let compressor = ckpt.compressor(layer, ratio)?;
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let x = io.get("x").expect("tensor x");
    println!("compressor of layer {layer} (ratio {ratio}), {} tokens:", x.shape()[0]);
    let mut carry = Carry::default();
    let whole = compressor.forward(x, 0, &mut carry)?.expect("latent rows");
    report("one call", &whole, io.get("latent").expect("latent"))?;
    let mut carry = Carry::default();
    let mut parts = Vec::new();
    for (lo, hi) in [(0, cut), (cut, x.shape()[0])] {
        if let Some(rows) = compressor.forward(&x.index((lo..hi, ..)), lo, &mut carry)? {
            parts.push(rows);
        }
    }
    let split = mlx_rs::ops::concatenate_axis(&parts, 0)?;
    report(&format!("two calls, split at token {cut}"), &split, io.get("latent_split").expect("latent_split"))?;
    Ok(())
}
