//! Checks the Rust port of a trunk block's second half (hyper-connections + norm + MoE) against a
//! reference file written by `ffn_reference.py`.
//!
//!   dsv41-ffn-check <model_dir> <reference.safetensors> [--layer N]
//!
//! The file holds h ([rows, 4, 5120] bf16), ap ([rows, 4] f32) and the reference h_out, fp.

use deepseek_v41_mlx::weights::Checkpoint;
use mlx_rs::{error::Exception, Array, Dtype};

fn report(name: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?, want.as_dtype(Dtype::Float32)?);
    let diff = g.subtract(&w)?.abs()?;
    let mismatches = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    println!(
        "{name}: max |rust - reference| = {:.3e}, mismatching elements = {mismatches} of {} (reference mean |v| = {:.3e}, max = {:.3e})",
        diff.max(None)?.item::<f32>(),
        w.size(),
        w.abs()?.mean(None)?.item::<f32>(),
        w.abs()?.max(None)?.item::<f32>()
    );
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-ffn-check <model_dir> <reference.safetensors> [--layer N]");
    let path = args.get(2).expect("reference file");
    let layer: usize = args.iter().position(|a| a == "--layer").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(6);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let half = ckpt.ffn_half(layer)?;
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let h = io.get("h").expect("tensor h").as_dtype(Dtype::Bfloat16)?;
    let ap = io.get("ap").expect("tensor ap").as_dtype(Dtype::Float32)?;
    for (name, expert_major) in [("row-major", false), ("expert-major", true)] {
        let (h_out, fp) = half.forward(&h, &ap, expert_major, None)?;
        mlx_rs::transforms::eval([&h_out, &fp])?;
        println!("layer {layer}, {name}:");
        report("  stream after the block", &h_out, io.get("h_out").expect("tensor h_out"))?;
        report("  pre mix for the next block", &fp, io.get("fp").expect("tensor fp"))?;
    }
    Ok(())
}
