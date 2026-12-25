//! Runs one DeepSeek-V4.1 MoE layer from the real checkpoint on this Mac's GPU.
//!
//!   dsv41-moe-bench <model_dir> [--layer N] [--check <io.safetensors>] [--batches 1,4,8,16,32,64]
//!
//! `--check` reads tensor `x` ([rows, 5120], bf16) from a safetensors file, writes the layer output next to
//! it as `<file>.rust.safetensors` (tensor `y`), and prints the difference to tensor `y` if the file has one.

use std::{collections::HashMap, time::Instant};

use deepseek_v41_mlx::weights::Checkpoint;
use mlx_rs::{error::Exception, transforms::eval, Array, Dtype};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-moe-bench <model_dir> [--layer N] [--check file] [--batches a,b,c]");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let layer: usize = opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(6);
    let batches: Vec<i32> = opt("--batches")
        .unwrap_or_else(|| "1,4,8,16,32,64".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();

    let mut ckpt = Checkpoint::open(model_dir)?;
    // config.json: num_experts_per_tok 6, routed_scaling_factor 1.5, swiglu_limit 10
    let moe = ckpt.moe_layer(layer, 6, 1.5, 10.0)?;
    // `--shard r/s`: hold only rank r's slice of an s-way tensor-parallel split and time its partial output
    // (no cross-Mac sum), to see what a shard costs on its own.
    let moe = match opt("--shard") {
        Some(v) => {
            let (r, n) = v.split_once('/').expect("--shard r/s");
            moe.shard(r.parse().unwrap(), n.parse().unwrap())?
        }
        None => moe,
    };
    let t = Instant::now();
    let mut resident: Vec<&Array> = vec![&moe.gate_wt, &moe.gate_bias];
    for p in moe.routed.iter().chain(moe.shared.iter()) {
        resident.push(&p.weight);
        resident.push(&p.scales);
    }
    eval(resident)?;
    println!(
        "layer {layer}: experts resident in {:.1}s; one expert = {:.1} MB, routed bank = {:.2} GB",
        t.elapsed().as_secs_f64(),
        moe.expert_bytes() as f64 / 1e6,
        moe.routed.iter().map(|p| p.nbytes()).sum::<usize>() as f64 / 1e9
    );

    if let Some(path) = opt("--check") {
        let io = Array::load_safetensors(&path).map_err(|e| Exception::custom(format!("{e:?}")))?;
        let x = io.get("x").expect("tensor x").as_dtype(Dtype::Bfloat16)?;
        for (name, expert_major) in [("row-major", false), ("expert-major", true)] {
            let y = moe.forward(&x, expert_major)?;
            y.eval()?;
            if let Some(reference) = io.get("y") {
                let diff = y.as_dtype(Dtype::Float32)?.subtract(reference.as_dtype(Dtype::Float32)?)?.abs()?;
                let scale = reference.as_dtype(Dtype::Float32)?.abs()?.max(None)?;
                println!(
                    "check {name}: max |rust - reference| = {:.3e} (reference max |y| = {:.3e}), mismatching elements = {}",
                    diff.max(None)?.item::<f32>(),
                    scale.item::<f32>(),
                    diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>()
                );
            }
            if !expert_major {
                let mut out = HashMap::new();
                out.insert("y".to_string(), y);
                Array::save_safetensors(out, None, format!("{path}.rust.safetensors")).map_err(|e| Exception::custom(format!("{e:?}")))?;
            }
        }
    }

    let dim = moe.gate_wt.shape()[0];
    let expert = moe.expert_bytes() as f64;
    println!("batch | order        | ms/layer | GB/s over (row, expert) pairs | rows/s if all 40 layers ran here");
    for &b in &batches {
        let x = mlx_rs::random::normal::<f32>(&[b, dim], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        for (name, expert_major) in [("row-major", false), ("expert-major", true)] {
            if b > 256 && !expert_major {
                continue; // one weight read per (row, expert) pair: pointless at prompt-chunk sizes
            }
            for _ in 0..2 {
                moe.forward(&x, expert_major)?.eval()?;
            }
            let mut best = f64::MAX;
            for _ in 0..(if b > 256 { 3 } else { 6 }) {
                let t = Instant::now();
                moe.forward(&x, expert_major)?.eval()?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!(
                "{b:5} | {name:12} | {:8.2} | {:8.0} | {:8.1}",
                best * 1e3,
                b as f64 * 6.0 * expert / best / 1e9,
                b as f64 / (best * 40.0)
            );
        }
    }
    Ok(())
}
