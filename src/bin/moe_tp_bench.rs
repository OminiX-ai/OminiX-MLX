//! One DeepSeek-V4.1 MoE layer split over several Macs (tensor parallel over Thunderbolt RDMA).
//! Run the same command on every rank (MLX_RANK, MLX_JACCL_COORDINATOR and MLX_IBV_DEVICES set):
//!
//!   dsv41-moe-tp-bench <model_dir> [--layer N] [--check <io.safetensors>] [--batches 1,8,32,64]

use std::time::Instant;

use deepseek_v41_mlx::{dist::Group, weights::Checkpoint};
use mlx_rs::{error::Exception, transforms::eval, Array, Dtype};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-moe-tp-bench <model_dir> [--layer N] [--check file] [--batches a,b,c]");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let layer: usize = opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(6);
    let batches: Vec<i32> = opt("--batches").unwrap_or_else(|| "1,8,32,64".into()).split(',').map(|v| v.parse().unwrap()).collect();
    // `--sum bf16`: each rank rounds its partial to bf16 before the cross-Mac sum (half the bytes on the link)
    let narrow = opt("--sum").as_deref() == Some("bf16");

    let group = Group::init("jaccl")?;
    let (rank, size) = (group.rank(), group.size());
    let mut ckpt = Checkpoint::open(model_dir)?;
    let moe = ckpt.moe_layer(layer, 6, 1.5, 10.0)?.shard(rank, size)?;
    let mut resident: Vec<&Array> = vec![&moe.gate_wt, &moe.gate_bias];
    for p in moe.routed.iter().chain(moe.shared.iter()) {
        resident.push(&p.weight);
        resident.push(&p.scales);
    }
    eval(resident)?;
    let say = |line: String| println!("[rank {rank}/{size}] {line}");
    say(format!("layer {layer}: holding {:.2} GB of the routed bank", moe.routed.iter().map(|p| p.nbytes()).sum::<usize>() as f64 / 1e9));

    if let Some(path) = opt("--check") {
        let io = Array::load_safetensors(&path).map_err(|e| Exception::custom(format!("{e:?}")))?;
        let x = io.get("x").expect("tensor x").as_dtype(Dtype::Bfloat16)?;
        let y = moe.forward_tp(&x, true, &group)?;
        y.eval()?;
        if let Some(reference) = io.get("y") {
            let r = reference.as_dtype(Dtype::Float32)?;
            let diff = y.as_dtype(Dtype::Float32)?.subtract(&r)?.abs()?;
            say(format!(
                "check against the single-Mac reference: max |tp - reference| = {:.3e}, mean = {:.3e} (reference mean |y| = {:.3e}, max = {:.3e})",
                diff.max(None)?.item::<f32>(), diff.mean(None)?.item::<f32>(), r.abs()?.mean(None)?.item::<f32>(), r.abs()?.max(None)?.item::<f32>()
            ));
        }
    }

    let dim = moe.gate_wt.shape()[0];
    mlx_rs::random::seed(20261124)?; // every rank draws the same inputs
    if rank == 0 {
        println!("cross-Mac sum in {}", if narrow { "bf16" } else { "float32" });
        println!("batch | order        | ms/layer | rows/s if all 40 layers ran this way");
    }
    for &b in &batches {
        let x = mlx_rs::random::normal::<f32>(&[b, dim], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        for (name, expert_major) in [("row-major", false), ("expert-major", true)] {
            if b > 256 && !expert_major {
                continue; // one weight read per (row, expert) pair: pointless at prompt-chunk sizes
            }
            let run = |x: &Array| -> Result<Array, Exception> {
                if narrow { moe.forward_tp_narrow(x, expert_major, &group) } else { moe.forward_tp(x, expert_major, &group) }
            };
            for _ in 0..2 {
                run(&x)?.eval()?;
            }
            let mut best = f64::MAX;
            for _ in 0..(if b > 256 { 3 } else { 6 }) {
                let t = Instant::now();
                run(&x)?.eval()?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            if rank == 0 {
                println!("{b:5} | {name:12} | {:8.2} | {:8.1}", best * 1e3, b as f64 / (best * 40.0));
            }
        }
    }
    Ok(())
}
