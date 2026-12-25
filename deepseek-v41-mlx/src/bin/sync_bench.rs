//! What does one cross-Mac sum cost inside an MLX graph? Run on every rank of a JACCL group.
//!
//!   dsv41-sync-bench [rows=1] [dim=5120] [iters=100] [dtype=bf16|f32]
//!
//! A tensor-parallel token is a chain: (GPU work → cross-Mac sum) × 80, evaluated as ONE graph.
//! This times such chains with a trivial GPU step between the sums, so what is measured is the
//! hand-off itself and not the work around it. Per K (sums in the chain), time for the whole chain:
//!   gpu chain        : K trivial GPU steps, no sum                      (graph overhead only)
//!   cpu hop chain    : K × (GPU step → the same step on the CPU stream) (GPU↔CPU hand-off, no network)
//!   sum chain        : K × (GPU step → all_sum)                         (hand-off + the RDMA exchange)
//! and, separately, `sum only` = K sums back to back on CPU data (the exchange alone).

use std::time::Instant;

use deepseek_v41_mlx::dist::Group;
use mlx_rs::{error::Exception, Array, Dtype, Stream};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let rows: i32 = args.get(1).map(|v| v.parse().unwrap()).unwrap_or(1);
    let dim: i32 = args.get(2).map(|v| v.parse().unwrap()).unwrap_or(5120);
    let iters: usize = args.get(3).map(|v| v.parse().unwrap()).unwrap_or(100);
    let dtype = match args.get(4).map(|s| s.as_str()) {
        Some("f32") => Dtype::Float32,
        _ => Dtype::Bfloat16,
    };
    let group = Group::init("jaccl")?;
    let (rank, size) = (group.rank(), group.size());
    mlx_rs::random::seed(7)?;
    let x = mlx_rs::random::normal::<f32>(&[rows, dim], None, None, None)?.as_dtype(dtype)?;
    x.eval()?;
    let half = Array::from_slice(&[0.5f32], &[1]).as_dtype(dtype)?;
    let inv = Array::from_slice(&[1.0f32 / size as f32], &[1]).as_dtype(dtype)?;
    let cpu = Stream::cpu();
    // one trivial GPU step (keeps values bounded so a long chain stays finite)
    let step = |a: &Array| -> Result<Array, Exception> { a.multiply(&half)?.add(&half) };
    let bytes = rows as usize * dim as usize * if dtype == Dtype::Float32 { 4 } else { 2 };
    if rank == 0 {
        println!(
            "{rows} x {dim} {:?} ({:.1} KB per sum), {size} ranks, MLX_METAL_FAST_SYNCH={}",
            dtype,
            bytes as f64 / 1024.0,
            std::env::var("MLX_METAL_FAST_SYNCH").unwrap_or_default()
        );
        println!("sums in chain | gpu chain ms | cpu hop chain ms | sum chain ms | per sum: hand-off us, with exchange us | sum only us");
    }
    let ks: &[usize] = if rows > 64 { &[1, 4, 16] } else { &[1, 8, 40, 80] };
    for &k in ks {
        let gpu_chain = || -> Result<Array, Exception> {
            let mut a = x.clone();
            for _ in 0..k {
                a = step(&a)?;
            }
            Ok(a)
        };
        let hop_chain = || -> Result<Array, Exception> {
            let mut a = x.clone();
            for _ in 0..k {
                a = mlx_rs::ops::multiply_device(&step(&a)?, &inv, &cpu)?;
            }
            Ok(a)
        };
        let sum_chain = || -> Result<Array, Exception> {
            let mut a = x.clone();
            for _ in 0..k {
                a = group.all_sum(&step(&a)?)?.multiply(&inv)?;
            }
            Ok(a)
        };
        let sum_only = || -> Result<Array, Exception> {
            let mut a = x.clone();
            for _ in 0..k {
                a = mlx_rs::ops::multiply_device(&group.all_sum(&a)?, &inv, &cpu)?;
            }
            Ok(a)
        };
        let mut out = [0f64; 4];
        let cases: [&dyn Fn() -> Result<Array, Exception>; 4] = [&gpu_chain, &hop_chain, &sum_chain, &sum_only];
        for (slot, case) in cases.iter().enumerate() {
            for _ in 0..5 {
                case()?.eval()?;
            }
            let n = if rows > 64 { iters.min(10) } else { iters };
            let t = Instant::now();
            for _ in 0..n {
                case()?.eval()?;
            }
            out[slot] = t.elapsed().as_secs_f64() / n as f64;
        }
        if rank == 0 {
            println!(
                "{k:13} | {:12.3} | {:16.3} | {:12.3} | {:8.0} {:8.0} | {:8.0}",
                out[0] * 1e3,
                out[1] * 1e3,
                out[2] * 1e3,
                (out[1] - out[0]) * 1e6 / k as f64,
                (out[2] - out[0]) * 1e6 / k as f64,
                out[3] * 1e6 / k as f64
            );
        }
    }
    Ok(())
}
