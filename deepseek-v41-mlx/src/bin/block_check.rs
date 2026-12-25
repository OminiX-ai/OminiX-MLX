//! Checks a whole Rust sliding-window block against a reference file written by `block_reference.py`.
//!
//!   dsv41-block-check <model_dir> <reference.safetensors> [--layer N]
//!
//! The file holds h ([tokens, 4, 5120] bf16), pre ([tokens, 4] f32) and the reference h_out, fp.

use std::time::Instant;

use deepseek_v41_mlx::{attn::WindowState, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

fn report(name: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?.reshape(&[-1])?, want.as_dtype(Dtype::Float32)?.reshape(&[-1])?);
    let diff = g.subtract(&w)?.abs()?;
    let mismatches = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    // One bf16 step at a reference value v is 2^(floor(log2 |v|) - 7): how many values are further off than that.
    let step = Array::from_slice(&[2.0f32], &[1]).power(mlx_rs::ops::maximum(w.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?)?;
    let far = diff.gt(&step)?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    println!(
        "  {name:34} max |diff| {:.3e}  mean {:.3e}  mismatching {mismatches}/{}, more than one bf16 step off {far}  (mean |reference| {:.3e})",
        diff.max(None)?.item::<f32>(),
        diff.mean(None)?.item::<f32>(),
        w.size(),
        w.abs()?.mean(None)?.item::<f32>()
    );
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-block-check <model_dir> <reference.safetensors> [--layer N]");
    let path = args.get(2).expect("reference file");
    let layer: usize = args.iter().position(|a| a == "--layer").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(0);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let block = ckpt.window_block(layer)?;
    if let Some(sizes) = args.iter().position(|a| a == "--bench").and_then(|i| args.get(i + 1)) {
        // timing only: random streams of the given token counts, one call each from position 0
        mlx_rs::random::seed(3)?;
        println!("block {layer}: tokens | ms per call | tokens/s for this block | tokens/s if 40 such blocks ran on this Mac");
        for tokens in sizes.split(',').map(|v| v.parse::<i32>().unwrap()) {
            let h = mlx_rs::random::normal::<f32>(&[tokens, 4, 5120], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let pre = mlx_rs::random::uniform::<f32, f32>(0.1, 0.9, &[tokens, 4], None)?;
            mlx_rs::transforms::eval([&h, &pre])?;
            let mut best = f64::MAX;
            for round in 0..4 {
                let mut s = WindowState::default();
                let t = Instant::now();
                block.forward(&h, &pre, 0, &mut s, true)?.0.eval()?;
                if round > 0 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            println!("  {tokens:6} | {:9.1} | {:9.0} | {:7.0}", best * 1e3, tokens as f64 / best, tokens as f64 / best / 40.0);
        }
        return Ok(());
    }
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let h = io.get("h").expect("tensor h").as_dtype(Dtype::Bfloat16)?;
    let pre = io.get("pre").expect("tensor pre").as_dtype(Dtype::Float32)?;
    let tokens = h.shape()[0];
    let mut state = WindowState::default();
    let (h_out, fp) = block.forward(&h, &pre, 0, &mut state, true)?;
    mlx_rs::transforms::eval([&h_out, &fp])?;
    println!("block {layer}, {tokens} tokens from position 0:");
    report("stream after the block", &h_out, io.get("h_out").expect("h_out"))?;
    report("mix for the next block", &fp, io.get("fp").expect("fp"))?;

    // speed: the whole prompt chunk at once, then one token at a time continuing from it
    for _ in 0..2 {
        let mut s = WindowState::default();
        block.forward(&h, &pre, 0, &mut s, true)?.0.eval()?;
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut s = WindowState::default();
        let t = Instant::now();
        block.forward(&h, &pre, 0, &mut s, true)?.0.eval()?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("  whole block, {tokens} tokens in one call: {:.2} ms", best * 1e3);
    let (h1, pre1) = (h.index((tokens - 1.., .., ..)), pre.index((tokens - 1.., ..)));
    let mut steps = Vec::new();
    for _ in 0..12 {
        let t = Instant::now();
        block.forward(&h1, &pre1, tokens, &mut state, true)?.0.eval()?;
        steps.push(t.elapsed().as_secs_f64());
    }
    steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("  whole block, one token continuing from that state: {:.2} ms (median of 12)", steps[6] * 1e3);

    // The fused decode path (`WindowBlock::forward_fused`): its output for the file's first rows against the
    // reference, then decode timed as a step runs it: twenty one-token calls chained through the window state in
    // one graph and one evaluation.
    if args.iter().any(|a| a == "--fused") {
        // Two fused paths: the mixes and the expert half fused with the reference's attention chain, and the same
        // with the attention's weighted sum on its launch pair too.
        let fused_ffn = block.fused()?;
        let mut fused = block.fused()?;
        fused.attn = Some(deepseek_v41_mlx::attn_fused::FusedAttn::new()?);
        for (label, f) in [("expert half fused", &fused_ffn), ("attention launch too", &fused)] {
            for rows in [1i32, 6] {
                let mut s = WindowState::default();
                deepseek_v41_mlx::quant::set_fast(true);
                let (got, _) = block.forward_fused(f, &h.index(..rows), &pre.index(..rows), 0, &mut s)?;
                got.eval()?;
                deepseek_v41_mlx::quant::set_fast(false);
                report(&format!("  fused path ({label}), first {rows} row(s): stream after the block"), &got, &io.get("h_out").expect("h_out").index(..rows))?;
            }
        }
        // `--depth N` calls chained in one graph (20: a burst the GPU does not reach full speed in; 1000: steady).
        let depth: i32 = args.iter().position(|a| a == "--depth").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(20);
        let chain = |fast: bool, fused: &deepseek_v41_mlx::block::FusedBlock| -> Result<f64, Exception> {
            deepseek_v41_mlx::quant::set_fast(fast);
            let mut base = WindowState::default();
            block.forward(&h, &pre, 0, &mut base, true)?.0.eval()?;
            let kv0 = base.kv.clone();
            let run = || -> Result<(), Exception> {
                let mut s = WindowState { kv: kv0.clone() };
                let (mut hh, mut pp) = (h1.clone(), pre1.clone());
                for i in 0..depth {
                    let (a, b) = if fast { block.forward_fused(fused, &hh, &pp, tokens + i, &mut s)? } else { block.forward(&hh, &pp, tokens + i, &mut s, true)? };
                    hh = a;
                    pp = b;
                }
                hh.eval()
            };
            for _ in 0..3 {
                run()?;
            }
            let t = Instant::now();
            for _ in 0..10 {
                run()?;
            }
            deepseek_v41_mlx::quant::set_fast(false);
            Ok(t.elapsed().as_secs_f64() * 1e3 / (10 * depth) as f64)
        };
        let (stock, half, fast) = (chain(false, &fused)?, chain(true, &fused_ffn)?, chain(true, &fused)?);
        println!(
            "  one token a call, {depth} calls chained in one graph: stock ops {stock:.3} ms a token, expert half fused {half:.3} ms ({:.1}x), attention launch too {fast:.3} ms ({:.1}x); 40 such blocks: {:.0}, {:.0} and {:.0} tokens/s",
            stock / half,
            stock / fast,
            1e3 / stock / 40.0,
            1e3 / half / 40.0,
            1e3 / fast / 40.0
        );
    }
    Ok(())
}
