//! A whole block of a layer with compressed keys (`block::SparseBlock`) against `sparse_block_reference.py`'s file:
//! every token in one call on stock ops, then the last six tokens as one decode-width call after the rest was read
//! as a prompt, on stock ops and on the fused launches.
//!
//!   dsv41-sparse-block-check <model_dir> <sparse_block_l20.safetensors> [--layer 20] [--depth N] [--rows 1..16]

use std::time::Instant;

use deepseek_v41_mlx::{attn::{Shared, SparseState}, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, transforms::eval, Array, Dtype};

fn report(label: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?, want.as_dtype(Dtype::Float32)?);
    let diff = g.subtract(&w)?.abs()?;
    let differ = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?;
    let step = Array::from_slice(&[2.0f32], &[1]).power(mlx_rs::ops::maximum(w.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?)?;
    let far = diff.gt(&step)?.as_dtype(Dtype::Int32)?.sum(None)?;
    let (dmax, dmean, wmean) = (diff.max(None)?, diff.mean(None)?, w.abs()?.mean(None)?);
    eval([&differ, &far, &dmax, &dmean, &wmean])?;
    let total: i32 = want.shape().iter().product();
    println!(
        "  {label}: {} of {total} values differ ({} by more than one bf16 step), largest {:.3e}, mean {:.3e} (mean |reference| {:.3e})",
        differ.item::<i32>(),
        far.item::<i32>(),
        dmax.item::<f32>(),
        dmean.item::<f32>(),
        wmean.item::<f32>()
    );
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: dsv41-sparse-block-check <model_dir> <reference.safetensors> [--layer 20] [--depth N]";
    let (model_dir, path) = (args.get(1).expect(usage), args.get(2).expect(usage));
    let opt = |name: &str, default: usize| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(default);
    let (layer, depth) = (opt("--layer", 20), opt("--depth", 200) as i32);
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let get = |name: &str| io.get(name).unwrap_or_else(|| panic!("tensor {name}")).clone();
    let (h, pre, want) = (get("h").as_dtype(Dtype::Bfloat16)?, get("pre").as_dtype(Dtype::Float32)?, get("h_out"));
    let t = h.shape()[0];
    let mut ckpt = Checkpoint::open(model_dir)?;
    let mut block = ckpt.sparse_block(layer)?;
    // the exact MXFP8 copy of wo_a for the fused output launch (taken in the server flavour; DSV41_WO_A_K6=0 keeps the steps)
    eprintln!("wo_a exact in MXFP8: {}", block.attn.base.with_wo_a8()?);

    let (mut state, mut shared) = (SparseState::default(), Shared::default());
    let (out, fp) = block.forward(&h, &pre, 0, &mut state, &mut shared, true)?;
    eval([&out, &fp])?;
    let want_idx: &[i32] = io.get("idx").expect("idx").as_slice();
    let (table, count) = shared.chosen.as_ref().expect("row choice");
    println!("layer {layer}, {t} tokens: {count} picks a token; row choice equal to the reference in {} of {} slots", table.iter().zip(want_idx).filter(|(a, b)| a == b).count(), table.len());
    report("every token in one call, stock ops", &out, &want)?;
    {
        // Is the distance spread over all tokens, or do a few tokens carry it (an expert chosen differently on a near-tie)?
        let diff = out.as_dtype(Dtype::Float32)?.subtract(want.as_dtype(Dtype::Float32)?)?.abs()?.reshape(&[t, -1])?;
        let (worst, mean) = (diff.max_axis(-1, false)?, diff.mean_axis(-1, false)?);
        eval([&worst, &mean])?;
        let (worst, mean): (&[f32], &[f32]) = (worst.as_slice(), mean.as_slice());
        let far: Vec<usize> = (0..t as usize).filter(|&i| worst[i] > 0.05).collect();
        let rest: Vec<f32> = (0..t as usize).filter(|&i| worst[i] <= 0.05).map(|i| mean[i]).collect();
        println!(
            "    tokens with a value more than 0.05 off: {} of {t} (their mean difference {:.3e}); the other {} tokens: mean difference {:.3e}, largest {:.3e}",
            far.len(),
            far.iter().map(|&i| mean[i]).sum::<f32>() / far.len().max(1) as f32,
            rest.len(),
            rest.iter().sum::<f32>() / rest.len().max(1) as f32,
            (0..t as usize).filter(|&i| worst[i] <= 0.05).map(|i| worst[i]).fold(0.0f32, f32::max)
        );
    }
    report("mix for the next block", &fp, &get("fp"))?;

    let tail = 6.min(t - 1);
    let split = t - tail;
    let fused_ffn = block.fused()?;
    let mut fused = block.fused()?;
    fused.attn = Some(deepseek_v41_mlx::attn_fused::FusedAttn::new()?);
    let mut fused_proj = block.fused()?;
    fused_proj.attn = Some(deepseek_v41_mlx::attn_fused::FusedAttn::new()?);
    fused_proj.proj = Some(block.projections()?);
    for (label, mode) in [("stock ops", 0), ("fused, attention on its op chain", 1), ("fused, attention launch too", 2), ("fused, input projections launched too", 3)] {
        let (mut state, mut shared) = (SparseState::default(), Shared::default());
        block.forward(&h.index(..split), &pre.index(..split), 0, &mut state, &mut shared, true)?.0.eval()?;
        deepseek_v41_mlx::quant::set_fast(mode > 0);
        let (hh, pp) = (h.index(split..), pre.index(split..));
        let (y, _) = match mode {
            0 => block.forward(&hh, &pp, split, &mut state, &mut shared, true)?,
            1 => block.forward_fused(&fused_ffn, &hh, &pp, split, &mut state, &mut shared)?,
            2 => block.forward_fused(&fused, &hh, &pp, split, &mut state, &mut shared)?,
            _ => block.forward_fused(&fused_proj, &hh, &pp, split, &mut state, &mut shared)?,
        };
        y.eval()?;
        deepseek_v41_mlx::quant::set_fast(false);
        report(&format!("last {tail} tokens after a {split}-token prompt, {label}"), &y, &want.index(split..))?;
        let worst = y.as_dtype(Dtype::Float32)?.subtract(want.index(split..).as_dtype(Dtype::Float32)?)?.abs()?.reshape(&[tail, -1])?.max_axis(-1, false)?;
        let mean = y.as_dtype(Dtype::Float32)?.subtract(want.index(split..).as_dtype(Dtype::Float32)?)?.abs()?.reshape(&[tail, -1])?.mean_axis(-1, false)?;
        eval([&worst, &mean])?;
        let per: Vec<String> = worst.as_slice::<f32>().iter().zip(mean.as_slice::<f32>()).map(|(w, m)| format!("{w:.3}/{m:.4}")).collect();
        println!("      largest/mean difference of each of those tokens: {}", per.join("  "));
    }

    // Decode timing: one token a call from the prompt's state, `depth` calls chained in one graph (the same token's
    // stream each time, so the compressed rows keep growing as in a real run).
    // `--rows N`: N rows a call (a batched step's width, up to 16) instead of one; the prompt then ends N tokens
    // before the file's last token, and every call takes those same N rows (timing only: the values are not compared)
    let loose = std::env::args().any(|a| a == "--loose");
    let rows = (opt("--rows", 1) as i32).clamp(1, 16.min(t - 1));
    let split = if rows > tail { t - rows } else { split };
    let (h1, pre1) = (h.index(split..split + rows), pre.index(split..split + rows));
    for (label, mode) in [("stock ops", 0), ("fused, attention on its op chain", 1), ("fused, attention launch too", 2), ("fused, input projections launched too", 3)] {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let (mut state, mut shared) = (SparseState::default(), Shared::default());
            block.forward(&h.index(..split), &pre.index(..split), 0, &mut state, &mut shared, true)?.0.eval()?;
            deepseek_v41_mlx::quant::set_fast(mode > 0);
            let clock = Instant::now();
            // Every call's whole output (stream and next mix) feeds the next call's input, times zero: without that
            // only the state a call leaves (key/value rows, picks) is on the evaluated chain, and the attention's
            // output and the expert half of every call but the last are never run. `--loose` keeps that old loop.
            let mut last: Option<Array> = None;
            let mut last_mix: Option<Array> = None;
            let zero = Array::from_slice(&[0.0f32], &[1, 1, 1]);
            for i in 0..depth {
                let (hin, pin) = match (&last, &last_mix, loose) {
                    (Some(y), Some(m), false) => (
                        h1.add(y.multiply(zero.as_dtype(y.dtype())?)?)?,
                        pre1.add(m.multiply(zero.reshape(&[1, 1])?.as_dtype(m.dtype())?)?.as_dtype(pre1.dtype())?)?,
                    ),
                    _ => (h1.clone(), pre1.clone()),
                };
                let (y, m) = match mode {
                    0 => block.forward(&hin, &pin, split + i * rows, &mut state, &mut shared, true)?,
                    1 => block.forward_fused(&fused_ffn, &hin, &pin, split + i * rows, &mut state, &mut shared)?,
                    2 => block.forward_fused(&fused, &hin, &pin, split + i * rows, &mut state, &mut shared)?,
                    _ => block.forward_fused(&fused_proj, &hin, &pin, split + i * rows, &mut state, &mut shared)?,
                };
                last = Some(y);
                last_mix = Some(m);
            }
            last.expect("depth > 0").eval()?;
            deepseek_v41_mlx::quant::set_fast(false);
            best = best.min(clock.elapsed().as_secs_f64() * 1e3 / depth as f64);
        }
        println!("  {rows} row(s) a call, {depth} calls, {label}: {best:.3} ms a call");
    }
    Ok(())
}
