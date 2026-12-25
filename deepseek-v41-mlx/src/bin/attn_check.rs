//! Checks the Rust sliding-window attention against a reference file written by `attn_reference.py`.
//!
//!   dsv41-attn-check <model_dir> <reference.safetensors> [--layer N]
//!
//! The file holds x ([1, tokens, 5120] bf16), y (oMLX's module), y_plain (the same arithmetic with stock
//! ops and a plain softmax) and intermediates q, kv, o, low.

use deepseek_v41_mlx::{attn::WindowState, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

fn report(name: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?.reshape(&[-1])?, want.as_dtype(Dtype::Float32)?.reshape(&[-1])?);
    let diff = g.subtract(&w)?.abs()?;
    let mismatches = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    println!(
        "  {name:44} max |diff| {:.3e}  mean {:.3e}  mismatching {mismatches}/{}  (mean |reference| {:.3e})",
        diff.max(None)?.item::<f32>(),
        diff.mean(None)?.item::<f32>(),
        w.size(),
        w.abs()?.mean(None)?.item::<f32>()
    );
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-attn-check <model_dir> <reference.safetensors> [--layer N]");
    let path = args.get(2).expect("reference file");
    let layer: usize = args.iter().position(|a| a == "--layer").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(0);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let attn = ckpt.window_attention(layer)?;
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    if io.contains_key("y_full") {
        // the long reference (`attn_reference_long.py`): one call, two calls, and single-token steps at the end
        let cut: i32 = args.iter().position(|a| a == "--cut").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(150);
        let x = io.get("x").expect("tensor x");
        let tokens = x.shape()[1];
        let x = x.reshape(&[tokens, -1])?;
        println!("layer {layer}, {tokens} tokens:");
        let mut state = WindowState::default();
        let full = attn.forward(&x, 0, &mut state)?;
        report("one call vs oMLX one call", &full, io.get("y_full").expect("y_full"))?;
        {
            // where do they differ? mismatching values per token, in buckets of 16 tokens
            let want = io.get("y_full").expect("y_full").reshape(&[tokens, -1])?.as_dtype(Dtype::Float32)?;
            let differs = full.as_dtype(Dtype::Float32)?.subtract(&want)?.abs()?.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum_axis(-1, false)?;
            let per_token: &[i32] = differs.as_slice();
            let buckets: Vec<String> = per_token.chunks(16).enumerate().map(|(i, c)| format!("{}:{}", i * 16, c.iter().sum::<i32>())).collect();
            println!("    mismatching values by first token of each 16-token bucket: {}", buckets.join(" "));
            let tokens_off: Vec<String> = per_token.iter().enumerate().filter(|(_, n)| **n > 0).map(|(t, n)| format!("{t}:{n}")).collect();
            println!("    tokens with any mismatch ({} of {tokens}), token:values {}", tokens_off.len(), tokens_off.join(" "));
        }
        if args.iter().any(|a| a == "--stages") {
            // Where the fused launch parts from the op chain: the last six tokens after the rest as a prompt, the heads
            // (the weighted sum itself), the grouped low-rank projection behind one FP8 rounding, and the output behind two.
            use deepseek_v41_mlx::attn::Slots;
            let fused = deepseek_v41_mlx::attn_fused::FusedAttn::new()?;
            let split = tokens - 6;
            let mut state = WindowState::default();
            attn.forward(&x.index((..split, ..)), 0, &mut state)?.eval()?;
            let kept = state.kv.as_ref().expect("window rows");
            let old_len = split.min(attn.window).min(kept.shape()[0]);
            let old = kept.index((kept.shape()[0] - old_len.., ..));
            let tail = x.index((split.., ..));
            let (cos, sin) = attn.rope.table(split..tokens);
            deepseek_v41_mlx::attn::set_unrounded_probabilities(true);
            let (y_ops, _, t_ops) = attn.core(&tail, Some(&old), &cos, &sin, &Slots::new(6, split, old_len, attn.window))?;
            mlx_rs::transforms::eval([&y_ops, &t_ops.o, &t_ops.low])?;
            deepseek_v41_mlx::attn::set_unrounded_probabilities(false);
            let (y_ref, _, t_ref) = attn.core(&tail, Some(&old), &cos, &sin, &Slots::new(6, split, old_len, attn.window))?;
            let (y_f, _, t_f) = attn.core_fused(&fused, &tail, Some(&old), &cos, &sin, split)?;
            println!("  last six tokens after a {split}-token prompt:");
            report("heads: launch vs chain, unrounded p", &t_f.o, &t_ops.o)?;
            report("heads: reference chain vs unrounded p", &t_ref.o, &t_ops.o)?;
            report("after wo_a: launch vs chain, unrounded p", &t_f.low, &t_ops.low)?;
            report("output: launch vs chain, unrounded p", &y_f, &y_ops)?;
            report("output: reference chain vs unrounded p", &y_ref, &y_ops)?;
            return Ok(());
        }
        let mut state = WindowState::default();
        let a = attn.forward(&x.index((..cut, ..)), 0, &mut state)?;
        let b = attn.forward(&x.index((cut.., ..)), cut, &mut state)?;
        let split = mlx_rs::ops::concatenate_axis(&[a, b], 0)?;
        report(&format!("split at {cut} vs oMLX split at {cut}"), &split, io.get("y_split").expect("y_split"))?;
        let mut state = WindowState::default();
        let mut parts = vec![attn.forward(&x.index((..tokens - 4, ..)), 0, &mut state)?];
        for t in tokens - 4..tokens {
            parts.push(attn.forward(&x.index((t..t + 1, ..)), t, &mut state)?);
        }
        let steps = mlx_rs::ops::concatenate_axis(&parts, 0)?;
        report("last 4 tokens one at a time vs oMLX same", &steps, io.get("y_steps").expect("y_steps"))?;
        report("(for scale) Rust one call vs Rust split", &full, &split)?;
        return Ok(());
    }
    let x = io.get("x").expect("tensor x");
    let tokens = x.shape()[1];
    let x = x.reshape(&[tokens, -1])?;
    let mut state = WindowState::default();
    let (y, trace) = attn.forward_traced(&x, 0, &mut state)?;
    mlx_rs::transforms::eval([&y, &trace.q, &trace.kv, &trace.o, &trace.low])?;
    println!("layer {layer}, {tokens} tokens from position 0:");
    report("queries after rotation", &trace.q, io.get("q").expect("q"))?;
    report("stored key/value rows", &trace.kv, io.get("kv").expect("kv"))?;
    report("attention output (vs plain softmax)", &trace.o, io.get("o").expect("o"))?;
    report("low-rank output (vs plain softmax path)", &trace.low, io.get("low").expect("low"))?;
    report("layer output vs oMLX's module", &y, io.get("y").expect("y"))?;
    report("layer output vs plain-softmax arithmetic", &y, io.get("y_plain").expect("y_plain"))?;
    Ok(())
}
