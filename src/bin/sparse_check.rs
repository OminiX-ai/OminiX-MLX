//! Checks the Rust compressed-key attention against a reference file written by `sparse_reference.py`:
//! a key-and-index source layer and the layer after it, which reuses its rows and choice.
//!
//!   dsv41-sparse-check <model_dir> <reference.safetensors> [--layer N]

use deepseek_v41_mlx::{
    attn::{Shared, SparseState},
    weights::Checkpoint,
};
use mlx_rs::{error::Exception, Array, Dtype};

fn report(name: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let tokens = want.shape()[0];
    let (g, w) = (got.as_dtype(Dtype::Float32)?, want.as_dtype(Dtype::Float32)?);
    let diff = g.subtract(&w)?.abs()?;
    let differs = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?;
    let per_token = differs.sum_axis(-1, false)?;
    let per_token: &[i32] = per_token.as_slice();
    println!(
        "  {name:34} max |diff| {:.3e}  mean {:.3e}  mismatching {}/{}  tokens with any mismatch {}/{tokens}  (mean |reference| {:.3e})",
        diff.max(None)?.item::<f32>(),
        diff.mean(None)?.item::<f32>(),
        differs.sum(None)?.item::<i32>(),
        w.size(),
        per_token.iter().filter(|n| **n > 0).count(),
        w.abs()?.mean(None)?.item::<f32>()
    );
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-sparse-check <model_dir> <reference.safetensors> [--layer N]");
    let path = args.get(2).expect("reference file");
    let layer: usize = args.iter().position(|a| a == "--layer").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(2);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let (a, b) = (ckpt.sparse_attention(layer)?, ckpt.sparse_attention(layer + 1)?);
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let (x_a, x_b) = (io.get("x_a").expect("x_a"), io.get("x_b").expect("x_b"));
    let mut shared = Shared::default();
    let (mut state_a, mut state_b) = (SparseState::default(), SparseState::default());
    let y_a = a.forward(x_a, 0, &mut state_a, &mut shared)?;
    y_a.eval()?;
    let want_idx: &[i32] = io.get("idx").expect("idx").as_slice();
    let (table, count) = shared.chosen.as_ref().expect("row choice");
    let differing_queries = table.chunks(*count as usize).zip(want_idx.chunks(*count as usize)).filter(|(a, b)| a != b).count();
    let differing_slots = table.iter().zip(want_idx).filter(|(a, b)| a != b).count();
    println!(
        "layers {layer} and {}, {} tokens: {} slots per query; row choice equal to the reference for {} of {} queries ({} of {} slots differ)",
        layer + 1,
        x_a.shape()[0],
        count,
        x_a.shape()[0] as usize - differing_queries,
        x_a.shape()[0],
        differing_slots,
        table.len()
    );
    report(&format!("layer {layer} (key and index source)"), &y_a, io.get("y_a").expect("y_a"))?;
    let y_b = b.forward(x_b, 0, &mut state_b, &mut shared)?;
    report(&format!("layer {} (reuses rows and choice)", layer + 1), &y_b, io.get("y_b").expect("y_b"))?;

    // `--fused`: the file's last six tokens as one decode-width call after the rest was read as a prompt, on stock ops
    // and with the weighted sum on the fused launch pair (`SparseAttention::forward_fused`), against the same rows.
    if args.iter().any(|a| a == "--fused") {
        use mlx_rs::ops::indexing::IndexOp;
        let fused = deepseek_v41_mlx::attn_fused::FusedAttn::new()?;
        let t = x_a.shape()[0];
        let tail = 6.min(t - 1);
        let split = t - tail;
        let (want_a, want_b) = (io.get("y_a").expect("y_a").index((split.., ..)), io.get("y_b").expect("y_b").index((split.., ..)));
        let mut tails: Vec<(Array, Array)> = Vec::new();
        for mode in 0..3 {
            let launch = mode == 1;
            // mode 2: the op chain with unrounded probabilities (not the reference's arithmetic; see below)
            deepseek_v41_mlx::attn::set_unrounded_probabilities(mode == 2);
            let mut shared = Shared::default();
            let (mut sa, mut sb) = (SparseState::default(), SparseState::default());
            a.forward(&x_a.index((..split, ..)), 0, &mut sa, &mut shared)?.eval()?;
            b.forward(&x_b.index((..split, ..)), 0, &mut sb, &mut shared)?.eval()?;
            let (xa, xb) = (x_a.index((split.., ..)), x_b.index((split.., ..)));
            let ya = if launch { a.forward_fused(&fused, &xa, split, &mut sa, &mut shared)? } else { a.forward(&xa, split, &mut sa, &mut shared)? };
            ya.eval()?;
            let yb = if launch { b.forward_fused(&fused, &xb, split, &mut sb, &mut shared)? } else { b.forward(&xb, split, &mut sb, &mut shared)? };
            let how = ["stock ops", "fused launch", "stock ops, unrounded probabilities"][mode];
            report(&format!("last {tail} tokens, {how}, layer {layer}"), &ya, &want_a)?;
            report(&format!("last {tail} tokens, {how}, layer {}", layer + 1), &yb, &want_b)?;
            yb.eval()?;
            tails.push((ya, yb));
        }
        deepseek_v41_mlx::attn::set_unrounded_probabilities(false);
        // How much of the launch's distance from the reference is the reference's rounding of probabilities to bf16:
        // the launch against the op chain with that rounding left out.
        report(&format!("fused launch against the op chain with unrounded probabilities, layer {layer}"), &tails[1].0, &tails[2].0)?;
        report(&format!("fused launch against the op chain with unrounded probabilities, layer {}", layer + 1), &tails[1].1, &tails[2].1)?;
    }
    Ok(())
}
