//! A whole forward of the trunk for one short request on ONE Mac: the forty layers one after another, each layer's
//! weights loaded for its turn and dropped again (the model is larger than a Mac's memory, a layer is about 7 GB).
//! Everything is the reference port on stock ops; the fast-path launches are not used. It is a correctness run, not
//! a serving path: one pass takes minutes.
//!
//!   dsv41-forward <model_dir> <engram_consts.safetensors> <token ids, space or comma separated>
//!
//! Prints the most likely next token after every position (so a known continuation can be checked position by
//! position in one pass). Limits: at most 128 tokens (beyond that the reference reads the upper layers on the last
//! rows only, which this runner does not do), text only.

use std::time::Instant;

use deepseek_v41_mlx::{
    attn::{Shared, SparseState, WindowState},
    engram::Hasher,
    weights::Checkpoint,
};
use mlx_rs::{error::Exception, ops::indexing::{argmax_axis, IndexOp}, transforms::eval, Array, Dtype};

const LAYERS: usize = 40;

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: dsv41-forward <model_dir> <engram_consts.safetensors> <token ids>";
    let (model_dir, consts) = (args.get(1).expect(usage), args.get(2).expect(usage));
    let ids: Vec<i32> = args[3..].iter().flat_map(|a| a.split(|c: char| c == ',' || c.is_whitespace())).filter(|s| !s.is_empty()).map(|s| s.parse().expect("a token id")).collect();
    assert!(!ids.is_empty() && ids.len() <= 128, "1 to 128 token ids");
    let hasher = Hasher::load(consts)?;
    let clock = Instant::now();

    let ends = Checkpoint::open(model_dir)?.ends()?;
    let (mut h, mut pre) = ends.begin(&ids)?;
    eval([&h, &pre])?;
    let mut shared = Shared::default();
    for layer in 0..LAYERS {
        let started = Instant::now();
        // A reader of its own for every layer: what it opened is dropped with it.
        let mut ckpt = Checkpoint::open(model_dir)?;
        if let Some(table) = hasher.layer_ids.iter().position(|&l| l as usize == layer) {
            let rows = hasher.rows(table, &ids, &mut [-1i64; 3]);
            h = ckpt.engram(layer)?.forward(&h, &rows)?.0;
        }
        let (next, mix) = if layer < 2 {
            ckpt.window_block(layer)?.forward(&h, &pre, 0, &mut WindowState::default(), true)?
        } else {
            ckpt.sparse_block(layer)?.forward(&h, &pre, 0, &mut SparseState::default(), &mut shared, true)?
        };
        // Everything that outlives the layer is evaluated now, so nothing lazy holds on to its weights.
        let mut keep: Vec<&Array> = vec![&next, &mix];
        keep.extend(shared.kv.iter());
        keep.extend(shared.index_keys.iter());
        eval(keep)?;
        (h, pre) = (next, mix);
        drop(ckpt);
        unsafe { mlx_sys::mlx_clear_cache() };
        eprintln!("layer {layer:2}: {:.1} s", started.elapsed().as_secs_f64());
    }
    let logits = ends.logits(&h, &pre)?;
    let best = argmax_axis(&logits, -1, false)?.as_dtype(Dtype::Int32)?;
    let top = logits.max_axis(-1, false)?;
    eval([&best, &top])?;
    let best: Vec<String> = best.as_slice::<i32>().iter().map(|v| v.to_string()).collect();
    println!("next: {}", best.join(" "));
    // Log-probabilities: of the most likely token after each position, and of the token that actually follows it.
    let lse = logits.subtract(top.expand_dims(-1)?)?.exp()?.sum_axis(-1, false)?.log()?.add(&top)?; // [tokens]
    let top_lp = top.subtract(&lse)?;
    eval([&top_lp])?;
    println!("top_logprob: {}", top_lp.as_slice::<f32>().iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
    if ids.len() > 1 {
        let t = ids.len() as i32;
        let follows = Array::from_slice(&ids[1..], &[t - 1, 1]);
        let actual = logits.index((..t - 1, ..)).take_along_axis(&follows, -1)?.reshape(&[t - 1])?.subtract(lse.index(..t - 1))?;
        eval([&actual])?;
        println!("actual_logprob: {}", actual.as_slice::<f32>().iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
    }
    eprintln!("{} tokens through {LAYERS} layers in {:.0} s", ids.len(), clock.elapsed().as_secs_f64());
    Ok(())
}
