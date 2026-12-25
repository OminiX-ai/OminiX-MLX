//! One generated token through a whole sliding-window block: built op by op each step, versus traced once
//! with MLX's graph compiler and replayed (which also fuses runs of element-wise operations into one kernel).
//!
//!   dsv41-step-bench <model_dir> [--layer N] [--steps 200]

use std::{cell::RefCell, rc::Rc, time::Instant};

use deepseek_v41_mlx::{
    attn::{Slots, WindowState},
    block::WindowBlock,
    weights::Checkpoint,
};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, transforms::compile::compile, Array, Dtype};

thread_local! {
    static BLOCK: RefCell<Option<Rc<WindowBlock>>> = const { RefCell::new(None) };
    static SLOTS: RefCell<Option<Rc<Slots>>> = const { RefCell::new(None) };
}

/// args: stream [1, 4, dim], mix [1, 4], kept rows [window, head_dim], cos [1, 32], sin [1, 32]
/// returns: stream, mix for the next block, kept rows after this token
fn step(args: &[Array]) -> Result<Vec<Array>, Exception> {
    let block = BLOCK.with(|b| b.borrow().clone()).expect("block set");
    let slots = SLOTS.with(|s| s.borrow().clone()).expect("slots set");
    let (h_out, fp, kv_all) = block.core(&args[0], &args[1], Some(&args[2]), &args[3], &args[4], &slots, false)?;
    Ok(vec![h_out, fp, kv_all.index((1.., ..))])
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-step-bench <model_dir> [--layer N] [--steps N]");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let layer: usize = opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(0);
    let steps: usize = opt("--steps").map(|v| v.parse().unwrap()).unwrap_or(200);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let block = Rc::new(ckpt.window_block(layer)?);
    let window = block.attn.window;
    mlx_rs::random::seed(5)?;
    // fill the window with a prompt of `window` tokens, then generate from there
    let h0 = mlx_rs::random::normal::<f32>(&[window, 4, 5120], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
    let pre0 = mlx_rs::random::uniform::<f32, f32>(0.1, 0.9, &[window, 4], None)?;
    let mut state = WindowState::default();
    block.forward(&h0, &pre0, 0, &mut state, true)?.0.eval()?;
    let kv0 = state.kv.clone().expect("window rows");
    kv0.eval()?;
    let h = mlx_rs::random::normal::<f32>(&[1, 4, 5120], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
    let pre = mlx_rs::random::uniform::<f32, f32>(0.1, 0.9, &[1, 4], None)?;
    mlx_rs::transforms::eval([&h, &pre])?;
    let slots = Rc::new(Slots::new(1, window, window, window));
    BLOCK.with(|b| *b.borrow_mut() = Some(block.clone()));
    SLOTS.with(|s| *s.borrow_mut() = Some(slots.clone()));

    let run = |compiled: bool| -> Result<(f64, Array), Exception> {
        let mut f = compile(step, None);
        let mut kv = kv0.clone();
        let mut times = Vec::with_capacity(steps);
        let mut last = h.clone();
        for i in 0..steps + 10 {
            let (cos, sin) = block.attn.rope.table(window + i as i32..window + i as i32 + 1);
            let t = Instant::now();
            let inputs = [h.clone(), pre.clone(), kv.clone(), cos, sin];
            let out = if compiled { f(&inputs)? } else { step(&inputs)? };
            mlx_rs::transforms::eval([&out[0], &out[1], &out[2]])?;
            if i >= 10 {
                times.push(t.elapsed().as_secs_f64());
            }
            kv = out[2].clone();
            last = out[0].clone();
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((times[times.len() / 2], last))
    };
    let (plain_ms, plain_out) = run(false)?;
    let (compiled_ms, compiled_out) = run(true)?;
    let differing = plain_out.as_dtype(Dtype::Float32)?.subtract(compiled_out.as_dtype(Dtype::Float32)?)?.abs()?
        .gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
    println!("block {layer}, one token per step with a full window, median of {steps} steps:");
    println!("  built op by op each step : {:.3} ms", plain_ms * 1e3);
    println!("  traced once and replayed : {:.3} ms", compiled_ms * 1e3);
    println!("  values differing in the last step's stream between the two: {differing} of {}", plain_out.size());
    Ok(())
}
