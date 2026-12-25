//! Layer 1 as the reference runs it: the n-gram lookup on the incoming stream, then the sliding-window block, against
//! two reference files made in that order (`engram_reference.py ... 16 1`, then `block_reference.py <out> 1 16 <that file>`).
//!
//!   dsv41-layer1-check <model_dir> <engram_l1_16.safetensors> <engram_consts.safetensors> <block_l1_chain.safetensors>

use deepseek_v41_mlx::{attn::WindowState, engram::Hasher, weights::Checkpoint};
use mlx_rs::{error::Exception, transforms::eval, Array, Dtype};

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
        "{label}: {} of {total} values differ ({} by more than one bf16 step), largest {:.3e}, mean {:.3e} (mean |reference| {:.3e})",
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
    let usage = "usage: dsv41-layer1-check <model_dir> <engram file> <engram consts> <block file>";
    let (model_dir, efile, consts, bfile) = (args.get(1).expect(usage), args.get(2).expect(usage), args.get(3).expect(usage), args.get(4).expect(usage));
    let load = |p: &String| Array::load_safetensors(p).map_err(|e| Exception::custom(format!("{e:?}")));
    let (eio, bio) = (load(efile)?, load(bfile)?);
    let hasher = Hasher::load(consts)?;
    let table = hasher.layer_ids.iter().position(|&l| l == 1).expect("layer 1 has a table");
    let ids: Vec<i32> = eio.get("ids").expect("ids").as_dtype(Dtype::Int32)?.as_slice::<i32>().to_vec();
    let row_ids = hasher.rows(table, &ids, &mut [-1i64; 3]);
    let mut ckpt = Checkpoint::open(model_dir)?;
    let (engram, block) = (ckpt.engram(1)?, ckpt.window_block(1)?);
    let h_in = eio.get("h").expect("h").as_dtype(Dtype::Bfloat16)?;
    let pre = bio.get("pre").expect("pre").as_dtype(Dtype::Float32)?;
    let want = bio.get("h_out").expect("h_out");

    let (after_lookup, _) = engram.forward(&h_in, &row_ids)?;
    report("stream after the lookup against the block reference's input", &after_lookup, bio.get("h").expect("h"))?;
    let (out, _) = block.forward(&after_lookup, &pre, 0, &mut WindowState::default(), true)?;
    report(&format!("layer 1, {} tokens in one call, stock ops", ids.len()), &out, want)?;

    // The first six tokens as a decode-width call on the fused path (launches for the mixes, rotations, weighted sum and experts).
    use mlx_rs::ops::indexing::IndexOp;
    let fused = block.fused()?;
    deepseek_v41_mlx::quant::set_fast(true);
    let (h6, _) = engram.forward(&h_in.index(..6), &row_ids[..6 * deepseek_v41_mlx::engram::ROWS])?;
    let (out6, _) = block.forward_fused(&fused, &h6, &pre.index(..6), 0, &mut WindowState::default())?;
    out6.eval()?;
    deepseek_v41_mlx::quant::set_fast(false);
    report("layer 1, first 6 tokens, fused path (attention on its op chain)", &out6, &want.index(..6))?;
    Ok(())
}
