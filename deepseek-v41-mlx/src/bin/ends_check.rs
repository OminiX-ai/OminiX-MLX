//! The trunk's two ends (`ends.rs`) against a reference file written by `ends_reference.py`: the stream and first mix
//! for a list of token ids, and the final norm's output and the logits for a stream and mix.
//!
//!   dsv41-ends-check <model_dir> <ends.safetensors>

use deepseek_v41_mlx::weights::Checkpoint;
use mlx_rs::{error::Exception, transforms::eval, Array, Dtype};

fn report(label: &str, got: &Array, want: &Array) -> Result<(), Exception> {
    let (g, w) = (got.as_dtype(Dtype::Float32)?, want.as_dtype(Dtype::Float32)?);
    let diff = g.subtract(&w)?.abs()?;
    let differ = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?;
    let (dmax, wmean) = (diff.max(None)?, w.abs()?.mean(None)?);
    eval([&differ, &dmax, &wmean])?;
    let total: i32 = want.shape().iter().product();
    println!("{label}: {} of {total} values differ, largest difference {:.3e} (mean |reference| {:.3e})", differ.item::<i32>(), dmax.item::<f32>(), wmean.item::<f32>());
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let (model_dir, file) = (args.get(1).expect("usage: dsv41-ends-check <model_dir> <ends.safetensors>"), args.get(2).expect("reference file"));
    let io = Array::load_safetensors(file).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let get = |name: &str| io.get(name).unwrap_or_else(|| panic!("tensor {name}")).clone();
    let mut ckpt = Checkpoint::open(model_dir)?;
    let ends = ckpt.ends()?;

    let ids: Vec<i32> = get("ids").as_dtype(Dtype::Int32)?.as_slice::<i32>().to_vec();
    let (h0, pre0) = ends.begin(&ids)?;
    report("stream from the embedding", &h0, &get("h0"))?;
    report("first mix", &pre0, &get("pre0"))?;

    let (h, pre) = (get("h").as_dtype(Dtype::Bfloat16)?, get("pre").as_dtype(Dtype::Float32)?);
    report("final norm's output", &ends.hidden(&h, &pre)?, &get("x"))?;
    let logits = ends.logits(&h, &pre)?;
    report("logits (float32 matmul with the head)", &logits, &get("logits"))?;
    // The reference's decode-width projection runs its own kernel (other float32 sum order): how far the plain product is from it.
    if let Some(decode) = io.get("logits_decode") {
        report("logits against the reference's decode-path kernel", &logits, decode)?;
        let (a, b) = (mlx_rs::ops::indexing::argmax_axis(&logits, -1, false)?, mlx_rs::ops::indexing::argmax_axis(decode, -1, false)?);
        println!("argmax tokens equal to the decode-path kernel's: {} of {}", a.eq(&b)?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>(), ids.len());
    }
    let (a, b) = (mlx_rs::ops::indexing::argmax_axis(&logits, -1, false)?, mlx_rs::ops::indexing::argmax_axis(&get("logits"), -1, false)?);
    let same = a.eq(&b)?.as_dtype(Dtype::Int32)?.sum(None)?;
    println!("argmax tokens equal to the reference's: {} of {}", same.item::<i32>(), ids.len());
    Ok(())
}
