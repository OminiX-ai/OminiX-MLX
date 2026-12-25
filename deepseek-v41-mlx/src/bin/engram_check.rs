//! The n-gram lookup (`engram.rs`) against `engram_reference.py`'s file for trunk layer 1: the hashed row ids and the
//! decoded rows must be exact (integer and exact float arithmetic); the projection, gates and output are compared with
//! the reference's CPU result.
//!
//!   dsv41-engram-check <model_dir> <engram_l1.safetensors> <engram_consts.safetensors>

use deepseek_v41_mlx::{engram::{Hasher, ROWS}, weights::Checkpoint};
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
    let usage = "usage: dsv41-engram-check <model_dir> <engram_l1.safetensors> <engram_consts.safetensors>";
    let (model_dir, file, consts) = (args.get(1).expect(usage), args.get(2).expect(usage), args.get(3).expect(usage));
    let io = Array::load_safetensors(file).map_err(|e| Exception::custom(format!("{e:?}")))?;
    let get = |name: &str| io.get(name).unwrap_or_else(|| panic!("tensor {name}")).clone();
    let hasher = Hasher::load(consts)?;
    let layer: usize = args.get(4).map(|v| v.parse().expect("layer")).unwrap_or(1);
    let table = hasher.layer_ids.iter().position(|&l| l as usize == layer).expect("the layer has a table");
    let ids: Vec<i32> = get("ids").as_dtype(Dtype::Int32)?.as_slice::<i32>().to_vec();
    let mut history = [-1i64; 3];
    let row_ids = hasher.rows(table, &ids, &mut history);
    let want_ids: Vec<i64> = get("row_ids").as_dtype(Dtype::Int64)?.as_slice::<i64>().to_vec();
    let same = row_ids.iter().zip(&want_ids).filter(|(a, b)| a == b).count();
    println!("hashed row ids: {same} of {} equal to the reference's ({ROWS} a token)", want_ids.len());
    // A decode loop hashes a token at a time: the same ids in two calls, the history carried between them.
    let mut carried = [-1i64; 3];
    let split = ids.len() / 2;
    let mut in_two = hasher.rows(table, &ids[..split], &mut carried);
    in_two.extend(hasher.rows(table, &ids[split..], &mut carried));
    println!("the same ids hashed in two calls with the history carried: {}", if in_two == row_ids && carried == history { "the same row ids" } else { "DIFFERENT row ids" });

    let mut ckpt = Checkpoint::open(model_dir)?;
    let engram = ckpt.engram(layer)?;
    let (out, trace) = engram.forward(&get("h").as_dtype(Dtype::Bfloat16)?, &want_ids)?;
    report("decoded table rows", &trace.rows, &get("rows"))?;
    report("projection into keys and value", &trace.kv, &get("kv"))?;
    report("gates", &trace.gate, &get("gate"))?;
    report("stream after the lookup", &out, &get("out"))?;
    if let Some(own) = io.get("out_module") {
        report("stream after the lookup against oMLX's own Engram module", &out, own)?;
    }
    Ok(())
}
