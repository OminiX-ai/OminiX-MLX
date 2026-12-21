use anyhow::{bail, Context, Result};
use clap::Parser;
use mlx_rs::{ops, Array, Device};
use pp_ocrv6_mlx::PpOcrV6Pipeline;
use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};

/// Native Apple Silicon MLX CLI for PP-OCRv6 (Medium/Small) text detection & 48-language recognition.
#[derive(Parser)]
struct Args {
    /// Directory containing `det/` and `rec/` subdirectories (overridden by `--det-dir` / `--rec-dir`).
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Explicit directory for `PP-OCRv6_medium_det_safetensors`.
    #[arg(long)]
    det_dir: Option<PathBuf>,

    /// Explicit directory for `PP-OCRv6_medium_rec_safetensors`.
    #[arg(long)]
    rec_dir: Option<PathBuf>,

    /// One or more PNG, JPEG, or WebP images to OCR.
    #[arg(long, num_args = 0..)]
    image: Vec<PathBuf>,

    /// Batch size for CTC text-line recognition.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,

    /// Optional DB binarization threshold override (default: 0.2).
    #[arg(long)]
    thresh: Option<f32>,

    /// Optional DB box score threshold override (default: 0.45).
    #[arg(long)]
    box_thresh: Option<f32>,

    /// Optional DB unclip expansion ratio override (default: 1.4).
    #[arg(long)]
    unclip_ratio: Option<f32>,

    /// Output compact JSONL (default prints human-readable lines + summary unless `--json` is set).
    #[arg(long)]
    json: bool,

    /// Optional safetensors file with `det_in`, `det_out`, `rec_in`, `rec_out` from official ONNX to verify parity.
    #[arg(long)]
    verify_onnx: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    Device::set_default(&Device::gpu());

    let (det_dir, rec_dir) = match (&args.det_dir, &args.rec_dir, &args.model_dir) {
        (Some(d), Some(r), _) => (d.clone(), r.clone()),
        (_, _, Some(root)) => (
            args.det_dir.clone().unwrap_or_else(|| root.join("det")),
            args.rec_dir.clone().unwrap_or_else(|| root.join("rec")),
        ),
        _ => bail!("specify --model-dir <root> or both --det-dir <dir> and --rec-dir <dir>"),
    };

    let t0 = Instant::now();
    let pipe = PpOcrV6Pipeline::load(&det_dir, &rec_dir)?;
    eprintln!(
        "[pp-ocrv6-mlx] Loaded det + rec in {:.3}s",
        t0.elapsed().as_secs_f64()
    );

    if let Some(ref ref_path) = args.verify_onnx {
        let refs = Array::load_safetensors(ref_path)
            .with_context(|| format!("loading {}", ref_path.display()))?;

        let det_in = refs.get("det_in").context("missing det_in")?;
        let det_ref = refs.get("det_out").context("missing det_out")?;
        let t = Instant::now();
        let det_got = pipe.detector.forward_nchw(det_in)?;
        let det_ms = t.elapsed().as_secs_f64() * 1000.0;
        let det_diff = ops::abs(&det_got.subtract(det_ref)?)?;
        let det_max = ops::max(&det_diff, false)?.try_item::<f32>()?;
        let det_mean = det_diff.mean(false)?.try_item::<f32>()?;
        println!(
            "[PARITY det] shape={:?} max_abs={:.7} mean_abs={:.7} ({:.2}ms)",
            det_got.shape(),
            det_max,
            det_mean,
            det_ms
        );

        let rec_in = refs.get("rec_in").context("missing rec_in")?;
        let rec_ref = refs.get("rec_out").context("missing rec_out")?;
        let t = Instant::now();
        let rec_got = pipe.recognizer.forward_nchw(rec_in)?;
        let rec_ms = t.elapsed().as_secs_f64() * 1000.0;
        let rec_diff = ops::abs(&rec_got.subtract(rec_ref)?)?;
        let rec_max = ops::max(&rec_diff, false)?.try_item::<f32>()?;
        let rec_mean = rec_diff.mean(false)?.try_item::<f32>()?;
        println!(
            "[PARITY rec] shape={:?} max_abs={:.7} mean_abs={:.7} ({:.2}ms)",
            rec_got.shape(),
            rec_max,
            rec_mean,
            rec_ms
        );
    }

    let mut det_opts = pipe.detector.default_options();
    if let Some(v) = args.thresh {
        det_opts.thresh = v;
    }
    if let Some(v) = args.box_thresh {
        det_opts.box_thresh = v;
    }
    if let Some(v) = args.unclip_ratio {
        det_opts.unclip_ratio = v;
    }

    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for path in &args.image {
        let img = image::open(path).with_context(|| format!("opening {}", path.display()))?;
        let res = pipe
            .ocr(&img, Some(&det_opts), args.batch_size)
            .with_context(|| format!("running OCR on {}", path.display()))?;
        if args.json {
            let record = serde_json::json!({
                "image": path,
                "ocr": res,
            });
            serde_json::to_writer(&mut stdout, &record)?;
            writeln!(stdout)?;
        } else {
            writeln!(
                stdout,
                "=== {} ({}x{}) | {} lines | det={:.1}ms rec={:.1}ms total={:.1}ms ===",
                path.display(),
                res.width,
                res.height,
                res.lines.len(),
                res.det_ms,
                res.rec_ms,
                res.total_ms
            )?;
            for (i, line) in res.lines.iter().enumerate() {
                writeln!(
                    stdout,
                    "  [{:02}] (det={:.2} rec={:.3}) {}",
                    i + 1,
                    line.det_score,
                    line.rec_score,
                    line.text
                )?;
            }
        }
        stdout.flush()?;
    }

    Ok(())
}
