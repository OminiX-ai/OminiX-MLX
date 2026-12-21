//! Native Apple Silicon MLX inference for PP-OCRv6 (Medium & Small):
//!   - Text Detection: `PPLCNetV4` + `RepLKFPN` (`LKPAN` + `IntraclassBlock`) + `DBHead` + pure-Rust `DBPostProcess`
//!   - Text Recognition: `PPLCNetV4` + `EncoderWithLightSVTR` + `CTCHead` (18,710-char 48-language vocabulary)

mod backbone;
pub mod det;
pub mod rec;
mod weights;

use anyhow::Result;
use image::{DynamicImage, GenericImageView};
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};

pub use det::{DetOptions, DetectedBox, PpOcrV6Detector};
pub use rec::{crop_quad, PpOcrV6Recognizer, RecResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrLine {
    pub quad: [[f32; 2]; 4],
    pub text: String,
    pub det_score: f32,
    pub rec_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub width: u32,
    pub height: u32,
    pub det_ms: f64,
    pub rec_ms: f64,
    pub total_ms: f64,
    pub lines: Vec<OcrLine>,
}

impl OcrResult {
    /// Join all recognized text lines with newlines in reading order.
    pub fn full_text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub struct PpOcrV6Pipeline {
    pub detector: PpOcrV6Detector,
    pub recognizer: PpOcrV6Recognizer,
}

impl PpOcrV6Pipeline {
    /// Load detector and recognizer from their respective safetensors checkpoint directories.
    pub fn load(det_dir: impl AsRef<Path>, rec_dir: impl AsRef<Path>) -> Result<Self> {
        let detector = PpOcrV6Detector::load(det_dir)?;
        let recognizer = PpOcrV6Recognizer::load(rec_dir)?;
        Ok(Self {
            detector,
            recognizer,
        })
    }

    /// Load from a parent directory containing `det/` and `rec/` subdirectories.
    pub fn load_from_root(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root = root_dir.as_ref();
        Self::load(root.join("det"), root.join("rec"))
    }

    /// Run full detect -> perspective-crop -> batched-CTC-recognize pipeline on an image.
    pub fn ocr(
        &self,
        image: &DynamicImage,
        det_opts: Option<&DetOptions>,
        rec_batch_size: usize,
    ) -> Result<OcrResult> {
        let t_all = Instant::now();
        let (width, height) = image.dimensions();

        let t_det = Instant::now();
        let boxes = self.detector.detect(image, det_opts)?;
        let det_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_rec = Instant::now();
        let crops: Vec<DynamicImage> = boxes.iter().map(|b| crop_quad(image, &b.quad)).collect();
        let mut recs = self.recognizer.recognize_batch(&crops, rec_batch_size)?;

        // For tall/vertical strips with low confidence (<0.80), retry 180° flip (covers both CW and CCW vertical text)
        let retry_idxs: Vec<usize> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                (rec::is_vertical_quad(&b.quad) && recs[i].score < 0.80).then_some(i)
            })
            .collect();
        if !retry_idxs.is_empty() {
            let flipped: Vec<DynamicImage> = retry_idxs
                .iter()
                .map(|&i| crops[i].rotate180())
                .collect();
            let alt = self.recognizer.recognize_batch(&flipped, rec_batch_size)?;
            for (idx, cand) in retry_idxs.into_iter().zip(alt.into_iter()) {
                if cand.score > recs[idx].score {
                    recs[idx] = cand;
                }
            }
        }
        let rec_ms = t_rec.elapsed().as_secs_f64() * 1000.0;

        let lines = boxes
            .into_iter()
            .zip(recs.into_iter())
            .filter(|(_, r)| !r.text.is_empty())
            .map(|(b, r)| OcrLine {
                quad: b.quad,
                text: r.text,
                det_score: b.score,
                rec_score: r.score,
            })
            .collect();

        Ok(OcrResult {
            width,
            height,
            det_ms,
            rec_ms,
            total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
            lines,
        })
    }
}
