# pp-ocrv6-mlx

Native Apple Silicon MLX inference for **PP-OCRv6** (`PP-OCRv6_medium` and `PP-OCRv6_small`) in pure Rust with zero OpenCV or Python runtime dependencies.

## Architecture

- **Detector (`PP-OCRv6_medium_det_safetensors`)**: `PPLCNetV4` MetaFormer backbone + `RepLKFPN` (`LKPAN` + 4× multi-scale asymmetric `IntraclassBlock`) + `DBHead` (`ConvTranspose2d` 4× upsampling) + pure-Rust `DBPostProcess` (connected components, convex hull, rotating-calipers `min_area_rect`, polygon mean scoring, vector-normal unclip).
- **Recognizer (`PP-OCRv6_medium_rec_safetensors`)**: `PPLCNetV4` backbone + `AvgPool2d(3, 2)` + `EncoderWithLightSVTR` (1×7 depthwise local conv + 2-layer 8-head SVTR Transformer with additive skip) + `CTCHead` (18,710-character 48-language vocabulary) + 3×3 perspective quad warping and aspect-bucketed dynamic batching.
- All `Conv2d + BatchNorm2d` and `ConvTranspose2d + BatchNorm2d` pairs are algebraically folded at load time.

## Download Official Safetensors Checkpoints

```bash
hf download PaddlePaddle/PP-OCRv6_medium_det_safetensors --local-dir ./PP-OCRv6-medium/det
hf download PaddlePaddle/PP-OCRv6_medium_rec_safetensors --local-dir ./PP-OCRv6-medium/rec
```

## Build & Run

```bash
cargo build --release -p pp-ocrv6-mlx
./target/release/pp-ocrv6-mlx \
  --model-dir ./PP-OCRv6-medium \
  --image page1.png page2.png
```

Pass `--json` for structured JSONL output (`quad`, `text`, `det_score`, `rec_score`, `det_ms`, `rec_ms`, `total_ms`).
