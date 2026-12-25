#!/bin/bash
# One-command build & GPU unit-test verification gate for the unified OminiX-MLX monorepo.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="/Users/Shared/rust/cargo/bin:$HOME/.cargo/bin:$PATH"
export CARGO_HOME="${CARGO_HOME:-/Users/Shared/rust/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/Users/Shared/rust/rustup}"
export MLX_PREBUILT_PATH="${MLX_PREBUILT_PATH:-/Users/Shared/src/mlx-prebuilt-0.32.5}"
export DYLD_LIBRARY_PATH="${DYLD_LIBRARY_PATH:-$MLX_PREBUILT_PATH}"

cd "$ROOT"

echo "=== 1/2 Running unit & Metal GPU parity tests (single-threaded for MLX safety) ==="
cargo test --release --offline \
  -p ominix-ops \
  -p mlx-rs-core \
  -p deepseek-v41-mlx \
  -p glm53-mlx \
  -p glm54-mlx \
  -p mistral5-mlx \
  -p qwen4-mlx \
  -p minimax-h3-mlx \
  -p qwen-image21-mlx \
  -p qwen3-tts-mlx \
  -p qwen3-asr-mlx \
  -p pp-ocrv6-mlx \
  --lib -- --test-threads=1

echo "=== 2/2 Building all flagship cluster & serving release binaries ==="
cargo build --release --offline \
  -p jaccl-a2a --bin jaccl-a2a-bench \
  -p deepseek-v41-mlx --bin dsv41-serve --bin dsv41-block-check \
  -p glm53-mlx --bin glm53-serve --bin glm53-bench \
  -p glm54-mlx --bin glm54-serve --bin glm54-bench --bin glm54-kbench --bin glm54-parity \
  -p mistral5-mlx --bin mistral5-serve --bin mistral5-bench \
  -p qwen4-mlx --bin qwen4-serve \
  -p minimax-h3-mlx --bin h3-daemon --bin h3-bench-dit \
  -p qwen-image21-mlx --bin qwen-image21 --bin qwen-image21-daemon \
  -p pp-ocrv6-mlx --bin pp-ocrv6-serve

echo "=== ALL OminiX-MLX MONOREPO GATES PASSED ==="
