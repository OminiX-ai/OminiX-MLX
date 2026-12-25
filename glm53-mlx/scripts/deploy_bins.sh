#!/bin/bash
# Build release binaries and sync /Users/Shared/glm53-bin/ across all 4 Macs (ms001-ms004).
set -euo pipefail

export PATH="/Users/Shared/rust/cargo/bin:$HOME/.cargo/bin:/Users/ms001/.local/bin:$PATH"
export CARGO_HOME=/Users/Shared/rust/cargo
export RUSTUP_HOME=/Users/Shared/rust/rustup
export MLX_PREBUILT_PATH=/Users/Shared/src/mlx-prebuilt-0.32.5
export DYLD_LIBRARY_PATH=/Users/Shared/src/mlx-prebuilt-0.32.5

SRC=/Users/Shared/src/ominix-glm53-mlx
DST=/Users/Shared/glm53-bin
mkdir -p "$DST"

cd "$SRC"
cargo build --release

cp "$SRC/target/release/glm53-bench" "$DST/"
cp "$SRC/target/release/glm53-serve" "$DST/"
cp "$SRC/target/release/glm53-kbench" "$DST/"
cp "$MLX_PREBUILT_PATH/libmlx.dylib" "$DST/"
cp "$MLX_PREBUILT_PATH/libjaccl.dylib" "$DST/"
cp "$MLX_PREBUILT_PATH/mlx.metallib" "$DST/"
cp /Users/Shared/dsv41-bench/ibv_devices.json "$DST/ibv_devices_single.json"
cp /Users/Shared/dsv41-bench/ibv_devices_double.json "$DST/ibv_devices_double.json"

for h in ms002 ms003 ms004; do
  ssh -o ConnectTimeout=5 "$h" "mkdir -p '$DST'"
  rsync -a "$DST/" "$h:$DST/" &
done
wait
echo "Deployed glm53-bin cleanly to ms001-ms004."
