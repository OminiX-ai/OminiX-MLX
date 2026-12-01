# DeepSeek V4.1 Flash on MLX

This crate contains the Metal inference runtime, tensor-parallel JACCL
support, and the `dsv41-serve` OpenAI-compatible server. It takes a local
MLX checkpoint and a matching Engram constants file.

Build the server and the MLX C bridge with a Metal-capable toolchain. For
`MLX_PREBUILT_PATH` builds, use a matching MLX and MLX C bundle with the
`mlx_distributed_init_backend` and `mlx_distributed_group_free` bridge
symbols. The in-tree MLX C build includes this bridge. The validated
four-rank setup used MLX 0.32.5.

On the coordinator, run `dsv41-serve <model_dir> <engram_consts> --port 8013`.
For distributed runs, set `MLX_RANK`, `MLX_JACCL_COORDINATOR`,
`MLX_IBV_DEVICES`, and `DSV41_CTL` for the participating hosts. Set
`DSV41_FUSED=1` and `DSV41_DSPARK=1` for the tested serving path. Use
`--alone` to run without a distributed group.

`cargo test -p deepseek-v41-mlx --lib --bin dsv41-serve` runs the CPU-side
unit tests. Set `DSV41_TEST_MODEL_DIR` to enable the model-tokenizer checks.
