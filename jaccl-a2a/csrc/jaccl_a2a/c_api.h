#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jaccl_a2a_group jaccl_a2a_group_t;

/// Initialize a native full-mesh dual-wire TB5 RDMA group for concurrent All-to-All & Broadcast.
/// - `rank`: this node's rank (0..size-1). If < 0, reads JACCL_RANK / MLX_RANK.
/// - `ibv_devices_json_path`: path to ibv_devices JSON. If NULL, reads JACCL_IBV_DEVICES / MLX_IBV_DEVICES.
/// - `coordinator`: "<ip>:<port>". If NULL, reads JACCL_COORDINATOR / MLX_JACCL_COORDINATOR and adds `port_offset`.
/// - `port_offset`: added to coordinator port when `coordinator` is NULL (e.g., +1 to avoid colliding with MLX JACCL).
/// Returns NULL on error (and writes error message to stderr).
jaccl_a2a_group_t* jaccl_a2a_init(
    int rank,
    const char* ibv_devices_json_path,
    const char* coordinator,
    int port_offset);

void jaccl_a2a_destroy(jaccl_a2a_group_t* g);

int jaccl_a2a_rank(const jaccl_a2a_group_t* g);
int jaccl_a2a_size(const jaccl_a2a_group_t* g);

/// Concurrent dual-wire full-mesh All-to-All.
/// `input` and `output` each hold `size * chunk_bytes` contiguous bytes (must not alias).
/// Returns 0 on success, non-zero on error.
int jaccl_a2a_all_to_all(
    jaccl_a2a_group_t* g,
    const void* input,
    void* output,
    size_t chunk_bytes);

/// Concurrent dual-wire full-mesh Broadcast from `root` to all ranks.
/// `data` holds `n_bytes` bytes (read on root, written on peers).
int jaccl_a2a_broadcast(
    jaccl_a2a_group_t* g,
    void* data,
    size_t n_bytes,
    int root);

/// Concurrent dual-wire full-mesh All-Gather (`input`: `chunk_bytes`, `output`: `size * chunk_bytes`).
int jaccl_a2a_all_gather(
    jaccl_a2a_group_t* g,
    const void* input,
    void* output,
    size_t chunk_bytes);

/// Point-to-point dual-wire send/recv (useful for A/B benchmarking sequential XOR vs concurrent A2A).
int jaccl_a2a_send(jaccl_a2a_group_t* g, const void* input, size_t n_bytes, int dst);
int jaccl_a2a_recv(jaccl_a2a_group_t* g, void* output, size_t n_bytes, int src);

int jaccl_a2a_barrier(jaccl_a2a_group_t* g);

#ifdef __cplusplus
}
#endif
