// Copyright © 2025 Apple Inc.

#pragma once

#include <cstddef>
#include <memory>

namespace jaccl_a2a {

/**
 * Abstract base class for a JACCL communication group.
 */
class Group {
 public:
  virtual ~Group() {}

  virtual int rank() = 0;
  virtual int size() = 0;

  virtual void
  all_sum(const void* input, void* output, size_t n_bytes, int dtype) = 0;

  virtual void
  all_max(const void* input, void* output, size_t n_bytes, int dtype) = 0;

  virtual void
  all_min(const void* input, void* output, size_t n_bytes, int dtype) = 0;

  virtual void all_gather(const void* input, void* output, size_t n_bytes) = 0;

  /**
   * Reduce scatter with a sum reduction.
   *
   * The input holds size() contiguous chunks of n_bytes each (total
   * size() * n_bytes bytes). After the call, output (n_bytes bytes) on rank r
   * contains the elementwise sum over all ranks of the r-th input chunk.
   */
  virtual void
  sum_scatter(const void* input, void* output, size_t n_bytes, int dtype) = 0;

  /**
   * Concurrent full-mesh All-to-All.
   *
   * Both input and output hold size() contiguous chunks of chunk_bytes each.
   * Rank r sends input chunk p to peer p and receives peer p's chunk r into
   * output chunk p, driving all peers and all dual-TB5 wires concurrently.
   */
  virtual void
  all_to_all(const void* input, void* output, size_t chunk_bytes) = 0;

  /**
   * Concurrent multicast broadcast from root to all other ranks over all wires.
   */
  virtual void broadcast(void* data, size_t n_bytes, int root) = 0;

  virtual void send(const void* input, size_t n_bytes, int dst) = 0;
  virtual void recv(void* output, size_t n_bytes, int src) = 0;
  virtual void barrier() = 0;
};

/**
 * Type IDs for dispatch in the standalone JACCL library.
 *
 * Users pass one of these to all_sum/all_max/all_min so JACCL knows how to
 * interpret the data for typed reduction operations.
 */
enum Dtype {
  Bool = 0,
  Int8,
  Int16,
  Int32,
  Int64,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
  Float16,
  BFloat16,
  Float32,
  Float64,
  Complex64,
};

} // namespace jaccl_a2a
