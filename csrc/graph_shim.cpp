// Adapted from mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/sdk/weights/streamed/csrc/mlx_graph_shim.cpp:
// the graph tally only (one tally), built against MLX 0.32.5's headers (re-verify on every MLX bump).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "mlx/array.h"
#include "mlx/config.h"
#include "mlx/c/private/array.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/transforms.h"

namespace mx = mlx::core;

namespace {
struct Tally {
  std::map<std::string, long> hist;
  long total = 0, cpu = 0, calls = 0;
};
Tally g_tally[2];  // 0: trunk steps, 1: drafts
}  // namespace

extern "C" {

// A result the caller is about to read: handed to its stream if it is still lazy, then polled (the shared event's
// signaled value, no system call) for up to max_us before the caller's own eval, which sleeps in the kernel until the
// event fires and takes a scheduler wake-up to come back. The GPU sits idle for that wake-up when the next step waits
// on what the caller reads.
void dsv41_spin_available(mlx_array a, int max_us) {
  try {
    if (!a.ctx) return;
    mx::array& arr = mlx_array_get_(a);
    if (arr.status() == mx::array::Status::unscheduled) {
      if (!arr.has_primitive()) return;
      mx::async_eval({arr});
    }
    auto t0 = std::chrono::steady_clock::now();
    int n = 0;
    while (!arr.is_available()) {
      if ((++n & 255) == 0 &&
          std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() > max_us) {
        return;
      }
    }
  } catch (...) {
  }
}

// MLX's tape order: how many arrays wide its breadth-first walk of a graph goes before it falls back to depth-first
// (MLX_BFS_MAX_WIDTH, 20). Wider keeps independent chains (one per request of a batched step) level with one another,
// so their launches need no barrier between them. `width` below 1 restores MLX's own value (the environment's or 20).
void dsv41_bfs_width(int width) {
  static int base = -1;
  if (base < 0) base = mx::config::get("MLX_BFS_MAX_WIDTH", 20);
  mx::config::update("MLX_BFS_MAX_WIDTH", width > 0 ? width : base);
}

int dsv41_graph_count_add_to(int which, const mlx_array* roots, size_t n) {
  try {
    Tally& g = g_tally[which & 1];
    auto& g_hist = g.hist;
    auto& g_total = g.total;
    auto& g_cpu = g.cpu;
    auto& g_calls = g.calls;
    std::unordered_set<std::uintptr_t> seen, prims;
    std::vector<mx::array> stack;
    for (size_t i = 0; i < n; ++i) {
      if (roots[i].ctx) stack.push_back(mlx_array_get_(roots[i]));
    }
    while (!stack.empty()) {
      mx::array a = std::move(stack.back());
      stack.pop_back();
      if (!seen.insert(a.id()).second) continue;
      if (a.status() != mx::array::Status::unscheduled || !a.has_primitive()) continue;
      if (prims.insert(a.primitive_id()).second) {
        auto& p = a.primitive();
        std::string name = p.name();
        if (name == "CustomKernel") {
          name = "K:" + std::get<0>(static_cast<const mx::fast::CustomKernel&>(p).state());
        }
        if (p.stream().device == mx::Device::cpu) {
          name = "cpu:" + name;
          g_cpu++;
        }
        g_hist[name]++;
        g_total++;
      }
      for (auto& in : a.inputs()) stack.push_back(in);
    }
    g_calls++;
    return 0;
  } catch (...) {
    return -1;
  }
}

// "<total> primitives (<cpu> on the CPU stream) in <calls> evals: name:count name:count ..." (most frequent first).
int dsv41_graph_count_add(const mlx_array* roots, size_t n) {
  return dsv41_graph_count_add_to(0, roots, n);
}

int dsv41_graph_count_report_of(int which, char* out, size_t cap);

int dsv41_graph_count_report(char* out, size_t cap) {
  return dsv41_graph_count_report_of(0, out, cap);
}

int dsv41_graph_count_report_of(int which, char* out, size_t cap) {
  Tally& g = g_tally[which & 1];
  auto& g_hist = g.hist;
  auto& g_total = g.total;
  auto& g_cpu = g.cpu;
  auto& g_calls = g.calls;
  if (cap == 0) return -1;
  std::vector<std::pair<long, std::string>> v;
  for (auto& [k, c] : g_hist) v.emplace_back(c, k);
  std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
  std::string s = std::to_string(g_total) + " primitives (" + std::to_string(g_cpu) + " on the CPU stream) in " +
      std::to_string(g_calls) + " evals:";
  for (auto& [c, k] : v) s += " " + k + ":" + std::to_string(c);
  std::snprintf(out, cap, "%s", s.c_str());
  g_hist.clear();
  g_total = g_cpu = g_calls = 0;
  return 0;
}

}  // extern "C"
