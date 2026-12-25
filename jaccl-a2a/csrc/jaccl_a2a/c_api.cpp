#include "jaccl_a2a/c_api.h"
#include "jaccl_a2a/mesh.h"
#include "jaccl_a2a/tcp.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Minimal zero-dependency parser for JACCL ibv_devices JSON:
//   [ [ null, "rdma_en2", ["rdma_en3", "rdma_en4"] ], ... ]
struct MiniJsonParser {
  const std::string& s;
  size_t pos = 0;

  void skip_ws() {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
      pos++;
    }
  }

  void expect(char c) {
    skip_ws();
    if (pos >= s.size() || s[pos] != c) {
      std::ostringstream msg;
      msg << "[jaccl_a2a] JSON parse error at byte " << pos << ": expected '" << c << "'";
      throw std::runtime_error(msg.str());
    }
    pos++;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
      if (s[pos] == '\\' && pos + 1 < s.size()) {
        pos++;
      }
      out.push_back(s[pos++]);
    }
    expect('"');
    return out;
  }

  void parse_null() {
    skip_ws();
    if (s.compare(pos, 4, "null") != 0) {
      throw std::runtime_error("[jaccl_a2a] JSON parse error: expected null");
    }
    pos += 4;
  }

  std::vector<std::string> parse_cell() {
    skip_ws();
    std::vector<std::string> devs;
    if (pos >= s.size()) {
      throw std::runtime_error("[jaccl_a2a] JSON unexpected EOF");
    }
    if (s[pos] == 'n') {
      parse_null();
    } else if (s[pos] == '"') {
      devs.push_back(parse_string());
    } else if (s[pos] == '[') {
      pos++;
      skip_ws();
      if (pos < s.size() && s[pos] != ']') {
        while (true) {
          devs.push_back(parse_string());
          skip_ws();
          if (pos < s.size() && s[pos] == ',') {
            pos++;
          } else {
            break;
          }
        }
      }
      expect(']');
    } else {
      throw std::runtime_error("[jaccl_a2a] JSON unexpected token in device cell");
    }
    return devs;
  }

  std::vector<std::vector<std::vector<std::string>>> parse_matrix() {
    std::vector<std::vector<std::vector<std::string>>> mat;
    expect('[');
    skip_ws();
    if (pos < s.size() && s[pos] != ']') {
      while (true) {
        std::vector<std::vector<std::string>> row;
        expect('[');
        skip_ws();
        if (pos < s.size() && s[pos] != ']') {
          while (true) {
            row.push_back(parse_cell());
            skip_ws();
            if (pos < s.size() && s[pos] == ',') {
              pos++;
            } else {
              break;
            }
          }
        }
        expect(']');
        mat.push_back(std::move(row));
        skip_ws();
        if (pos < s.size() && s[pos] == ',') {
          pos++;
        } else {
          break;
        }
      }
    }
    expect(']');
    return mat;
  }
};

std::vector<std::vector<std::vector<std::string>>> parse_devices_json(
    const char* path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    std::ostringstream msg;
    msg << "[jaccl_a2a] Failed to open device file: " << path;
    throw std::runtime_error(msg.str());
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  std::string content = ss.str();
  MiniJsonParser p{content, 0};
  return p.parse_matrix();
}

const char* getenv_pair(const char* a, const char* b) {
  const char* v = std::getenv(a);
  if (v && *v) return v;
  v = std::getenv(b);
  if (v && *v) return v;
  return nullptr;
}

std::string offset_coordinator_port(const std::string& coord, int port_offset) {
  if (port_offset == 0) return coord;
  auto colon = coord.rfind(':');
  if (colon == std::string::npos) return coord;
  int port = std::atoi(coord.c_str() + colon + 1);
  return coord.substr(0, colon + 1) + std::to_string(port + port_offset);
}

} // namespace

struct jaccl_a2a_group {
  std::unique_ptr<jaccl_a2a::MeshGroup> mesh;
};

#define EXPORT __attribute__((visibility("default")))

extern "C" {

EXPORT jaccl_a2a_group_t* jaccl_a2a_init(
    int rank,
    const char* ibv_devices_json_path,
    const char* coordinator,
    int port_offset) {
  try {
    if (!jaccl_a2a::ibv().is_available()) {
      std::fprintf(stderr, "[jaccl_a2a] librdma/ibv is not available\n");
      return nullptr;
    }

    int r = rank;
    if (r < 0) {
      const char* rs = getenv_pair("JACCL_RANK", "MLX_RANK");
      if (!rs) {
        std::fprintf(stderr, "[jaccl_a2a] missing JACCL_RANK / MLX_RANK\n");
        return nullptr;
      }
      r = std::atoi(rs);
    }

    const char* dev_path = ibv_devices_json_path;
    if (!dev_path || !*dev_path) {
      dev_path = getenv_pair("JACCL_IBV_DEVICES", "MLX_IBV_DEVICES");
    }
    if (!dev_path || !*dev_path) {
      std::fprintf(stderr, "[jaccl_a2a] missing JACCL_IBV_DEVICES / MLX_IBV_DEVICES\n");
      return nullptr;
    }

    std::string coord_str;
    if (coordinator && *coordinator) {
      coord_str = offset_coordinator_port(coordinator, port_offset);
    } else {
      const char* cs = getenv_pair("JACCL_A2A_COORDINATOR", "JACCL_COORDINATOR");
      if (!cs) cs = std::getenv("MLX_JACCL_COORDINATOR");
      if (!cs) {
        std::fprintf(stderr, "[jaccl_a2a] missing coordinator env\n");
        return nullptr;
      }
      coord_str = offset_coordinator_port(cs, port_offset);
    }

    auto matrix = parse_devices_json(dev_path);
    int world = static_cast<int>(matrix.size());
    if (world < 2 || r < 0 || r >= world) {
      std::fprintf(stderr, "[jaccl_a2a] invalid rank=%d world=%d\n", r, world);
      return nullptr;
    }

    size_t n_wires = matrix[0][1].size();
    for (int src = 0; src < world; src++) {
      for (int dst = 0; dst < world; dst++) {
        if (src != dst) {
          n_wires = std::min(n_wires, matrix[src][dst].size());
        }
      }
    }
    if (n_wires == 0) {
      std::fprintf(stderr, "[jaccl_a2a] device matrix is not a full mesh\n");
      return nullptr;
    }

    std::vector<std::vector<std::string>> devices(
        n_wires, std::vector<std::string>(world));
    for (size_t w = 0; w < n_wires; w++) {
      for (int dst = 0; dst < world; dst++) {
        if (dst != r) {
          devices[w][dst] = matrix[r][dst][w];
        }
      }
    }

    auto tcp = std::make_shared<jaccl_a2a::TCPAllGather>(r, world, coord_str.c_str());
    jaccl_a2a::SideChannel sc(
        r,
        world,
        [tcp = std::move(tcp)](const char* src, char* dst, size_t n_bytes) {
          (*tcp)(src, dst, n_bytes);
        });

    auto* g = new jaccl_a2a_group();
    g->mesh = std::make_unique<jaccl_a2a::MeshGroup>(r, devices, std::move(sc));
    return g;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] init error: %s\n", e.what());
    return nullptr;
  }
}

EXPORT void jaccl_a2a_destroy(jaccl_a2a_group_t* g) {
  delete g;
}

EXPORT int jaccl_a2a_rank(const jaccl_a2a_group_t* g) {
  return g && g->mesh ? g->mesh->rank() : -1;
}

EXPORT int jaccl_a2a_size(const jaccl_a2a_group_t* g) {
  return g && g->mesh ? g->mesh->size() : 0;
}

EXPORT int jaccl_a2a_all_to_all(
    jaccl_a2a_group_t* g,
    const void* input,
    void* output,
    size_t chunk_bytes) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->all_to_all(input, output, chunk_bytes);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] all_to_all error: %s\n", e.what());
    return -2;
  }
}

EXPORT int jaccl_a2a_broadcast(
    jaccl_a2a_group_t* g,
    void* data,
    size_t n_bytes,
    int root) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->broadcast(data, n_bytes, root);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] broadcast error: %s\n", e.what());
    return -2;
  }
}

EXPORT int jaccl_a2a_all_gather(
    jaccl_a2a_group_t* g,
    const void* input,
    void* output,
    size_t chunk_bytes) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->all_gather(input, output, chunk_bytes);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] all_gather error: %s\n", e.what());
    return -2;
  }
}

EXPORT int jaccl_a2a_send(
    jaccl_a2a_group_t* g,
    const void* input,
    size_t n_bytes,
    int dst) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->send(input, n_bytes, dst);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] send error: %s\n", e.what());
    return -2;
  }
}

EXPORT int jaccl_a2a_recv(
    jaccl_a2a_group_t* g,
    void* output,
    size_t n_bytes,
    int src) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->recv(output, n_bytes, src);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] recv error: %s\n", e.what());
    return -2;
  }
}

EXPORT int jaccl_a2a_barrier(jaccl_a2a_group_t* g) {
  if (!g || !g->mesh) return -1;
  try {
    g->mesh->barrier();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[jaccl_a2a] barrier error: %s\n", e.what());
    return -2;
  }
}

} // extern "C"
