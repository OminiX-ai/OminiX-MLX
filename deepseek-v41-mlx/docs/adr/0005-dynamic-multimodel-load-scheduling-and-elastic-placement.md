# ADR 0005: Dynamic Multi-Model Load Scheduling, Elastic Placement, and Multimodal Co-Residency on Unified-Memory Clusters

> **Related Docs:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ADR 0001: RDMA Networking](0001-rdma-dynamic-networking.md) | [ADR 0003: OASP/1.0](0003-open-agentic-session-protocol.md) | [ADR 0004: Heterogeneous CPU Utilization](0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md) | [ADR 0006: Unified Cross-Pair KV Pool](0006-unified-cross-pair-kv-cache-pool.md)

- **Status:** Proposed
- **Date:** 2026-12-04
- **Scope:** `ominix-ds4f-cluster` + `OminiX-API` control plane (`ms001–ms004`, 4× Apple M5 Ultra Mac Studio, `256 GiB` unified memory / `2 TB` NVMe SSD per node = `1 TiB` cluster RAM)

---

## 1. Context & Empirical Baseline

Historically, the 4-Mac Studio M5 Ultra cluster ran a single static LLM (`DeepSeek-V4.1-Flash` via `dsv41-serve`) behind a thin HTTP forwarder (`gateway.py`). As real-world agentic workloads expand to combine frontier reasoning (`DeepSeek-V4.1-Flash`), fast 1M-context multimodal coding/vision MoEs (`Qwen4-35B-A3B`), speech recognition (`Qwen3-ASR 1.7B`), speech synthesis/voice cloning (`Qwen3-TTS 1.7B`), and image/OCR models (`FLUX`, `PaddleOCR-VL`), static single-model allocation leaves substantial unified memory and NVMe bandwidth unused while forcing separate hardware for every modality.

### 1.1 Measured Live Memory Headroom (`2026-12-04 15:44 PST`, Active `1× TP=4` DeepSeek + Audio)

Measured via `vm_stat` (`16 KiB` pages) across all four `256 GiB` M5 Ultra nodes while `dsv41-serve` (`e26c`, `TP=4`) and `OminiX-API` (`v1.2.0`, `Qwen3-ASR 1.7B` + `Qwen3-TTS 1.7B` hot in RAM) were serving live OASP traffic:

| Node | Role | Wired Memory | Active Memory | Reclaimable + Free (`inactive+free+spec`) | Practical Elastic Budget *(under ~192 GiB wired cap)* |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`ms001`** | DeepSeek Rank 0 + `OminiX-API` (`Qwen3-ASR` + `Qwen3-TTS`) | `121.4 GiB` | `47.0 GiB` | **`62.1 GiB`** | `~25–45 GiB` |
| **`ms002`** | DeepSeek Rank 1 | `115.5 GiB` | `66.0 GiB` | **`72.3 GiB`** | `~35–55 GiB` |
| **`ms003`** | DeepSeek Rank 2 | `115.6 GiB` | `66.1 GiB` | **`72.7 GiB`** | `~35–55 GiB` |
| **`ms004`** | DeepSeek Rank 3 | `115.5 GiB` | `68.7 GiB` | **`69.9 GiB`** | `~35–55 GiB` |
| **Cluster Total** | **4× M5 Ultra (`1,024 GiB`)** | **`468.0 GiB`** | **`247.8 GiB`** | **`277.0 GiB`** | **`~130–210 GiB` elastic** |

*(Note: DeepSeek L1 KV was at `18.3%` occupancy / `2.55M` tokens during sampling; budgeting `~45 GiB/node` worst-case L1 KV headroom still leaves `~30–35 GiB/node` safe wired margin on `ms002–ms004`.)*

### 1.2 Measured Multimodal Co-Residency on `ms001` (`2026-12-04 15:18 PST`)

Verified live from `thinker` over LAN against `OminiX-API` (`10.145.201.210:8000`) fronting `dsv41-serve` (`127.0.0.1:8013`):

| Workload | Process / Model | Measured Latency / Throughput | RSS Footprint |
| :--- | :--- | :--- | :---: |
| **Qwen3-ASR 1.7B (8-bit)** | `ominix-api` in-process MLX | `93–194 ms` for `3.76–7.04 s` audio (**`36–40×` realtime**) | `2.47 GiB` |
| **Qwen3-TTS 1.7B (CustomVoice 5-bit)** | `ominix-api` in-process MLX | `2.87 s` cold lazy-load (`0.41×` RTF); **`0.68 s` warm** for `3.76 s` audio (**`5.5×` realtime**) | `+2.02 GiB` (`4.49 GiB` combined) |
| **DeepSeek-V4.1-Flash TP=4 (Solo)** | `dsv41-serve` (`160 tok`) | `0.76 s` (**`209.5 tok/s`**) | `~115 GiB` wired/rank |
| **DeepSeek + Qwen3-TTS + Qwen3-ASR (Simultaneous)** | Separate OS processes sharing `ms001` Metal GPU | DeepSeek: **`206.2 tok/s`** (**`-1.6%`**); TTS `1.57 s` (`6.32 s` audio); ASR `116 ms` post-TTS; **zero Metal crashes** | `dsv41-serve` untouched (`6h+` uptime) |

### 1.3 Candidate Single-Node Frontier MoE (`Qwen4-35B-A3B-oQ4e-mtp`)

Released `2026-12-04` (`35B` MoE with `~3.8B` active, `20B` Layer-1/2 PLE N-gram table, `2B` MTP head, `27`-layer vision encoder, native `1M` context):
- **All-in-RAM:** `32.8 GiB` weights (`~35–37 GiB` with DeltaNet/QSA KV & buffers).
- **SSD N-gram Offload:** **`20.9 GiB`** weights (`~23–25 GiB` total), streaming only needed rows from the `12.8 GB` N-gram table.
- **NVMe cold-load time at `~6–7 GB/s`:** **`~3–5 s`** from NVMe, or **`< 1–2 s`** when warm in macOS inactive OS page cache.

---

## 2. Architectural Decisions

### Decision 1: Process-Level Metal Isolation Behind a Single Unified `OminiX-API` Control Plane

All models are served behind one unified endpoint (`OminiX-API` on `ms001:8000`, exposing OpenAI `/v1/*`, `OASP/1.0-draft` `/v1/oasp/ws`, UDS, and `/v1/audio/*`), **but heavyweight inference engines MUST run in isolated OS processes rather than sharing one in-process MLX graph**:

- **Why:** MLX/Metal is not thread-safe across concurrent GPU callers in a single process (within `ominix-api`, ASR and TTS already serialize on one inference thread). Separate OS processes allow macOS Metal to schedule GPU command buffers safely across engines with zero cross-engine crashes, and let single-Mac models load, reload, or evict in `< 5 s` without ever disturbing the 4-Mac DeepSeek weights or warm KV cache.
- **Unified discovery:** `GET /v1/models` and `oasp/hello` aggregate all registered models across the cluster (advertising both **resident/hot** and **cold/load-on-demand** models with `state: "loaded" | "cold"`).

---

### Decision 2: Placement Policy by Active Footprint (Single-Mac Replicas vs. Tensor Parallelism)

Do **not** blindly shard every model across TP=4. Placement follows memory footprint and active bytes-per-step:

| Model Class | Examples | Footprint | Optimal Placement | Scaling Strategy |
| :--- | :--- | :---: | :--- | :--- |
| **Frontier Distributed LLM** | `DeepSeek-V4.1-Flash` (`~380 GB`) | `> 150 GiB` | `1× TP=4` (`ms001–004`) or `2× TP=2` | TP=4 for peak ITL/TTFT; `2× TP=2` for 2× concurrent throughput or elastic isolation |
| **Small-Active MoE / Dense LLM** | `Qwen4-35B-A3B-oQ4e-mtp` (`21–33 GiB`), `Qwen3-8B` | `10–50 GiB` | **Single Mac (`TP=1`)** — e.g. `ms004` | **Data-parallel replicas** (`ms004`, then `ms003`) with prefix-affinity routing; never TP=4 (80 RDMA allreduces/step hurts 3B-active latency) |
| **Audio / Vision / Diffusion** | `Qwen3-ASR 1.7B`, `Qwen3-TTS 1.7B`, `FLUX-4B`, `PaddleOCR-VL` | `2–12 GiB` | **Single Mac (`TP=1`)** — least-loaded node | Lazy-load on demand; in-place talker swap (`CustomVoice ↔ Base`); burst-friendly |

---

### Decision 3: Control Plane + Per-Node `ominix-node` Agents with Demand-Driven Load & Swap

Extend `OminiX-API` (`ms001:8000`) with a lightweight cluster scheduler coordinating four per-host `ominix-node` daemons (`ms001–ms004`):

```
Clients (OpenAI HTTP / SSE / OASP WS / Audio)
                     │
                     ▼
   OminiX-API Control Plane & Model Router (ms001:8000)
   ├── Model Policy Table (pinned, min_replicas, max_replicas, idle_ttl, tp_size, est_wired_gb)
   ├── Request-Triggered Auto-Load Queue (holds request during ~1-5s load; emits OASP task.queued)
   ├── Prefix-Affinity & Least-Loaded Replica Router
   └── LRU / TTL / Memory-Pressure Evictor (OASP ctx.pin & priority aware)
        │                │                │                │
        ▼                ▼                ▼                ▼
   [ms001 agent]    [ms002 agent]    [ms003 agent]    [ms004 agent]
   (wired/free GB, active_slots, kv_warmth; spawns/stops model workers on local ports)
```

1. **Per-node telemetry (2 s heartbeat over TB5 IP):** each `ominix-node` reports `(node_id, wired_gb, free_reclaimable_gb, gpu_util_pct, workers: [{model_id, port, rss_gb, active_slots, last_used_ms, pinned_ctxs}])`.
2. **Zero-error request-triggered loading:** when a request arrives for a registered `cold` model (e.g., `Qwen4-35B-A3B-oQ4e-mtp`):
   - Control plane selects the node with the highest `(free_wired_headroom - est_wired_gb)` and lowest concurrent sidecar count (e.g., `ms004`, avoiding `ms001` which already hosts ASR/TTS).
   - If insufficient wired headroom exists, control plane evicts the lowest-priority idle model (`LRU`, never evicting active slots or OASP-pinned contexts unless preempted by higher priority).
   - Incoming HTTP/OASP request waits transparently in a bounded admission queue (OASP emits `task.queued` with `"reason": "loading_model"`) until `/health` returns `200` (`~1–5 s`), then streams normally — **zero `404`/`503` errors**.
3. **Idle swap-out with macOS page-cache warmth:**
   - When a non-pinned worker stays idle (`active_slots == 0`) past `idle_ttl` (e.g., `600 s`), `ominix-node` gracefully stops/unloads it (`< 100 ms` to release wired GPU memory).
   - Because macOS retains read safetensors pages in inactive OS page cache until memory pressure reclaims them, subsequent reloads of recently evicted models typically complete in **`< 1–2 s`**.
4. **Demand-driven replica scale-out:**
   - If an elastic single-Mac model (`Qwen4-35B-A3B`) sustains queue depth `> Q_scale` (e.g., `> 4` waiting requests for `> 10 s`) and `replicas < max_replicas`, control plane spawns an additional single-Mac replica on the next-best node (`ms003`) and routes with sticky prefix affinity.

---

### Decision 4: Two Operating Modes for DeepSeek Co-Residency vs. Zero-Contention Isolation

Because `dsv41-serve` TP=4 synchronizes all 4 ranks over TB5 RDMA every `~18 ms`, sustained GPU decode on any single rank slows all 4 ranks proportionally during overlapping decode windows:
- **Short audio bursts (`Qwen3-ASR` ~100 ms, `Qwen3-TTS` ~0.7 s):** measured overhead on concurrent DeepSeek TP=4 is negligible (`-1.6%`).
- **Sustained dual-LLM decode (`DeepSeek TP=4` + `Qwen4-35B-A3B` overlapping):** safe with zero crashes, but the node hosting Qwen4 splits unified memory bandwidth (`819 GB/s`) with its DeepSeek rank, causing an estimated **`~25–45%` temporary DeepSeek `tok/s` dip** only during simultaneous Qwen4 generation bursts.

Therefore, the scheduler supports two configurable modes:

| Mode | Topology | DeepSeek Speed | Contention | Best For |
| :--- | :--- | :---: | :---: | :--- |
| **Mode A: Elastic Sidecars** *(default)* | `DeepSeek TP=4` pinned across `ms001–004` + dynamic `TP=1` models in `~130–210 GiB` spare RAM | Peak (`~200 tok/s` when sidecars idle) | Low for audio/turn-based; temporary dip on simultaneous Qwen4 decode | Default daily driving, voice + coding agents, occasional Qwen4/VLM/Image |
| **Mode B: Elastic Topology Rebalancing** *(opt-in)* | Drain & shift `DeepSeek` to `TP=2` on `ms001+ms002`; dedicate `ms003` + `ms004` (`512 GiB`, 2 uncontested GPUs) to Qwen4 replicas & multimodal | `TP=2` speed (`52/87` TB2.1 parity with TP=4) | **Zero GPU/RDMA contention** between DeepSeek and Qwen4/multimodal | Sustained concurrent dual-LLM benchmarks, heavy multi-tenant Qwen4 + DeepSeek serving |

*(In Mode B, [ADR 0006](0006-unified-cross-pair-kv-cache-pool.md) ensures DeepSeek's L2 NVMe KV cache remains valid across `TP=4 ↔ TP=2` shifts so rebalancing does not wipe warm prefix caches.)*

---

### Decision 5: OASP-Aware Contention & Hard Wired-Memory Guardrails

1. **Hard per-node wired-memory ceiling (`185 GiB` soft / `200 GiB` hard on `256 GiB` Macs):** control plane refuses to place a new worker on any node whose `wired_gb + est_worker_gb` exceeds `185 GiB` without first evicting an idle worker, preventing macOS Jetsam/watchdog panics (aligning with `e24b` memory guards).
2. **OASP priority & pin respect:** eviction order is strictly:
   1. Idle unpinned workers past `idle_ttl` (oldest `last_used_ms` first),
   2. Idle unpinned workers holding coldest KV cache,
   3. Never evict workers with `active_slots > 0` or live `ctx.pin` leases unless preempted by an `interactive` / `control` request.
3. **Contention-aware deferral:** in Mode A, when `dsv41-serve` reports `active_slots > 0`, `OminiX-API` may defer `batch` / `background` OASP class tasks targeting co-resident single-Mac models on `ms001–ms004` for a short window so interactive DeepSeek latency stays flat.

---

## 3. Phased Implementation Plan

### Phase 1 — Multi-Model Upstream Router + `ominix-node` Worker Manager (Mode A)
- Add `src/cluster/` in `OminiX-API` with model-ID routing across multiple upstreams (`DeepSeek` → `127.0.0.1:8013`, `Qwen4-35B-A3B` → `http://ms004:8014`, local audio → in-process MLX).
- Deploy lightweight `ominix-node` daemon on `ms001–ms004` exposing `GET /node/status`, `POST /node/workers/start`, `POST /node/workers/stop`.
- Implement request-triggered lazy load with pending queue, `185 GiB` wired-memory gate, and `idle_ttl` LRU swap-out.
- **Exit Gate:** Send a request for unloaded `Qwen4-35B-A3B` to `10.145.201.210:8000/v1/chat/completions` while DeepSeek TP=4 is live; verify automatic spawn on `ms004`, streamed `200 OK` completion in `< 8 s` TTFT, automatic idle eviction after TTL freeing wired RAM back to `~116 GiB`, and zero DeepSeek errors.

### Phase 2 — Demand-Driven Replica Scale-Out & Prefix-Affinity Routing
- Enable `max_replicas: 2` for `Qwen4-35B-A3B` (`ms004` + `ms003`) with prefix-hash sticky routing in `OminiX-API` and OASP `task.queued` loading progress events.
- Wire OASP `modality: "asr"` and `"tts"` in [oasp.rs](../../../OminiX-API/src/handlers/oasp.rs) so multimodal tasks share the same admission/scheduling loop.
- **Exit Gate:** Burst 8 concurrent `Qwen4-35B-A3B` sessions; verify auto-scale to 2 replicas across `ms003` + `ms004` and scale-down back to 1 (then 0) when idle.

### Phase 3 — Elastic Topology Rebalancing (Mode B: `1× TP=4 ↔ TP=2 + Elastic Nodes`)
- Integrate `use-layout.sh` / supervisor orchestration with `OminiX-API` drain semantics so sustained dual-LLM contention can shift DeepSeek to `ms001+ms002` (`TP=2`) while preserving L2 KV via ADR 0006, freeing `ms003` + `ms004` as dedicated elastic GPUs.
- **Exit Gate:** Trigger Mode A → Mode B transition under load with zero dropped client requests (requests drain/queue cleanly across the ~25 s switch) and `< 1%` DeepSeek ITL variance during concurrent Qwen4 decode.

---

## 4. Consequences & Risks

- **Positive:** Turns 4 Macs from a single-model appliance into a self-managing multimodal inference cluster (`DeepSeek` + `Qwen4-35B-A3B` + `Qwen3-ASR` + `Qwen3-TTS` + `VLM`/`Image`) behind one OpenAI/OASP endpoint.
- **Risk — Thrashing under alternating traffic:** If two heavy models repeatedly evict each other every few seconds, NVMe reads waste latency. **Mitigation:** enforce minimum residency hysteresis (`min_resident_secs >= 120`) and spread models across all 4 Macs before evicting.
- **Risk — DeepSeek L1 KV growth colliding with co-resident sidecar:** If DeepSeek's L1 KV expands rapidly from `18%` to `90%` while a `33 GiB` sidecar is loaded on `ms004`, wired memory could approach macOS limits. **Mitigation:** `ominix-node` monitors `wired_gb` every `2 s` and proactively evicts idle sidecars (or shifts Qwen4 to SSD N-gram mode `20.9 GiB`) once node wired memory crosses `175 GiB`.
