# ADR 0001: Dynamic RDMA Networking, Discovery, Identity, and Routing for OminiX DS4F Clusters

> **Architecture Guide:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ARCHITECTURE.zh-CN.md](../ARCHITECTURE.zh-CN.md)

- **Status:** Proposed
- **Date:** 2026-12-02
- **Scope:** `ominix-ds4f-cluster` (4× Mac Studio M5 Ultra TP4 cluster today; scaling to multi-group 2× TP2, 8–16+ Mac clusters, and disaggregated Prefill/Decode)

---

## 1. Context & Problem Statement

Today's 4-Mac Studio M5 Ultra cluster runs `DeepSeek-V4.1-Flash` TP4 over direct-attached Thunderbolt 5 RDMA (`MLX JACCL`) with a 3-tier 4× cluster-striped KV cache (`L1 Hot RAM → L1.5 4× Striped RAM → L2 4× Striped NVMe`, promoted in `e24` at up to `18.2 GB/s` RAM / `13.4 GB/s` cold NVMe `all_gather`).

While KV cache keys are already content-addressed (`SHA-256(magic, num_blocks, prefix_tokens)` in `deepseek-v41-mlx/src/kv_disk.rs`), **every layer of cluster networking is currently static**:

1. **Hardcoded physical cable matrix:** `serve4.sh` hand-codes all 12 directed `ms00i → ms00j` Thunderbolt RDMA interfaces (`rdma_en2`, `rdma_en3`, `rdma_en13`, `rdma_en14`) into `ibv_devices.json`. Swapping a cable, rebooting into a different macOS interface enumeration, or standing up a second rack breaks startup.
2. **Static rank & coordinator addressing:** `MLX_RANK=0..3` and `MLX_JACCL_COORDINATOR=10.145.201.210:59431` are fixed by launch script.
3. **Single-group lockstep collectives only:** `deepseek-v41-mlx/src/dist.rs` only exposes synchronous group collectives (`all_sum`, `all_gather`), and `serve.rs` dispatches `Op`s as JSONL over TCP (`DSV41_CTL` over Thunderbolt link-local `169.254.x.x`, `~0.19 ms/step`). This works cleanly inside a single TP4 group, but cannot support:
   - Multiple independent TP groups (e.g., 2× TP2 pairs or 2× TP4 replicas),
   - Disaggregated Prefill/Decode (PD) KV handoff without stalling remote GPUs,
   - Node failover / hot replacement without manual reconfiguration.

We need a clean architecture that **keeps the single-TP4 fast path deterministic and zero-overhead**, while making **link discovery, cluster membership, identity fencing, and cross-group KV routing dynamic**.

---

## 2. Decisions

### Decision 1: Split Control Plane vs. Two-Mode RDMA Data Plane

Cluster communication is split into three distinct channels rather than overloading one transport:

| Plane | Traffic | Transport / Protocol | Latency / BW Goal |
|---|---|---|---|
| **Data Plane A (Intra-TP Sync)** | TP `all_sum`, intra-group striped KV `all_gather` | **RDMA Verbs (`RC` QP) via MLX JACCL** over pre-registered Memory Regions (MRs) | `~15–40 µs` small `all_sum`; `13–18+ GB/s` `all_gather` |
| **Data Plane B (Inter-Group / PD Async)** | Cross-replica KV migration, remote L1.5/L2 KV fetch, PD handoff | **One-sided `RDMA_READ` / `RDMA_WRITE`** (UCX / NIXL / Mooncake style) referencing `(rkey, vaddr, len)` | Zero remote CPU/GPU stall; no global barrier |
| **Control Plane** | Op dispatch, QP/MR handshake, prefix index updates, heartbeats, eviction | **Framed binary RPC (`bincode`/FlatBuffers) over `TCP_NODELAY` on Thunderbolt IP** (with optional inline RDMA header for hot-path `Op::Step`) | `< 50–190 µs` control RTT; cleanly isolated from bulk transfers |

**Rationale:**
- Synchronous collectives (`all_gather`) are optimal **inside** a TP group because every rank already participates in lockstep (`e24` proves `11.7 ms` / `18.2 GB/s` for 64K-token L1.5 restore).
- Across independent TP groups or PD pools, lockstep barriers destroy tail latency. One-sided `RDMA_READ` lets a decoding group pull KV stripes directly from a peer's registered host-RAM slab without interrupting the remote scheduler or Metal queue.

---

### Decision 2: Strictly Separate Three Identity Planes

Never conflate physical machine identity, collective rank, and KV object identity:

1. **`NodeID` (Persistent, Hardware-Bound):**
   - Stable UUID derived from platform hardware UUID (e.g., `IOPlatformUUID` on macOS) stored locally.
   - Survives IP changes, Thunderbolt cable replugging, macOS interface renumbering, and rank reassignment.
2. **`(GroupID, Epoch, Rank)` (Ephemeral, Collective-Scoped):**
   - `GroupID`: Identifies a TP collective group (e.g., `tp4-0`, `tp2-a`).
   - `Epoch`: Monotonically increasing 64-bit generation counter incremented on every group formation or restart. Every control message, QP handshake, and KV lease carries `epoch`; stale messages or QPs from older epochs are immediately dropped (**fencing**).
   - `Rank`: `0..W-1` within `(GroupID, Epoch)`, assigned dynamically at group formation from sorted `NodeID`s (or rack-aware placement).
3. **`KV ObjectID` (Content-Addressed, Immutable):**
   - `SHA-256(magic, model_id, num_blocks, prefix_tokens)` (already implemented as 128-bit digest in `kv_disk.rs`, optionally extended to chunked rolling block hashes `H_i = SHA-256(H_{i-1} || block_i)` for sub-prefix sharing).
   - Deterministic from tokens alone: any node can name, deduplicate, and look up cached prefixes with **zero central ID allocator**.

---

### Decision 3: Dynamic Discovery & Membership, Static Intra-Epoch Layout

| Layer | Static or Dynamic? | Mechanism |
|---|---|---|
| **Physical TB5 Link / Port Topology** | **Dynamic** | Link-local UDP/mDNS neighbor probe on every local `en*` / `rdma_en*` interface (`169.254.x.x`) advertising `(NodeID, local_if, rdma_dev, GID, link_speed)`. Each node builds its local neighbor table and **auto-synthesizes `ibv_devices.json`** + Thunderbolt control IPs (`DSV41_CTL`). |
| **Cluster Membership & Health** | **Dynamic** | Lease-based membership with short TTL heartbeats (3–5 s): lightweight **etcd/Raft** coordinator for managed multi-rack deployments, or **SWIM gossip** for zero-dependency clusters. Dead nodes expire automatically without manual intervention. |
| **RDMA QP / MR Exchange** | **Dynamic** | Exchanged over the control plane during `Epoch` bootstrap (for JACCL collectives) and lazily on first peer transfer (for inter-group one-sided `RDMA_READ` MRs). |
| **Intra-Epoch TP Rank Order & Striping** | **Static per Epoch** | Once `(GroupID, Epoch)` is active, rank `0..W-1` and equal `1/W` byte-striping (`[r*S .. (r+1)*S)`) stay fixed until epoch teardown — zero routing-table overhead on the hot path. |

---

### Decision 4: Layered Routing (Request → KV Pool → RDMA Fabric)

Routing operates at three decoupled layers:

1. **L7 Prefix-Aware Request Routing (Gateway → TP Group):**
   - Each TP group asynchronously publishes compact prefix summaries (or Bloom/bucket keys of its L1 + L1.5 + L2 prefixes) to the gateway router.
   - Incoming requests are routed to the TP group with the **longest warm L1/L1.5 hit first**, avoiding cross-group RDMA transfers whenever locality exists, with load-aware overflow when a group's queue depth exceeds threshold.
2. **Distributed KV Routing (Within vs. Across Groups):**
   - *Intra-group (1 TP group, `e24` live):* Deterministic equal `1/W` byte striping across all ranks; reconstructed in one `all_gather` with zero metadata lookup.
   - *Inter-group (N TP groups or dedicated KV storage nodes):* **Rendezvous (HRW) consistent hashing** on `KV ObjectID` selects the home owner(s) with minimal remapping on node join/leave, backed by a lightweight location table mapping `ObjectID → [(NodeID, Tier, Epoch, rkey, vaddr, len)]` for direct one-sided `RDMA_READ`.
3. **RDMA Fabric Routing (Physical Links):**
   - *≤4 Macs direct TB5 full mesh (or switched RoCEv2/IB):* Direct 1-hop QP per peer pair.
   - *>4 Macs direct TB5 (ring / torus / 2×4-Mac bridged clusters):* Construct the adjacency graph from Phase-1 link discovery; run **hierarchical collectives** (intra-group TB5 full mesh + inter-group bridge hops) so TP traffic stays 1-hop while KV/control traffic traverses bridge links.

---

### Decision 5: Physical Thunderbolt 5 Port Allocation on 6-Port Mac Studios

Each Mac Studio M5 Ultra exposes **6× Thunderbolt 5 ports** (80 Gbps symmetric / ~6–8 GB/s usable per port). For a 4-Mac cluster, we explicitly **reject Dual Full-Mesh (6 RDMA ports, 0 storage)** in favor of a **"3 + 2 + 1" hybrid port budget**:

- **3 TB5 ports → Single Full-Mesh RDMA (`ms001`–`ms004`):**
  - DeepSeek-V4.1-Flash TP4 decode `all_sum` is `H=4096` bf16 (`8 KB/row`, `~384 KB` even at 48 verify rows → `~40 µs` wire time), which is **RDMA/sync latency-bound, not bandwidth-bound**. A second full mesh yields `~0%` decode ITL gain today (and MLX JACCL currently maps 1 RDMA device per peer pair).
  - Single full mesh already delivers **`18.2 GB/s`** L1.5 striped RAM and **`13.4 GB/s`** L2 striped NVMe `all_gather`.
- **1–2 TB5 ports → External NVMe Storage (optional, up to `64 TB/Mac`):**
  - Internal drives are `2 TB/Mac` (`~1.4 TB` free after weights → `2.0 TB` unique striped KV at `512 GB/Mac`).
  - Adding 1–2 external TB5 NVMe enclosures (`16–64 TB/Mac` → up to `256 TB` unique striped KV ≈ `~75B` tokens) provides replaceable wear media (protecting soldered internal NAND) and `~11–12 GB/s` local read across 2 striped ports.
- **1–2 TB5 ports → Reserved for Horizontal Expansion:**
  - Enables direct TB5 bridging to a **second 4-Mac cluster (8-Mac multi-group fabric)** or a future **dedicated out-of-band KV RDMA plane** (isolating bulk KV transfer from latency-sensitive decode collectives) without consuming all ports.

---

## 3. Phased Implementation Plan

To avoid adding distributed-systems complexity to the live TP4 serving path before it is needed, implementation proceeds in three independent phases:

### Phase 1 — Zero-Config TB5 Discovery Daemon (Immediate ROI on 4 Macs)
- Add a standalone Rust discovery helper (`dsv41-discover`) that probes all local `en*`/`rdma_en*` link-local interfaces (`169.254.x.x`), exchanges `(NodeID, rdma_dev, GID, tb_ip)` over UDP multicast/broadcast + TCP verify, and emits:
  - Dynamic `ibv_devices.json` (sorted deterministically by `NodeID` or configured rank map),
  - Peer `DSV41_CTL` Thunderbolt IPs and `MLX_JACCL_COORDINATOR` endpoint.
- **Exit Gate:** Swap any two Thunderbolt 5 cables between `ms001`–`ms004`, restart `serve4.sh` with zero manual edits, and pass full TP4 `endpoint_check.py` + `e24` striped KV verification.

### Phase 2 — Multi-Group Membership, Epoch Fencing & Prefix-Aware L7 Router (2× TP2 / 8+ Macs)
- Introduce persistent `NodeID` and `(GroupID, Epoch, Rank)` headers on all control ops (`serve.rs`) and health leases.
- Migrate hot-path `Op::Step` control messages from JSONL to fixed-size binary framing (or inline RDMA header) to cut control overhead from `~190 µs` toward `< 40 µs`.
- Upgrade the gateway (`port 8000`) with a prefix-aware router tracking per-group L1/L1.5 prefix buckets and health leases.
- **Exit Gate:** Run 2 independent TP2 groups (or 2× TP4 clusters) behind one gateway with automatic failover on single-group kill and `> 95%` sticky prefix hit rate on multi-turn AgentX workloads.

### Phase 3 — Cross-Group One-Sided RDMA KV Pool (Disaggregated PD / Shared Cluster KV)
- Register a bounded slab of L1.5 host RAM (`kv_ram_stripe_mb`) as pinned RDMA Memory Regions exposing `(rkey, vaddr, len)` per `KV ObjectID`.
- Implement async one-sided `RDMA_READ` fetch across TP groups using Rendezvous consistent hashing + location directory, falling back seamlessly to L2 striped NVMe on miss.
- **Exit Gate:** Cross-group 64K-token KV transfer in `< 20 ms` with `< 1 ms` ITL impact on active decoders on the source group, verified 100% bit-exact via 1.71-Gbit SHA-256 roundtrip proof.

---

## 4. Consequences & Risks

### Positive
- Eliminates brittle hardcoded cable tables (`ibv_devices.json`) immediately in Phase 1.
- Clean separation of `NodeID`, `(GroupID, Epoch, Rank)`, and content-addressed `KV ObjectID` prevents painful rewrites when scaling from 4 → 8 → 16+ Macs.
- Preserves **zero overhead** on the active single-TP4 decode and `e24` `all_gather` fast paths.

### Tradeoffs & Risks
- **macOS Thunderbolt link-local quirks:** `169.254.x.x` assignment and `rdma_en*` interface readiness can lag a few seconds after cable hot-plug; Phase 1 discovery must retry with bounded backoff and validate RDMA verbs device state (`IBV_PORT_ACTIVE`) before generating `ibv_devices.json`.
- **Pinned MR memory pressure (Phase 3):** Apple Silicon unified memory is shared between Metal GPU and RDMA pinned slabs. Pinned L1.5 MRs must remain strictly capped (`kv_ram_stripe_mb`, e.g., `32 GB/Mac`) so wired memory stays well below the `225 GB/Mac` swap-free ceiling.
- **Epoch fencing discipline:** Any failure to check `epoch` on in-flight control or RDMA operations during a fast restart can hang a collective; all control frames and MR leases must fail closed on epoch mismatch.
