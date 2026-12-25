# ADR 0004: Heterogeneous CPU Utilization on Apple Silicon Unified-Memory Inference Clusters

> **Related Docs:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ADR 0001: RDMA Networking](0001-rdma-dynamic-networking.md) | [ADR 0002: Agent–Engine Protocol](0002-agent-engine-session-protocol.md) | [ADR 0003: OASP/1.0](0003-open-agentic-session-protocol.md)

- **Status:** Proposed
- **Date:** 2026-12-04
- **Scope:** `ominix-ds4f-cluster` (4× Apple M5 Ultra Mac Studio cluster, `30` CPU cores / `80` GPU cores / `256 GB` unified memory per node; applicable to `512 GB` and multi-group Apple Silicon clusters)

---

## 1. Context & Empirical Baseline

During active multi-session agent inference (`DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp`, `1× TP4` over Thunderbolt 5 JACCL RDMA, build `e26c`), the cluster's GPU fabric carries the forward pass while **`~90%` of the cluster's 120 CPU cores remain idle**.

### 1.1 Measured Live Cluster Telemetry (`2026-12-04 11:40 PST`, `N=2` Frontier-CS Benchmark)

Hardware per node (`sysctl`): **Apple M5 Ultra**, `30` CPU cores (`10` P-cores + `20` E-cores), `80` GPU cores, `256 GB` unified LPDDR5X (`120` CPU cores / `320` GPU cores / `1,024 GB` unified memory cluster-wide).

| Node | GPU Util (4-sample avg / trace) | GPU In-Use Mem | System CPU (Active / Idle) | `dsv41-serve` CPU / RSS | Load Avg (1/5/15m) | PhysMem Wired |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ms001`** *(rank 0 + gateway)* | `71%` *(51/64/85/83%)* | `111.9 GB` *(alloc `112.6 GB`)* | `12.5%` *(7.0% usr, 5.5% sys / **87.5% idle**)* | `189%` / `70.8 GB` | `4.07 / 4.19 / 4.17` | `118 GB` |
| **`ms002`** *(rank 1)* | `53%` *(64/54/46/49%)* | `110.9 GB` *(alloc `111.0 GB`)* | `10.6%` *(6.3% usr, 4.3% sys / **89.4% idle**)* | `173%` / `70.8 GB` | `3.59 / 3.40 / 3.35` | `117 GB` |
| **`ms003`** *(rank 2)* | `50%` *(52/46/65/39%)* | `110.5 GB` *(alloc `111.4 GB`)* | `6.9%` *(4.6% usr, 2.3% sys / **93.3% idle**)* | `170%` / `71.4 GB` | `3.25 / 3.15 / 3.02` | `117 GB` |
| **`ms004`** *(rank 3)* | `46%` *(58/53/32/40%)* | `110.3 GB` *(alloc `111.2 GB`)* | `6.9%` *(4.6% usr, 2.3% sys / **93.1% idle**)* | `175%` / `71.8 GB` | `3.13 / 3.03 / 2.97` | `117 GB` |

Across all four nodes, **`~108–110` CPU cores** and **`~130 GB/node`** of non-wired RAM are unused while inference is running.

### 1.2 Measured `e26c` Batched Step Breakdown (`serve0.log`, 200-Round Rolling Mean)

At `2.00` active sessions (`6.26` verified draft rows/round), each decode round takes **`22.12 ms`**:

| Phase | Time / Round | Share | Current Execution Locus |
| :--- | ---: | ---: | :--- |
| **Speculative Draft (`draft`)** | `2.20 ms` | `10.0%` | GPU MTP / n-gram drafter |
| **Model Verify Issue (`verify.issue`)** | `17.48 ms` | `79.0%` | GPU Metal forward pass + TB5 JACCL RDMA `all_sum` |
| **Sampling & Logit Processing (`verify.sample`)** | `1.65 ms` | `7.5%` | Post-verify sampling path |
| **Verdict & Commit (`verdict`)** | `0.06 ms` | `0.3%` | Host CPU bookkeeping |
| **Engram Host Lookup Wait** | `0.01 ms` | `<0.1%` | In-RAM sharded Engram (`60,096` rows / 200 rounds, `0` SSD reads) |

### 1.3 System-Level Asymmetry

While `~110` M5 Ultra CPU cores sit idle on `ms001–ms004`, agent benchmark runs (`Terminal-Bench 2.1`, `AlgoTune`, `Frontier-CS`) execute all Docker containers, C++/Rust compilations, `pytest` suites, and judge harnesses on an external client laptop (`thinker`). This creates three avoidable failure modes:
1. External client CPU/thermal/battery bottlenecks and LAN round-trips on every turn.
2. Under-utilized cluster compute during agent tool-execution windows and speculative verify stalls.
3. No parallel test-time verification (Best-of-N / race-group judging) despite abundant local CPU cores.

---

## 2. Core Hardware Constraint: Why Naive CPU Offload Fails on Apple Silicon

### Decision 0 (Explicit Rejection): Do NOT Offload Heavy Transformer Matmuls to CPU

Unlike discrete GPU servers (x86 + NVIDIA HBM3e + separate host DDR5 channels), where hybrid CPU/GPU MoE engines (such as KTransformers or `llama.cpp` partial offload) exploit an **independent host DRAM bus**, Apple Silicon places CPU and GPU behind the **same unified LPDDR5X memory fabric and shared SoC thermal/power envelope**:

| Architecture | Memory Bus Topology | Hybrid CPU MoE Matmul Effect During Decode |
| :--- | :--- | :--- |
| **x86 + Discrete GPU** | GPU HBM (independent) + Host DDR5 (independent) | Adds aggregate bandwidth when cold experts spill to host RAM |
| **Apple M5 Ultra (Unified)** | **Single shared LPDDR5X fabric** + shared package TDP | **Contends directly with GPU weight/KV reads** — degrades GPU `tok/s` and raises ITL |

Therefore, **cold MoE expert GEMVs, dense MLP projections, and attention layers MUST remain on the GPU/Metal path** (with `e24` striped RAM/NVMe KV cache handling memory capacity).

### Operating Principle: The Cache-Resident & Zero-Contention Rule

Any CPU workload co-scheduled on `ms001–ms004` during active GPU inference **MUST** satisfy three invariants:
1. **Low Sustained DRAM Footprint:** Operate primarily inside CPU L1/L2/SLC caches, compute-bound ALU loops, or NVMe/network I/O — consuming **`< 5%`** of peak unified memory bandwidth so GPU decode ITL regresses by **`<= 1%`**.
2. **Strict Core & QoS Isolation:** Never preempt `dsv41-serve` rank threads, RDMA polling threads, or Metal command submission (`QOS_CLASS_USER_INTERACTIVE` / dedicated P-cores).
3. **Anti-Watchdog Memory Ceiling (`e24b` Guard):** Aggregate wired + active sandbox RSS **MUST** stay strictly below the macOS watchdog cliff (`>= 48 GB` free/reclaimable RAM preserved per `256 GB` node).

---

## 3. Architectural Decisions: Five High-ROI CPU Workloads

Ranked by expected end-to-end return for agentic LLM workloads on `ominix-ds4f-cluster`:

### Decision 1 (Tier-1 ROI): Co-Located Agent Sandboxes, Build Workers & Parallel Test-Time Verification

Move agent tool execution (shell commands, C++/Rust/Python compilation, unit test suites, and Best-of-N solution judges) from external client laptops directly onto the cluster's idle CPU cores (`ms002–ms004` primary, `ms001` overflow).

- **Mechanism:** Run isolated execution workers (macOS Virtualization.framework / Apple Containers / OCI microVMs or sandboxed build workers) communicating with `dsv41-serve` / `OminiX-API` over same-host Unix Domain Sockets (`OASP/1.0`, `~117 µs` RTT) or Thunderbolt link-local IPC.
- **Test-Time Compute Synergy:** Pair directly with OASP `group.create({ policy: "race" | "quorum" })` (ADR 0003 §9): while the GPU decodes candidate patch `k+1`, idle CPU cores compile and test candidate patches `1..k` in parallel and immediately cancel losing GPU branches via `task.cancel` once a passing build/test is verified.
- **Expected Impact:** Eliminates external host failure domains, cuts tool-wait wall time on compile-heavy tasks (`Terminal-Bench 2.1`, `AlgoTune`, `Frontier-CS`), and directly converts idle CPU cores into higher benchmark pass rates.

### Decision 2 (Tier-1 Inference Latency ROI): Overlapped CPU Sampling, Grammar FSM Masking & Wire Framing

Target the **`1.65 ms/round` (`7.5%`)** `verify.sample` phase and streaming output path observed in `serve0.log`.

- **Mechanism:**
  - Precompute constrained decoding / JSON tool-call grammar token bitmasks (e.g., `llguidance`-style compiled FSM masks) on dedicated P-cores **in parallel with the `17.48 ms` GPU verify pass**, rather than blocking after logits land.
  - Parallelize multi-session top-p/top-k filtering, maximal-coupling rejection sampling bookkeeping, incremental BPE detokenization, and SSE/JSON-RPC framing across dedicated P-cores.
- **DRAM Contention:** Negligible (vocab logit vector for `6` draft rows is `< 2 MB`, fitting inside L2/SLC cache).
- **Expected Impact:** Reclaim **`0.5–1.2 ms/round`** (`+2.5%` to `+5.5%` decode throughput) with zero GPU architectural risk and bit-exact greedy equivalence.

### Decision 3 (Tier-2 Speculative ROI): Asynchronous Cache-Resident CPU Suffix-Tree & Workspace Drafting

Target the **`2.20 ms/round` (`10.0%`)** GPU `draft` phase and boost multi-token acceptance on coding/editing turns.

- **Context:** Live `serve0.log` shows high copy-draft hit rates on coding agents (`67/88`, `37/50` accepted), and `Terminal-Bench` / `AlgoTune` traces exhibit **`96.4%–98.4%`** prompt-cache hit rates with heavy repetition of file contents, symbols, diffs, and tool outputs.
- **Mechanism:** Maintain a per-session + workspace-indexed **suffix automaton / rolling n-gram trie** on CPU P-cores. Run tree-candidate lookup **asynchronously during the `19.8 ms` GPU verify step** so draft candidates for round `t+1` are ready at `t_commit + 0 ms`. Feed hybrid CPU-lookup + GPU-MTP candidates into the existing lossless maximal-coupling verifier (`spec_ratio=1`).
- **DRAM Contention:** Near-zero (compact suffix tables for active 64K–128K token sessions occupy `< 16 MB`, staying cache-resident in M5 Ultra L2/SLC).
- **Expected Impact:** Higher average accepted tokens per round on coding/edit workloads and partial/full hiding of the `2.20 ms` draft step whenever high-confidence suffix matches exist.

### Decision 4 (Tier-2 Memory ROI): Off-Critical-Path KV Compression, Prefix Hashing & Predictive L1.5 ↔ L2 Tiering

Leverage E-cores to eliminate synchronous host stalls in the 3-tier KV cache (`L1 Hot RAM → L1.5 4× Striped RAM → L2 4× Striped NVMe`, `e24`).

- **Mechanism:**
  - Offload BPE tokenization, rolling SHA-256 `KV ObjectID` computation (ADR 0001 Decision 2), and background L1 → L1.5 demotion / L2 NVMe flush onto `QOS_CLASS_UTILITY` E-core worker pools.
  - Add optional fast lossless byte-plane LZ4/Zstd compression on L1.5/L2 MLA slabs (`3.4–3.8 KB/tok` raw) when CPU cycles are idle, increasing effective parked RAM and NVMe capacity while reducing NVMe write amplification.
  - Wire E-core prefetch queues to **OASP `ctx.hint({ hint: "tool_wait" | "prefetch" })`** (ADR 0003 §7.2): immediately demote VRAM/L1 KV during 5–30 s tool runs and asynchronously stage L2 NVMe stripes back into L1.5 RAM before the agent's next turn arrives.
- **Expected Impact:** Zero synchronous admission stalls under multi-user RAM spill and larger effective KV working sets on `256 GB` nodes.

### Decision 5 (Tier-3 Agent Efficiency ROI): Cluster-Local Code Indexing, Static Analysis & Retrieval Sidecars

Run deterministic local developer-intelligence sidecars on idle E-cores alongside sandboxed workspaces.

- **Mechanism:** Maintain incremental `tree-sitter` symbol graphs, `ripgrep` indexes, LSP/compiler diagnostic caches, and fast BM25 / compact CPU rerankers for active agent repositories.
- **Expected Impact:** Reduces exploratory shell/read turns per task — directly attacking token bloat, `16,384`-token `output_truncated` failures, and `AgentTimeoutError` rates without adding GPU load.

---

## 4. Per-Node Core, QoS & Memory Isolation Budget (`4× M5 Ultra 256 GB`)

To guarantee zero interference with GPU inference and prevent macOS watchdog reboots (`e24b`):

| Resource Pool | `ms001` *(Rank 0 + Gateway)* | `ms002`–`ms004` *(Ranks 1–3, each)* | macOS QoS / Priority | Hard RAM Cap |
| :--- | :--- | :--- | :--- | :--- |
| **Inference Engine (`dsv41-serve`, RDMA, Engram, Overlapped Sampling/Draft)** | `8` P-cores + `2` E-cores (`10` cores) | `6` P-cores + `2` E-cores (`8` cores) | High / `USER_INTERACTIVE` (unthrottled) | `~118 GB` wired + `16 GB` L1.5 (`e24b` cap) |
| **KV Tiering, Compression, Hashing & Code Indexers** | `4` E-cores | `6` E-cores | `QOS_CLASS_UTILITY` | `<= 8 GB` scratch |
| **Co-Located Agent Sandboxes & Parallel Verifiers** | `2` P-cores + `10` E-cores (`12` cores) | `4` P-cores + `12` E-cores (`16` cores) | `QOS_CLASS_BACKGROUND` (`taskpolicy -b`) | **`<= 48 GB` (`ms001`) / `<= 64 GB` (`ms002–004`)** |
| **OS / macOS Reserve & Watchdog Headroom** | `4` E-cores | — *(shared OS headroom)* | System default | **`>= 50 GB` free/reclaimable safety floor** |

### Closed-Loop Backpressure Circuit Breaker (via OASP `engine/state`)

Co-located CPU schedulers (sandbox launcher, KV compressor, indexer) **MUST** subscribe to `engine/state` telemetry (ADR 0003 §10.1) and enforce automatic shedding:
- **`pressure == "elevated"`** (or rolling `verify` p90 regresses `> 3%`, or node free+reclaimable RAM `< 48 GB`): pause new sandbox/compiler starts and drop LZ4 compression to passthrough.
- **`pressure == "critical"`** (or free+reclaimable RAM `< 32 GB`): suspend non-essential E-core indexers and throttle background build parallelism (`-j`) to `2` cores until pressure clears.

---

## 5. Phased Implementation Plan & Acceptance Gates

| Phase | Deliverable | Primary Files / Components | Acceptance Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Overlapped CPU Sampling & Grammar FSM Masking** | `deepseek-v41-mlx/src/serve.rs`, `chat.rs` | `verify.sample` reduced by **`>= 0.5 ms/round`**; `100%` SHA-256 bit-exact greedy (`T=0.0`); `0` JIT/sync stalls |
| **Phase 2** | **Async CPU Suffix-Automaton Drafter + E-Core KV Compression/Prefetch** | `deepseek-v41-mlx/src/serve.rs`, `kv_disk.rs`, OASP `ctx.hint` handler | `>= +5%` accepted tokens/round on 73K Python edit benchmark OR `>= -15%` L2 restore TTFT; `<= 1%` ITL regression |
| **Phase 3** | **Co-Located Sandbox & Parallel Verifier Pool (`ms002–ms004`)** | Cluster worker daemon + `OminiX-API` / OASP `group.*` + `engine/state` circuit breaker | `<= 1%` GPU decode regression under `16`-core concurrent C++/Rust build; `0` watchdog reboots; measurable drop in `AgentTimeoutError` on TB 2.1 / Frontier-CS |

---

## 6. Consequences & Risks

- **Positive:**
  - Converts `~100+` currently idle M5 Ultra CPU cores into measurable gains across **decode latency** (overlapped sampling & suffix drafting), **KV capacity** (background compression/prefetch), and **agent task pass rates** (local sandboxes & parallel Best-of-N verification).
  - Decouples multi-hour agent evaluations from fragile external laptops (`thinker` suspend/battery outages).
- **Risks & Mitigations:**
  - **Unified DRAM bandwidth contention during heavy C++/Rust links or `pytest` memory scans:** Mitigated by strict core caps, `QOS_CLASS_BACKGROUND`, and the `engine/state` ITL-regression circuit breaker.
  - **macOS kernel watchdog reboots under memory overcommit:** Mitigated by hard per-sandbox container memory limits preserving **`>= 48–50 GB`** headroom per `256 GB` node (extending `e24b` anti-watchdog invariants).
  - **Security isolation on inference hosts:** Untrusted agent code **MUST** execute inside VM-backed isolation (Apple Virtualization.framework / microVM container runtime) with read-only weight mounts excluded and UDS access restricted by OASP principal ACL ceilings (ADR 0003 §4).
  - **Thermal/power throttling under sustained simultaneous GPU + CPU load:** Mitigated by capping sustained sandbox concurrency on `ms001` (`12` cores) and monitoring Mac Studio die telemetry during Phase 3 qualification.
