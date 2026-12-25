# ADR 0003: Open Agentic Session Protocol (`OASP/1.0-draft`)

> **Architecture Guide:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ARCHITECTURE.zh-CN.md](../ARCHITECTURE.zh-CN.md)  
> **Related ADRs:** [ADR 0001: Dynamic RDMA Networking](0001-rdma-dynamic-networking.md) | [ADR 0002: Stateful Agent–Engine Session Protocol](0002-agent-engine-session-protocol.md)

- **Status:** Draft (`oasp/1.0-draft` — wire contract held open until two independent implementations pass Milestone 1 conformance)
- **Date:** 2026-12-02
- **Scope:** On-premise agentic inference infrastructure — `OminiX-API` (gateway / meta-scheduler), `ominix-ds4f-cluster` (`dsv41-serve`), `OminiX-MLX`, `OminiX-SGLang`, `octos`, and any third-party inference engine or agent runtime adopting OASP.
- **Relationship to ADR 0002:** Evolves the provisional `ominix-inference/v1` control-plane concept into the open `OASP` specification. Existing `/v1/ominix/ws` remains a **protocol translation adapter** (not a URL alias), and `/v1/responses` + `/v1/chat/completions` remain OpenAI compatibility facades lowered onto OASP with explicit retention semantics (§4.4).

---

## 1. Motivation: The Missing Standard in On-Premise Agent Infrastructure

The open agentic ecosystem has converged on interoperable standards for three of its four boundaries, while leaving the most performance-critical on-premise boundary unstandardized:

| Boundary | Emerging Open Standard | Role |
|---|---|---|
| Agent ↔ UI | **OUP / AG-UI** | Streaming UI surfaces, approvals, session replay |
| Agent ↔ Tools | **MCP** | Tool discovery, sandboxed execution, resources |
| Agent ↔ Agent | **A2A** | Cross-agent delegation and task handoff |
| **Agent ↔ Inference Engine** | **OASP (`oasp/1.0-draft`)** *(this ADR)* | **Shared KV context trees, priority/deadline/preemptive scheduling, correlated task groups, multimodal GPU arbitration, closed-loop telemetry** |

### Why Neither Chat Completions Nor OpenAI Responses API Is Sufficient

Stateless `/v1/chat/completions` and stateful `/v1/responses` were designed for **cloud, multi-tenant, untrusted-client RPC**. When the operator owns both the agent orchestrator and the inference cluster (Apple Silicon RDMA clusters, local workstations, private CUDA/Ascend racks), cloud RPC semantics hit five structural walls:

1. **No Task Queue, Priority, Deadline, or Workload-Class Semantics:** An inference engine cannot distinguish a deadline-critical interactive user turn (TTFT `< 300 ms`), a 16-token routing classifier (`SJF` fast lane, no KV write), a 1-of-8 subagent barrier branch (straggler-sensitive), or a 32K background compaction job (preemptible, idle backfill only).
2. **Opaque Linear Transcripts (`previous_response_id`) ≠ Explicit Shared Context Trees:** Modeling shared repositories, tool schemas, and multi-agent dossiers as fake empty responses (`generate: false`) fails once agents need first-class `Context` handles—explicit prefix trees, exact engine token counts, TTL pinning, proactive `L1 → L1.5` demotion during tool waits, and pre-return prefetching.
3. **No Chunk-Level Preemption or Pause/Resume:** Hard `cancel` discards completed prefill compute. On-premise engines need pause-at-chunk and checkpoint-and-yield preemption so an interactive turn can preempt a long background prefill at the next chunk boundary (`~40–350 ms`) without discarding its work.
4. **No Correlated Group / DAG Primitives:** Multi-agent fan-out (`barrier`, `quorum(k)`, `race`, Tree-of-Thoughts, Best-of-N) needs explicit membership boundaries (`expected_members` / `group.seal`), single-flight shared-prefix admission, automatic straggler priority elevation, and microsecond in-engine cancellation of losing siblings.
5. **No Unified Multimodal Hardware Arbitration:** On unified-memory Apple Silicon and local GPU nodes, an interactive voice pipeline (`ASR` → `LLM` → `TTS`) competes for the exact same GPU and memory pool as background coding subagents or embedding jobs. Text-only cloud APIs cannot arbitrate cross-modality contention.

---

## 2. Core Architectural Decisions

### Decision 1: Unified Multimodal Contract from Day 1, LLM-First Rollout

OASP defines a **single unified `Task` + `Schedule` + `Group` + `Telemetry` model** across modalities (`llm`, `vlm`, `asr`, `tts`, `embed`), while prioritizing **LLM interoperability & co-scheduling (KV trees, idempotent task submission, bounded replay, priority/EDF queues, preemption, groups)** as the Phase 1 implementation target.

- `modality` defaults to `"llm"` so pure-LLM engines and clients pay zero schema overhead.
- VLM, ASR, TTS, and Embedding engines plug into the exact same scheduling & telemetry envelope in Phase 3.

### Decision 2: Local-Network-First Transport, Idempotency & Bounded Durability

OASP uses JSON-RPC 2.0 at the message layer and is optimized for **same-host IPC and local RDMA/LAN networks**:

| Deployment Scope | Primary Binding | Wire Framing & Optimizations |
|---|---|---|
| **Same-host** *(agent + engine/API on one box)* | **Unix Domain Socket** (`unix:///run/ominix/oasp.sock` or `~/.ominix/oasp.sock`, mode `0600` or `0660`) | Single-line compact **JSON-RPC 2.0 NDJSON** (`\n`-delimited); `< 150 µs` hop latency, zero TCP/TLS overhead, OS peer credential identity via `SO_PEERCRED` |
| **LAN / Cluster** *(agent host ↔ GPU/Mac cluster)* | **Persistent WebSocket** (`ws://<host>/v1/oasp/ws` or `wss://...`) | `TCP_NODELAY`, multiplexed single socket; JSON-RPC 2.0 text frames + optional **binary frames** for raw audio/image payloads |
| **Zero-copy local media** *(ASR/TTS/VLM, Phase 3)* | Local reference URIs inside JSON-RPC params | `shm://<name>?len=<bytes>` (POSIX shared memory) or `file://<abs_path>` (allowlisted dir) or WebSocket binary frame correlation (`blob_id`) |
| **External / Legacy Compatibility** | HTTP + WS `/v1/responses`, HTTP `/v1/chat/completions`, WS `/v1/ominix/ws` | Thin protocol translation adapters (§4.4) |

#### Submission Idempotency & Durability Matrix

To prevent duplicate generations or silent state drift across disconnects and restarts, OASP separates **socket disconnect survival** from **process restart survival**:

| Object / State | Survives Socket Disconnect? | Survives Engine Process Restart? | Client Recovery Contract |
|---|---|---|---|
| Active/recent `task_id` & bounded event buffer | **Yes** (retained for `replay_ttl_ms`, default `300_000 ms`, capped at `replay_capacity_events`, default `2_048`) | **No** (new `engine_epoch_id` advertised in `oasp/hello`) | Reconnect and call `task.attach(task_id, after_seq)`; if `-32013 replay_cursor_expired` or new `engine_epoch_id`, treat stream as truncated/reset |
| `idempotency_key` deduplication entries | **Yes** (retained for `idempotency_ttl_ms`, default `900_000 ms`) | **No** | Retrying `task.submit`, `ctx.fork`, or `group.create` with the same `(principal_id, idempotency_key)` returns the **exact original handle** without creating duplicate work |
| In-memory `ctx_id` (L1 / L1.5) & `group_id` | **Yes** | **No** (handle table resets on new `engine_epoch_id`) | Rebuild `ctx_id` via `ctx.fork`; if underlying content matches L2 disk KV prefix index, engine automatically restores L2 (`kv_tier: "l2_striped_ssd"`) |
| L2 NVMe content-addressed KV entries | **Yes** | **Yes** (re-indexed at startup) | Automatically hit on subsequent `ctx.fork` / `task.submit` with identical token prefix |

**Atomic Replay-to-Live Handoff (`task.attach`):** When a client calls `task.attach(task_id, after_seq)`:
1. The server acquires the task lock once, validates `after_seq` against `earliest_retained_seq`:
   - If `after_seq > 0 && after_seq + 1 < earliest_retained_seq` (or `after_seq == 0 && earliest_retained_seq > 1`), the server returns **`-32013 replay_cursor_expired`** with `data: { "earliest_seq": ..., "latest_seq": ... }`.
2. Otherwise, the server registers the connection as a live subscriber with filter `min_live_seq = latest_seq` **before** releasing the lock, snapshots retained events in `(after_seq, latest_seq]`, sends the `task.attach` JSON-RPC result, replays the snapshot in order, and then forwards live events with `seq > latest_seq`. This guarantees **zero gaps and zero duplicates** across the handoff.

### Decision 3: Engine-Native Scheduler + Thin Cluster Meta-Scheduler (Split Control Plane)

```mermaid
flowchart TB
  subgraph Agents["Agent Runtimes (Octos, OminiX-Agent, OpenClaw, Custom Swarms)"]
    Orch["Agent Orchestrator / Fleet\n(declares intent: ctx tree, class, priority, deadline, groups)"]
    SDK["External OpenAI / LangGraph / Codex Clients"]
  end

  subgraph GW["OminiX-API — Cluster Meta-Scheduler, Auth & Compatibility Adapters"]
    Facade["Compatibility Adapters\n(/v1/responses, /v1/chat/completions, /v1/ominix/ws)"]
    Meta["OASP Meta-Scheduler\n- Principal auth, handle ACLs, privilege ceilings\n- KV-locality placement (kv/residency)\n- Cross-replica & cross-modality arbitration"]
    Facade --> Meta
  end

  subgraph Engines["Engine-Native OASP Schedulers (Sub-ms Hardware Control)"]
    DS4F["dsv41-serve (4x Mac RDMA)\nPriority/EDF + Starvation Floor + Chunk Preemption\nL1 GPU / L1.5 TB5 RAM / L2 NVMe"]
    MLX["OminiX-MLX Local\nUnified Apple Silicon Queue\n(LLM + VLM + ASR + TTS)"]
    SG["OminiX-SGLang / vLLM / llama.cpp\nRadix/Paged KV + Priority Queue"]
  end

  Orch <-->|"OASP/1.0-draft (UDS / WS)"| Meta
  SDK <-->|"HTTP / WS"| Facade
  Meta <-->|"OASP/1.0-draft (UDS / LAN WS)"| DS4F
  Meta <-->|"OASP/1.0-draft (in-proc / UDS)"| MLX
  Meta <-->|"OASP/1.0-draft (UDS / LAN WS)"| SG
```

- **Inference Engines** own sub-millisecond hardware mechanics: priority/EDF queue ordering, starvation-free floors, chunk-level prefill preemption, L1/L1.5/L2 KV slab tiering, single-flight prefix coalescing, and TP/RDMA collectives.
- **`OminiX-API` (Meta-Scheduler)** owns principal authentication & scheduling privilege ceilings, cross-replica placement (`kv/residency` + `engine/state`), cross-modality GPU arbitration, multi-replica group coordination, and compatibility adapters.

### Decision 4: Ownership, Tenancy & Scheduling Privilege Model

Because handles (`ctx_id`, `task_id`, `group_id`) are cluster-scoped and direct engine access may bypass the gateway on single-host setups, OASP enforces an explicit **Principal & Ceiling Model** at every listener:

1. **Principal Resolution:**
   - **Gateway WS/HTTP:** derived from authenticated Bearer token / mTLS subject (`token:<id>`) or `"local-default"` when running in single-tenant loopback mode.
   - **Same-host UDS:** derived automatically from OS kernel peer credentials (`SO_PEERCRED` → `unix:uid:<uid>`), with socket filesystem permissions restricted to `0600` (owner-only) or `0660` (trusted service group). Direct engine sockets MUST bind loopback/UDS-only; LAN exposure requires `OminiX-API` or an authenticated TLS reverse proxy.
2. **Handle Ownership & ACLs:**
   - Every `ctx_id`, `task_id`, and `group_id` records `owner_principal_id` plus an optional explicit `acl: { "share_with": ["principal_b"] }` (e.g. a coordinator sharing a warmed `ctx_id` with worker subagents).
   - Cross-principal `inspect`, `pin`, `unpin`, `hint`, `drop`, `attach`, `cancel`, `reprioritize`, `seal`, or `status` returns **`-32003 permission_denied`** unless the caller is the owner, listed in `acl.share_with`, or holds the `oasp.admin` role.
3. **Scheduling & KV Privilege Ceilings:**
   - Each principal carries server-configured ceilings: `max_class`, `max_priority` (`0..=255`), `max_pinned_tokens`, `max_concurrent_tasks`, and `clamp_or_reject` (`"clamp"` default, or `"reject"` → `-32003`).
   - Whenever a request exceeds the principal's ceiling under `"clamp"`, the server enforces the ceiling and echoes the actual granted **`effective_schedule`** (`{ class, priority, preemptible, clamped: true }`) in the `task.submit` response so orchestrators never operate under false assumptions.

### Decision 5: Progressive Conformance Profiles & Interoperability Milestone 1

| Profile ID | Scope | Minimum Requirement |
|---|---|---|
| `oasp.core.v1` **(L0 — Milestone 1)** | `oasp/hello` (with `engine_epoch_id`, replay bounds), `ctx.fork/inspect/drop`, `task.submit` (with `idempotency_key`), `task.cancel`, `task.attach` (bounded replay + `-32013`), exact `token_count`, streaming `task/event` | First interoperability target with machine-checked Phase 1 JSON-RPC conformance fixtures (~500 LOC adapter for any engine) |
| `oasp.sched.v1` **(L1)** | `schedule.class`, `priority`, `ttft_deadline_ms` + `completion_deadline_ms`, `task.reprioritize`, `ctx.pin/hint`, `preemption_mode: "pause_in_slot"` (or `"checkpoint_l15"`), starvation-free floor, `engine/state` push | Co-scheduling target for `dsv41-serve`, `OminiX-API`, `OminiX-SGLang`, `octos` |
| `oasp.group.v1` **(L1)** | `group.create` (`expected_members` or `group.seal`), `group.status`, `group.cancel`, `all` / `quorum(k)` / `race`, impossible-quorum `group.failed`, `straggler_boost`, single-flight prefix coalescing | Multi-agent fan-out & speculative branch swarms |
| `oasp.cluster.v1` **(L2)** | Multi-replica `kv.locate` / `kv/residency` push, replica-affinity placement, `task.pause`/`resume` with `Op::CheckpointReading` | Multi-node Apple Silicon RDMA & multi-GPU racks |
| `oasp.multimodal.v1` **(L2)** | `modality: vlm \| asr \| tts \| embed`, binary WS frames / `shm://` media refs, cross-modality GPU arbitration | Unified multimodal on-prem servers (`OminiX-API`) |
| `oasp.ctx.compose.v1-exp` *(Experimental)* | Non-prefix modular block composition (`ctx.compose([ctx_a, ctx_b])`) | **Experimental only:** RoPE rebasing adjusts positions, but arbitrary non-prefix KV reuse also requires selective cross-block attention recomputation (see CacheBlend, [arXiv:2405.16444](https://arxiv.org/abs/2405.16444)) to preserve accuracy |

---

## 3. OASP Wire Specification (`oasp/1.0-draft`)

All control messages use **JSON-RPC 2.0** (`"jsonrpc": "2.0"`):
- **Requests** carry `"id"`, `"method"`, `"params"` and receive a matching `"result"` or `"error"`.
- **Notifications** omit `"id"` (`task/event`, `group/event`, `engine/state`, `kv/residency`; client hints like `ctx.hint` may also be sent as notifications).

### 3.1 Connection Handshake (`oasp/hello`)

**Client → Server:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "oasp/hello",
  "params": {
    "protocol": "oasp/1.0-draft",
    "client": {"name": "octos", "version": "2.2.0"},
    "profiles": ["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1"],
    "binary_transports": ["ws_binary", "file_ref"],
    "telemetry": {"engine_state_interval_ms": 500, "kv_residency_push": true}
  }
}
```

**Server → Client:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "protocol": "oasp/1.0-draft",
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "principal_id": "unix:uid:501",
    "server": {"name": "ominix-api", "version": "1.2.0"},
    "accepted_profiles": ["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1"],
    "limits": {
      "replay_capacity_events": 2048,
      "replay_ttl_ms": 300000,
      "idempotency_ttl_ms": 900000,
      "max_class": "interactive",
      "max_priority": 255
    },
    "models": [
      {
        "id": "deepseek-v41",
        "modality": "llm",
        "context_window": 131072,
        "kv_tiers": ["l1", "l1.5", "l2"],
        "preemption_modes": ["pause_in_slot"],
        "supports_constraints": []
      }
    ],
    "engine_state": {
      "ts_ms": 1796256800123,
      "replicas": [
        {
          "id": "ds4f-0",
          "models": ["deepseek-v41"],
          "active_slots": 0,
          "max_slots": 8,
          "prefill_queue_tokens": 0,
          "starvation_policy": "wrr_floor",
          "preemption_mode": "pause_in_slot",
          "overload": false
        }
      ]
    }
  }
}
```

---

### 3.2 Primitive 1: `Context` (`ctx/*`) — Prefix-Tree Virtual Memory

| Method | Required Params | Optional Params | Returns |
|---|---|---|---|
| `ctx.fork` | `items` *(or `parent_ctx_id`)* | `idempotency_key`, `parent_ctx_id`, `model`, `tools`, `instructions`, `reasoning_effort`, `warm` (`"eager" \| "lazy" \| "none"`), `pin` (`{tier, ttl_ms}`), `semantic_boundaries`, `acl` (`{share_with: [...]}`), `metadata` | `{ ctx_id, parent_ctx_id, owner_principal_id, token_count, cached_tokens, tier, replica_id, semantic_checkpoint }` |
| `ctx.hint` | `ctx_id`, `state` (`"active" \| "tool_wait" \| "prefetch" \| "cold"`) | `eta_ms`, `target_tier` | `{ ok, ctx_id, current_tier }` |
| `ctx.pin` | `ctx_id`, `ttl_ms` | `tier` (`"l1" \| "l1.5" \| "l2"`) | `{ ok, ctx_id, tier, pinned_until_ms }` |
| `ctx.unpin` | `ctx_id` | — | `{ ok, ctx_id }` |
| `ctx.inspect` | `ctx_id` | — | `{ ctx_id, parent_ctx_id, owner_principal_id, model, token_count, tier, replica_id, pinned_until_ms, children_count, created_at_ms }` |
| `ctx.drop` | `ctx_id` | `cascade` (`bool`, default `false`) | `{ deleted, dropped_ids, freed_tokens_est }` |
| `ctx.compose` *(Experimental)* | `blocks: [ctx_id, ...]`, `model` | `warm`, `pin`, `recompute_ratio` | `{ ctx_id, token_count, tier, replica_id }` |

**Semantics:**
- **Exact tokenization:** `ctx.fork` returns the engine's exact `token_count`.
- **Boundary-safe eager warm-up:** When `warm: "eager"` prefills KV without decode, engines MUST trim any trailing BPE merge boundary token so child forks achieve `>99%` exact token prefix matches.
- **Idempotency:** Retrying `ctx.fork` with the same `(principal_id, idempotency_key)` returns the existing `ctx_id` without re-warming.

---

### 3.3 Primitive 2: `Task` (`task/*`) — Priority, Deadlines & Preemption

#### `task.submit` Request Schema
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "task.submit",
  "params": {
    "idempotency_key": "req-9b2f7c10-6a8d-4f19-8a31-2f109840c001",
    "modality": "llm",
    "model": "deepseek-v41",
    "ctx_id": "ctx_91",
    "delta": [
      {"type": "function_call_output", "call_id": "call_1", "output": "{\"q4_arr\":\"$48.2M\"}"}
    ],
    "group_id": "grp_7",
    "schedule": {
      "class": "agent",
      "priority": 160,
      "ttft_deadline_ms": 1500,
      "completion_deadline_ms": 12000,
      "deadline_policy": "drop_if_missed",
      "preemptible": true,
      "preemption_mode": "pause_in_slot"
    },
    "cache": {
      "read": true,
      "write": true,
      "pin_ttl_ms": 60000,
      "on_complete": "keep"
    },
    "generation": {
      "max_output_tokens": 1024,
      "temperature": 0.0,
      "reasoning_effort": "none",
      "tools": [],
      "output_constraint": null
    }
  }
}
```

**Immediate Admission Response:**
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "result": {
    "task_id": "tsk_1042",
    "replica_id": "ds4f-0",
    "state": "queued",
    "deduplicated": false,
    "effective_schedule": {
      "class": "agent",
      "priority": 160,
      "preemptible": true,
      "clamped": false
    },
    "estimated_ttft_ms": 185
  }
}
```

#### Exact Deadline Semantics
All deadline clocks start at **server receipt time (`t_received`)** of `task.submit`:
- **`ttft_deadline_ms`** *(alias `deadline_ms` when omitted)*: targets **first token emitted (or prefill completion)**. Checked **pre-admission** against `est_queue_wait_ms + est_prefill_ms`. Under `deadline_policy: "drop_if_missed"`, unachievable tasks fail fast with `task.deadline_missed` (`-32020`) before consuming any slot.
- **`completion_deadline_ms`**: targets **terminal task completion**. Checked pre-admission AND post-admission:
  - `deadline_policy: "best_effort"`: used for EDF slack boosting only; never aborts an already-admitted task.
  - `deadline_policy: "drop_if_missed"`: sheds pre-admission if unachievable, but once admitted lets generation finish cleanly.
  - `deadline_policy: "abort_if_missed"`: sheds pre-admission AND aborts mid-generation at the next chunk/decode step if `now > t_received + completion_deadline_ms` (`task.deadline_missed` with `phase: "decode"`).

#### Workload Classes (`schedule.class`) & Defaults

| `class` | Default Priority Band | Default `preemptible` | Default `cache.write` | Intended Workload & Engine Policy |
|---|---|---|---|---|
| `interactive` | `220` (`200–255`) | `false` | `true` | Active user chat / live voice turn. Preempts `batch`/`background` prefills at chunk boundaries; pins L1 KV. |
| `control` | `190` (`170–199`) | `false` | `false` | Tiny routers, guardrails, tool-selector classifiers (`max_output_tokens <= 64`). SJF fast lane; no KV writes. |
| `agent` | `140` (`110–169`) | `false` *(default)* | `true` | Autonomous multi-turn tool loop. Cooperative L1 ↔ L1.5 tiering via `ctx.hint(tool_wait)`. |
| `batch` | `80` (`40–109`) | `true` | `true` *(shared prefix)* | Parallel subagent fan-out, map-reduce, Best-of-N. Eligible for group prefix coalescing and `straggler_boost`. |
| `background` | `20` (`0–39`) | `true` | `false` | Context compaction, memory extraction, evals. Yields immediately to higher classes, protected from indefinite starvation by the starvation floor (§4.1). |

#### Mid-Flight Task Control Methods

| Method | Params | Effect |
|---|---|---|
| `task.reprioritize` | `task_id`, `class?`, `priority?`, `ttft_deadline_ms?`, `completion_deadline_ms?` | Dynamically promotes/demotes a queued or running task (subject to principal ceilings). |
| `task.cancel` | `task_id`, `reason?` | Immediately aborts queued, prefilling, or decoding task and releases GPU slots. |
| `task.attach` | `task_id`, `after_seq` | Bounded replay + atomic live stream handoff; returns `-32013 replay_cursor_expired` if `after_seq` fell outside the retained ring buffer. |
| `task.pause` / `task.resume` *(L2)* | `task_id`, `keep_kv: "l1.5" \| "drop"` | Explicit mid-decode suspension using `Op::CheckpointReading` / `Op::DemoteRam` across TP ranks. |

---

### 3.4 Primitive 3: `Group` (`group/*`) — Explicit Membership Boundaries & DAG Policies

| Method | Params | Returns |
|---|---|---|
| `group.create` | `policy` (`"all" \| {"quorum": k} \| "race"`), `expected_members?` (`u32 >= 1` or `null` for open-until-sealed), `idempotency_key?`, `shared_ctx_id?`, `straggler_boost?` (`bool`), `max_concurrency?`, `deadline_ms?`, `default_schedule?`, `cancel_on_fail?` (`bool`, default `true`), `acl?` | `{ group_id, policy, expected_members, sealed, shared_ctx_id }` |
| `group.seal` | `group_id` | `{ group_id, sealed: true, total_members, state }` — closes membership; immediately evaluates `all` satisfaction, `straggler_boost`, or impossible-quorum failure |
| `group.status` | `group_id` | `{ group_id, policy, state, expected_members, sealed, total, active, completed, failed, cancelled, winner_task_ids }` |
| `group.cancel` | `group_id`, `reason?` | `{ group_id, state: "cancelled", cancelled_task_ids }` |

**Deterministic Membership & Termination Rules:**
1. **No premature `all` satisfaction:** A group with `expected_members: N` becomes sealed automatically when the `N`-th task is submitted; a group with `expected_members: null` remains **open** until `group.seal(group_id)` is called. Neither `policy: "all"` satisfaction nor `straggler_boost` may fire while the group is still open!
2. **Late submissions rejected:** Submitting a task to a sealed, satisfied, failed, or cancelled group (or past `expected_members`) returns **`-32014 group_closed`**.
3. **Impossible quorum (`group.failed`):** For `quorum(k)` (and `all`, where `k = expected_members` or `sealed_total`), once the group is sealed/fixed, if `completed + active < k`, the group immediately transitions to terminal **`failed`**, emits `group/event { "type": "group.failed", "reason": "quorum_unreachable", "completed": ..., "required": k }`, and cancels remaining active members when `cancel_on_fail == true`.
4. **Satisfied `race` / `quorum(k)`:** Can satisfy **even before sealing** the moment `completed >= k` (for `race`, `k = 1`); the engine marks the group `satisfied` (closing it to late submissions with `-32014`), cancels all remaining active members in-process, and emits `group/event { "type": "group.satisfied", "winner_task_ids": [...], "cancelled_task_ids": [...] }`.

---

### 3.5 Primitive 4: Closed-Loop `Telemetry` & Lifecycle Stream

```mermaid
stateDiagram-v2
  [*] --> queued: task.submit
  queued --> deadline_missed: est_ttft > ttft_deadline_ms (drop_if_missed)
  queued --> cancelled: task.cancel / group.cancel / race lost
  queued --> admitted: scheduler picks task
  admitted --> kv_restoring: L1.5/L2 prefix hit
  admitted --> prefilling: L1 hit or cold
  kv_restoring --> prefilling
  prefilling --> preempted: higher-priority arrival (chunk boundary)
  prefilling --> generating: prefill complete
  preempted --> prefilling: high-priority burst cleared (pause_in_slot)
  generating --> deadline_missed: completion_deadline_ms (abort_if_missed)
  generating --> completed: EOS / stop / max_tokens / tool_calls
  generating --> cancelled: task.cancel / race lost
  prefilling --> failed: engine error
  generating --> failed: engine error
  completed --> [*]
  cancelled --> [*]
  deadline_missed --> [*]
  failed --> [*]
```

#### `engine/state` Push
```json
{
  "jsonrpc": "2.0",
  "method": "engine/state",
  "params": {
    "ts_ms": 1796256800123,
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "replicas": [
      {
        "id": "ds4f-0",
        "models": ["deepseek-v41"],
        "active_slots": 3,
        "max_slots": 8,
        "prefill_queue_tokens": 18400,
        "starvation_policy": "wrr_floor",
        "preemption_mode": "pause_in_slot",
        "estimated_ttft_ms": {
          "interactive": 190,
          "control": 210,
          "agent": 420,
          "batch": 1450,
          "background": 6200
        },
        "kv_occupancy": {"l1_entries": 12, "l1_tokens": 184000, "l1_pct": 1.3, "l15_entries": 4, "l2_entries": 184},
        "counters": {"preemptions_total": 1, "deadlines_dropped_total": 1, "cancellations_total": 2, "starvation_promotions_total": 0},
        "overload": false
      }
    ]
  }
}
```

#### `kv/residency` Notification
```json
{
  "jsonrpc": "2.0",
  "method": "kv/residency",
  "params": {
    "ctx_id": "ctx_91",
    "replica_id": "ds4f-0",
    "prev_tier": "l1",
    "tier": "l1.5",
    "token_count": 14208,
    "ts_ms": 1796256802400
  }
}
```

### 3.6 Standard Error Codes

| Code | Name | Meaning & Recommended Client Action |
|---|---|---|
| `-32003` | `permission_denied` | Caller principal does not own handle / lacks ACL or scheduling privilege |
| `-32010` | `ctx_not_found` | `ctx_id` evicted, unknown, or lost across `engine_epoch_id` restart |
| `-32011` | `task_not_found` | `task_id` unknown or expired past `replay_ttl_ms` |
| `-32012` | `group_not_found` | `group_id` unknown |
| `-32013` | `replay_cursor_expired` | `after_seq` fell behind `earliest_retained_seq`; `data` carries `{earliest_seq, latest_seq}` |
| `-32014` | `group_closed` | Late `task.submit` to a sealed, satisfied, failed, or cancelled group |
| `-32020` | `deadline_unachievable` | `ttft_deadline_ms` or `completion_deadline_ms` missed under `drop_if_missed` / `abort_if_missed` |
| `-32021` | `overloaded_shed` | Engine memory/slot guard active; back off or route elsewhere |
| `-32022` | `context_window_exceeded` | `token_count + max_output_tokens > context_window`; trigger compaction |
| `-32030` | `modality_unsupported` | Model/worker does not support requested `modality` |
| `-32031` | `constraint_invalid` | Malformed `output_constraint` schema/grammar |
| `-32040` | `preempted_unrecoverable` | Preempted task's checkpoint was evicted under memory pressure |

---

## 4. Reference Engine Scheduler, DS4F Preemption & Migration Adapters

### 4.1 Priority + EDF + Starvation-Free Floor

Inside `dsv41-serve` (and any L1-conformant engine), waiting tasks are ordered by:
1. **Admission deadline gate (`drop_if_missed` / `abort_if_missed`):** If `est_queue_wait_ms + est_prefill_ms > remaining_ttft_deadline_ms` (or `> remaining_completion_deadline_ms`), fast-fail with `-32020` before consuming any slot.
2. **Starvation-Free Floor (`starvation_policy: "wrr_floor"`):** Under sustained 100% `interactive` traffic, purely class-capped aging starves `batch`/`background` indefinitely. Engines implementing `wrr_floor` track `starvation_ms` (default `10_000 ms`, configurable via `DSV41_STARVATION_MS`): whenever a waiting task has waited `>= starvation_ms` without admission and no starvation promotion occurred in the last admission window, it receives one **guaranteed floor promotion** above the normal class cap (incrementing `counters.starvation_promotions_total`). Operators who explicitly want strict priority may set `starvation_ms = 0` (`starvation_policy: "strict_priority"`, advertised in `engine/state`).
3. **Effective Priority Scoring:**
   $$\text{eff\_prio}(t) = \min\!\Big(\text{cap}(t),\; t.\text{priority} + \Delta_{\text{straggler}}(t) + \Delta_{\text{slack}}(t) + \lfloor \text{wait\_s}(t) \cdot 2 \rfloor\Big)$$
   where $\text{cap}(t) = 255$ if $t.\text{priority} \ge 200$ else $199$ (overridden to $255$ only when the starvation floor triggers). Ties break by shortest uncached prompt (`SJF`) for `control`, L1 KV locality, and FIFO.

### 4.2 Honest DS4F Preemption Architecture (`pause_in_slot` vs. `checkpoint_l15`)

In `dsv41-serve`, completed prefix KV entries live in `Engine::cache` (`HashMap<u64, Session>`, moved by `Op::DemoteRam` / `Op::PromoteRam`), whereas partial chunked prefills live in a **separate slot map** (`Engine::reading: HashMap<i32, Session>`). OASP therefore cleanly separates two preemption modes:

1. **Phase 1 — `preemption_mode: "pause_in_slot"` (Zero New TP Ops, Implemented in `e26`):**
   - Preemptible `batch`/`background` prompts longer than `preempt_chunk` (default `4,096` tokens) execute via lockstep `Op::ReadPart` with `last_defers: false`.
   - Between chunks, if a higher-priority task arrives (`eff_prio >= rd.prio + 30`), `dsv41-serve` admits it immediately into any free slot `k != rd.slot`, emits `oasp.preempted`, and pauses `rd` in `Engine::reading[rd.slot]` while higher-priority turns decode at full speed (`0` prefill stalls, `0` wasted prefill compute).
   - Tradeoff: holds 1 of `N` slots (`1/8`) while paused.
2. **Phase 2 — `preemption_mode: "checkpoint_l15"` (Full 8/8 Slot Reclamation):**
   - Requires a dedicated lockstep TP operation across all ranks:
     - `Op::CheckpointReading { slot: i32, to_entry: u64 }` — moves `self.reading.remove(&slot)` into `self.cache[to_entry]` and immediately invokes `Op::DemoteRam { entry: to_entry }` (freeing the slot AND 75% L1 RAM/node!).
     - `Op::RestoreReading { from_entry: u64, slot: i32 }` — promotes `from_entry` back into `self.reading[slot]` on resume.
   - Engines advertise which modes they actually support in `oasp/hello` (`models[].preemption_modes`).

### 4.3 Unified Multimodal Arbitration in `OminiX-API` (Phase 3)

On single-Mac Apple Silicon deployments, `OminiX-API` serializes all Metal GPU work through one dedicated inference thread (`src/inference/thread.rs`). Replacing its FIFO `mpsc` channel with an OASP Priority + Deadline Queue enables interactive voice pipelines (`ASR(interactive)` → `LLM(interactive)` → `TTS(interactive)`) to preempt queued `LLM(background)` or `Embed(background)` work on the same unified memory pool.

### 4.4 Protocol Migration Adapters & OpenAI Facade Retention Matrix

1. **Dedicated ADR 0002 Adapter (`/v1/ominix/ws`):**
   - `/v1/ominix/ws` speaks ADR 0002 (`engine/hello`, `response.create`, `session/hint`) and **MUST NOT** be aliased directly to `/v1/oasp/ws`. It remains mounted as a dedicated protocol translation adapter during the deprecation window, translating ADR 0002 calls into OASP primitives internally.
2. **OpenAI `/v1/responses` Facade Mapping (`response_id ↔ ctx_id` & `store × cache.write`):**
   - When `store: true`, the adapter maintains a 1:1 bijection between the public `response_id` (transcript/output anchor for `previous_response_id` & `DELETE /v1/responses/{id}`) and its backing `ctx_id`.
   - **`store` (transcript/handle durability) and `cache.write` (KV prefix-slab persistence) are orthogonal axes:**

| Responses `store` | `x_ominix_cache.cache_retention` | OASP Lowering | Handle (`previous_response_id`) | KV Slab Write (`L1/L1.5/L2`) |
|---|---|---|---|---|
| `true` *(default)* | `"default"` *(default)* | `task.submit(cache: {read: true, write: true})` → keep `ctx_id` | Persisted (`200` on follow-up) | Written to KV tiers |
| `true` | `"none"` | `task.submit(cache: {read: true, write: false})` → keep transcript-only anchor | Persisted (`200`, replays logically) | Skipped (no KV slab pollution) |
| `false` | `"default"` | `task.submit(cache: {read: true, write: true, on_complete: "drop"})` | Not persisted (`404` on follow-up) | Written to KV prefix cache for implicit reuse *(or skipped if engine treats `store:false` as no-cache)* |
| `false` | `"none"` | `task.submit(cache: {read: true, write: false, on_complete: "drop"})` | Not persisted (`404` on follow-up) | Skipped (private ephemeral call) |
| `generate: false` | `"default"` | `ctx.fork(warm: "eager")` | Persisted (`resp_id` ↔ `ctx_id`) | Warmed into L1 (boundary-trimmed) |

---

## 5. Phased Implementation Plan & Interoperability Milestones

### Phase 1 — Milestone 1 Interop, Conformance Fixtures & Engine Co-Scheduling (`OminiX-API` + `dsv41-serve`)
1. **Milestone 1 Core Interop + Conformance Suite:** Ship machine-checked JSON-RPC fixtures (`tests/oasp_conformance.json`) verifying `oasp/hello` (`engine_epoch_id`, limits), `ctx.fork/inspect/drop(cascade)` with `idempotency_key`, `task.submit` deduplication, `task.cancel`, bounded replay `task.attach` + `-32013 replay_cursor_expired`, principal ownership `-32003`, and `group.create` (`expected_members` / `group.seal` / `-32014 group_closed` / impossible-quorum `group.failed`).
2. **Engine Co-Scheduling in `dsv41-serve` (`e26`+):** Priority/EDF queue + `wrr_floor` starvation prevention, `ttft_deadline_ms` + `completion_deadline_ms` (`drop_if_missed` / `abort_if_missed`), `pause_in_slot` chunk preemption, cooperative cancellation, live atomic reprioritization, and `/v1/oasp/state`.
3. **Gateway Runtime in `OminiX-API`:** Same-host UDS (`SO_PEERCRED` principal) + LAN `WS /v1/oasp/ws`, keeping `/v1/ominix/ws` as a separate ADR 0002 adapter.

### Phase 2 — Agent Runtime (`Octos`), `Op::CheckpointReading` & Multi-Replica Placement
1. Add lockstep `Op::CheckpointReading` / `Op::RestoreReading` + engine-level `ctx.hint` (`Op::DemoteRam` / `Op::PromoteRam` / `Op::PrefetchDisk`) and `ctx.pin` LRU protection in `dsv41-serve`.
2. Add native `OaspProvider` in `octos-llm` (UDS / WS, workload classes, `ctx.hint` around tool calls, `group.create`/`group.seal` for `octos-swarm`, exact `token_count`).
3. Wire `OminiX-API` meta-scheduler placement across `2× TP2` / `4× TP1` replicas using `kv/residency` + `engine/state` + `deadline_policy: "downgrade"`.

### Phase 3 — Unified Multimodal Arbitration & Standalone Open Spec
1. Upgrade `OminiX-API`'s local MLX inference queue (`src/inference/thread.rs`) to OASP priority/deadline scheduling across `llm`, `vlm`, `asr`, `tts`, and `embed`, plus binary WS / `shm://` media refs.
2. Freeze `"oasp/1.0"` once at least two independent engines (`dsv41-serve` + `OminiX-MLX` / `OminiX-SGLang` / `llama.cpp`) pass the conformance suite, and publish a standalone `OminiX-ai/oasp` spec & SDK repository.

### Acceptance Benchmarks (Phase 1 Exit Criteria)

| Metric | Stateless Baseline | OASP Target (4-Mac `dsv41-serve` + `OminiX-API`) |
|---|---|---|
| Interactive TTFT during long `background` prefill (10 chunks / ~40K tok) | `> 5,000 ms` (FIFO head-of-line blocking) | **`< 500 ms`** (`pause_in_slot` chunk preemption) |
| Shared-context 4–8× subagent fan-out L1 KV hit rate | `0–20%` (thundering herd) | **`>= 99%`** (`ctx.fork` warm + single-flight coalescing) |
| `race` group sibling decode cancellation | `N-1×` full tail decode | **Cancelled in-engine on next decode step** |
| Same-host UDS control-plane round-trip (`ctx.inspect`) | `~1–3 ms` (HTTP/TCP) | **`< 0.25 ms` p50** |
| Fast-fail latency on unachievable `ttft_deadline_ms` (`drop_if_missed`) | Full queue wait (`> 5 s`) | **`< 50 ms`** (`-32020`) |
