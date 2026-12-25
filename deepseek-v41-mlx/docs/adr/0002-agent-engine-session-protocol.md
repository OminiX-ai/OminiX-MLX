# ADR 0002: Stateful Agent–Engine Session & Co-Scheduling Protocol (`ominix-inference/v1`)

> **Architecture Guide:** [ARCHITECTURE.md](../ARCHITECTURE.md) | [ARCHITECTURE.zh-CN.md](../ARCHITECTURE.zh-CN.md)  
> **Related ADRs:** [ADR 0001: Dynamic RDMA Networking](0001-rdma-dynamic-networking.md) | [ADR 0003: Open Agentic Session Protocol (`OASP/1.0`)](0003-open-agentic-session-protocol.md)

- **Status:** Proposed
- **Date:** 2026-12-02
- **Scope:** `ominix-ds4f-cluster` (`dsv41-serve` + multi-replica `2× TP2` / `4× TP1` gateway) and open-source coding-agent runtimes, specifically **`octos-org/octos`** (`octos-llm`, `octos-fleet`, `octos-swarm`, OUP)

---

## 1. Context & Problem Statement

On-premise coding-agent clusters running multi-subagent swarms (e.g., 10–40 concurrent Octos peers or 20–40 slide parallel generation workloads on `e24b` `2× TP2`) expose fundamental structural mismatches in the stateless OpenAI `/v1/chat/completions` API.

### 1.1 Empirical Bottlenecks Observed in Production Agent Fleets

Combined evidence from the **OminiX Agent Report** (Nov 2026, SGLang + DeepSeek-V4.1-Flash + Octos 2.1.0-rc.1) and our own **`e24` / `e24b`** 4× Mac Studio M5 Ultra benchmarks shows that **the stateless Chat API is the bottleneck not because of HTTP/JSON parsing (~0.5 ms), but because of information loss**:

1. **Prefill-compute dominance & silent prefix invalidation:** Real agent traffic exhibits a ~9:1 new-prefill-to-decode ratio (6% of turns with `>20K` new tokens cause 65% of all prefill work). Re-sending 50K–100K tokens as raw text every turn risks retokenization boundary drift and silent in-place history edits (in Octos, `~2.6%` of history-rewriting turns caused `~40%` of all cold prefill tokens).
2. **Cold-start prefill stampede:** Fanning out $N$ sub-agents that share an identical 8K–30K system/repo/deck prefix over `/v1/chat/completions` fires $N$ concurrent requests that miss each other's in-flight prefix cache, multiplying cold prefill by $N\times$.
3. **Blind KV lifecycle management:** When a sub-agent enters a 20–60 s tool call (`pytest`, build, rendering) or finishes permanently, the inference engine cannot tell whether to keep KV hot in L1 RAM, demote it to L1.5 4× TB5-striped RAM (`Op::DemoteRam`, `1.3–3.8 ms`, freeing 75% RAM/Mac), spill to L2 4× striped NVMe, or evict immediately. Hot RAM is wasted until reactive LRU eviction kicks in.
4. **No critical-path scheduling semantics:** Blind engine heuristics fail on long-context agent traffic (`shortest-prefill-first` lost `-25%` completed requests at 48 AgentX sessions; porting foreign `prefill/decode interval=96` degraded p50 TTFT `0.28 → 4.58 s`). Yet without explicit criticality signals (`priority`, `deadline_ms`), critical-path coordinator turns or straggler sub-agents wait behind low-priority background prefills.
5. **No two-way cluster backpressure:** On tightly bounded Apple Silicon slot budgets (`8` slots on `1× TP4`, `16` slots on `2× TP2`), blind fan-out past active slot capacity triggers sharp TTFT cliffs (`12s` on `1× TP4`: p90 TTFT `6,738 ms` vs `612 ms` on `2× TP2`). Orchestrators need live per-replica slot and prefill-queue visibility.

### 1.2 Why Not Plain OpenAI Responses API — and Why Not a Clean-Slate Bespoke Protocol

- **OpenAI Responses API (`POST /v1/responses` + WebSocket mode)** already solves **~70%** of the data-plane problem: stateful `previous_response_id` delta turns, `generate: false` prefix warm-up, implicit copy-on-write `fork()` (multiple turns referencing the same `previous_response_id`), `stream_id` multiplexing, `prompt_cache_key`, and native typed `reasoning` / `function_call` items.
  - **What it still lacks for on-premise co-scheduling (~30%):** No lifecycle/KV-tiering hints (`tool_wait`, `prefetch`, `done`), no explicit scheduling priority/deadline, no server→client replica telemetry push, and no semantic-checkpoint restore feedback.
  - **One cloud trap to avoid:** OpenAI's WebSocket Responses mode binds its in-memory state cache to a **single WebSocket connection**. On an on-premise cluster (`2× TP2`, `peer_handoff`, restart-persistent `e24` L2 NVMe KV), state **must** be keyed by cluster-durable `response_id`, never tied to socket lifetime.
- **Octos (`octos-org/octos @ c73d397`) and `dsv41-serve` (`e24b`) already contain most of the pieces on both sides:**
  - **In Octos:** `OpenAIResponsesProvider` + SHA-256 `Continuations` fallback (`crates/octos-llm/src/openai_responses/`), `PromptCacheContext` (`affinity_key`, `epoch_id`, `stable_prefix_hash`, `semantic_boundaries: Vec<SemanticCheckpointHint>`), `CacheRetention::Default | None`, `LlmProvider::supports_semantic_checkpoint_hints()`, `TokenUsage.semantic_checkpoint: Option<SemanticCheckpointReport>`, `octos-fleet` (deterministic `redb` plan/lease store), `octos-swarm`, and **OUP (`octos-ui/v1alpha1`)** proving single-line JSON-RPC 2.0 over WebSocket/NDJSON with `client_hello` negotiation.
  - **In `dsv41-serve` (`deepseek-v41-mlx/src/serve.rs`):** Zero-copy MLX CoW KV branching (`Op::Admit { from: Option<u64>, keep: Option<u64> }`), lockstep L1.5 TB5-striped RAM (`Op::DemoteRam`, `Op::PromoteRam`, `Op::EvictStripedRam`), non-blocking L2 background prefetch (`Op::PrefetchDisk`), and content-addressed L2 striped NVMe (`Op::SaveDisk`, `Op::LoadDisk`, `Op::EvictDisk`).

Therefore, we adopt a **hybrid design**: **OpenAI Responses semantics as the data plane + OUP-style bidirectional JSON-RPC 2.0 as the transport/control plane + 4 thin OminiX co-scheduling extensions** wired directly into existing Octos and `dsv41-serve` primitives.

---

## 2. Architectural Decisions

### Decision 1: Split Data-Plane Semantics from Co-Scheduling Control Plane

```mermaid
flowchart LR
  subgraph Agent["Agent Runtime (octos serve / octos-fleet / octos-swarm)"]
    Plan["Outer LLM Planner\n(plans DAG, reviews worktrees)"]
    Fleet["Deterministic Execution Layer\n(octos-fleet: priority, caps, backfill)"]
    LLM["octos-llm Adapter\n(Responses Core + PromptCacheContext)"]
    Plan --> Fleet --> LLM
  end

  subgraph Proto["ominix-inference/v1 (WS / UDS JSON-RPC 2.0)"]
    DP["Data Plane: response.create\n(previous_response_id, generate:false,\nprompt_cache_key, stream_id)"]
    CP1["Client -> Engine:\nsession/hint (tool_wait, prefetch, done, pin)\nx_ominix_cache, x_ominix_schedule"]
    CP2["Engine -> Client:\nengine/state (slots, prefill_q, KV tiers)\nSemanticCheckpointReport"]
  end

  subgraph Cluster["OminiX DS4F Cluster (:8000 Gateway + dsv41-serve e24b)"]
    GW["Prefix- & Load-Aware Gateway\n(single-flight prefill, sticky routing)"]
    PA["Replica A (TP2 / TP4)\nL1 CoW KV + Decode Slots"]
    PB["Replica B (TP2)\nL1 CoW KV + Decode Slots"]
    KV["e24 3-Tier Striped KV Pool\nL1.5 TB5 RAM (128 GB) + L2 NVMe (2.0 TB)"]
    GW --> PA
    GW --> PB
    PA <--> KV
    PB <--> KV
  end

  LLM <--> DP
  LLM --> CP1
  CP2 --> Fleet
  DP <--> GW
  CP1 --> GW
  GW --> CP2
```

- **Backward compatibility preserved:** `/v1/chat/completions` and standard HTTP `POST /v1/responses` remain supported on `:8000` as thin facades over the exact same internal scheduler and `response_id` store.
- **Strict policy boundary:**
  - The **Agent / Orchestrator (`octos-fleet`)** owns *intent*: task DAG criticality (`priority`/`deadline`), `fork` topology, tool-wait lifecycle hints, and global concurrency admission.
  - The **Inference Engine (`dsv41-serve` + gateway)** owns *mechanics*: deterministic prefill/decode batching, CoW KV placement across L1 / L1.5 / L2, single-flight prefill deduplication, and lockstep RDMA collectives.

---

### Decision 2: OUP-Style Bidirectional Transport, Decoupled from KV Lifetime

Modeled directly on Octos's OUP framing (`crates/octos-core/src/app_ui_codec.rs`):

| Aspect | Specification | Rationale |
|---|---|---|
| **Wire Framing** | Single-line compact **JSON-RPC 2.0** (`"jsonrpc": "2.0"`), request/response/error/notification envelopes | Reuses OUP conventions, trivial to inspect/log, zero schema-compiler tax during iteration (protobuf/bincode optional later if needed) |
| **Transports** | **WebSocket** (`ws://<host>:8000/v1/ominix/ws`) across LAN/TB5; **Unix Domain Socket NDJSON** (`/tmp/dsv41-serve.sock`) for same-host clients | Persistent bidirectional channel for server push (`engine/state`) + out-of-band hints (`session/hint`) + instant cancel (`response.cancel`), with zero TCP overhead locally |
| **Capability Negotiation** | Mandatory first RPC `engine/hello` (mirroring OUP `client_hello`), negotiating protocol version (`ominix-inference/v1`) and feature flags (`responses.tool_continuation.v1`, `cache.semantic_checkpoints.v1`, `session.kv_hints.v1`, `schedule.priority.v1`, `engine.state_push.v1`) | Clean forward/backward evolution; degrades gracefully to plain OpenAI Responses if an endpoint lacks an extension |
| **Multiplexing** | Concurrent requests & forked sub-agent streams share one socket keyed by `stream_id` / JSON-RPC `id` | Matches Responses WebSocket multiplexing; avoids per-subagent connection churn |
| **State Scoping** | **`response_id` state is cluster-scoped, NEVER connection-scoped** | Unlike OpenAI's connection-local WS cache, a reconnecting client, a sibling `peer_handoff`, or a restarted worker resolves any `previous_response_id` backed by `e24` L1 / L1.5 / L2 KV |

---

### Decision 3: OpenAI Responses Core Semantics Mapped to `dsv41-serve` CoW KV

The data plane adopts OpenAI Responses semantics with two targeted improvements for coding agents:

1. **Cluster `ResponseAnchor` State Machine:**
   Every completed or warmed (`generate: false`) response registers a lightweight `ResponseAnchor` on rank 0 / the gateway:
   ```text
   response_id ("resp_<group>_<epoch>_<seq>") -> {
     group_id, epoch,
     parent_response_id: Option<String>,
     token_ids: Vec<i32>,                // exact committed prompt + generated tokens (incl. reasoning & tool calls)
     kv_loc: HotL1(u64) | StripedRamL15(u64) | StripedDiskL2(kv_hash) | Evicted,
     pinned_until: Option<Instant>,
     cache_epoch_id: Option<String>,     // from Octos PromptCacheContext
     semantic_boundary_id: Option<String>,
   }
   ```
   - **Zero-copy `fork()`:** When 12 slide/coding sub-agents pass the same `previous_response_id` (`resp_deck_prefix`) with distinct `input` deltas, `dsv41-serve` invokes its *already-existing* `Op::Admit { from: Some(parent_entry), stable: delta_tokens, ... }` — sharing MLX KV arrays via reference counting with **zero byte copies** and **zero redundant prefill**.
   - **Exact token-ID continuity:** Because `ResponseAnchor` stores the exact committed `token_ids` (including reasoning tokens and tool-call markup), appending a delta never re-tokenizes prior turns and eliminates UTF-8 boundary cache breaks.
   - **Crash-safe fallback:** If `previous_response_id` is unknown (e.g., evicted beyond L2 retention or routed to a fresh replica before ADR 0001 Phase 3 cross-group RDMA), the engine returns standard JSON-RPC error `-32010` (`response_not_found`), triggering Octos's existing SHA-256 `Continuations` automatic full-history replay (which then hits `e24`'s content-addressed L2 `.kv` prefix cache if present).

2. **Closing Two Critical Gaps:**
   - **Enable `previous_response_id` on `ToolUse` turns:** In Octos (`crates/octos-llm/src/openai_responses/continuation.rs`), lift the `StopReason::EndTurn && tool_calls.is_empty()` restriction when negotiated via `responses.tool_continuation.v1` (storing canonical provider `call_id`s so message repair does not rewrite them mid-loop).
   - **Single-flight prefix coalescing (`generate: false` + automatic dedup):**
     - Explicit: Orchestrators issue `response.create` with `"generate": false` (and optional `"pin_ttl_ms": 120000`) to warm a shared system/repo/deck prefix once and receive `response.id` before spawning peers.
     - Implicit safety net: Even for legacy `/v1/chat/completions` callers or uncoordinated peers, if multiple requests arrive concurrently with an identical uncached prefix of length `>= 2,048` tokens, the scheduler coalesces prefill into **one in-flight `ReadPart` leader** and attaches followers via `Op::Admit { from: Some(leader_entry) }` once the shared prefix completes.

---

### Decision 4: Four Thin Harmonization Extensions

#### Extension A — Semantic Cache & Checkpoint Handshake (`x_ominix_cache`)
Bridges Octos's existing `PromptCacheContext` directly into `dsv41-serve`:
- **Request fields (`x_ominix_cache`):**
  - `affinity_key`: Stable routing key (replaces or mirrors `prompt_cache_key`) for sticky `2× TP2` replica placement.
  - `epoch_id` & `stable_prefix_hash`: Allows the engine to detect intentional compaction/route epochs cleanly.
  - `cache_retention`: `"default"` or `"none"` (mapped from Octos `CacheRetention`). When `"none"`, `dsv41-serve` sets `keep: None` in `Op::Admit` and skips L1.5/L2 persistence so one-shot summarizers never displace active agent KV.
  - `semantic_boundaries`: Optional array of Octos `SemanticCheckpointHint`s (`boundary_id`, `prefix_hash`, `prefix_token_estimate`, `checkpoint_priority`) informing which prefix cuts are worth promoting/retaining in L1.5/L2.
- **Response usage field (`semantic_checkpoint`):**
  - `dsv41-serve` populates `{ restored_boundary_id, restored_prefix_tokens, re_prefill_tokens, kv_tier: "l1" | "l15_striped_ram" | "l2_striped_ssd" | "cold" }`, directly feeding Octos's existing `observe_semantic_checkpoint_report()`.

#### Extension B — Explicit Critical-Path Scheduling (`x_ominix_schedule`)
- **Request fields (`x_ominix_schedule`):**
  - `priority`: `"critical"` (outer coordinator, interactive user turn, final straggler blocking merge) | `"normal"` (default active worker) | `"background"` (speculative/prefetch/low-priority batch).
  - `deadline_ms`: Optional relative soft deadline used only for tie-breaking and aging.
  - `expected_prefill_tokens`: Optional hint for gateway replica selection before tokenization.
- **Engine scheduling policy (strict guardrails from OminiX Agent Report §9.6):**
  - **Within each priority class, preserve FCFS + longest-prefix affinity** — explicitly **reject** blind `shortest-prefill-first` (which lost `-25%` throughput at 48 long-context sessions).
  - **Bounded aging:** Waiting `"normal"` / `"background"` requests accumulate effective priority boost after a configurable wait threshold (default `3 s` / `10 s`) so long-context workers are never starved.
  - **Active decode slots are never preempted mid-generation**; priority applies strictly at **prefill admission and chunked `ReadPart` interleaving** boundaries.

#### Extension C — Proactive KV Lifecycle Hints (`session/hint`, Client → Engine Notification)
Turns `e24`'s existing reactive KV tiering `Op`s into proactive agent-driven memory management:

| Hint `state` | Parameters | Exact `dsv41-serve` Action (`deepseek-v41-mlx/src/serve.rs`) | Measured Latency / Payoff |
|---|---|---|---|
| `tool_wait` | `response_id`, `est_ms` | If `est_ms >= 5_000` and L1 pressure `> 50%`: immediately issue **`Op::DemoteRam { entry }`** (frees 75% RAM/Mac into L1.5 128 GB TB5-striped pool). If `est_ms >= 60_000`: schedule background **`Op::SaveDisk`** to L2 NVMe. | `1.3–3.8 ms` demote; immediately unlocks L1 RAM for active peers |
| `prefetch` | `response_id` | If KV is in L1.5 striped RAM: schedule **`Op::PromoteRam`** at next safe op boundary. If KV is in L2 NVMe: immediately trigger non-blocking **`Op::PrefetchDisk { hash }`** while active sessions keep decoding! | Hides `11.7–35.3 ms` restore behind tail of tool execution → near-0 ms TTFT penalty |
| `done` | `response_id`, `cascade_children: bool` | Immediately issue **`Op::Evict`** (L1) and/or **`Op::EvictStripedRam`** (L1.5) for leaf entries not shared by active forks (`refcount == 0`). | Eliminates dead sub-agent RAM drag in 20–40 page swarms |
| `pin` / `unpin` | `response_id`, `ttl_ms` | Marks `entry` immune to LRU eviction up to bounded `ttl_ms` (hard-capped, e.g., `600 s`) while a swarm is fanning out from a shared root prefix. | Guarantees shared deck/repo root stays in L1/L1.5 across entire swarm |

#### Extension D — Live Cluster Telemetry Push (`engine/state`, Engine → Client Notification)
Pushed by the gateway/rank-0 every `250–500 ms` (or immediately on slot/overload transitions) to subscribed `octos-fleet` / `octos-swarm` controllers:
- Per-replica (`Pair A`, `Pair B`, or `TP4-0`): `active_decode_slots`, `max_decode_slots`, `queued_prefill_reqs`, `queued_prefill_tokens`, `l1_used_gb / l1_budget_gb`, `l15_used_gb / l15_budget_gb`, `avg_itl_ms`, and `overload: bool`.
- Enables the deterministic execution layer to hold concurrency right at the cluster sweet spot (e.g., `10–12` active peers on `2× TP2` = `348–416 tok/s`, or `6–8` on `1× TP4`) and immediately backfill completed slots without polling storms or TTFT cliffs.

---

### Decision 5: Wire Protocol Examples (`ominix-inference/v1`)

1. **Handshake (`engine/hello`):**
```json
{"jsonrpc":"2.0","id":1,"method":"engine/hello","params":{"client":"octos","version":"2.1.0","capabilities":["responses.tool_continuation.v1","cache.semantic_checkpoints.v1","session.kv_hints.v1","schedule.priority.v1","engine.state_push.v1"]}}
```
```json
{"jsonrpc":"2.0","id":1,"result":{"protocol":"ominix-inference/v1","model":"deepseek-v4.1-flash","replicas":[{"id":"tp2-a","max_slots":8},{"id":"tp2-b","max_slots":8}],"accepted_capabilities":["responses.tool_continuation.v1","cache.semantic_checkpoints.v1","session.kv_hints.v1","schedule.priority.v1","engine.state_push.v1"]}}
```

2. **Prefix Warm-Up (`generate: false`, shared swarm root):**
```json
{"jsonrpc":"2.0","id":2,"method":"response.create","params":{"model":"deepseek-v4.1-flash","generate":false,"input":[{"role":"system","content":"..."},{"role":"user","content":"<shared 25K deck spec>"}],"tools":[...],"prompt_cache_key":"deck-q4-root","x_ominix_cache":{"epoch_id":"ep_01","cache_retention":"default","pin_ttl_ms":180000},"x_ominix_schedule":{"priority":"critical"}}}
```
→ Returns `{"jsonrpc":"2.0","id":2,"result":{"response_id":"resp_tp2a_7_104","replica_id":"tp2-a","cached_tokens":25120,"kv_tier":"l1"}}`.

3. **Forked Sub-Agent Delta Turn (`previous_response_id` + `stream_id`):**
```json
{"jsonrpc":"2.0","id":3,"method":"response.create","params":{"stream_id":"slide-07","previous_response_id":"resp_tp2a_7_104","input":[{"role":"user","content":"Draft slide 7: revenue bridge"}],"prompt_cache_key":"deck-q4-slide-07","x_ominix_cache":{"epoch_id":"ep_01","cache_retention":"default","semantic_boundaries":[{"boundary_id":"b_root","boundary_kind":"deck_spec","prefix_hash":"9a4f...","prefix_token_estimate":25120,"estimated_recompute_tokens":25120,"checkpoint_priority":255}]},"x_ominix_schedule":{"priority":"normal","deadline_ms":30000}}}
```

4. **Lifecycle Hints (`session/hint` — Fire-and-Forget Notification):**
```json
{"jsonrpc":"2.0","method":"session/hint","params":{"response_id":"resp_tp2a_7_129","state":"tool_wait","est_ms":25000}}
{"jsonrpc":"2.0","method":"session/hint","params":{"response_id":"resp_tp2a_7_129","state":"prefetch"}}
{"jsonrpc":"2.0","method":"session/hint","params":{"response_id":"resp_tp2a_7_129","state":"done","cascade_children":false}}
```

5. **Cluster Telemetry Push (`engine/state` — Engine → Orchestrator):**
```json
{"jsonrpc":"2.0","method":"engine/state","params":{"ts_ms":1796244012345,"replicas":[{"id":"tp2-a","active_slots":6,"max_slots":8,"queued_prefill_tokens":4200,"l1_used_gb":18.4,"l15_used_gb":41.2,"avg_itl_ms":21.4,"overload":false},{"id":"tp2-b","active_slots":5,"max_slots":8,"queued_prefill_tokens":0,"l1_used_gb":15.9,"l15_used_gb":38.0,"avg_itl_ms":19.8,"overload":false}]}}
```

---

### Decision 6: Concrete Integration Map Across Both Codebases

| Codebase | File / Module | Scope of Change |
|---|---|---|
| **`ominix-ds4f-cluster`** | `deepseek-v41-mlx/src/bin/serve.rs` | Add `ResponseAnchor` map (`response_id -> token_ids + L1/L1.5/L2 ref`), HTTP `POST /v1/responses` (`generate: false` + `previous_response_id`), single-flight prefix coalescing, priority prefill queue with aging, and WS/UDS JSON-RPC 2.0 endpoint (`/v1/ominix/ws`) dispatching `session/hint` to existing `Op::DemoteRam` / `Op::PromoteRam` / `Op::PrefetchDisk` / `Op::Evict`. |
| **`ominix-ds4f-cluster`** | `deepseek-v41-mlx/src/serve.rs` | Add optional `pin` refcount tracking on cache entries so shared swarm roots are never evicted under `pin_ttl_ms`; zero changes to hot decode/RDMA kernels. |
| **`ominix-ds4f-cluster`** | Multi-replica gateway (`2× TP2` router) | Route by `previous_response_id` replica prefix first, then `prompt_cache_key` / `affinity_key` sticky hash, with `engine/state` aggregation across replicas. |
| **`octos-org/octos`** | `crates/octos-llm/src/openai_responses/continuation.rs` | Persist `previous_response_id` across `ToolUse` turns (and `generate: false` warm-ups), preserving server-emitted tool `call_id`s across `normalize_call_id` rewrites so delta `function_call_output` items match server state (keeping SHA-256 fallback on miss). |
| **`octos-org/octos`** | `crates/octos-llm/src/openai_responses.rs` & `websocket.rs` | Add persistent multiplexed WebSocket transport (`wss://.../v1/responses`, `response.create`, `stream_id`), `warm_prefix()` (`generate: false`), `with_provider_label()`, order-independent `with_prompt_cache_affinity()`, `CacheRetention::None -> store: false`, non-OpenAI `ReasoningEffort::Max -> "max"` + DeepSeek `enable_thinking: false`, opt-in `with_semantic_checkpoint_hints()`, and `SemanticCheckpointReport` parsing on both HTTP SSE and WS streams. |
| **`octos-org/octos`** | `crates/octos-services/src/provider_factory.rs`, `octos-llm/src/registry/openai.rs`, `discovery.rs`, `local_context_probe.rs`, `octos-cli` (`qos_catalog.rs`, `ui_protocol_transport.rs`, `init.rs`) | Enable `api_type = "responses"` and `"responses_ws"` on `custom` and keyless `local` / `vllm` / `ollama` families (preserving `prompt_cache_affinity`, provider label, and HTTP `LocalContextProbe` URL conversion from `ws://`/`wss://`), delegate `api_style()` / `supports_semantic_checkpoint_hints()` / `provider_lane_count()` through `LocalContextProbe`, and enable `with_response_continuation(true)` on auto-detected OpenAI Responses models. |
| **`octos-org/octos`** | `crates/octos-llm/src/ominix_engine.rs` (Phase 2–3 extension) | Extend Responses WS/UDS client with `engine/hello` capability negotiation, `session/hint` notifications (`tool_wait`, `prefetch`, `done`, `pin`), and `engine/state` subscriptions into `octos-fleet` / `octos-swarm`. |

---

## 3. Phased Implementation Plan & Exit Gates

### Phase 1 — Stateful HTTP `/v1/responses` + Single-Flight Coalescing (Fastest Immediate ROI)
- Implement `POST /v1/responses` in `dsv41-serve` supporting `previous_response_id`, `generate: false` warm-up, `prompt_cache_key`, and `x_ominix_cache.cache_retention`.
- Add single-flight in-flight prefix coalescing for identical concurrent prefixes (`>= 2,048` tok) across both `/v1/chat/completions` and `/v1/responses`.
- Close Octos's Responses API client gaps (`ToolUse` + `generate: false` continuation with server `call_id` preservation, `custom` and keyless `local` `api_type = "responses" | "responses_ws"` factory wiring, order-independent `prompt_cache_affinity`, `CacheRetention::None -> store: false`, `SemanticCheckpointReport` parsing, and persistent multiplexed WebSocket transport).
- **Exit Gate:** 12 simultaneous identical-prefix sub-agents perform **1×** cold prefill instead of 12× (`>= 85%` reduction in opening prefill tokens); 20-turn tool-call loop sends delta-only inputs with `0` cache-breaking retokenization misses and seamless full-history recovery after a simulated server restart.

### Phase 2 — Bidirectional WS/UDS JSON-RPC 2.0 + Proactive `e24` KV Hints
- Add `/v1/ominix/ws` and local UDS listener with `engine/hello` negotiation and `stream_id` multiplexing.
- Wire `session/hint` (`tool_wait`, `prefetch`, `done`, `pin`) directly into `Op::DemoteRam`, `Op::PromoteRam`, `Op::PrefetchDisk`, and `Op::Evict`.
- Return `SemanticCheckpointReport` in usage and verify Octos's `observe_semantic_checkpoint_report()` logs exact boundary restores with `0` unmatched warnings.
- **Exit Gate:** Under 32 concurrent coding sessions with 15–30 s tool pauses, `tool_wait` + `prefetch` reduces peak L1 RAM occupancy by `>= 40%` while adding `< 3 ms` median TTFT overhead (vs synchronous cold restore) and preserving `0` bit errors on `e24` striped KV roundtrips.

### Phase 3 — Co-Scheduled Priority Admission + `octos-fleet` Telemetry Loop
- Implement 3-tier priority prefill queue (`critical` / `normal` / `background`) with bounded aging and `engine/state` push telemetry across `1× TP4` and `2× TP2` replicas.
- Integrate `engine/state` with `octos-fleet` / `octos-swarm` admission control and ADR 0001 Phase 2–3 cross-group prefix routing / one-sided RDMA KV fetch.
- **Exit Gate:** On a 120-task mixed-priority swarm on `2× TP2`, high-priority median completion drops by `>= 35%` while total throughput and p90 completion remain within `<= 3%` of unprioritized baseline, and AgentX `C=32` maintains or exceeds `251.8 tok/s` (`0 MB` swap).

---

## 4. Consequences, Guardrails & Non-Goals

### Positive
- **Maximum open-source leverage:** Directly activates hooks Octos already built (`PromptCacheContext`, `SemanticCheckpointReport`, `CacheRetention`, `OpenAIResponsesProvider`, `octos-fleet`, OUP framing) rather than maintaining a divergent agent fork.
- **Direct synergy with `e24` / `e24b`:** Turns our already-verified lockstep `Op::DemoteRam` / `Op::PromoteRam` / `Op::PrefetchDisk` and zero-copy MLX KV cloning into an agent-harmonized memory plane.
- **Zero lock-in:** Standard `/v1/chat/completions` and HTTP `/v1/responses` remain first-class citizens for every non-Octos tool.

### Guardrails & Risks
- **Never couple `response_id` to WebSocket lifetime:** Reconnects, peer handoffs, and multi-process `octos-fleet` workers must resolve anchors cleanly from the cluster KV store; bound `ResponseAnchor` metadata in RAM (e.g., LRU cap `8,192` anchors; evicted entries cleanly return `response_not_found` for automatic fallback).
- **Never allow unbounded `pin_ttl_ms`:** Cap pin duration and total pinned RAM fraction (e.g., `<= 25%` of L1 budget) so a crashed client cannot deadlock KV capacity (auto-unpin on TTL expiry).
- **Never re-introduce `shortest-prefill-first`:** Priority reordering must be driven exclusively by explicit orchestrator `priority` + aging, preserving FCFS + prefix locality inside each class.
- **Security & redaction:** `ResponseAnchor` and `engine/state` telemetry must never expose raw prompt text or secrets across tenants/sessions; anchor access is scoped to the authenticated session/tenant token, aligning with Octos's `octos_core::secret_redaction` guarantees.

### Non-Goals
- Replacing OUP (`UI/Orchestrator ↔ octos serve`): `ominix-inference/v1` sits strictly **below** the agent runtime (`octos serve / octos-fleet ↔ dsv41-serve`).
- Putting LLM-generated scheduling decisions inside the inference engine's per-step batch loop.
