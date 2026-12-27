# OminiX DS4F Cluster

> **语言：** [English](README.md) | **中文**

基于 Rust MLX 绑定、定制 Metal 核函数与 JACCL Thunderbolt 5 RDMA 张量并行的 Apple Silicon DeepSeek V4.1 Flash 分布式推理引擎，提供 OpenAI 兼容补全接口。

- **编译与启动指南：** [deepseek-v41-mlx/README.md](deepseek-v41-mlx/README.md)
- **架构与扩展指南（`1× TP4` vs `2× TP2` vs `4× TP1`、PP 瓶颈分析、GLM-5.3 / 512 GB 机型规划、TB5 端口分配、防 Watchdog 内存护栏）：** [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)（[English](docs/ARCHITECTURE.md)）
- **动态 RDMA 网络架构决策记录（ADR）：** [docs/adr/0001-rdma-dynamic-networking.md](docs/adr/0001-rdma-dynamic-networking.md)
- **有状态 Agent–推理引擎协同调度协议（ADR）：** [docs/adr/0002-agent-engine-session-protocol.md](docs/adr/0002-agent-engine-session-protocol.md)
- **开放智能体会话协议 OASP/1.0（ADR）：** [docs/adr/0003-open-agentic-session-protocol.md](docs/adr/0003-open-agentic-session-protocol.md)
- **统一内存集群异构 CPU 利用架构决策（ADR）：** [docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md](docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md)
- **动态多模型负载调度与弹性编排架构决策（ADR）：** [docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md](docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md)
- **双组 `2× TP2` 统一跨组 RAM + NVMe KV 缓存池架构决策（ADR）：** [docs/adr/0006-unified-cross-pair-kv-cache-pool.md](docs/adr/0006-unified-cross-pair-kv-cache-pool.md)
- **活跃稀疏聚合分级 KV 缓存架构决策（压缩 RAM + 分页 NVMe，多路 1M MLA，ADR）：** [docs/adr/0007-active-sparse-gather-kv-cache.md](docs/adr/0007-active-sparse-gather-kv-cache.md)

测试集群由四台 M5 Ultra Mac Studio（单机 `256 GB` 统一内存、80 核 GPU、`2.0 TB` NVMe SSD、6× Thunderbolt 5 端口）组成，运行官方原生混合精度权重 `DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp`（原生 `MXFP4` 专家 + 原生 `MXFP8` 投影/Engram + `BF16`/`FP32` 归一化/词表头）。

---

## 实测基准（4× Mac Studio M5 Ultra，Thunderbolt 5 JACCL RDMA）

### 1. OminiX（`dsv41-serve`）对比 `mlx-serve` — 官方 AgentX 基准（240 s 窗口，Seed `20261124`）

#### 标准并发：AgentX `C=16`（16 个 Agent 通道，`1× TP4`）

| 指标（`C=16`） | `mlx-serve`（`u94_a` / `u94_d29`） | OminiX `e19` | OminiX `e22`（R1 / R2） | **OminiX `e23`/`e24b`** | **OminiX 对比 `mlx-serve u94`** |
|---|---:|---:|---:|---:|---:|
| **总输出吞吐（Output tok/s）** | `216.6 / 214.4 tok/s` | `207.4 tok/s` | `224.3 / 226.6` | **`240.3 tok/s`** | **`+10.9%` 至 `+12.1%`** |
| **p90 交互速率（`*main*`）** | `26.3 / 27.2 tok/s/u` | `32.1 tok/s/u` | `36.4 / 37.3` | **`37.9 tok/s/u`** | **`+39.3%` 至 `+44.1%`** |
| **p75 交互速率** | `31.0 / 32.6 tok/s/u` | `36.3 tok/s/u` | `44.3 / 44.8` | **`45.8 tok/s/u`** | **`+40.5%` 至 `+47.7%`** |
| **单用户输出速度（均值 / p50 / p10）** | `46.3 / — / —` · `45.3` | `52.3` | `65.3–66.5 / 60.6–61.1 / 38–39` | **`66.8 / 61.8 / 44.5`** | **均值 `+44.3%` 至 `+47.5%`** |
| **Token 间延迟 ITL（p50 / p90）** | `23.0–23.3 / 33.1–35.3 ms` | `20.4 / 26.8 ms` | `16.4–16.5 / 25.7–26.3 ms` | **`16.20 / 22.46 ms`** | **p50 `-29.5%` / p90 `-32.1%` 至 `-36.3%`** |
| **首字延迟 TTFT（p50 / p90）** | `393–437 / 2,441–3,250 ms` | `379 / 1,837 ms` | `277–358 / 1,617–1,697 ms` | **`315 / 1,810 ms`** | **p50 `-19.8%` 至 `-27.9%` / p90 `-25.8%` 至 `-44.3%`** |
| **完成请求数 / 错误率 / 前缀缓存命中** | `75` / `0.00%` / `95.7–95.8%` | `74` / `0.00%` / `95.7%` | `80` / `0.00%` / `96.0%` | **`81` / `0.00%` / `95.9%`** | **请求数 `+8.0%`**，`0` 慢步 |

#### 高并发：AgentX `C=32`（32 个 Agent 通道，`1× TP4` vs. `2× TP2` vs. `mlx-serve`）

| 指标（`C=32`） | `mlx-serve`（`v5_c32`） | OminiX `e24` `1× TP4` | **OminiX `e24b` `2× TP2`** | **`2× TP2` 对比 `1× TP4`** | **`2× TP2` 对比 `mlx-serve`** |
|---|---:|---:|---:|---:|---:|
| **总输出吞吐（Output tok/s）** | `164.5 tok/s` | `215.4 tok/s` | **`251.8 tok/s`** *（集群历史新高！）* | **`+16.9%`** | **`+53.1%`** |
| **活跃解码吞吐（均值 / p90 / p99）** | `171.8 / 269.1 / 305.4` | `215.6 / 348.6 / 451.3` | **`260.9 / 425.8 / 514.4 tok/s`** | **均值 `+21.0%` / p90 `+22.1%`** | **均值 `+51.9%`** |
| **单用户解码速度（均值 / p50 / p90）** | `27.3 / 24.9 / 39.1` | `36.4 / 35.3 / 45.7` | **`48.0 / 46.6 / 67.0 tok/s/u`** | **均值 `+31.9%` / p50 `+32.0%`** | **均值 `+75.8%`** |
| **交互速率 p75 / p90（`*main*`）** | `17.9` / `14.7` | `27.6` / `21.9` | **`31.2` / `22.5`** | **p75 `+13.3%` / p90 `+3.0%`** | **`+74.3%` / `+53.1%`** |
| **Token 间延迟 ITL（p50 / p90 / p99）** | `40.2 / 55.7 / 70.9 ms` | `28.3 / 36.8 / 127.6 ms` | **`21.5 / 35.5 / 78.9 ms`** | **p50 `-24.2%` / p99 `-38.2%`** | **p50 `-46.6%`** |
| **端到端请求延迟（均值 / p50 / p99）** | `15,009 / 7,918 / 79,036 ms` | `10,885 / 6,295 / 67,259 ms` | **`8,906 / 5,184 / 50,471 ms`** | **均值 `-18.2%` / p99 `-25.0%`** | **均值 `-40.7%`** |
| **首字延迟 TTFT（p50 / p90）** | `593 / 2,574 ms` | **`360`** / `2,324 ms` | `488` / **`1,857 ms`** | p50 `+35.6%` / **p90 `-20.1%`** | **p50 `-17.7%` / p90 `-27.9%`** |
| **完成请求数 / 错误率 / 缓存命中** | `136` / `0.00%` / `97.1%` | `168` / `0.00%` / `96.7%` | **`195`** / `0.00%` / `95.7%` | **请求数 `+16.1%`**（双对 `51/49` 均衡） | **请求数 `+43.4%`** |

---

### 2. 受控 73K 长上下文并发扩展：`1× TP4` vs. `2× TP2`（`100%` 缓存命中，`T=1.0`）

| 同时在途 73K 会话数 | `e24` `1× TP4` 总吞吐 / 单流 | **`e24b` `2× TP2` 总吞吐 / 单流** | **`2× TP2` 对比 `1× TP4`** | p90 TTFT（`1× TP4` → `2× TP2`） |
|---:|---:|---:|---:|---|
| **1 路（单流）** | **`107.4` / `110.3 tok/s`** | `86.5` / `90.1 tok/s` | `-19.5%` | `61 ms` → `116 ms` |
| **4 路** | **`233.5`** / `64.4 tok/s` | `202.8` / **`70.0 tok/s` 单流** | `-13.1%` 总墙钟（`+8.7%` 单流） | `289 ms` → `1,272 ms` |
| **6 路** | `286.1` / `52.6 tok/s` | **`300.4` / `55.1 tok/s`** | **`+5.0%`** | `434 ms` → **`317 ms`（`-27%`）** |
| **8 路** | `306.6` / `41.2 tok/s` | **`348.2` / `47.3 tok/s`** | **`+13.6%`**（单流 `+14.8%`） | `605 ms` → **`401 ms`（`-34%`）** |
| **12 路** | `279.8` *（触及 8 槽位上限）* | **`416.3 tok/s`**（`37.9/流`） | **`+48.8%`** | `6,738 ms` → **`612 ms`（快 `11.0×`）** |

**部署选型建议（256 GB vs. 512 GB 及 GLM-5.3 详细测算见 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)）：**
- **同时在途请求 `1–4` 路**（单人交互开发、AgentX `C≤16`）：优先 **`1× TP4`**（单流 `107–185 tok/s`，73K 冷启动 `~7.5 s`）。
- **同时在途请求 `6–12+` 路**（重度多子 Agent 编程、20–40 页 PPTX 并行生成、AgentX `C≥32` 或 `60–120` 人类对话用户）：优先 **`2× TP2`**（总吞吐高 **`+17%` 至 `+49%`**、`16` 槽位 / `12` 路 DSpark 草稿、Prefill 互不阻塞，`e24b` 逐层释放权重减少 `96.3 GB/台` 加载峰值，实测 `0 MB` swap）。
- **4× `512 GB` Mac Studio 集群：** DeepSeek-V4.1-Flash 原生 `oQ4e`（主干 `288 GiB`）单机可完整装下，可运行 **`4× TP1`**（`0` 次 TP RDMA 栅栏、`24` 路草稿 / `32` 槽位、16–24 并发预计 `~550–640 tok/s`），同时释放 TB5 RDMA 专用于 `~15 ms` 跨机 KV 迁移。

---

### 3. 受控 73K 上下文解码 ABBA（`e23` vs. `e22` / `e21`，`1× TP4`）

| 73K 缓存前缀负载 | `e21` | `e22` | **`e23`** | `e23` 对比 `e22` | 说明 |
|---|---:|---:|---:|---:|---|
| **1 路解码（`T=0.0`）** | `125.24 / 128.15` (`T=1`) | `127.86 / 132.24` | **`129.82 / 134.15 tok/s`** | **`+1.54%` 墙钟 / `+1.45%` 净速** | 100% SHA-256 比特一致 |
| **5 路解码（`T=0.0`）** | `277.80 / 296.83` (`T=1`) | `288.31 / 314.19` | **`294.41 / 322.99 tok/s`** | **`+2.12%` 墙钟 / `+2.80%` 净速** | 峰值 `299.35 / 325.91`，`p90g -0.95 ms` |
| **6 路解码（`T=0.0` / `T=1.0`）** | `291.83 / 313.52` | `299.99 / 329.87` · `293.49 / 316.95` | **`316.76 / 343.21` · `305.05 / 330.81`** | **`+5.59% / +4.05%`** (`T=0`) · **`+3.94% / +4.37%`** (`T=1`) | 峰值 **`317.62` / `346.63`**，`0` JIT 停顿 |
| **4 路 73K Python 编辑（`T=0.0`）** | `408.55 / 455.90` | `417.49 / 467.15` | **`442.51 / 491.36`**（峰值 **`453.11`**） | **`+6.02%` 墙钟 / `+5.18%` 净速** | `ast_ok=4/4`，100% 比特一致，步长 `-2.0 ms` |

---

### 4. 多用户长生命周期三级集群条带化 RAM + NVMe KV 缓存（`e24`，真冷盘 `F_NOCACHE`）

DeepSeek-V4.1 的压缩 MLA KV 仅需 `~3.4–3.8 KB/token`（比稠密 GQA 小 `86×`）且各 TP 节点比特完全一致。`e24` 将驻留冷内存（**L1.5**，`kv_ram_stripe=1`）与持久化 NVMe（**L2**，`kv_disk_striped=1`）在 4 节点条带化存储，命中时经单次 TB5 JACCL `all_gather` 重建：

| 多用户场景 | 基线 / 全量复制（v1） | **`e24`（TB5 JACCL 4× 条带化 RAM + SSD）** | 收益 |
|---|---|---|---|
| **L2 SSD 容量与写入磨损（6× 64K–80K 会话）** | `5,694.3 MB`（`1,424.9 MB/台`） | **`1,424.9 MB`（`357.5 / 355.8 MB/台`）**（`512 GB/台` = **`2.0 TB`** 唯一 KV ≈ `5.8–6.0 亿` token） | **`4.00×` 唯一 SSD 容量，SSD 写入磨损降为 1/4** |
| **L2 真冷盘 `F_NOCACHE` 恢复（64K–80K token）** | `35.3–51.2 ms`（`4.2–6.1 GB/s`），均值 TTFT `345.5 ms` | **`16.0–35.3 ms`（`7.5–13.4 GB/s`）**，均值 TTFT **`326.9 ms`**（`code60k` **`85.7 ms`**） | **冷恢复快最高 `2.2×`（均值 TTFT `-18.6 ms`）**；17.1 亿比特 SHA-256 零误差 |
| **L1.5 4× 条带化冷内存池（零 SSD I/O）** | 直接淘汰至 SSD（冷 Prefill 需 `~7,500 ms`） | **降级 `1.3–3.8 ms`**（立省 75% 内存）；**TB5 恢复 `11.7–13.6 ms`（`15.9–18.2 GB/s`）**，均值 TTFT **`328.8 ms`** | **`128 GB` 唯一冷内存（额外 `~36M` token）**；比冷 Prefill 快 `~640×`；17.1 亿比特零误差 |
| **10 用户内存溢出回流（64K–80K/人，共 674K）** | `7,935.3 ms` 均值 TTFT（纯内存） | **`421.4 ms`**（L2 冷盘）/ **`328.8 ms`**（L1.5 条带内存） | **TTFT 提速 `18.8×–24.1×`** |
| **4×73K 活跃解码 + 3 路冷盘并发到达** | `38–64 ms` 同步加载卡顿 | **`9.6–21.6 ms`（异步预取 + 4× 条带）**（实效 `10–26 GB/s`） | **主线程停顿减半**且 SSD 占用仅 1/4 |
| **集群同步淘汰（`e23b` / `e24`）** | 单机 FIFO（`256 GB/台`） | **`Op::EvictDisk` + `Op::EvictStripedRam` 真 LRU + 命中续期 + 优先淘汰旧前缀** | `ms001`–`ms004` `0` 孤儿分片 |

---

### 核心优化演进（`e20`–`e24b`）
- **`e20`：** 全内存分片 Engram（`45.78 GiB/台`，主机等待 `-99%`）、分片组 Markov 草稿、无损最大耦合比例验证（`spec_ratio=1`）、自适应单/组复制草稿。
- **`e21`：** 移除冗余 `kv16` 副本（`no_kv16=1`）、单次 16 行 NAX `wq_b` 与 `lm_head`、融合单次比例验证核、校准版 `copy_v2`、优先裁剪过期祖先前缀（峰值内存 `-17.4 GB/台`）。
- **`e22`：** L2 重启持久化 NVMe KV 缓存（`kv_disk=1`）、Split-K `SK=8` NAX `in_proj`、单次 NAX `wo_b`、Split-K NAX 路由门控（`gate_rows=3`）、长上下文单次 Top-K、`RM=8|16` 分桶编译（`0` 运行时 JIT 卡顿）。
- **`e23` / `e23b`：** Split-K NAX 共享专家（融合 `shared_swiglu + act_quant`，`shared_nax=5`）、Split-K `SK=4` NAX `wq_b`、作用域分组 `in_proj_nax=3`、NAX `engram.wkv`、3× `ds.main_proj` 循环外提修复、后台零卡顿异步 NVMe 预取（`kv_disk_prefetch=1`）、淘汰前异步落盘（`kv_disk_evict_save=1`）及集群锁步真 LRU `Op::EvictDisk`（默认 `512 GB/台`）。
- **`e24` / `e24b`：** 基于 TB5 JACCL RDMA 的三级 **4× 集群条带化 RAM + SSD KV 缓存池**（`kv_disk_striped=1`、`kv_ram_stripe=1`，17.1 亿比特 SHA-256 无损校验）；叠加 `e24b` 防 Watchdog 内存护栏（`flock` 单实例锁、逐层释放冗余专家权重使 TP2 加载峰值下降 `96.3 GB/台`、启动前硬内存上限 `DSV41_MLX_MEM_LIMIT_GB` 与安全 Wired 封顶）。

## 文档导航
- [架构与扩展指南（中文）](docs/ARCHITECTURE.zh-CN.md) | [Architecture & Scaling Guide (EN)](docs/ARCHITECTURE.md)
- [ADR 0001: Dynamic RDMA Networking (EN)](docs/adr/0001-rdma-dynamic-networking.md)
- [ADR 0002: Stateful Agent–Engine Session & Co-Scheduling Protocol (EN)](docs/adr/0002-agent-engine-session-protocol.md)
- [ADR 0003: Open Agentic Session Protocol (`OASP/1.0`) (EN)](docs/adr/0003-open-agentic-session-protocol.md)
- [ADR 0004: Heterogeneous CPU Utilization on Unified-Memory Clusters (EN)](docs/adr/0004-heterogeneous-cpu-utilization-on-unified-memory-clusters.md)
- [ADR 0005: Dynamic Multi-Model Load Scheduling & Elastic Placement (EN)](docs/adr/0005-dynamic-multimodel-load-scheduling-and-elastic-placement.md)
- [ADR 0006: Unified Cross-Pair RAM + NVMe KV Cache Pool (EN)](docs/adr/0006-unified-cross-pair-kv-cache-pool.md)
- [ADR 0007: Active Sparse-Gather Tiered KV Cache — Compressed RAM + Paged NVMe (EN)](docs/adr/0007-active-sparse-gather-kv-cache.md)

本项目基于 OminiX-MLX 的 DeepSeek 运行时构建，详见 [第三方声明](deepseek-v41-mlx/THIRD_PARTY_NOTICES.md) 与仓库许可证。
