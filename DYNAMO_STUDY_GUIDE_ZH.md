# NVIDIA `ai-dynamo/dynamo` 架构与背景深度指南

> 本文档面向有分布式缓存（Redis / Rudis / Memorystore）与查询引擎背景的工程师，用大白话+真实代码路径把 **`ai-dynamo/dynamo`** 解决什么问题、怎么设计的、核心 Rust 模块怎么协作，以及哪些高含金量 Issue 值得上手，一次性讲透。
>
> 本地仓库路径：[dynamo](file:///usr/local/google/home/warrenzhu/github/dynamo)

---

## 1. Dynamo 到底在解决什么问题？（背景知识）

单机跑一个 vLLM 或 SGLang 已经很快了，但当你在生产集群里部署 **几十到几百张 GPU** 服务大流量 LLM（尤其是长上下文 + 多轮 Agent 对话）时，传统“负载均衡器（Nginx / Round-Robin）+ 一堆独立推理引擎”会撞上 **3 堵墙**：

1. **Prefill 与 Decode 互相打架（P/D 耦合）**：
   - **Prefill（首字计算阶段）**：一次把几万个输入 token 全算一遍，是 **Compute-bound（算力密集）**，直接决定 **TTFT（Time To First Token，首字延迟）**。
   - **Decode（逐字生成阶段）**：每次只算 1 个新 token，但要反复读整个 KV Cache，是 **Memory-bandwidth-bound（显存带宽密集）**，决定 **TPOT（Time Per Output Token，吐字速度）**。
   - 混在同一个 Worker 上时，一个长 Prefill 会把正在 Decode 的所有请求卡顿几百毫秒。
   - **解法：P/D Disaggregation（Prefill/Decode 分离）**——专门的 Prefill 集群算完首字和 KV Cache，再通过高速网络（NVLink / RDMA / NIXL）把 KV Cache 传给 Decode 集群慢慢吐字。

2. **传统负载均衡把 KV Cache 命中率打成 0%**：
   - 多轮对话（比如 Agent 连续调工具 20 轮，每轮前面 32K token 的系统提示词 + 历史记录完全一样）如果被 Round-Robin 随机打到不同 GPU，每台 GPU 都要把 32K token 从头算一遍（Re-prefill），算力浪费 90%+，TTFT 暴涨。
   - **解法：KV-Aware Routing（KV 感知路由）**——Router 在集群全局维护一张“**哪段 Token 前缀的 KV Cache 正在哪台 Worker（甚至哪个存储层 HBM/DRAM/SSD）上**”的实时索引，把请求精准路由到命中率最高、且队列不拥堵的 Worker。

3. **多副本 Router 状态不同步 + 热点打爆单机**：
   - 光看“谁命中最高”会把所有同前缀请求全灌给一台 Worker，把它的 Prefill 队列打爆（尾延迟飙升）。
   - 同时生产环境往往部署多个 Router 副本，如果它们各自记账（谁正在跑哪些请求、预占了多少 KV 显存），就会产生决策冲突。
   - **解法：全局 Slot 记账 + 多副本状态同步（Replica Sync）+ 成本函数（Cost Function）**——在“KV 命中收益”与“排队/显存负载成本”之间动态权衡。

**一句话定位**：
> **vLLM / SGLang 是“单机/单组 GPU 的发动机”，而 NVIDIA Dynamo 是用 Rust 打造的“分布式推理集群大脑（路由 + KV 全局索引 + P/D 编排 + 准入控制 + 故障恢复）”。**

---

## 2. 整体架构：纯 Rust 的 `lib/router` 流水线

Dynamo 最核心、最值得贡献、且**100% 纯 Rust + 无需 GPU 即可单测/压测**的部分，就是 [lib/router/README.md](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/README.md) 里的 **13 个核心 Crate + 5 个 Runtime 耦合 Crate**。

设计上非常干净——采用 **“无横向耦合的流水线架构（Scheduler Kernel）”**：各个阶段彼此不直接发消息，而是由 `dynamo-scheduler` 像管道一样把上一阶段的输出作为下一阶段的输入串起来：

```mermaid
flowchart LR
    Req["用户请求 (Prompt Tokens + Session ID)"] --> Hash["dynamo-kv-hashing<br/>分块哈希计算"]
    Hash --> Idx["dynamo-kv-indexer<br/>全局前缀树匹配<br/>(哪台 Worker 命中多少块)"]
    Idx --> Slot["dynamo-slot-tracker<br/>& session-affinity<br/>在途负载 + 会话粘性"]
    Slot --> Adm["dynamo-admission<br/>准入控制 / 排队 / 过载拒绝"]
    Adm --> Sel["dynamo-worker-selection<br/>成本函数打分选出最优 Worker"]
    Sel --> Hint["dynamo-kv-hints<br/>生成 KV 预取/迁移提示"]
    Hint --> Host["dynamo-router-host<br/>执行 P/D 分发与流式转发"]

    Eng["vLLM / SGLang / Mocker Workers"] -->|"ZMQ / NATS KV Events<br/>(BlockStored / Removed / Cleared)"| Agent["dynamo-kv-state-agent<br/>& dynamo-state-sync"]
    Agent --> Idx
    Agent --> Slot
```

### 核心 Crate 速查（对应你的 Rust + Memorystore 知识地图）

| Crate | 路径 | 干什么的（大白话） | 和你熟悉的系统类比 |
| :--- | :--- | :--- | :--- |
| **`dynamo-kv-hashing`** | [kv-hashing](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-hashing) | 把 token 序列按固定块大小（如 16/64 tokens）做成**前缀链式哈希**（`xxhash`），并统一多模态图片/视频的块标识 | 内容寻址的 Key 生成器 |
| **`dynamo-kv-events`** | [kv-events](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-events) | 定义引擎上报的 KV 变更事件（`BlockStored`、`BlockRemoved`、`AllBlocksCleared`）、重放游标与存储层级（HBM / Host DRAM / Disk / Shared） | Binlog / CDC 变更流协议 |
| **`dynamo-kv-indexer`** | [kv-indexer](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer) | **全仓最硬核的数据结构层**！维护全局前缀索引（压缩 Radix Tree、`BranchShardedIndexer`、并发树、Cuckoo Filter、近似 LRU、低层存储续接索引、Session Prefix Index），输入 KV 事件，输出每个 Worker 的命中块数（Overlap Score） | 分布式内存索引引擎（极像 `Rudis` 的并发数据结构核心） |
| **`dynamo-slot-tracker`** | [slot-tracker](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/slot-tracker) | 追踪每台 Worker 当前在途的 Prefill token 数、Decode 活跃序列、已预占 KV 块，并支持多 Router 副本间的 ZMQ/NATS 状态同步（含 `PromptMembershipTrie`） | 分布式锁/配额记账与 Gossip/Replica Sync |
| **`dynamo-session-affinity`** | [session-affinity](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/session-affinity) | 维护 `session_id -> worker` 粘性绑定及跨 Router 副本复制 | Sticky Session 路由表 |
| **`dynamo-worker-selection`** | [worker-selection](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/worker-selection) | 拿到候选 Worker 表（命中分 + 负载 + 粘性），通过可插拔策略（如默认成本函数、Two-Tier Cost Function）选出最终 Worker | 调度器打分插件 |
| **`dynamo-admission`** | [admission](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/admission) | 决定请求立刻放行、排队等待还是直接返回 429/503 过载拒绝 | 限流器与背压队列 |
| **`dynamo-scheduler`** | [scheduler](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/scheduler) | 原子化串联上述 5 个阶段的主控内核 | 查询执行器主循环 |
| **`dynamo-mocker`** | [mocker](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/mocker) | **无 GPU 神器**！纯 Rust 模拟真实 LLM 引擎的 KV Cache 分配/淘汰、Prefill/Decode 调度与 KV Event 上报，可在 CPU 上跑完整的分布式端到端压测 | 分布式集群仿真器 |

---

## 3. 深入看最核心的两个机制

### 3.1 `dynamo-kv-indexer` 是怎么做到高并发低延迟的？
打开 [kv-indexer/src/lib.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/lib.rs) 可以看到，它针对不同并发规模演进了多层数据结构：
- **单树版**：`RadixTree` / `PositionalRadixTree` / `CompressedRadixTree`（压缩单链节点，减少指针跳跃和内存开销）。
- **并发与分片版**：
  - `ConcurrentRadixTreeCompressed`：细粒度并发压缩前缀树。
  - `ThreadPoolIndexer` + **`BranchShardedIndexer`**（按前缀分支把树分片到多个 shard / worker 线程，避免全局大锁）。
- **近似路由模式（Approximate / Predict-on-Route）**：当引擎不开 KV Events 时，Router 可以根据自己派发出去的请求“预测”哪台 Worker 缓存了哪些前缀，并用 `ApproximateLru` + TTL 模拟淘汰。
- **多级存储感知（Lower-tier Indexers）**：除了 GPU HBM，还索引 Host DRAM / SSD / Mooncake 等共享层的块命中，并用加权 Overlap Score 打分。

### 3.2 路由打分的核心博弈：Cache Hit vs. Queue Load
Router 拿到每台 Worker 的 `overlap_blocks`（命中块数）和 `potential_active_tokens`（当前排队+正在算的 Prefill token + Decode KV 占用）后，计算成本函数：
- **命中越多 → 未命中需要重算的 Prefill token 越少 → 成本越低**；
- **排队越长 / 显存越满 → 等待时间越长 → 成本越高**。
- 当集群过载或出现“热点前缀”时，如何既不把单台 Worker 打死、又不把多轮对话的缓存白白踢掉，是当前 Dynamo Router 社区最活跃的优化战场（如 Two-Tier Cost Function、Shortest-Prefill-First 计价、Session-Aware 索引）。

---

## 4. 关键调研发现：哪些 Issue 已被占坑 vs 哪些高价值 Issue 仍可切入？

> ⚠️ **防撞车提醒**：我们刚刚逐一检索了 `ai-dynamo/dynamo` 的全部 Open PR，发现几个热门 Issue **已经有人提了 PR**，千万别重复造轮子：
> - `#19148`（Prompt-trie cleanup 阻塞副本同步）→ 已有 PR `#19153`、`#19154`
> - `#20816`（`BranchShardedIndexer::apply_removed` 双查 DashMap）→ 已有 PR `#20817`
> - `#21250`（Shortest-Prefill-First 计价）→ 已有 PR `#21247`
> - `#21335`（KV events 覆盖过期 predict-on-route）→ 已有 PR `#21253`

### ✅ 当前**未被认领（无 Open PR）**的高价值纯 Rust 候选清单

| 优先级 | Issue | 涉及 Crate | 核心问题与架构价值 | 适合讲的面试点 |
| :---: | :--- | :--- | :--- | :--- |
| **🔥 P0** | **`#21381`** `[CONTRIBUTION]: Account for queued prefill and KV footprint in two-tier routing` | `dynamo-router-policies` (`two_tier_cost_fn.rs`) | 默认 Two-Tier 路由在长上下文过载时，高缓存命中 Worker 即使排队爆表也会赢，导致 **P90 TTFT 劣化 +1.6s**。引入 `prefill_gate_tokens` + `kv_weight` 代价门控，可将 P90 TTFT 从 4.68s 压回 3.07s（**-34%**） | 缓存局部性 vs 尾延迟排队的量化权衡（可用 `mocker` 完整复现压测！） |
| **🔥 P0** | **`#21360`** `[BUG]: HiCache Router drops all Mooncake routing hints when its index exceeds capacity` | `dynamo-kv-indexer` / `dynamo-kv-hints` | 当索引超过容量阈值时，整个 Mooncake 路由提示被一把清空（缓存雪崩），而不是按 LRU/增量淘汰 | 分布式缓存索引容量上限与防雪崩淘汰策略 |
| **⭐ P1** | **`#21404`** `[BUG]: Inhibited worker returns to full traffic on the next reconcile tick with no probe` | `dynamo-runtime` / `dynamo-router-host` | 故障隔离（Inhibit）的 Worker 在下一次 reconcile 时未经探测直接恢复全量流量，且隔离时长被截断，引发级联故障 | 分布式熔断器（Circuit Breaker）、半开探测与慢启动恢复 |
| **⭐ P1** | **`#21446`** `[BUG]: A map-form AllBlocksCleared that names a medium clears every tier` | `dynamo-kv-events` / `dynamo-kv-indexer` | 指定某个存储介质（如只清 Host DRAM）的 `AllBlocksCleared` 事件误把 HBM/Disk 所有层级全清了 | 多级缓存一致性的事件语义隔离 |
| **⭐ P1** | **`#21374`** `[FEATURE]: Expose pre-overload Prefill ranks and typed overload rejection` | `dynamo-admission` / `dynamo-worker-selection` | 暴露准过载 Prefill Rank 状态与类型化过载拒绝，支撑上游弹性扩缩容与精细背压 | 背压信号透传与优雅降级 |

> **主动挖矿机会（超越现有 Issue）**：除了认领上面这些 Issue，你完全可以用你做 `Rudis` 的功底，直接对 [dynamo/lib/router/kv-indexer](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer) 跑一遍 `criterion` / `flamegraph` CPU profiling（高并发 Zipf 热点 + Eviction Storm），自己挖出新的锁竞争 / 内存分配 / 分片倾斜瓶颈并提 RFC + PR——这种“**自己用 Profiling 发现并根治系统级瓶颈**”在面试里比单纯认领 Issue 含金量高一个量级！
