# 深入 NVIDIA Dynamo：从分布式缓存视角彻底读懂纯 Rust LLM 推理路由器

> **阅读对象与定位**：本文专门写给有分布式缓存（Redis / Rudis / Memorystore）、存储或查询引擎背景、但刚切入 AI Infra 推理路由领域的工程师。我们**不假设你背过任何 LLM 推理术语**——每一个缩写、每一笔显存算账、每一条并发不变量，都会从第一性原理讲透，并直接映射到你熟悉的 Redis 概念与 `ai-dynamo/dynamo` 最新 `main` 分支（v1.9）的真实 Rust 源码路径。
>
> 本地仓库路径：[dynamo](file:///usr/local/google/home/warrenzhu/github/dynamo)

---

## 一、零门槛前置背景：为什么传统负载均衡在 LLM 场景全面失效？

如果你用过 Nginx、Envoy 或 Redis Cluster，脑子里的“缓存与路由”直觉大概是这样的：
- Key 是扁平的字符串，精确匹配（`O(1)` 哈希槽），要么命中（1）要么不命中（0）；
- 一次 `GET` 只要几微秒，所有请求的 CPU 开销几乎一模一样；
- 内存满了直接 LRU 淘汰或返回 OOM，不会拖垮整个节点。

**在 LLM 推理集群里，这三条直觉全部崩塌。** 要理解 NVIDIA Dynamo 为什么必须花这么大力气用 Rust 造一套 13 个 Crate 的“集群大脑”，必须先看懂大模型推理的 6 个物理现实。

### 1. Token 与 Tokenizer：路由器眼里没有“字符串”，只有 `u32` 数组
大模型不直接处理汉字或英文单词，入口处会先由 **Tokenizer（分词器）** 把文本切成一串整数 ID（`Vec<u32>`，称为 **Token**）。
- **关键坑点**：BPE 分词存在边界效应——`tokenize(A + B)` 不一定等于 `tokenize(A) + tokenize(B)`；换一个 Chat Template 或 Tokenizer 版本，整串 Token ID 都会变。因此 **Router 必须与后端引擎用完全一致的 Tokenizer 和模板**，否则下面要讲的前缀哈希匹配率直接跌成 0%。

### 2. 一次推理的两个物理阶段：Prefill（短跑）与 Decode（马拉松）
用户发来一段 8,000 Token 的提示词（Prompt），要求模型输出 500 个 Token，GPU 内部会经历两个物理特性完全相反的阶段：
- **Prefill（预填充 / 首字计算）**：一次性把 8,000 个输入 Token 并行跑完前向计算，算出第 1 个输出 Token。它的注意力计算复杂度是 $O(n^2)$，线性层是 $O(n)$，属于典型的 **Compute-Bound（算力密集）**，直接决定 **TTFT（Time To First Token，首字延迟）**。
- **Decode（自回归解码 / 逐字生成）**：接下来每一步只吐出 **1 个** 新 Token，但为了算这 1 个 Token，GPU 每一步都要把前面所有历史 Token 的注意力中间结果（KV Cache）从显存（HBM）里完整搬进算力单元读一遍！所以它是典型的 **Memory-Bandwidth-Bound（显存带宽密集）**，决定 **TPOT / ITL（Time Per Output Token / Inter-Token Latency，每字吐字间隔）**。

顺手把面试和源码里天天出现的缩写一次认全：
- **ISL / OSL**：Input / Output Sequence Length（输入长度 / 输出长度）。
- **E2E Latency**：端到端总延迟 = `TTFT + OSL × TPOT`。
- **Throughput vs. Goodput**：前者是总吐字速度（tok/s），后者只统计**同时满足 TTFT 和 TPOT 的 SLA/SLO（服务等级目标）**的有效吞吐。
- **MFU / HBM**：Model FLOPs Utilization（算力利用率）/ High Bandwidth Memory（GPU 高带宽显存）。
- **TP / DP / PP / EP**：张量并行 / 数据并行 / 流水线并行 / 专家并行。特别注意 **DP Attention（注意力数据并行，如 DeepSeek MoE）**：同一个 Worker 进程里会有多个独立的 `dp_rank`，各自维护独立的 KV Cache 显存池和调度队列，所以 Dynamo 里的**最小路由单位不是 IP/Pod，而是 `(worker_id, dp_rank)`**！

### 3. KV Cache 到底有多大？算一笔硬账就懂为什么要“绕着它做路由”
Transformer 每一层都会为每一个 Token 缓存一份 Key 向量和 Value 向量，统称 **KV Cache**。单 Token 的显存占用公式极其简单：
$$\text{每 Token KV 大小} = 2 \text{ (K 和 V)} \times \text{层数} \times \text{KV 头数} \times \text{head\_dim} \times \text{每元素字节数}$$

代入两个真实模型算一下：
- **Llama-3-8B**（32 层，GQA 8 个 KV 头，head_dim=128，BF16=2B）：$2 \times 32 \times 8 \times 128 \times 2 = \mathbf{128\text{ KiB/token}}$。一条 4K Prompt 就占 **512 MiB**。
- **Llama-3-70B**（80 层，GQA 8 个 KV 头，head_dim=128，BF16=2B）：$\mathbf{320\text{ KiB/token}}$。一条 8K Prompt 单请求就吃掉 **2.5 GB 显存**！
- **不同注意力架构的“缓存价值密度”**：MHA（多头）→ GQA（分组头）→ MQA（单头）→ **DeepSeek MLA（Multi-head Latent Attention）**，MLA 把 KV 压缩成低维潜向量，单 Token 只有约 70 KB，比 70B GQA 小好几倍。

### 4. PagedAttention（分块）与 Prefix Caching（前缀复用）的两条铁律
为了避免连续显存分配造成的碎片，vLLM / SGLang 等引擎把 KV Cache 像操作系统虚拟内存页（或 Redis 的 Slab）一样，按固定 `block_size`（比如 16、64 或 128 个 Token）切成一个个**逻辑块（Block / Page）**按页分配、引用计数共享和 LRU 淘汰。

但 KV Cache 复用有两条**死规律**：
1. **只能从第 0 个 Token 开始连续匹配（前缀依赖）**：因为因果注意力（Causal Attention）和旋转位置编码（RoPE）让第 $i$ 个 Token 的 KV 严格依赖前面 $0..i-1$ 的所有 Token。**只要第 3 块不一样，哪怕第 4~100 块文字一模一样，KV 也完全不同，绝对不能复用！**
2. **只有填满 `block_size` 的完整块才进入前缀缓存**：比如 `block_size = 16`，来了 38 个 Token，只有前 2 个完整块（0..15, 16..31）会被哈希并共享；最后 6 个零头（partial tail）不入前缀树。

> **【Redis 思维切换点】**：在 Redis 里，Key 是扁平的、命中是 0/1；在 LLM 路由里，**Key 是一条变长前缀路径，命中程度是连续值（0% ~ 100%）**——哪怕只命中前 80% 的前缀，就能省掉 80% 的 Prefill 算力！而且连续批处理（Continuous Batching）+ 分块预填充（Chunked Prefill）让同一张卡的负载变成了多维动态量（待算 Prefill Token + 活跃 Decode 块数），**100 个 32-Token 请求和 100 个 32K-Token 请求的压力完全不是一个量级**。

### 5. PD 分离与 Dynamo 的生态定位
当单机混部扛不住严苛的 TTFT + TPOT 双重 SLA 时，超大规模集群会采用 **PD Disaggregation（Prefill-Decode 分离）**：专门的 Prefill 集群算完首字和 KV，再通过 **NIXL（NVIDIA Inference Xfer Library，底层走 UCX / GPUDirect RDMA）** 零拷贝把 KV 传给 Decode 集群慢慢吐字。

**NVIDIA Dynamo（Apache 2.0，主语言 Rust）就是坐落在 vLLM / SGLang / TensorRT-LLM 之上的分布式集群操作系统**，底层由三个解耦平面构成：
- **Discovery Plane（发现平面）**：管理 Worker 注册、健康与租约（K8s CRD / etcd）。
- **Request Plane（请求平面）**：承载前后端流式请求转发（TCP / NATS / Velo）。
- **Event Plane（事件平面）**：异步广播毫秒级 KV 缓存变更事件与前向推理指标（ZeroMQ / NATS JetStream）。
- **Planner**：根据实时负载动态做 P/D 扩缩容。

---

## 二、纯 Rust `lib/router` 架构总览：为什么拆成 13 个 Crate？

打开 [lib/router/README.md](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/README.md)，Dynamo 把路由器精心拆成了 **13 个无 Runtime 依赖的核心纯 Rust Crate** + **5 个运行时耦合 Crate**。这么拆的最大工程红利是：**每一层都能脱离 Python 和 GPU 单独做 `cargo test` 和 `criterion` 微基准压测**（比如 `mooncake_bench` 直接测 `dynamo-kv-indexer`）。

架构采用**严格单向流水线（Scheduler Kernel）**——各阶段彼此不直接发消息，全部由 `dynamo-scheduler` 原子化串联：

```mermaid
flowchart LR
    Req["1. 请求进入<br/>(Tokens + Session + LoRA/MM)"] --> Hash["2. dynamo-kv-hashing<br/>切块 + 链式哈希"]
    Hash --> Idx["3. dynamo-kv-indexer<br/>并发压缩前缀树查命中块数<br/>(OverlapScores)"]
    Idx --> Slot["4. dynamo-slot-tracker<br/>& session-affinity<br/>在途负载账本 + 会话粘性"]
    Slot --> Adm["5. dynamo-admission<br/>过载检查 / 排队 / 429 拒绝"]
    Adm --> Sel["6. dynamo-worker-selection<br/>Default / Two-Tier 成本函数打分"]
    Sel --> Hint["7. dynamo-kv-hints<br/>生成 KV 预取/跨层迁移提示"]
    Hint --> Host["8. dynamo-router-host<br/>登记槽位 -> P/D 转发 -> 回调释放"]

    Eng["vLLM / SGLang / TRT-LLM / Mocker"] -->|"ZMQ / NATS KV Events"| Sync["dynamo-kv-state-agent<br/>& dynamo-state-sync"]
    Sync --> Idx
    Sync --> Slot
```

---

## 三、地基协议：`kv-hashing` 与 `kv-events`

### 3.1 `kv-hashing`：为什么每个块必须有两种哈希？
在 [kv-hashing](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-hashing) 里，每个完整块同时对应两个 64 位哈希（底层用 `xxhash3`）：
1. **`LocalBlockHash`**：只对当前这 1 块里的 `block_size` 个 Token（加上可选的 `lora_name`、`cache_namespace/salt`、多模态媒体哈希）算哈希。
   - **为什么多模态必须混入媒体哈希？** 因为图片在 Token 序列里往往只是一串相同的 `<image_pad>` 占位 ID！如果不把图片内容哈希混进去，两张完全不同的图会算出相同的 Token 哈希，引发假命中。
2. **`ExternalSequenceBlockHash`（链式序列哈希）**：等价于 `H(parent_seq_hash, local_hash_i)`，像 Git Commit Hash / Merkle Chain 一样把整条前缀血统编码进去。
   - **反例**：Prompt A = `[B0, B1, B2]`，Prompt B = `[B0, B1', B2]`。虽然两者的第 3 块文字都是 `B2`（`LocalBlockHash` 相同），但父链不同，所以 `ExternalSequenceBlockHash` 必然不同，彻底杜绝跨上下文缓存投毒。
   - **为什么要同时保留两种？** 前缀树的每条边用 `LocalBlockHash` 即可（因为树路径本身已经代表了父链）；但引擎发 `Removed(block_hash)` 要删某个块时，没有父路径，必须用全局唯一的 `ExternalSequenceBlockHash` 走反查表定位！

> **【新人排障第一大坑】**：Router 和引擎之间的 `block_size`、Tokenizer/Chat Template、哈希种子（或 vLLM 侧的 `PYTHONHASHSEED`）只要有一丁点没对齐，**系统不会报任何错，只是前缀命中率静默归零**！但反过来说，极低概率的 64 位哈希碰撞也**不会导致生成结果出错**——因为 Router 索引只是 Soft-State 路由提示，引擎内部有自己的精确块校验。

### 3.2 `kv-events`：异步变更流、Gap 检测与幂等契约
引擎每完成一块 KV 提交（注意：是**提交到可复用前缀缓存时**，而不是刚分配显存时），会批量发送三类事件（经 ZMQ PUB → `kv-state-agent` → NATS/JetStream）：
- **`Stored { parent_hash, blocks: [{tokens_hash, block_hash}] }`**：新写入前缀块。
- **`Removed { block_hashes }`**：显存 LRU 淘汰块。
- **`Cleared`**：整池清空（如 `reset_prefix_cache` 或引擎重启）。

**核心一致性机制（【Redis 类比】：完全等价于 Redis 主从复制 `repl_offset` + `PSYNC`！）**：
- **单 Worker 内保序**：每个 `(worker_id, dp_rank)` 维护单调递增的 `event_id`。不同 Worker 的块彼此独立，因此事件摄取可以按 Worker 完美并行。
- **Gap Detection（断号检测）**：如果 Router 收到 `event_id = 105`，上一个却是 `102`，说明丢包了！此时必须触发 Replay 补拉，补不上就清空该 Worker 状态并做快照全量同步（类似 Redis `PSYNC` 退化为 RDB 全量同步）。
- **孤儿事件与幂等性**：JetStream 是 At-Least-Once（至少一次）投递，重连/回放会产生重复事件，因此重复 `Stored` 必须是 no-op、删不存在的块必须忽略；如果 `Stored` 带来的 `parent_hash` 在树里找不到（比如 Router 中途刚启动），只能丢弃告警，这就是“冷启动盲区”。
- **背压铁律**：宁可丢弃索引事件导致短暂命中率下降，**绝对不能反向阻塞 GPU 推理引擎的调度主循环**。

---

## 四、全仓最硬核的数据结构：`dynamo-kv-indexer` 的并发演化

如果你写过 `Rudis` 或 Redis `rax`，读 [kv-indexer/src/lib.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/lib.rs) 会极度亲切——Dynamo 的前缀索引经历了四代架构演化：

1. **第一代：单线程 Actor `RadixTree`**
   - 类似 Redis 单线程事件循环：一个线程独占整棵树，通过 `mpsc` 收事件和查询。无锁、强一致，但单核天花板低，查询和写入互相串行。
2. **第二代：按 Worker 分片（`KvIndexerSharded`）**
   - 写入只去 1 个分片，但每次查询要 **Scatter-Gather** 扇出到所有分片再合并；而且公共 System Prompt 在 $N$ 个分片里重复存 $N$ 份，内存放大 $N$ 倍。
3. **第三代：按前缀分支分片（`BranchShardedIndexer`）**（[branch_sharded.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/branch_sharded.rs)）
   - 顶层保留一棵浅层路由前缀树（深度 `max_routing_depth`），遇到分叉时把不同前缀子树路由到不同后端 Shard（类似把一棵大树按枝干切分），这样一次查询只需命中 1 个 Shard，不再全扇出！
   - **架构局限（热键倾斜）**：如果 90% 请求共享同一个超长 System Prompt，它们在浅层全走同一条枝干，最终都会落入**同一个 Shard**——这和 Redis Cluster 的“热 Key 倾斜”完全同构！所以单个 Shard 内部的数据结构本身必须扛得住高并发。
4. **第四代：分片内部引擎 `ConcurrentRadixTreeCompressed`（CRTC）**（[官方设计文档](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/concurrent_radix_tree_compressed/README.md)）
   - 这是 Dynamo 工程含金量最高的数据结构，藏着 **7 个神级 Rust 并发优化**：
     1. **路径压缩边（Compressed Edge）**：无分叉的一整条 Prefill 链压成一个节点里的 `Vec<(LocalBlockHash, ExternalSequenceBlockHash)>`；Decode 阶段新块直接往叶子尾部追加，不用每块 new 一个节点。
     2. **按 Worker 截断（Per-Worker Cutoffs）**：节点里分 `full_edge_workers`（完整覆盖整条边的 Worker）和 `worker_cutoffs`（只覆盖前 `k` 块的 Worker）。当某台 Worker 淘汰尾部几块时，**只需改它的 `cutoff` 数字，完全不需要物理分裂树节点**！
     3. **只分裂、不合并 + 粘性内部节点（Sticky Internal Node）**：一旦节点长过子节点，即使后来子节点全被清理光了，它也永久标记 `internal = true` 不再开放叶子追加，彻底消除清理与追加并发的 ABA 竞态。
     4. **紧凑反查索引（`edge_index`）**：边长 ≤16 块时不建索引直接从尾扫；>16 块才建紧凑开放寻址表（`u32` 下标，仅占 5~11 字节/块），边分裂时前缀表 $O(1)$ 复用。
     5. **按 Lane 托管引用计数（`LaneLookup`）**：每条事件处理线程（Lane）本地维护 `ExternalHash -> Node` 反查表，且**每个不同节点只持有一份 `Arc`**，靠本地计数管理——增删块时**完全不碰全局 `Arc` 原子引用计数**，消除多核 CPU Cache-Line Bouncing！
     6. **细粒度读写锁 + 版本门控（`shape_gate` & `shape_version`）**：
        - `children` 在 ≤4 个子节点时用小有序列表，超过 4 个自动升级为 `DashMap`（高扇出写不阻塞读）；
        - 热读路径（`find_matches`）**不拿 `shape_gate`**，只拿轻量共享读锁，允许在极端并发分裂瞬间轻微低估分数（Soft-State 哲学：绝不 panic、绝不越界高估，换来极致读吞吐！）。
     7. **64 位 XOR 指纹跳过求交（Equal-Set Skip）**：沿树向下匹配时，每跳都要把“仍在匹配的 Worker 集合”和当前节点的 `full_edge_workers` 求交。CRTC 给每个 `WorkerSet` 维护了成员 64 位哈希的 **XOR 指纹**——如果大小和指纹都相等，直接 $O(1)$ 跳过整次集合求交！**实测在 128-Worker Mooncake 回放上直接把 Lookup P50 降低了 34%**！
     8. **双轨死叶回收 + 惰性反查修复（Lazy Lookup Repair）**：删光持有者的死叶子不会阻塞写路径，由 per-lane 队列批量摘除 + 后台 `kv-maint` 线程兜底清扫（确认 `Arc::strong_count == 2` 才安全摘除）；跨线程分裂导致其他 Lane 反查表过期时，等下次真正访问 miss 时再向下扫描惰性修复。

---

## 五、在途盲区治理：`slot-tracker`、`PromptMembershipTrie` 与多副本同步

即使 `kv-indexer` 做到了微秒级，如果只看后端发来的 KV Events，上线立刻会撞上**“在途惊群（Thundering Herd）”**：
- 时刻 `t=0`：请求 A（32K Prompt）被派给 Worker 1，Worker 1 要花 800ms 才能算完 Prefill 并发出 `BlockStored`。
- 时刻 `t=10ms`：一模一样前缀的请求 B、C、D 涌进来——此时 `kv-indexer` 里查不到 Worker 1 的缓存，且引擎心跳还没上报新负载，于是 Router 把 B、C、D 也全砸向 Worker 1 或散落到 4 台机器全量重算！

### 1. `slot-tracker`：零延迟本地预测账本 + RAII 铁律
[slot-tracker](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/slot-tracker) 在 Router 本地维护每台 `(worker_id, dp_rank)` 的**实时在途槽位账本**，生命周期严格走三态机：
```text
派发请求 (add_request)
  ──► [Prefill 态]：记入 booked_prefill_tokens + 预期 KV 块
        │  收到第 1 个输出 Token (mark_prefill_completed)
        ▼
      [Decode 态]：立刻释放 prefill 算力负载，保留并随输出增长累加 active_decode_blocks
        │  请求完成 / 超时 / 客户端断开 (free)
        ▼
      [Released]：彻底清空槽位
```
> **【Rust 工程生死坑】**：槽位释放必须绑定 RAII Guard（`Drop`）。只要有一条异常路径（比如客户端 HTTP 半途断连）漏调了 `free`，这个 Worker 的预测负载就会永久虚高（**Ghost Load / 幽灵负载**），久而久之彻底被 Router 饿死！

### 2. `PromptMembershipTrie`：为什么不能直接并进 `kv-indexer`？
`slot-tracker` 内部还维护了一棵专门的 `PromptMembershipTrie`（记录哪些前缀**正在途**派往了哪台 Worker）：
- 它和 `kv-indexer` 职责分离：`kv-indexer` 是**引擎已落盘的观测事实**（靠 KV Events 驱动），`PromptMembershipTrie` 是**Router 自己派出去的乐观预测**（随请求完成/超时撤销，不污染真实索引树）。

### 3. 多副本 Router 同步（Replica Sync）
生产环境通常会起 2~4 个 Router 副本扛入口流量：
- **KV Indexer 不需要副本间同步**：所有 Router 订阅同一个 NATS 事件流，本质上是复制状态机，自动收敛到相同状态。
- **Slot Tracker 必须同步（`--router-replica-sync`）**：否则 4 个 Router 都以为 Worker 3 最闲，同时把脉冲流量砸过去引发羊群效应。副本间通过 ZMQ/NATS 异步广播 `add / mark_prefill_completed / free`；如果某个 Router 副本崩溃，靠租约/TTL 自动回收它留下的僵尸槽位。

---

## 六、核心调度博弈：`worker-selection` 成本函数与 `admission`

**必须先建立一条核心认知：缓存命中只是手段，不是最终目的。** 看一个直击灵魂的反例：

| 指标 | Worker 1（缓存热节点） | Worker 2（空闲冷节点） |
| :--- | :---: | :---: |
| 前缀命中率 | **90%** | 30% |
| 当前排队等待时间 | **800 ms** | 20 ms |
| 剩余 Prefill 计算耗时 | 50 ms | 200 ms |
| **预计真实 TTFT** | **850 ms（输！）** | **220 ms（赢！）** |

### 1. Default Cost Function（默认加权代价公式）
在 [worker-selection](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/worker-selection) 里，Router 对每台候选 Worker 计算统一代价（概念模型）：
$$\text{Cost}(w) = \alpha \cdot \underbrace{\max\left(0,\; \text{QueuedPrefillBlocks}(w) + \text{PromptBlocks} - \text{OverlapCredit}(w)\right)}_{\text{预计 Prefill 算力代价 } P_w} + \beta \cdot \underbrace{\text{ActiveDecodeBlocks}(w)}_{\text{显存/带宽压力 } D_w}$$
其中 `OverlapCredit` 会按存储层级加权（GPU HBM 权重最高，Host DRAM / Disk / Shared 层按加载开销打折）。
- **手算感受权重杠杆（假设新请求 100 块）**：
  - Worker A：命中 80 块（新算 20 块），排队 120 块（$P_A = 140$），活跃 Decode 400 块（$D_A = 400$）。
  - Worker B：命中 0 块（新算 100 块），排队 0 块（$P_B = 100$），活跃 Decode 50 块（$D_B = 50$）。
  - 即使 Worker A 命中了 80%，但因为排队太长，它的 $P_A = 140 > P_B = 100$，公式会自动把请求分流到空闲的 Worker B——**Worker B 算完后自然成了这份热前缀的新副本，自动打破正反馈热点循环（Positive Feedback Loop）**！
- **Tie-breaking（平局随机打破）**：冷启动全空闲时所有 Worker 代价都是 0，必须随机打破平局，绝不能按 ID 最小选 Worker 0！此外高并发下还可以用 **Softmax + Temperature** 引入受控随机性，防止多 Router 同时选中同一最优节点引发同步振荡。

### 2. Two-Tier Cost Function（两层策略）
单一线性加权在极端长上下文过载时容易失效。Two-Tier 把决策拆成两关：
1. **第一层（负载/容量硬过滤）**：先把明显过载或排队超阈值的 Worker 过滤掉，守住尾延迟底线；
2. **第二层（缓存命中优先 + 负载决胜）**：在健康候选池里优先选加权缓存命中最高者，避免热点缓存被轻微负载波动轻易打散。

### 3. `admission`（准入控制）与 `session-affinity`（会话粘性）
- **为什么 LLM 比 Redis 更怕过载？** Redis 内存满可以毫秒级 LRU 淘汰；LLM 显存满会触发 **Preemption（抢占正在生成的请求并把 KV Swap 到 CPU 或直接重算）**，引发剧烈抖动（Thrashing），吞吐暴跌、P99 飙升 10 倍。所以 `dynamo-admission` 在显存/队列到达硬红线时必须果断排队或返回 429/503（Load Shedding）。
- **`session-affinity`**：多轮 Agent 对话携带 `session_id` 时优先粘在同一台 Worker；但一旦该 Worker 触发过载红线，必须允许**过载逃生（Fallback）**，绝不能死守粘性把节点打穿。

---

## 七、无 GPU 开发与压测闭环：`mocker` 与 `mooncake_bench`

这是 Dynamo 对我们当前**纯 CPU 开发机**最友好、最杀手级的工程资产：
1. **`dynamo-mocker`**（[lib/mocker](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/mocker)）：纯 Rust 高保真推理引擎仿真器，完整模拟显存页表、LRU 淘汰、多项式 TTFT/ITL 物理耗时模型，并真实发射 `BlockStored/Removed` 事件流。我们不需要一块 GPU 就能在本地拉起 64 卡、128 卡仿真集群做端到端回归！
2. **`mooncake_bench`**（[lib/bench/kv_router/INDEXER_BENCH.md](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/bench/kv_router/INDEXER_BENCH.md)）：NVIDIA 官方基于 FAST'25 真实工业 **Mooncake Trace** 打造的 KV Indexer 压测框架。
   - **为什么绝不能用随机均匀 Prompt 测 LLM Router？** 因为随机 Prompt 缓存命中率恒为 0，根本测不出 RadixTree 锁竞争、热点分片倾斜和 Eviction Storm！只有带真实前缀复用拓扑、长尾分布和突发潮汐的 Mooncake Trace 才具有工程说服力。

---

## 八、给 Rust 贡献者的 4 条避坑铁律 & 实战切入方向

1. **防撞车**：Dynamo 社区极其活跃，几乎每个刚开的 Issue 旁边都有作者同步开的 PR（我们已排查 `#19148/#20816/#21250/#21335/#21360/#21404/#21446/#21374` 均有 Open PR）。写代码前务必先 `gh pr list` 查全仓。
2. **四大 Rust 并发深坑**：① 绝不持同步锁跨 `.await` 或在 Tokio Worker 线程里长持重锁；② 树节点只存紧凑 `u64` 哈希与 `u32` 下标，绝不存原始 `Vec<u32>` Token；③ 警惕大规模 Eviction Storm 下的锁竞争与内存峰值；④ 任何在途状态必须绑定 RAII `Drop` 防止幽灵负载。
3. **当前最有含金量的实战路径（路线 A：主动 Profiling 挖热点）**：
   - 在本地直接编译跑 `selection_core`、`worker_selection` 和 `mooncake_bench`（我们已实测 `dynamo-kv-indexer` 仅需 **35 秒编译、13 秒跑完 675 个单测**）；
   - 重点审计 `BranchShardedIndexer`（如 `route_stored` 每次事件都对外层 `worker_block_index` 拿独占写锁 `RefMut` 串行化同 shard 读写、`reconcile_active_workers` 双倍探测 `live_workers`）、`ConcurrentRadixTreeCompressed` 以及 `selection_core`（4096 workers 耗时 387 µs）的热路径，用真实 A/B Profiling 数据支撑一个零撞车的高影响力性能 PR！
