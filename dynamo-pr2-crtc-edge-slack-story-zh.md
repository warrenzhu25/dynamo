# Dynamo KV-Indexer 优化实战（二）：为什么 `shrink_to_fit()` 在 `mimalloc` 下会失效？——CRTC 边向量容量治理与 $\Theta(n^2)$ 陷阱复盘

> **对应上游 Issue**：`ai-dynamo/dynamo#16000` Part 2（`kv-router: CRTC keeps holder-less leaves until the 5-minute sweep, so most indexer memory can be dead leaves under churn`）
> **涉及核心文件**：[state.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/concurrent_radix_tree_compressed/state.rs)
> **最终验证**：69/69 CRTC 单元测试 + `clippy --all-targets -D warnings` 零警告 + 三方红队（Claude Opus 5.5 / Gemini 4 Neon / GPT-6.3 Astra）**3:0 全票 PASS**

---

## 第一章：背景——什么是 CRTC，以及 `#16000` 留下的另一半坑

在大模型推理路由（KV-Aware Routing）里，Dynamo 的核心数据结构之一是 **CRTC（`ConcurrentRadixTreeCompressed`，并发压缩基数树）**。
为了把百万级 KV Cache 块的内存压到极致，CRTC 不再像传统前缀树那样“一个 block 建一个节点”，而是把一整条没有分叉的连续 block 链压缩存进同一个节点的 `Vec<(LocalBlockHash, ExternalSequenceBlockHash)>`（每个元素 16 字节），叫做一条 **压缩边（compressed edge）**。

当多台 GPU Worker 同时服务大量多轮对话和系统提示词时，树上最频繁发生两类结构变化：
1. **叶子追加（`append_blocks_to_leaf`）**：同一个请求在 Decode 阶段不断吐出新 block，沿着叶子节点的边尾部追加。
2. **边切分（`split_off_suffix`）**：一个新请求前半段命中了某条长边（比如 100 块里的前 80 块），第 81 块开始分叉——此时需要把这条长边一刀劈成“内部前缀节点（前 80 块）”和“后缀子节点（后 20 块）”。

在 `ai-dynamo/dynamo#16000` 中，核心维护者 `@PeaBrane` 在 128-worker Mooncake 真实 trace 回放里发现 CRTC 内存被两件事吃光了：
- **问题 A（死叶子滞留）**：已由 PR `#16313` 修复（在叶子失去最后一个持有者时立即回收）。
- **问题 B（边向量容量黑洞，PR `#16313` 明确留给后续 PR）**：
  1. `split_off_suffix` 调用 `self.edge.split_off(pos)` 后，保留下来的**内部前缀节点永远不会再增长**，但它的 `Vec` 依然死占着切分前的超大 `capacity`（例如 1024 块的叶子在 `pos = 4` 切分，内部前缀 `len = 4` 却永久占着 `cap = 1024`！）。
  2. `append_blocks_to_leaf` 直接调用 `self.edge.extend(...)`，触发 Rust `Vec` 默认的 **2× 翻倍扩容**，导致大量活跃叶子常年留着高达 **100%** 的空闲容量（slack）。
  3. 据 `#16000` 维护者实测估算：仅解决 split prefix 的冗余容量就能在 sweep 后再省 **~16% 内存**（`~11 B/membership`），sweep 前边存储更是能从 `~1,355 MB` 降到 `~760 MB`。

---

## 第二章：面试级硬核细节——为什么不能直接调 `Vec::shrink_to_fit()`？

很多工程师第一反应是：“这还不简单？`self.edge.split_off(pos)` 之后加一行 `self.edge.shrink_to_fit()` 不就完了吗？”

**错！这就是生产系统里最容易踩的 Allocator 暗坑：**
- Rust 标准库的 `Vec::shrink_to_fit()` 底层调用的是 **`GlobalAlloc::realloc`**。
- 而 Dynamo 在生产环境使用的分配器是 **`mimalloc`**（`mi_realloc`）。为了避免频繁搬运内存，`mimalloc` 有一条经典优化规则：**当缩容后的新尺寸 $\ge$ 原可用块尺寸的一半时，`realloc` 直接原地返回，根本不会把多余内存还给分配器！**
- 也就是说，如果一条 100 块的边在 `pos = 60`（甚至 `pos = 80`）切分，调用 `shrink_to_fit()` 虽然逻辑上把 `Vec::capacity()` 改成了 60，但在 `mimalloc` 里底层物理页依然死占着 100 块的内存槽位！

**唯一能跨 `mimalloc` / `jemalloc` / `glibc` 100% 真正归还物理内存的做法**，是用 **`alloc + memcpy + free`**（即 Rust 里极其干净的 `self.edge = self.edge.to_vec()`）：
- `slice::to_vec()` 分配一块**精确大小的新内存**，把前缀拷贝进去；
- 赋值覆盖 `self.edge` 后，旧的超大 `Vec` 立即 `Drop` 并调用 `dealloc`，物理内存 100% 归还给 `mimalloc`！

---

## 第三章：第一版方案与红队抓出的 $\Theta(n^2)$ 暗雷

### v1 设计
在第一版里，我们在 [state.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/concurrent_radix_tree_compressed/state.rs) 做了三处改动：
1. **切分无条件精确重分配**：`let suffix_edge = self.edge[pos..].to_vec(); self.edge = self.edge[..pos].to_vec();`
2. **叶子受限扩容**：`leaf_edge_capacity(new_len) = new_len + (new_len / 4).max(1)`（1.25× 几何扩容，slack 上限 25%）。
3. **清理空 `worker_cutoffs` 哈希表**：`suffix_cutoffs` 改用懒初始化 `FxHashMap::default()`（不再按父节点大小盲目预分配），且父节点在所有部分持有者晋升为满覆盖后若表已空，立刻重置为 `FxHashMap::default()` 释放底层桶内存。

### 三方红队第 1 轮对抗：Claude & Gemini PASS，GPT-6.3 Astra 一剑封喉！
Claude Opus 5.5 和 Gemini 4 Neon 都给了 `PASS`，但 **GPT-6.3 Astra** 从算法对抗角度抓出了 **2 个极其精准的问题**：

1. **🔴 阻断项：反复近尾切分的 $\Theta(n^2)$ 拷贝退化**
   - 构造一个真实场景：一条长 `n` 的热门前缀边，新请求在 `n-1` 分叉（劈掉最后 1 块），接着又在 `n-2` 分叉（又劈掉 1 块）……一路切到 1。
   - 原版 `split_off` 只拷贝被切掉的 1 块，总拷贝量是 $\Theta(n)$；
   - 而 v1 每次都无条件 `self.edge[..pos].to_vec()`，拷贝量变成了 $(n-1) + (n-2) + \dots + 1 = \mathbf{\Theta(n^2)}$，而且全程在节点写锁内执行！
2. **🟡 次要项：大 batch 追加反而比原版更费内存**
   - 如果一个刚建好的 1 块叶子一口气追加 4,096 块（`new_len = 4097`），原版 `Vec::extend` 看到精确长度迭代器会直接精确分配 **4,097** 槽位；而 v1 的 `leaf_edge_capacity` 会多要 25%（分配 **5,121** 槽位），反而多浪费了 1,024 槽位！

---

## 第四章：v2 终极方案——几何阈值平摊，拿下 3:0 全票 PASS

对照隔壁 `EdgeIndex::truncate` 的设计哲学，v2 用不到 10 行代码把这两个问题彻底变成教科书级的最优解：

1. **切分采用 `> 25%` 几何阈值触发 `alloc + copy`**：
   ```rust
   let suffix_edge = self.edge.split_off(pos);
   if self.edge.capacity() > pos.saturating_add(pos / 4) {
       self.edge = self.edge.to_vec();
   }
   ```
   - **任意切掉 >20% 的常见切分**（如 100 块在 `pos = 4` 或 `pos = 79` 切分）：立刻触发 `alloc + copy`，**0% 冗余容量**，绕开 `mimalloc` 的 `realloc` 不缩容陷阱。
   - **极端反复近尾切分**（`80 → 79 → ... → 1`）：`79..=64` 期间**零前缀拷贝**，直到 `pos = 63`（已经累计切掉 >20%）才拷贝一次，平摊总拷贝量严格 $\le 5n = \mathbf{O(n)}$，绝不退化到 $\Theta(n^2)$！
   - **任意内部前缀节点的 slack 严格封顶 ≤ 25%**。
2. **大 batch 精确分配 + 增量 1.25× 几何扩容**：
   - 在 `append_blocks_to_leaf` 中，若 `new_len > old_cap * 2`（大批量追加），直接 `reserve_exact` 精确分配 `new_len`（0% 冗余，绝不比原版更费内存）；
   - 若 `new_len <= old_cap * 2`（增量追加），按 `1.25×` 几何扩容（slack 封顶 25%，均摊 $O(1)$）。
3. **强约束回归测试**：
   - 验证 `100 + 1 → split(80)` 精确缩容为 `cap = 80` 且 `worker_cutoffs` 释放归零；
   - 验证 `80 → 79 → ... → 1` 连续尾切中 `79..=64` 保持 `cap = 80` 不触发拷贝、`pos = 63` 精确触发缩容到 `63`，且总缩容次数 $O(\log n)$（保护平摊复杂度不被未来改动破坏）；
   - 验证增量单块追加全程 `cap <= len + max(len/4, 1)`，大 batch 追加 `1 → 4096` 精确分配 `cap = 4096`。

### 验证与性能数据
- **三方第 2 轮最终验证**：Claude Opus 5.5（`PASS`）、Gemini 4 Neon（`PASS`）、GPT-6.3 Astra（`PASS`）——**3:0 全票通过，0 阻断项**。
- **测试与静态检查**：`69/69` CRTC 单元测试 + `cargo clippy -p dynamo-kv-indexer --all-targets -- -D warnings` 全部零警告通过。
- **64 核 `mooncake_bench` Release 验证**：吞吐维持 `~538k block ops/s`（零回退），单次查询 p50 `~15 µs`（在 A/A 噪声范围内）。
- **总代码改动**：单文件 [state.rs](file:///usr/local/google/home/warrenzhu/github/dynamo/lib/router/kv-indexer/src/concurrent_radix_tree_compressed/state.rs) 生产代码仅 **~+25 行**，干净克制。

---

## 第五章：可复用的工程心得

1. **缩容前先问分配器怎么干活**：在 `mimalloc` / `jemalloc` 下，`Vec::shrink_to_fit()` 调 `realloc` 很可能只是改了个逻辑数字而不还物理内存；需要真缩容时，显式 `alloc + copy`（`.to_vec()`）才是跨分配器的硬保证。
2. **动态数据结构的扩缩容必须成对用几何阈值保护**：扩容用 `1.25×` 几何步长保证增量均摊 $O(1)$，缩容同样要用 `> 25%` 几何阈值触发，才能防止反复近尾切分退化成 $\Theta(n^2)$。
3. **测试不仅要测“省了内存”，还要测“没多拷贝”**：只断言 `cap <= 1.25 * len` 挡不住退回无条件拷贝的回归；加上“在 `79..=64` 不缩容、`63` 才缩容 + 缩容次数 $O(\log n)$”的边界断言，才能同时锁死空间与时间两道不变量。
