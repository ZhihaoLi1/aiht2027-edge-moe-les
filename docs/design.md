# AIHT2027 课题 7.3 技术方案设计：端侧 MoE 专家流式推理（LES）软硬协同优化

## 1. 背景与源码级问题定义

在端侧受限内存（4GB–12GB）设备上部署大参数量稀疏 MoE 模型（如 `MiniCPM5-15B-A2.5B` 160E/top-16、`MiniCPM-V-4.7-35B-A3B` 256E/top-8）时，单 token 激活参数仅 2.5B–3B，算力并非主瓶颈；**全部路由专家权重无法常驻内存而必须经闪存（NVMe/UFS）按需流式读取**，存储带宽与跨层同步尾延迟成为一等公民瓶颈。

基于对上游基线仓 `tc-mb/llama.cpp-omni`（`5b7bb3b3`）核心源码的逐行审计：
- **单文件专家主序布局（`tools/moe/convert_les_gguf.py` + `docs/les/les-gguf-format.md`）**：
  常驻权重（attention、norm、router、shared expert、可选预测头 `ffn_gate_inp_pred[_prev]`）置于文件前段并 `mmap`；路由专家按 `layer -> expert -> (gate|up|down)` 4096 字节页对齐打包进 `blk.{L}.moe_exps_packed.weight`（`GGML_TYPE_I8` 载体，纯 byte-move），保证**单专家单次 `preadv`** 且不跨多余物理页。
- **双视图物理槽位池（`src/models/minicpm5-moe.cpp` / `qwen35moe.cpp`）**：
  每个 `(family, bytes_per_expert)` 组分配一块连续后端缓冲区 `base`，总槽位数为 `prefill_cap + Σ_L (layer_c[L] + k_pf)`。Prefill 阶段使用偏移 `0` 的共享视图；Decode 阶段使用每层独立的 `.dec` 视图（跨 token 保留常驻热专家）。
- **无损跨层前瞻与异步预取（`src/llama-moe-slot.cpp`）**：
  计算第 `L` 层时，用第 `L+1` 层自身 router 或轻量训练预测头（`--moe-predictor`，结合上一 token 缓存于双 bank `prev_state` 的 `ffn_norm`）预测 top-`depth` 专家并投递后台 I/O 线程预读至目标层窗口（标记 `kSlotPending` 无锁读盘）。真实计算仍严格遵循第 `L+1` 层真实 router（*"never changes the output"*）。

---

## 2. 现有 LES 1.0 基线的四大工程缺口

1. **单步前瞻窗口与短计算层空泡（`predictor.scope = 1`）**：
   前瞻仅跨越相邻单层（`L -> L+1`）。当某层命中率高（实际 matvec 少）或层计算耗时短于后台 `preadv` 批次耗时时，下一层 `process()` 被迫等待或降级为同步 demand miss。
2. **无差别固定深度预取的带宽污染**：
   `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` 全局固定（默认 8）。对预测排序靠后、置信度低的尾部候选无条件发起 `preadv`，一方面冲刷窗口内高频热专家，另一方面占满闪存队列拖慢主线程高优 demand 读取。
3. **LRU 淘汰缺乏跨步频率记忆**：
   当前窗口内淘汰仅做「跳过本步预测集合的近似 FIFO/LRU（pass0 -> pass1）」，未结合 MoE 显著的幂律（Zipf）专家激活分布保护高频核心专家。
4. **格式层分组混合精度（`groups`）未端到端打通**：
   `les.moe.layout` JSON schema 支持单层多 `groups`，但 `convert_les_gguf.py` 仍要求同层专家单一步长；冷专家高压缩率 + 热专家高保真常驻的存储协同仍有显著空间。

---

## 3. 软硬协同优化路线（路线 C：无损调度底座 + 格式/硬件进阶）

### 阶段一：真冷盘可复现基准、源码缺陷修复与细粒度归因（已完成实测闭环）
- **物理冷盘尾延迟摸底（`bench-io`）**：利用 macOS Darwin `fcntl(fd, F_NOCACHE, 1)` 在 Apple M5 NVMe SSD 上测得单专家（`1320 KiB`）冷读 `P50 = 510.2 us`、`P95 = 8.42 ms`、`P99 = 27.40 ms`（53× 尾延迟尖峰）；并发随机带宽从单线程 `0.33 GB/s` 扩展至 4 线程 `2.99 GB/s`、16 线程 `4.15 GB/s`。
- **6 臂无损端到端基准（`baseline` on `MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`）**：
  - 全部 6 个实验臂均与 `mmap_oracle`（`9.90 t/s`）**逐 token 100% 严格一致**；
  - `cold_demand_only`（`4.90 t/s`，Demand 读取 `5013 MiB`）→ `les_window32_nopf`（`8.80 t/s`，命中率 `53.0%`）→ `les_trained_pred_d8`（**`9.80 t/s`，`2.00×` 加速，达全内存 `mmap` 速度的 99.0%**，命中率 `74.5%`，物理内存 footprint 仅 `1.71 GiB` / RSS `2637 MiB`）；
  - **关键实测发现（预取带宽反噬悖论）**：`les_trained_pred_d12`（`window=40, depth=12`）虽然将命中率进一步推高至 `83.3%`、按需读压至 `839 MiB`，但解码速度却回落 24.5% 至 `7.40 t/s`，直接证明尾部低置信度预取会加剧闪存队列竞争并暴露 P99 尾延迟。
- **两项上游可合入补丁（`patches/0001-*.patch`、`patches/0002-*.patch`）**：
  1. 修复 `omni-ios.cpp` 与 `token2wav-impl.cpp` 在 `ENABLE_COREML=OFF` 下的编译链接错误；
  2. 修复 `llama-moe-slot.cpp` 在独占上下文（`reuse_windows`）多轮对话 Prefill→Decode 切换时误清私有解码窗口缓存的回归缺陷、收敛 `ubatch_acc` 跨层行数跟踪边界，并将 `test-moe-slot-window.cpp` 泛化支持含前导 Dense 层（`leading_dense_block_count > 0`）的模型，三组不变量单测全量通过。

### 阶段二：无损调度器核心升级（主攻上游可合入 C++ 补丁）
1. **频率衰减混合槽位替换（LFU-Decay + Prediction Pinning）**：
   在 `llama-moe-slot.cpp` 每层窗口维护轻量 8-bit 指数衰减频次计数，优先淘汰「非本步预测且历史频次最低」的冷槽位（已在 `studio/app.py` 离线仿真器实现对照基线）。
2. **置信度/带宽自适应预取门控（Confidence-Gated Prefetch）**：
   基于预测分数间隔与当前层剩余槽位热度动态截断尾部低置信度预取，降低无效 `pfread` 带宽浪费，保障主路径 demand I/O 零排队。
3. **跨层非均匀窗口配比（`LLAMA_MOE_LAYER_WINDOWS` 自动寻优）**：
   基于 `LLAMA_MOE_SWEEP` 实测各层路由熵（Entropy），在相同总 RAM 预算下给高熵层分配更宽窗口、给低熵集中层收缩窗口。

### 阶段三：软硬与格式协同进阶
- **Metal 统一内存零拷贝与 `matmul-split`（A2 延后读取重叠）调优**：在 Apple Silicon 统一内存架构下联调 `LLAMA_MOE_MATMUL_SPLIT`，让已命中的前段专家先上 GPU 计算，并行拉取末尾缺失专家。
- **热度感知分组混合精度重打包**（配 `llama-perplexity` PPL 精度护栏）与魔搭创空间（Studio）交互看板交付。
