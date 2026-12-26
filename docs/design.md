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
  - **方法学修正（关于早期单次 `t/s` 波动）**：首轮单次运行中 `d=12` 曾录得 `7.40 t/s`；在第二轮 7 臂受控消融中，`d=12` 实测达到 `11.50 t/s`（并发 I/O / NVMe 状态会造成 1.5–1.6× 的墙钟抖动）。因此判定调度优劣**以确定性指标 `total[final] miss / MiB / pfskip / pfread` 为主判据**，端到端 `t/s` 仅在空载多轮中位数下对比。
- **阶段二：LFU-Decay 替换、热专家防驱逐、自适应预取门控与熵规划（已完成 C++ 落地与 7 臂验证）**：
  - 导出补丁 `patches/0003-les-add-lfu-decay-eviction-and-adaptive-prefetch-gate.patch`（`6c5423a`），全部新增开关默认关闭（零回归风险），在新策略开启下三组 `test-moe-slot-window` 单元测试 **3/3 全通**；
  - 7 臂受控消融（`artifacts/ablate_20261227_010657/summary.md`，全部 **100% 逐 token 无损一致**）：
    - `w=32, d=8`（同 864-slot 预算）：`d8_lru_base` (`12,303 miss / 15,859.3 MiB / pfskip=20`) → `d8_lfu_decay` (`12,174 / 15,693.0 MiB / pfskip=12`) → `d8_lfu_gated` (`12,073 / 15,562.9 MiB / pfread=1502`) → `d8_lfu_layerwin`（`tools/plan_layer_windows.py` 熵规划）**`12,033 miss / 15,511.3 MiB`（-270 miss, -348.0 MiB）、`pfskip=8`（-60%）**；
    - `w=40, d=12`：`d12_lru_base` (`10,595 miss / 13,657.6 MiB / pfskip=32 / pfread=2077`) → `d12_lfu_gated` **`10,146 miss / 13,078.8 MiB`（-449 miss, -578.8 MiB, -4.24%）、`pfskip=22`（-31.3%）、`pfread=1866`（-10.2%，`adapt_trim=368`）**。
- **已导出上游补丁清单（`patches/`）**：
  1. `0001-fix-omni-non-coreml-build-guards.patch`：修复 `omni-ios.cpp` 与 `token2wav-impl.cpp` 在 `ENABLE_COREML=OFF` 下的编译链接错误；
  2. `0002-les-preserve-exclusive-decode-window-and-fix-slot-test.patch`：修复 `llama-moe-slot.cpp` 在独占上下文（`reuse_windows`）Prefill→Decode 切换时误清私有解码窗口缓存、收敛 `ubatch_acc` 跨层行数跟踪边界，并将 `test-moe-slot-window.cpp` 泛化支持含前导 Dense 层的模型；
  3. `0003-les-add-lfu-decay-eviction-and-adaptive-prefetch-gate.patch`：实现可开关 `LLAMA_MOE_EVICT_POLICY=lfu-decay`、`LLAMA_MOE_HOT_PIN_MIN`、`LLAMA_MOE_PREFETCH_MAX_READ` 与 `LLAMA_MOE_PREFETCH_ADAPTIVE`。

### 阶段三：第二几何模型 `MiniCPM-V-4.7-35B-A3B` 跨架构验证（已完成空载实测闭环）
- **模型重打包与逐字节校验（`tasks/pack-model.sh`）**：将 `MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf`（`qwen35moe`，40 MoE 层 × 256 专家 / top-8，`14.44 GiB`）重打包为 4096 字节页对齐 LES 1.0 单文件（`resident_bytes = 1.55 GiB`，`expert_bytes = 12.89 GiB`），`convert_les_gguf.py verify` 通过 **`OK: 653 byte-identical (613 resident tensors + 40 expert regions)`**。
- **3/3 单元测试全通**：在 35B `qwen35moe` + `lfu-decay + hot_pin_min=3 + pf_adaptive=1` 下 `test-moe-slot-window` 三组不变量全量通过。
- **7 臂空载对照（`artifacts/ablate35b_20261227_014449/summary.md`）**：
  - 原始 `mmap_oracle`（全量常驻）在 32GB 统一内存下飙升至 **`26,402 MiB` RSS / `13,452 MiB` Footprint** 并触发 Metal `Compute error`（直接复现端侧内存墙）；
  - 全部 6 个 LES 臂（Footprint 仅 `0.49–2.58 GiB`）**100% 逐 token 严格一致**；
  - `w24, d=8`（**同 2.18 GiB 物理内存预算**）：上游 LRU `6.90 t/s` (`10,185 miss / 13,129.1 MiB / pfskip=81 / pfread=2,436`) → `lfu-decay` `8.10 t/s` (`+17.4%`, `10,078 miss / pfskip=51`) → **`lfu-decay + hot_pin=3 + pf_adaptive=1` 达 `9.50 t/s`（`+37.7%` vs 上游 LES 1.0，`2.07×` vs 纯按需 `4.60 t/s`），`total[final] miss` 降至 `9,683`（`-647.1 MiB`, `-4.93%`），`pfskip` 降低 `59.3%`（`81 → 33`），采样 `pfread` 降低 `10.9%`（`2,436 → 2,170`, `adapt_trim=765`）**；
  - `w32, d=8`：`lfu_gated` 将 `total[final] miss` 从 `9,549` 降至 **`9,106`（`-571.1 MiB`, `-4.64%`）**，`pfskip` 降 **`52.5%`**（`40 → 19`），`pfread` 降 **`14.2%`**（`2,335 → 2,003`）。
  - 跨层路由 Top-8 召回率达 **`81.63%`**，静态 Top-24 热专家覆盖率 **`73.05%`**；`tools/plan_layer_windows.py` 规划在同 960-slot 预算下再降模拟缺失 **`-2.45%`**。
- **35B 进阶消融：`LLAMA_MOE_LAYER_WINDOWS` + `LLAMA_MOE_MATMUL_SPLIT`（`artifacts/ablate35b_adv_20261227_020510/summary.md`，全部 6 臂 100% 逐 token 一致）**：
  - `w24_lru_base` (`15.60 t/s` / `10,185 miss` / `pfskip=128`) → `w24_lfu_gated` (`15.50 t/s` / **`9,717 miss` (-603.3 MiB)** / `pfskip=64`, -50%)；
  - `w24_lfu_ms2` / `ms3` / `lw_ms2` 将 `total[final] miss` 进一步压至 **`9,474` / `9,457` / `9,455`（-941.0 MiB，-7.17%）**，`pfskip` 从 `128` 骤降至 **`11` / `6` / `2`（-98.4%）**，但解码吞吐在 Apple M5 上反而降至 `12.70 / 10.90 / 8.70 t/s`——证明在高速 NVMe + 统一内存上，每层额外插入 `build_deferred_trigger` CPU/GPU 同步屏障（40 次/token）的开销大于尾部重叠收益；`MATMUL_SPLIT` 应按存储延迟分级开启（高速 NVMe 关闭，慢速手机 UFS/闪存开启）。
- **分组混合精度理论与 I/O 权衡测算（`tools/analyze_mixed_prec_les.py`）**：
  - `MiniCPM-V-4.7-35B-A3B`（256E/layer）：仅 **Hot-32 专家（12.5%）即承接 `80.96%` 的路由激活**；朴素 `32 Q4_K / 224 Q2_K` 虽省闪存空间 `18.41%`（`12.89 → 10.52 GiB`），但未常驻时**激活加权 I/O 反增 `+20.18%`**；推荐 **`32 Q3_K / 224 Q2_K`**（闪存空间 **`-22.27%`** 至 `10.02 GiB`，激活加权 I/O **`-4.85%`**）。
  - `MiniCPM5-15B-A2.5B`（160E/layer）：Hot-32 专家（20%）承接 **`64.32%`** 路由激活。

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
