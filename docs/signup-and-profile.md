# 魔搭 AI 公开赛 2027（AIHT2027）报名增强与个人主页文稿（含 Phase 2 消融实测版）

> 说明：本文件供你在 `2027-01-10 18:00` 报名截止前核对参考，已严格去敏、仅使用公开仓库与本机可复现实验数据。
> - 个人主页编辑入口：`https://modelscope.cn/my/settings/profile`
> - 报名表修改入口：`https://modelscope.cn/events/455/signup?mode=edit`

---

## 一、魔搭个人主页简介

**LLM 系统与性能工程（Infra Engineer @ 面壁智能）**

聚焦大模型分布式训练、端侧/云端高效推理与软硬协同优化，长期从事生产级模型系统研发与性能调优：

- **低比特量化与数值精度**：具备 FP8 / NVFP4 等低比特混合精度计算、细粒度量化方案落地与严格数值一致性（bitwise / token-exact）回归验证经验；
- **MoE 与显存/通信优化**：深耕 MoE 路由与专家调度、长序列内存编排、严格断点续训与状态一致性等系统核心路径；
- **深度 Profiling 与底层算子**：熟练使用 PyTorch Profiler / Nsight / MindStudio 定位跨层尾延迟、I/O 与通信空泡、Host Stall 与显存分配瓶颈，具备多类 GPU 与异构 NPU/端侧硬件调优经验；
- **工程原则**：坚持基线可复现、指标闭环（精度 / 性能 / 显存与带宽），重视清晰可合入上游的开源代码质量。

---

## 二、报名表「为什么选择这个课题？以及你的初步提案」

**【主选 7.3：端侧 MoE 专家流式推理的软硬协同优化】**

1. **选择原因与实测进展（已完成本地基线、三项上游补丁与 7 臂受控消融）**
   端侧推理与本人日常 LLM Infra（MoE 系统优化、低比特混合精度、细粒度 Profiling）强相关。已在本地 Apple M5（Metal + `fcntl(F_NOCACHE=1)` 物理闪存冷读隔离）上完整编译跑通基线仓 `tc-mb/llama.cpp-omni`（`5b7bb3b3`）与 `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（1 dense + 27 MoE 层，160E/top-16）：
   - **冷盘 I/O 基线**：单专家（`1320 KiB`）`F_NOCACHE=1` 冷读 `P50 = 0.51 ms`，`P99 = 27.40 ms`（53× 尾延迟尖峰）；随机并发带宽 1→16 线程从 `0.33 GB/s` 扩展至 `4.15 GB/s`。
   - **三项已验证上游补丁**：(1) 修复 `omni-ios.cpp` / `token2wav-impl.cpp` 在 `ENABLE_COREML=OFF` 下的编译链接缺失；(2) 修复 `llama-moe-slot.cpp` 在独占上下文多轮对话 Prefill→Decode 切换时误清私有解码窗口缓存的回归缺陷、收敛 `ubatch_acc` 跨层行数跟踪边界，并泛化 `test-moe-slot-window.cpp` 支持前导 Dense 层模型；(3) 新增可开关 **LFU-Decay 槽位替换**、**热专家防预取驱逐（`LLAMA_MOE_HOT_PIN_MIN`）**、**按层 miss EMA 自适应预取门控（`LLAMA_MOE_PREFETCH_ADAPTIVE` / `PF_MAX_READ`）** 以及熵规划工具 `tools/plan_layer_windows.py`（全部 3 组槽位不变量单测在新策略下全通）。
   - **7 臂受控消融（全部 100% 逐 token 无损一致）**：
     - 同内存预算（`avg 32 slots, d=8`）：`total[final]` 缺失从上游 LRU 的 `12,303`（`15,859.3 MiB`）降至 **`12,033`（`15,511.3 MiB`，-348.0 MiB）**，`pfskip` 降低 **60%**（`20 → 8`），采样预取读减少 **6.0%**（`1608 → 1512`）。
     - 宽窗口（`w=40, d=12`）：`total[final]` 缺失从 `10,595`（`13,657.6 MiB`）降至 **`10,146`（`13,078.8 MiB`，-578.8 MiB，-4.24%）**，`pfskip` 降低 **31.3%**（`32 → 22`），采样预取读减少 **10.2%**（`2077 → 1866`，`adapt_trim=368`）。
     - *(方法学注记：实测发现并发写盘会导致单次墙钟 `t/s` 显著波动，后续评测统一以确定性 Miss/MiB 与空载多轮中位数为准。)*

2. **后续攻坚与双端开源交付**
   - 推进第二几何模型 `OpenBMB/MiniCPM-V-4.7-35B-A3B`（40L×256E/top-8）LES 重打包与跨模型泛化验证；
   - 联调 `LLAMA_MOE_MATMUL_SPLIT` 算存重叠与分组混合精度打包（配 `llama-perplexity` PPL 精度护栏）；
   - 在 GitHub 与魔搭同步开源可一键复现脚手架、Trace 数据集与魔搭创空间（Studio）交互式策略仿真看板，持续回馈上游 PR。

**【备选 3.3：Diffusion 模型的计算资源优化】**

个人对扩散生成架构有强烈技术兴趣，看好其长期潜力。拟围绕 `modelscope/DiffSynth-Studio` 的 `diffsynth.core.vram` 模块，面向 8–16GB 消费级显卡实施：(1) 基于 Pinned Memory 与独立 CUDA Stream 的 DiT 层级双缓冲异步预取，掩盖 CPU/Disk Offload 的传输空泡；(2) FP8 权重存储、动态精度调度与关键步特征缓存协同，在严控画质退化（PSNR/SSIM/LPIPS）的前提下显著降低峰值显存与端到端生成耗时，并交付标准 Benchmark 与魔搭创空间 Demo。
