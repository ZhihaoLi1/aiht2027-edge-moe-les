# 魔搭 AI 公开赛 2027（AIHT2027）报名增强与个人主页文稿（含已跑通实测证据版）

> 说明：本文件供你在 `2027-01-10 18:00` 报名截止前直接复制粘贴到魔搭后台，全程未打断你当前前台浏览器。
> - 个人主页编辑入口：`https://modelscope.cn/my/settings/profile`
> - 报名表修改入口：`https://modelscope.cn/events/455/signup?mode=edit`

---

## 一、魔搭个人主页简介（可直接粘贴至「个人简介」富文本栏）

**LLM 系统与性能工程（Infra Engineer @ 面壁智能）**

聚焦大模型分布式训练、端侧/云端高效推理与软硬协同优化，长期从事生产级模型系统研发与性能调优：

- **低比特量化与数值精度**：具备 FP8 / NVFP4 等低比特混合精度计算、细粒度量化方案落地与严格数值一致性（bitwise / token-exact）回归验证经验；
- **MoE 与显存/通信优化**：深耕 MoE 路由与专家调度、长序列内存编排、严格断点续训与状态一致性等系统核心路径；
- **深度 Profiling 与底层算子**：熟练使用 PyTorch Profiler / Nsight / MindStudio 定位跨层尾延迟、I/O 与通信空泡、Host Stall 与显存分配瓶颈，具备多类 GPU 与异构 NPU/端侧硬件调优经验；
- **工程原则**：坚持基线可复现、指标闭环（精度 / 性能 / 显存与带宽），重视清晰可合入上游的开源代码质量。

---

## 二、报名表「为什么选择这个课题？以及你的初步提案」硬核实测版

**【主选 7.3：端侧 MoE 专家流式推理的软硬协同优化】**

1. **选择原因与实测痛点归因（已完成本地基线复现与源码剖析）**
   端侧推理与本人日常 LLM Infra（MoE 系统优化、低比特混合精度、细粒度 Profiling）强相关。我已在本地 Apple M5（Metal + `fcntl(F_NOCACHE=1)` 物理闪存冷读隔离）上完整编译跑通基线仓 `tc-mb/llama.cpp-omni`（`5b7bb3b3`）与 `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（1 dense + 27 MoE 层，160E/top-16）6 臂无损对照实验，定位出三大核心瓶颈与两处上游缺陷：
   - **I/O 尾延迟与并发拐点**：单专家（`1320 KiB`）`F_NOCACHE=1` 冷读 `P50 = 0.51 ms`，但 `P99 = 27.40 ms`（53× 尾延迟尖峰）；单线程随机带宽仅 `0.33 GB/s`，4–16 线程并发可拉升至 `2.99–4.15 GB/s`。
   - **过激预取导致的带宽反噬悖论**：在 100% 逐 token 无损一致前提下，冷盘按需解码仅 `4.90 t/s`（需求读 `5013 MiB`），启用 `window=32 + --moe-predictor (depth=8)` 提速至 `9.80 t/s`（命中率 `74.5%`，达全量 `mmap` 上限 `9.90 t/s` 的 **99.0%**，物理内存峰值仅 `1.71 GiB`）；但进一步将预取深度推至 `depth=12 (window=40)` 时，尽管命中率升至 `83.3%`、按需读降至 `839 MiB`，**解码吞吐反而暴跌 24.5% 至 `7.40 t/s`**，证实无门控尾部预取占满闪存队列并放大关键路径尾延迟。
   - **已修复的上游运行时缺陷**：定位并修复了 (1) `llama-moe-slot.cpp` 在独占上下文多轮对话从 Prefill 切回 Decode 时误清私有解码窗口缓存，以及非末尾层 `ubatch` 行数跟踪污染的问题；(2) `omni-ios.cpp` / `token2wav-impl.cpp` 在 `ENABLE_COREML=OFF` 下的编译链接缺失，以及 `test-moe-slot-window.cpp` 对前导 Dense 层（`leading_dense_block_count > 0`）架构的泛化支持，三组槽位不变量测试已全量通过。

2. **后续技术攻坚与开源交付计划**
   - **无损调度核心升级**：将已在真实 27,216 次激活轨迹上验证有效的 **频率衰减混合槽位替换（LFU-Decay Hybrid，无预取下较 LRU 提升 +7.19% 命中率、减少 2.52 GiB 闪存读取）** 与 **置信度/带宽自适应预取门控** 合入 `llama-moe-slot.cpp`，消除 `depth>8` 时的带宽反噬；并基于逐层路由熵自动规划 `LLAMA_MOE_LAYER_WINDOWS`。
   - **软硬与格式协同进阶**：扩展 `MiniCPM-V-4.7-35B-A3B`（40L×256E/top-8）第二几何验证，联调 `LLAMA_MOE_MATMUL_SPLIT` 算存重叠与分组混合精度打包工具（配 PPL 精度护栏）。
   - **双端开源交付**：在 GitHub 与魔搭同步开源一键复现实验脚手架、Trace 数据集、魔搭创空间（Studio）交互式策略仿真看板，并将修复与通用调度改进持续回馈上游 PR。

**【备选 3.3：Diffusion 模型的计算资源优化】**

个人对扩散生成架构有强烈技术兴趣，看好其长期潜力。拟围绕 `modelscope/DiffSynth-Studio` 的 `diffsynth.core.vram` 模块，面向 8–16GB 消费级显卡实施：(1) 基于 Pinned Memory 与独立 CUDA Stream 的 DiT 层级双缓冲异步预取，掩盖 CPU/Disk Offload 的传输空泡；(2) FP8 权重存储、动态精度调度与关键步特征缓存协同，在严控画质退化（PSNR/SSIM/LPIPS）的前提下显著降低峰值显存与端到端生成耗时，并交付标准 Benchmark 与魔搭创空间 Demo。
