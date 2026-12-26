# AIHT2027 课题 7.3 结项技术说明文档模板（对齐官方 `/posts/440945` 8 段式规范）

> 快捷入口：`[体验 Demo（魔搭创空间）]` ｜ `[获取代码（GitHub）]` ｜ `[开始复现（ModelScope）]` ｜ `[相关资产（Trace 数据集）]`

## 1. 项目简介
面向魔搭 AI 公开赛 2027「方向七 · 课题 7.3：端侧 MoE 专家流式推理的软硬协同优化」，基于 `tc-mb/llama.cpp-omni`（LES 架构）在受限内存端侧设备上优化混合专家大模型的 SSD `preadv` 流式推理吞吐、I/O 带宽效率与尾延迟，同时严格保持逐 token 无损输出一致性。

## 2. 项目价值与完成工作
- **已有上游基础**：`tc-mb/llama.cpp-omni` LES 1.0 单文件专家主序重打包（4096 页对齐、`preadv` 单专家单系统调用）、跨层单步前瞻预取与训练预测头（`--moe-predictor`）、按层解码窗口（`--moe-decode-window`）。
- **本项目新增贡献**：
  1. 跨平台（Apple Silicon Metal + `F_NOCACHE=1` 真冷盘模拟）可复现评测与 Trace 归因管线（`bash run_experimental.sh ...`）；
  2. 受约束 Slot-Bank 离线策略仿真器与热度/置信度门控调度策略探索（`studio/app.py`）；
  3. （持续迭代中）C++ 运行时热度感知替换与动态预取预算门控补丁。

## 3. 成果与效果展示
- **双几何模型实测矩阵**（详见 `artifacts/latest_ablate/summary.md` 与 `artifacts/latest_ablate35b/summary.md`）：
  1. **`MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（27L×160E/top-16）**：全部 7 臂与 `mmap_oracle` **100% 逐 token 一致**；同 864-slot 预算下 `total[final]` 缺失从 `12,303`（`15,859.3 MiB`）降至 **`12,033`（`15,511.3 MiB`，-348.0 MiB）**、`pfskip` 降 **60%**（`20 → 8`）；宽窗口 `w40/d12` 下缺失从 `10,595` 降至 **`10,146`（-578.8 MiB，-4.24%）**。
  2. **`MiniCPM-V-4.7-35B-A3B-mix_q3gud_im-LES.gguf`（40L×256E/top-8，`653` 项逐字节校验通过）**：原始 `mmap` 在 32GB 统一内存下触发 `Compute error`（RSS `26,402 MiB`），全部 6 个 LES 臂仅占 **`0.49–2.58 GiB` Footprint** 且 **100% 逐 token 一致**；`w24/d8` 下 `lfu_gated` 较上游 LRU 从 `6.90 t/s` 提速至 **`9.50 t/s`（`+37.7%`，较纯按需 `2.07×`）**，`total[final]` 缺失从 `10,185` 降至 **`9,683`（-647.1 MiB）**、`pfskip` 降 **59.3%**、`pfread` 降 **10.9%**。

## 4. 核心技术方案
- **底层算力与环境**：Apple M5（32GB 统一内存，macOS Metal 嵌入式着色器后端 + `fcntl(F_NOCACHE=1)` 物理 NVMe 冷读隔离）。
- **参照模型**：`OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（1 dense + 27 MoE 层，160 专家 / top-16）与 `OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf`（40 MoE 层，256 专家 / top-8）。

## 5. 复现教程
```bash
bash run_experimental.sh env-check
bash run_experimental.sh build
bash run_experimental.sh download-model
bash run_experimental.sh test-unit
bash run_experimental.sh bench-io
bash run_experimental.sh baseline
```

## 6. 项目资源与使用说明
- 配置矩阵：`configs/les_matrix.yaml`
- 离线 Trace 分析与预热表生成：`tools/analyze_les_sweep.py`
- 魔搭创空间与策略仿真器：`studio/app.py`

## 7. 许可证与引用
遵循上游 `llama.cpp` / `tc-mb/llama.cpp-omni` MIT 开源许可证；按比赛开源礼仪披露 AI 辅助编程工具协助完成了评测脚手架、仿真器与文档构建。

## 8. 团队与成员介绍
- 参赛选手：`adrian8888`（单人参赛，LLM Infra 工程师）
- 课题指导：方向七 Google LiteRT / OpenBMB 多模态 Infra Mentor 团队
