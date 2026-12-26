# AIHT2027 Topic 7.3 — Edge MoE Expert Streaming Co-Optimization (LES)

> [![Open in ModelScope](https://img.shields.io/badge/ModelScope-Studio%20%26%20Demo-624aff)](https://modelscope.cn/studios/adrian8888/aiht2027-edge-moe-les)
> [![Profile](https://img.shields.io/badge/ModelScope-adrian8888-blue)](https://modelscope.cn/profile/adrian8888)
>
> 魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）方向七 · 课题 7.3：**端侧 MoE 专家流式推理的软硬协同优化**
>
> 双端同步开源：GitHub (`https://github.com/ZhihaoLi1/aiht2027-edge-moe-les`) × 魔搭创空间 (`https://modelscope.cn/studios/adrian8888/aiht2027-edge-moe-les`)

## 项目定位

针对端侧受限内存设备运行十亿至百亿级稀疏 MoE 模型时的**闪存带宽墙与跨层 I/O 尾延迟**问题，基于上游基线 [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni)（LES: Lookahead Expert Scheduling）构建：
1. **严格无损（Token-Exact）可复现评测体系**：通过 `LLAMA_MOE_F_NOCACHE=1` 绕过 OS 页缓存真实复刻端侧闪存冷读，自动化采集 **精度（逐 token 一致性）/ 性能（Prefill & Decode t/s）/ 内存与 I/O（峰值 RSS、命中率、Demand vs Prefetch 读取流量、`process()` 同步耗时）**；
2. **源码级轨迹归因与受约束 Slot-Bank 仿真器**：解析 `LLAMA_MOE_SWEEP` 逐层激活与预测轨迹，量化预测头 Top-K 召回率、专家幂律热度分布及替换/门控策略收益；
3. **软硬协同无损调度优化**：围绕热度感知窗口替换（LFU-Decay Hybrid）、置信度门控预取限流、按层熵自适应窗口配比与 Apple Silicon Metal 算存重叠持续迭代，并面向魔搭创空间提供交互式分析看板。

## 目录结构

```text
aiht2027-edge-moe-les/
├── run_experimental.sh          # 统一最外层启动入口（严禁绕过；新任务通过 tasks/*.sh 扩展）
├── configs/
│   └── les_matrix.yaml          # 双几何模型、端侧内存档位（4G/8G/12G）与实验臂矩阵定义
├── tasks/
│   ├── env-check.sh             # 硬件、工具链与上游基线 commit 核验
│   ├── build.sh                 # Apple Silicon Metal 嵌入式着色器 Release 编译
│   ├── download-model.sh        # 从魔搭拉取官方 LES 参照模型至 models/
│   ├── pack-model.sh            # 标准 GGUF -> LES 单文件重打包、逐字节校验与 probe
│   ├── test-unit.sh             # 运行 test-moe-slot-window 三组核心不变量单测
│   ├── bench-io.sh              # 运行上游带宽基准 + macOS F_NOCACHE 真冷盘延迟基准
│   ├── baseline.sh              # 运行 6 臂无损一致性与 LES 调度对照矩阵
│   ├── ablate-policy.sh         # 运行 7 臂 LFU-Decay / 热钉住 / 自适应预取 / 熵规划消融
│   └── analyze-trace.sh         # 重新解析实验日志与 LLAMA_MOE_SWEEP 轨迹产出报告
├── tools/
│   ├── macos_fnocache_io_bench.py # Darwin F_NOCACHE=1 物理 SSD P50/P95/P99 延迟与多线程带宽测量
│   ├── analyze_les_sweep.py     # LES 日志/轨迹全量确定性指标解析与静态预热表生成器
│   └── plan_layer_windows.py    # 基于路由熵与边际 Miss 下降的按层窗口背包规划器
├── studio/
│   └── app.py                   # 魔搭创空间（Gradio）看板 & 离线 Slot-Bank 策略对比仿真器
├── docs/
│   ├── design.md                # 源码级架构拆解与路线 C 技术方案设计
│   ├── signup-and-profile.md    # 待粘贴的魔搭个人主页简介与报名表升级提案
│   └── spotlight-report.md      # 对齐官方 8 段式规范的结项技术报告骨架
├── patches/                     # 面向 tc-mb/llama.cpp-omni 上游回馈的独立补丁目录
├── third_party/                 # (.gitignore) 上游 llama.cpp-omni 基线源码
├── models/                      # (.gitignore) 本地 GGUF 模型权重（单文件 >200MiB 严禁入库）
└── artifacts/                   # (.gitignore) 实测日志、Sweep 轨迹与 Markdown/JSON 报告
```

## 快速复现（全部通过统一入口 `run_experimental.sh` 执行）

```bash
# 1. 环境与基线核验
bash run_experimental.sh env-check

# 2. 编译 Apple Silicon Metal 推理引擎与单元测试
bash run_experimental.sh build

# 3. 下载官方 LES 1.0 参照模型（OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF）
bash run_experimental.sh download-model

# 4. 执行 LES 槽位驻留、预取与慢速 I/O 抢占单元测试
bash run_experimental.sh test-unit

# 5. 测量本机 NVMe SSD 顺序/随机及 F_NOCACHE=1 真冷读带宽与尾延迟
bash run_experimental.sh bench-io

# 6. 一键运行 6 臂逐 token 无损验证与 LES 调度对照实验
bash run_experimental.sh baseline

# 7. 运行离线 Slot-Bank 替换与门控策略仿真对比
.venv/bin/python studio/app.py --simulate artifacts/latest_baseline/trained_pred_sweep.txt
```
