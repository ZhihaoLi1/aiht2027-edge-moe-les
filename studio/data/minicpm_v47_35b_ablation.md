# AIHT2027 课题 7.3 端侧 MoE 专家流式推理（LES）实测对照报告

## 1. 全量确定性指标（精度 / I/O 流量 / 调度计数）与端到端性能、内存矩阵

| 实验臂 | 配置说明 | 逐Token一致 | Decode (t/s) | 峰值 RSS / Footprint (MiB) | `total[final]` Miss | `total[final]` MiB | `PF_armed` | 采样 `pfskip` | 采样 `pfread` | `hot_pin_skip` | `adapt_trim` |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmap_oracle` | 35B plain GGUF full mmap oracle reference | PASS (100%) | **0.00** | 26402 / 13452 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| `cold_demand_only` | 35B cold SSD, bank=256, window=0, pf=0 | DIFF | **4.60** | 2084 / 504 | 19996 | 25776.1 | 0 | 0 | 0 | 0 | 0 |
| `w24_d8_lru_base` | 35B w=24, d=8, LRU (upstream LES 1.0) | DIFF | **6.90** | 3816 / 2220 | 10185 | 13129.1 | 1446 | 81 | 2436 | 0 | 0 |
| `w24_d8_lfu_decay` | 35B w=24, d=8, LFU-Decay (interval=32) | DIFF | **8.10** | 3805 / 2210 | 10078 | 12991.2 | 1496 | 51 | 2618 | 0 | 0 |
| `w24_d8_lfu_gated` | 35B w=24, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1 | DIFF | **9.50** | 3825 / 2230 | 9683 | 12482.0 | 1541 | 33 | 2170 | 25103 | 765 |
| `w32_d8_lru_base` | 35B w=32, d=8, LRU (upstream LES 1.0) | DIFF | **10.10** | 4241 / 2646 | 9549 | 12309.3 | 1439 | 40 | 2335 | 0 | 0 |
| `w32_d8_lfu_gated` | 35B w=32, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1 | DIFF | **9.30** | 4238 / 2646 | 9106 | 11738.2 | 1473 | 19 | 2003 | 19449 | 696 |

## 2. 跨层预测召回率与专家热度分布（`LLAMA_MOE_SWEEP` 逐层轨迹）

- 采样规模：47 decode steps × 40 MoE layers（总专家激活次数：15040）
- 训练预测头 Top-K 召回率：`Top-4 = 47.17%` | `Top-8 = 81.63%` | `Top-12 = 81.63%` | `Top-16 = 81.63%`
- 每层静态 Top-24 热专家覆盖率：`73.05%`
