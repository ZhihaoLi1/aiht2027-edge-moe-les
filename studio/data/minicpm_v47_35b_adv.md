# AIHT2027 课题 7.3 端侧 MoE 专家流式推理（LES）实测对照报告

## 1. 全量确定性指标（精度 / I/O 流量 / 调度计数）与端到端性能、内存矩阵

| 实验臂 | 配置说明 | 逐Token一致 | Decode (t/s) | 峰值 RSS / Footprint (MiB) | `total[final]` Miss | `total[final]` MiB | `PF_armed` | 采样 `pfskip` | 采样 `pfread` | `hot_pin_skip` | `adapt_trim` |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w24_lru_base` | 35B uniform w=24, d=8, LRU baseline | PASS (100%) | **15.60** | 3802 / 2227 | 10185 | 13129.1 | 1334 | 128 | 2109 | 0 | 0 |
| `w24_lfu_gated` | 35B uniform w=24, d=8, LFU-Decay + hot_pin=3 + adaptive=1 | PASS (100%) | **15.50** | 3821 / 2227 | 9717 | 12525.8 | 1490 | 64 | 2091 | 24198 | 683 |
| `w24_lfu_layerwin` | 35B avg24 entropy-planned windows + lfu_gated | PASS (100%) | **14.80** | 3821 / 2228 | 9718 | 12527.1 | 1443 | 82 | 2059 | 21631 | 654 |
| `w24_lfu_ms2` | 35B uniform w=24, lfu_gated + MATMUL_SPLIT=2 | PASS (100%) | **12.70** | 3818 / 2224 | 9474 | 12212.6 | 1566 | 11 | 1994 | 23625 | 1092 |
| `w24_lfu_ms3` | 35B uniform w=24, lfu_gated + MATMUL_SPLIT=3 | PASS (100%) | **10.90** | 3814 / 2221 | 9457 | 12190.7 | 1565 | 6 | 1934 | 22603 | 1180 |
| `w24_lfu_lw_ms2` | 35B avg24 entropy windows + lfu_gated + MATMUL_SPLIT=2 | PASS (100%) | **8.70** | 3820 / 2227 | 9455 | 12188.1 | 1554 | 2 | 2008 | 22071 | 1067 |
