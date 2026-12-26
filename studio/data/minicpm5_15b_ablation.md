# AIHT2027 课题 7.3 端侧 MoE 专家流式推理（LES）实测对照报告

## 1. 全量确定性指标（精度 / I/O 流量 / 调度计数）与端到端性能、内存矩阵

| 实验臂 | 配置说明 | 逐Token一致 | Decode (t/s) | 峰值 RSS / Footprint (MiB) | `total[final]` Miss | `total[final]` MiB | `PF_armed` | 采样 `pfskip` | 采样 `pfread` | `hot_pin_skip` | `adapt_trim` |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmap_oracle` | Full mmap oracle reference | PASS (100%) | **18.40** | 1025 / 120 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| `d8_lru_base` | w=32, d=8, LRU (upstream LES 1.0) | PASS (100%) | **7.10** | 2608 / 1690 | 12303 | 15859.3 | 1237 | 20 | 1608 | 0 | 0 |
| `d8_lfu_decay` | w=32, d=8, LFU-Decay (interval=32) | PASS (100%) | **11.40** | 2635 / 1709 | 12174 | 15693.0 | 1319 | 12 | 1703 | 0 | 0 |
| `d8_lfu_gated` | w=32, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1 | PASS (100%) | **7.50** | 2634 / 1710 | 12073 | 15562.9 | 1325 | 16 | 1502 | 74309 | 8 |
| `d12_lru_base` | w=40, d=12, LRU unthrottled (regression baseline) | PASS (100%) | **11.50** | 3019 / 2123 | 10595 | 13657.6 | 1286 | 32 | 2077 | 0 | 0 |
| `d12_lfu_gated` | w=40, d=12, LFU-Decay + hot_pin=3 + max_read=6 + adaptive=1 | PASS (100%) | **10.40** | 3018 / 2124 | 10146 | 13078.8 | 1400 | 22 | 1866 | 87119 | 368 |
| `d8_lfu_layerwin` | avg32 entropy-planned windows + LFU-Decay + adaptive=1 | PASS (100%) | **11.00** | 2637 / 1697 | 12033 | 15511.3 | 1311 | 8 | 1512 | 70256 | 13 |
