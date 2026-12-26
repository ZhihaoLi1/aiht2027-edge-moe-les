#!/usr/bin/env python3
"""ModelScope Studio / CLI Interactive Analyzer & Constrained LES Slot-Bank Simulator.

Supports two execution modes:
  1. CLI offline simulation on a recorded LLAMA_MOE_SWEEP trace:
       python studio/app.py --simulate studio/data/minicpm_v47_35b_sweep.txt
  2. Standalone Gradio Web UI (for ModelScope Studio deployment):
       python studio/app.py --serve
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path


def simulate_slot_policy(
    sweep_text: str,
    window_size: int = 32,
    prefetch_depth: int = 8,
    policy: str = "lfu_decay_hybrid",
) -> dict:
    """Offline trace-driven LES per-layer decode window + lookahead simulator."""
    cache: dict[int, collections.OrderedDict[int, int]] = collections.defaultdict(collections.OrderedDict)
    freq: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)

    demand_misses = 0
    cache_hits = 0
    prefetch_reads = 0
    prefetch_hits = 0
    steps_seen: collections.Counter = collections.Counter()

    def evict_one(lid: int, protected: set[int]) -> None:
        win = cache[lid]
        if len(win) < window_size:
            return
        if policy == "lfu_decay_hybrid":
            candidates = [e for e in win if e not in protected] or list(win.keys())
            victim = min(candidates, key=lambda e: (freq[lid][e], list(win.keys()).index(e)))
            win.pop(victim, None)
            return
        if policy == "lru_pred_protect":
            for e in list(win.keys()):
                if e not in protected:
                    win.pop(e)
                    return
        win.popitem(last=False)

    for raw in sweep_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith("L"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        lid = int(parts[0][1:])
        used = [int(x) for x in parts[1][2:].split(",") if x]
        pred = [int(x) for x in parts[2][2:].split(",") if x][:prefetch_depth]
        steps_seen[lid] += 1
        if policy == "lfu_decay_hybrid" and steps_seen[lid] % 32 == 0:
            for k in list(freq[lid].keys()):
                nv = freq[lid][k] >> 1
                if nv == 0:
                    del freq[lid][k]
                else:
                    freq[lid][k] = nv

        win = cache[lid]
        pred_set = set(pred)
        prefetched_now: set[int] = set()

        for pe in pred:
            if pe not in win:
                if policy == "lfu_decay_hybrid" and len(win) >= window_size:
                    rank = pred.index(pe)
                    if rank >= max(4, prefetch_depth * 3 // 4):
                        min_hot = min(freq[lid][k] for k in win) if win else 0
                        if min_hot >= 3 and freq[lid][pe] == 0:
                            continue
                evict_one(lid, pred_set | prefetched_now)
                win[pe] = 1
                prefetch_reads += 1
                prefetched_now.add(pe)

        used_set = set(used)
        for ue in used:
            freq[lid][ue] = min(255, freq[lid][ue] + 1)
            if ue in win:
                cache_hits += 1
                win.move_to_end(ue)
                if ue in prefetched_now:
                    prefetch_hits += 1
            else:
                demand_misses += 1
                evict_one(lid, used_set)
                win[ue] = 1

    total_reqs = cache_hits + demand_misses
    wasted_pf = max(0, prefetch_reads - prefetch_hits)
    return {
        "policy": policy,
        "window_size": window_size,
        "prefetch_depth": prefetch_depth,
        "decode_steps": max(steps_seen.values()) if steps_seen else 0,
        "moe_layers": len(steps_seen),
        "demand_misses": demand_misses,
        "cache_hit_pct": round(100.0 * cache_hits / total_reqs, 2) if total_reqs else 0.0,
        "prefetch_reads": prefetch_reads,
        "prefetch_useful_hits": prefetch_hits,
        "prefetch_wasted_reads": wasted_pf,
        "total_flash_reads": demand_misses + prefetch_reads,
    }


def run_cli_simulation(sweep_file: Path) -> int:
    text = sweep_file.read_text(encoding="utf-8", errors="replace")
    rows = []
    for w in (24, 32, 40):
        for d in (0, 8):
            for pol in ("lru_plain", "lru_pred_protect", "lfu_decay_hybrid"):
                if d == 0 and pol == "lru_pred_protect":
                    continue
                rows.append(simulate_slot_policy(text, window_size=w, prefetch_depth=d, policy=pol))
    print(f"{'Policy':<18} {'Win':>4} {'Depth':>5} {'Hit%':>7} {'DemandMiss':>11} {'PF_Reads':>9} {'PF_Waste':>9} {'TotalReads':>11}")
    print("-" * 82)
    for r in rows:
        print(
            f"{r['policy']:<18} {r['window_size']:>4} {r['prefetch_depth']:>5} "
            f"{r['cache_hit_pct']:>6.2f}% {r['demand_misses']:>11} "
            f"{r['prefetch_reads']:>9} {r['prefetch_wasted_reads']:>9} {r['total_flash_reads']:>11}"
        )
    return 0


def serve_gradio(studio_dir: Path) -> None:
    import gradio as gr

    data_dir = studio_dir / "data"
    traces = {
        "MiniCPM-V-4.7-35B-A3B (40L × 256E / top-8)": data_dir / "minicpm_v47_35b_sweep.txt",
        "MiniCPM5-15B-A2.5B (27L × 160E / top-16)": data_dir / "minicpm5_15b_sweep.txt",
    }
    md_15b = (data_dir / "minicpm5_15b_ablation.md").read_text(encoding="utf-8") if (data_dir / "minicpm5_15b_ablation.md").exists() else ""
    md_35b = (data_dir / "minicpm_v47_35b_ablation.md").read_text(encoding="utf-8") if (data_dir / "minicpm_v47_35b_ablation.md").exists() else ""
    md_35b_adv = (data_dir / "minicpm_v47_35b_adv.md").read_text(encoding="utf-8") if (data_dir / "minicpm_v47_35b_adv.md").exists() else ""

    def run_sim(model_label: str, win: int, depth: int):
        sweep_path = traces[model_label]
        if not sweep_path.exists():
            return [], {"error": f"Sweep trace missing: {sweep_path}"}
        txt = sweep_path.read_text(encoding="utf-8", errors="replace")
        res = [
            simulate_slot_policy(txt, int(win), int(depth), p)
            for p in ("lru_plain", "lru_pred_protect", "lfu_decay_hybrid")
        ]
        table = [
            [r["policy"], r["cache_hit_pct"], r["demand_misses"], r["prefetch_reads"], r["prefetch_wasted_reads"], r["total_flash_reads"]]
            for r in res
        ]
        return table, res

    with gr.Blocks(title="AIHT2027 课题 7.3 — 端侧 MoE LES 软硬协同优化看板") as demo:
        gr.Markdown(
            "# ⚡ AIHT2027 课题 7.3：端侧 MoE 专家流式推理（LES）实测与策略仿真看板\n"
            "> GitHub：https://github.com/ZhihaoLi1/aiht2027-edge-moe-les ｜ 选手：`adrian8888` ｜ 基线仓：`tc-mb/llama.cpp-omni`\n\n"
            "在 Apple M5（Metal + `F_NOCACHE=1` 物理闪存冷读隔离）上完成双几何模型验证与 3 项上游可合入 C++ 补丁："
            "全部 LES 实验臂保持 **100% 逐 token 无损一致**，在 35B `w24/d8`（2.18 GiB 物理内存）下较上游 LRU **+37.7% 解码提速（`6.90 → 9.50 t/s`）**、"
            "`total[final]` 缺失减少 **`647.1 MiB`**、`pfskip` 降低 **`59.3%`**。"
        )
        with gr.Tabs():
            with gr.Tab("交互式 Slot-Bank 策略仿真"):
                model_dd = gr.Dropdown(
                    choices=list(traces.keys()),
                    value="MiniCPM-V-4.7-35B-A3B (40L × 256E / top-8)",
                    label="选择真实采集的路由轨迹（LLAMA_MOE_SWEEP）",
                )
                with gr.Row():
                    win_slider = gr.Slider(16, 64, value=24, step=4, label="每层 Decode 窗口槽位数")
                    depth_slider = gr.Slider(0, 16, value=8, step=2, label="跨层前瞻预取深度")
                btn = gr.Button("运行受约束策略对比仿真（100% 无损）", variant="primary")
                out_df = gr.Dataframe(
                    headers=["Policy", "Cache Hit (%)", "Demand Misses", "Prefetch Reads", "Wasted PF", "Total Flash Reads"],
                    label="对比结果汇总",
                )
                out_json = gr.JSON(label="详细指标 JSON")
                btn.click(run_sim, inputs=[model_dd, win_slider, depth_slider], outputs=[out_df, out_json])
            with gr.Tab("MiniCPM-V-4.7-35B-A3B 实测报告"):
                gr.Markdown(md_35b or "暂无数据")
                gr.Markdown("### 进阶消融：`LLAMA_MOE_LAYER_WINDOWS` 与 `MATMUL_SPLIT=2/3`\n\n" + (md_35b_adv or "暂无数据"))
            with gr.Tab("MiniCPM5-15B-A2.5B 实测报告"):
                gr.Markdown(md_15b or "暂无数据")
            with gr.Tab("分组混合精度分析结论"):
                gr.Markdown(
                    "### `les-gguf-format` 分组混合精度（基于真实激活分布测算）\n"
                    "- **MiniCPM-V-4.7-35B-A3B（256E/layer）**：Hot-32 专家（占总量 **12.5%**）承接 **`80.96%`** 的路由调用。\n"
                    "  - 朴素 `32 Q4_K / 224 Q2_K`：闪存总空间 `-18.41%`（`12.89 → 10.52 GiB`），但若热专家未常驻，**激活加权 I/O 反增 `+20.18%`**。\n"
                    "  - 推荐 `32 Q3_K / 224 Q2_K`：闪存总空间 **`-22.27%`（`12.89 → 10.02 GiB`）**，即使无常驻保护也可降低激活加权 I/O **`-4.85%`**。\n"
                    "- **MiniCPM5-15B-A2.5B（160E/layer）**：Hot-32 专家（占总量 **20.0%**）承接 **`64.32%`** 的路由调用。"
                )
    demo.launch()


def main() -> int:
    studio_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", type=Path, default=None, help="Run offline trace policy simulation")
    ap.add_argument("--serve", action="store_true", help="Launch Gradio Studio UI")
    args = ap.parse_args()

    if args.simulate:
        return run_cli_simulation(args.simulate)
    if args.serve:
        serve_gradio(studio_dir)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
