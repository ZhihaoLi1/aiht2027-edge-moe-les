#!/usr/bin/env python3
"""ModelScope Studio / CLI Interactive Analyzer & Constrained LES Slot-Bank Simulator.

Supports two execution modes:
  1. CLI offline simulation on a recorded LLAMA_MOE_SWEEP trace:
       python studio/app.py --simulate artifacts/latest_baseline/trained_pred_sweep.txt
  2. Gradio Web UI (for ModelScope Studio deployment required by AIHT2027 final spotlight):
       python studio/app.py --serve
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def simulate_slot_policy(
    sweep_text: str,
    window_size: int = 32,
    prefetch_depth: int = 8,
    policy: str = "lru_pred_protect",
) -> dict:
    """Offline trace-driven LES per-layer decode window + lookahead simulator.

    Policies:
      - lru_plain        : Standard LRU without protecting predicted experts
      - lru_pred_protect : Upstream LES pass0/pass1 eviction skipping predicted IDs
      - lfu_decay_hybrid : Frequency-aware hot-expert pinning + confidence-gated prefetch
    """
    cache: dict[int, collections.OrderedDict[int, int]] = collections.defaultdict(collections.OrderedDict)
    freq: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)

    demand_misses = 0
    cache_hits = 0
    prefetch_reads = 0
    prefetch_hits = 0
    steps_seen = collections.Counter()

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

        win = cache[lid]
        pred_set = set(pred)
        prefetched_now: set[int] = set()

        # Phase 1: Lookahead prefetch arrived before layer execution
        for pe in pred:
            if pe not in win:
                if policy == "lfu_decay_hybrid" and len(win) >= window_size:
                    # Gate low-rank tail predictions when window is hot
                    rank = pred.index(pe)
                    if rank >= max(4, prefetch_depth * 3 // 4):
                        min_hot = min(freq[lid][k] for k in win) if win else 0
                        if min_hot >= 3 and freq[lid][pe] == 0:
                            continue
                evict_one(lid, pred_set | prefetched_now)
                win[pe] = 1
                prefetch_reads += 1
                prefetched_now.add(pe)

        # Phase 2: True router execution (100% lossless)
        used_set = set(used)
        for ue in used:
            freq[lid][ue] += 1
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
        for d in (0, 8, 12):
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


def serve_gradio(default_summary: Path, default_sweep: Path) -> None:
    import gradio as gr

    def run_sim(win: int, depth: int):
        if not default_sweep.exists():
            return {"error": f"Sweep trace not found at {default_sweep}"}
        txt = default_sweep.read_text(encoding="utf-8", errors="replace")
        return [
            simulate_slot_policy(txt, int(win), int(depth), p)
            for p in ("lru_plain", "lru_pred_protect", "lfu_decay_hybrid")
        ]

    summary_md = default_summary.read_text(encoding="utf-8") if default_summary.exists() else "Run baseline first."
    with gr.Blocks(title="AIHT2027 Topic 7.3 — Edge MoE LES Co-Optimization Studio") as demo:
        gr.Markdown("# AIHT2027 课题 7.3：端侧 MoE 专家流式推理（LES）实测与策略仿真看板")
        gr.Markdown(summary_md)
        with gr.Row():
            win_slider = gr.Slider(16, 64, value=32, step=4, label="Per-Layer Decode Window Slots")
            depth_slider = gr.Slider(0, 16, value=8, step=2, label="Lookahead Prefetch Depth")
        btn = gr.Button("运行受约束 Slot-Bank 策略对比仿真")
        out_json = gr.JSON(label="Policy Comparison (100% Lossless)")
        btn.click(run_sim, inputs=[win_slider, depth_slider], outputs=out_json)
    demo.launch()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", type=Path, default=None, help="Run offline trace policy simulation")
    ap.add_argument("--serve", action="store_true", help="Launch Gradio Studio UI")
    args = ap.parse_args()

    if args.simulate:
        return run_cli_simulation(args.simulate)
    if args.serve:
        serve_gradio(
            root / "artifacts/latest_baseline/summary.md",
            root / "artifacts/latest_baseline/trained_pred_sweep.txt",
        )
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
