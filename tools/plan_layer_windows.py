#!/usr/bin/env python3
"""Optimal per-layer decode-window allocator for LES (LLAMA_MOE_LAYER_WINDOWS).

Given a recorded LLAMA_MOE_SWEEP trace, measures each routed layer's exact
miss-vs-window-size curve under LRU / LFU-Decay simulation, then uses greedy
marginal miss reduction (knapsack) to allocate the exact same total slot budget
across MoE layers (giving high-entropy layers wider windows and shrinking cold
layers). Outputs the ready-to-use LLAMA_MOE_LAYER_WINDOWS environment variable.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path


def parse_sweep_by_layer(sweep_path: Path) -> dict[int, list[list[int]]]:
    by_layer: dict[int, list[list[int]]] = collections.defaultdict(list)
    for raw in sweep_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith("L"):
            continue
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("E:"):
            continue
        lid = int(parts[0][1:])
        used = [int(x) for x in parts[1][2:].split(",") if x]
        by_layer[lid].append(used)
    return dict(sorted(by_layer.items()))


def layer_entropy(trace: list[list[int]]) -> float:
    cnt: collections.Counter[int] = collections.Counter()
    for step in trace:
        for e in step:
            cnt[e] += 1
    total = sum(cnt.values())
    if total == 0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in cnt.values() if v > 0)


def simulate_layer_misses(trace: list[list[int]], cap: int, policy: str = "lru") -> int:
    win: collections.OrderedDict[int, int] = collections.OrderedDict()
    freq: collections.Counter[int] = collections.Counter()
    misses = 0
    for step_idx, used in enumerate(trace):
        if policy == "lfu-decay" and step_idx > 0 and step_idx % 32 == 0:
            for k in list(freq.keys()):
                nv = freq[k] >> 1
                if nv == 0:
                    del freq[k]
                else:
                    freq[k] = nv
        used_set = set(used)
        for e in used:
            if e in win:
                win.move_to_end(e)
            else:
                misses += 1
                if len(win) >= cap:
                    if policy == "lfu-decay":
                        cands = [x for x in win if x not in used_set] or list(win.keys())
                        victim = min(cands, key=lambda x: freq[x])
                        win.pop(victim, None)
                    else:
                        win.popitem(last=False)
                win[e] = 1
            freq[e] = min(255, freq[e] + 1)
    return misses


def allocate_windows(
    by_layer: dict[int, list[list[int]]],
    avg_cap: int,
    min_cap: int,
    max_cap: int,
    step: int,
    policy: str,
) -> tuple[dict[int, int], dict]:
    layer_ids = list(by_layer.keys())
    n_layers = len(layer_ids)
    total_budget = avg_cap * n_layers

    # Precompute miss curve for each layer at step granularity
    grid = list(range(min_cap, max_cap + 1, step))
    curves: dict[int, dict[int, int]] = {}
    entropies: dict[int, float] = {}
    for lid in layer_ids:
        tr = by_layer[lid]
        entropies[lid] = round(layer_entropy(tr), 3)
        curves[lid] = {c: simulate_layer_misses(tr, c, policy=policy) for c in grid}

    # Start every layer at min_cap; greedily spend remaining budget by max marginal miss drop
    alloc = {lid: min_cap for lid in layer_ids}
    remaining = total_budget - min_cap * n_layers
    while remaining >= step:
        best_lid = None
        best_gain = -1
        for lid in layer_ids:
            c = alloc[lid]
            if c + step > max_cap:
                continue
            gain = curves[lid][c] - curves[lid][c + step]
            # Break ties by higher routing entropy
            if gain > best_gain or (gain == best_gain and best_lid is not None and entropies[lid] > entropies[best_lid]):
                best_gain = gain
                best_lid = lid
        if best_lid is None:
            break
        alloc[best_lid] += step
        remaining -= step

    total_reqs = sum(len(s) for tr in by_layer.values() for s in tr)
    uniform_misses = sum(simulate_layer_misses(by_layer[lid], avg_cap, policy=policy) for lid in layer_ids)
    planned_misses = sum(curves[lid][alloc[lid]] for lid in layer_ids)

    # LLAMA_MOE_LAYER_WINDOWS is indexed by routed-layer ordinal (0..n_moe-1)
    env_spec = ",".join(f"{ord_idx}:{alloc[lid]}" for ord_idx, lid in enumerate(layer_ids))
    summary = {
        "policy": policy,
        "n_moe_layers": n_layers,
        "avg_cap": avg_cap,
        "total_budget": total_budget,
        "allocated_sum": sum(alloc.values()),
        "total_activations": total_reqs,
        "uniform_misses": uniform_misses,
        "uniform_hit_pct": round(100.0 * (1.0 - uniform_misses / total_reqs), 2) if total_reqs else 0.0,
        "planned_misses": planned_misses,
        "planned_hit_pct": round(100.0 * (1.0 - planned_misses / total_reqs), 2) if total_reqs else 0.0,
        "miss_reduction_pct": round(100.0 * (uniform_misses - planned_misses) / uniform_misses, 2) if uniform_misses else 0.0,
        "env_value": env_spec,
        "per_layer": [
            {
                "moe_ordinal": i,
                "model_layer": lid,
                "entropy_bits": entropies[lid],
                "allocated_slots": alloc[lid],
                "misses_uniform": simulate_layer_misses(by_layer[lid], avg_cap, policy=policy),
                "misses_planned": curves[lid][alloc[lid]],
            }
            for i, lid in enumerate(layer_ids)
        ],
    }
    return alloc, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, type=Path)
    ap.add_argument("--avg-cap", type=int, default=32)
    ap.add_argument("--min-cap", type=int, default=16)
    ap.add_argument("--max-cap", type=int, default=64)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--policy", choices=("lru", "lfu-decay"), default="lfu-decay")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--env-out", type=Path, default=None)
    args = ap.parse_args()

    by_layer = parse_sweep_by_layer(args.sweep)
    if not by_layer:
        raise SystemExit(f"No decode layer records found in {args.sweep}")
    _, summary = allocate_windows(by_layer, args.avg_cap, args.min_cap, args.max_cap, args.step, args.policy)

    print(f"Policy={args.policy} | MoE layers={summary['n_moe_layers']} | Total budget={summary['total_budget']} slots (avg {args.avg_cap}/layer)")
    print(f"Uniform ({args.avg_cap}): misses={summary['uniform_misses']} (hit={summary['uniform_hit_pct']:.2f}%)")
    print(f"Planned         : misses={summary['planned_misses']} (hit={summary['planned_hit_pct']:.2f}%) | reduction={summary['miss_reduction_pct']:.2f}%")
    print(f"LLAMA_MOE_LAYER_WINDOWS={summary['env_value']}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.env_out:
        args.env_out.parent.mkdir(parents=True, exist_ok=True)
        args.env_out.write_text(summary["env_value"] + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
