#!/usr/bin/env python3
"""Grouped Mixed-Precision LES Layout Analyzer & Prototype Schema Generator.

The LES GGUF format (docs/les/les-gguf-format.md) allows each MoE layer to carry
multiple `groups` with distinct `expert_stride` / quantization types. Today
convert_les_gguf.py packs only a single uniform group per layer.

Given a recorded LLAMA_MOE_SWEEP trace and the model's exact per-expert byte size,
this tool:
  1. Ranks experts per layer by activation frequency (power-law / Zipf heat split);
  2. Emits a 4096-byte page-aligned multi-group `les.moe.layout` prototype spec
     (e.g., hot experts in Q3_K/Q4_K, cold experts in Q2_K/IQ2_XS);
  3. Quantifies exact total SSD storage reduction and expected per-token read-byte
     reduction weighted by real router activation frequency (not just expert count!).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

REGION_ALIGN = 4096
# Approximate GGML quantization bits-per-weight (including block scales/mins)
BPW = {
    "Q4_K": 4.50,
    "Q3_K": 3.44,
    "Q2_K": 2.56,
    "IQ2_XS": 2.31,
    "IQ2_XXS": 2.06,
}


def align_up(n: int, align: int = REGION_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def scaled_stride(base_bytes: int, src_quant: str, dst_quant: str) -> int:
    ratio = BPW[dst_quant] / BPW[src_quant]
    return align_up(int(math.ceil(base_bytes * ratio)), REGION_ALIGN)


def analyze(
    sweep_path: Path,
    n_expert: int,
    base_expert_bytes: int,
    base_quant: str,
    hot_k: int,
    hot_quant: str,
    cold_quant: str,
) -> dict:
    layer_freq: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    for raw in sweep_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith("L"):
            continue
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("E:"):
            continue
        lid = int(parts[0][1:])
        for x in parts[1][2:].split(","):
            if x:
                layer_freq[lid][int(x)] += 1

    hot_stride = scaled_stride(base_expert_bytes, base_quant, hot_quant)
    cold_stride = scaled_stride(base_expert_bytes, base_quant, cold_quant)

    total_base_storage = 0
    total_mixed_storage = 0
    total_base_read = 0
    total_mixed_read = 0
    total_acts = 0
    hot_acts = 0
    layer_specs = []

    for lid in sorted(layer_freq.keys()):
        cnt = layer_freq[lid]
        hot_ids = {eid for eid, _ in cnt.most_common(hot_k)}
        cold_count = n_expert - len(hot_ids)

        l_base_store = n_expert * base_expert_bytes
        l_mix_store = len(hot_ids) * hot_stride + cold_count * cold_stride
        total_base_storage += l_base_store
        total_mixed_storage += l_mix_store

        for eid, freq in cnt.items():
            total_acts += freq
            total_base_read += freq * base_expert_bytes
            if eid in hot_ids:
                hot_acts += freq
                total_mixed_read += freq * hot_stride
            else:
                total_mixed_read += freq * cold_stride

        layer_specs.append({
            "layer": lid,
            "n_expert": n_expert,
            "groups": [
                {
                    "group": "hot",
                    "quant": hot_quant,
                    "expert_count": len(hot_ids),
                    "expert_stride": hot_stride,
                    "page_aligned": hot_stride % REGION_ALIGN == 0,
                },
                {
                    "group": "cold",
                    "quant": cold_quant,
                    "expert_count": cold_count,
                    "expert_stride": cold_stride,
                    "page_aligned": cold_stride % REGION_ALIGN == 0,
                },
            ],
        })

    return {
        "sweep_file": str(sweep_path),
        "n_moe_layers": len(layer_specs),
        "n_expert": n_expert,
        "base_quant": base_quant,
        "base_expert_bytes": base_expert_bytes,
        "hot_k": hot_k,
        "hot_quant": hot_quant,
        "hot_stride_bytes": hot_stride,
        "cold_quant": cold_quant,
        "cold_stride_bytes": cold_stride,
        "hot_activation_share_pct": round(100.0 * hot_acts / total_acts, 2) if total_acts else 0.0,
        "storage_base_gib": round(total_base_storage / 2**30, 3),
        "storage_mixed_gib": round(total_mixed_storage / 2**30, 3),
        "storage_saving_pct": round(100.0 * (1.0 - total_mixed_storage / total_base_storage), 2) if total_base_storage else 0.0,
        "traffic_saving_pct": round(100.0 * (1.0 - total_mixed_read / total_base_read), 2) if total_base_read else 0.0,
        "layer_groups_preview": layer_specs[:3],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, type=Path)
    ap.add_argument("--n-expert", type=int, required=True)
    ap.add_argument("--base-expert-bytes", type=int, default=1351680)
    ap.add_argument("--base-quant", default="Q3_K", choices=tuple(BPW))
    ap.add_argument("--hot-k", type=int, default=32)
    ap.add_argument("--hot-quant", default="Q4_K", choices=tuple(BPW))
    ap.add_argument("--cold-quant", default="Q2_K", choices=tuple(BPW))
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    res = analyze(
        args.sweep,
        args.n_expert,
        args.base_expert_bytes,
        args.base_quant,
        args.hot_k,
        args.hot_quant,
        args.cold_quant,
    )
    print(f"=== Grouped Mixed-Precision LES Projection ({args.hot_k} {args.hot_quant} / {args.n_expert - args.hot_k} {args.cold_quant} vs {args.base_quant}) ===")
    print(f"  Hot-{args.hot_k} activation share : {res['hot_activation_share_pct']:.2f}% of all routed calls")
    print(f"  Expert stride (4K-aligned)  : hot={res['hot_stride_bytes']} B | cold={res['cold_stride_bytes']} B (base={res['base_expert_bytes']} B)")
    print(f"  Total expert flash storage  : {res['storage_base_gib']:.2f} GiB -> {res['storage_mixed_gib']:.2f} GiB ({res['storage_saving_pct']:+.2f}% saved)")
    print(f"  Activation-weighted I/O     : {res['traffic_saving_pct']:+.2f}% bytes saved vs uniform {args.base_quant}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
