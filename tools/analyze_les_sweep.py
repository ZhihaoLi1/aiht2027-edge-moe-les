#!/usr/bin/env python3
"""Parse llama.cpp-omni [les] stderr logs, TUI/perf timings, RSS, and LLAMA_MOE_SWEEP traces.

Reports BOTH:
  - Exact full-run totals (`total[final] miss/MiB/pread_ms`, `lookahead-prefetch: armed`, `policy-stats`)
  - Sampled per-ubatch decode metrics (explicitly noting logged span vs full generation)
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])|\r")
RE_TUI_SPEED = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")
RE_PERF_PROMPT = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)"
)
RE_PERF_EVAL = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)"
)
RE_TOTAL_FINAL = re.compile(r"\[les\]\s+total\[final\]:\s+miss=(\d+)\s+bytes=([\d.]+)\s+MiB\s+pread=([\d.]+)ms")
RE_ARMED = re.compile(r"\[les\]\s+lookahead-prefetch:\s+armed=(\d+)")
RE_POLICY_STATS = re.compile(
    r"\[les\]\s+policy-stats:\s+evict=(\S+)\s+hot_pin_skipped=(\d+)\s+adaptive_trimmed=(\d+)"
)
RE_MERGE = re.compile(
    r"\[les\]\s+merge-scan:\s+experts=(\d+)\s+runs=(\d+)\s+avg_run=([\d.]+)\s+max_run=(\d+)\s+zerocopy=([\d.]+)%"
)
RE_MISS_POS = re.compile(r"\[les\]\s+miss position.*?:\s+(.*)")
RE_METAL_PARK = re.compile(r"\[ggml-metal\]\s+park:\s+([\d.]+)\s+MiB\s+metal=released\s+allocated\s+now\s+([\d.]+)\s+MiB")
RE_UBATCH = re.compile(
    r"\[les\]\s+(?:prefill|decode)\s+#(\d+)\s+tok=(\d+)\s+used=(\d+)\s+layers=(\d+)\s+unique/l=([\d.]+)\s+"
    r"miss=(\d+)\s+hit=(\d+)\s+wincopy=(\d+).*?pread_wall=([\d.]+)ms\s+pread_sum=([\d.]+)ms\s+bytes=([\d.]+)MiB.*?"
    r"readall=([\d.]+)MiB\s+calls=(\d+)\s+realio=([\d.]+)MiB/s\s+span=(\d+)\s+pmgmt=([\d.]+)ms\s+"
    r"pfskip=(\d+)\s+pfwait=(\d+)/([\d.]+)ms\s+pfread=(\d+)\s+pfpub=(\d+)\s+pfhit=(\d+)\s+pfpredict=(\d+)\s+"
    r"pevsave=(\d+)\s+pevforced=(\d+)\s+pfcached=(\d+)\s+usedpf=(\d+)"
)
RE_TIME_RSS = re.compile(r"(\d+)\s+maximum resident set size")
RE_TIME_FOOTPRINT = re.compile(r"(\d+)\s+peak memory footprint")


def extract_clean_generation(raw_stdout: str) -> str:
    cleaned = ANSI_ESCAPE.sub("", raw_stdout)
    if "\n> " in cleaned:
        after_prompt = cleaned.split("\n> ", 1)[1]
        lines = after_prompt.splitlines()
        body_lines = []
        started = False
        for ln in lines[1:]:
            if "[ Prompt:" in ln or ln.strip() == "Exiting...":
                break
            if not started:
                ln = re.sub(r"^[|\-/\\\s]+", "", ln)
                if not ln.strip():
                    continue
                started = True
            body_lines.append(ln)
        return "\n".join(body_lines).strip()
    if "[ Prompt:" in cleaned:
        cleaned = cleaned.split("[ Prompt:", 1)[0]
    return cleaned.strip()


def parse_run_log(log_path: Path, out_txt_path: Path | None = None) -> dict:
    stderr_text = log_path.read_text(encoding="utf-8", errors="replace")
    stdout_raw = out_txt_path.read_text(encoding="utf-8", errors="replace") if out_txt_path and out_txt_path.exists() else ""
    clean_gen = extract_clean_generation(stdout_raw)

    result: dict = {
        "log_file": str(log_path),
        "prefill_tps": None,
        "decode_tps": None,
        "ms_per_token": None,
        "max_rss_mib": None,
        "peak_footprint_mib": None,
        "metal_slot_mib": None,
        "metal_resident_mib": None,
        "total_final_miss": 0,
        "total_final_mib": 0.0,
        "total_final_pread_ms": 0.0,
        "lookahead_armed": 0,
        "policy_evict": "lru",
        "hot_pin_skipped": 0,
        "adaptive_trimmed": 0,
        "decode_steps_logged": 0,
        "decode_miss_sum": 0,
        "decode_hit_sum": 0,
        "decode_demand_mib": 0.0,
        "decode_readall_mib": 0.0,
        "decode_pread_wall_ms": 0.0,
        "decode_pmgmt_ms": 0.0,
        "decode_pfread_sum": 0,
        "decode_pfskip_sum": 0,
        "decode_usedpf_max": 0,
        "miss_position_curve": None,
        "merge_avg_run": None,
        "merge_zerocopy_pct": None,
        "clean_generation": clean_gen,
    }

    m = RE_TUI_SPEED.search(ANSI_ESCAPE.sub("", stdout_raw)) or RE_TUI_SPEED.search(stderr_text)
    if m:
        result["prefill_tps"] = float(m.group(1))
        result["decode_tps"] = float(m.group(2))
        if result["decode_tps"] > 0:
            result["ms_per_token"] = round(1000.0 / result["decode_tps"], 2)

    m = RE_PERF_PROMPT.search(stderr_text)
    if m:
        result["prefill_tps"] = float(m.group(4))
    m = RE_PERF_EVAL.search(stderr_text)
    if m:
        result["ms_per_token"] = float(m.group(3))
        result["decode_tps"] = float(m.group(4))

    m = RE_TIME_RSS.search(stderr_text)
    if m:
        result["max_rss_mib"] = round(int(m.group(1)) / (1024 * 1024), 2)
    m = RE_TIME_FOOTPRINT.search(stderr_text)
    if m:
        result["peak_footprint_mib"] = round(int(m.group(1)) / (1024 * 1024), 2)

    m = RE_METAL_PARK.search(stderr_text)
    if m:
        result["metal_slot_mib"] = round(float(m.group(1)) - float(m.group(2)), 2)
        result["metal_resident_mib"] = round(float(m.group(2)), 2)

    m_all = RE_TOTAL_FINAL.findall(stderr_text)
    if m_all:
        result["total_final_miss"] = int(m_all[-1][0])
        result["total_final_mib"] = float(m_all[-1][1])
        result["total_final_pread_ms"] = float(m_all[-1][2])

    m = RE_ARMED.search(stderr_text)
    if m:
        result["lookahead_armed"] = int(m.group(1))

    m_ps = RE_POLICY_STATS.findall(stderr_text)
    if m_ps:
        result["policy_evict"] = m_ps[-1][0]
        result["hot_pin_skipped"] = int(m_ps[-1][1])
        result["adaptive_trimmed"] = int(m_ps[-1][2])

    m = RE_MISS_POS.search(stderr_text)
    if m:
        result["miss_position_curve"] = m.group(1).strip()

    m = RE_MERGE.search(stderr_text)
    if m:
        result["merge_avg_run"] = float(m.group(3))
        result["merge_zerocopy_pct"] = float(m.group(5))

    for m in RE_UBATCH.finditer(stderr_text):
        tok = int(m.group(2))
        span = int(m.group(15))
        if tok == 1:
            result["decode_steps_logged"] += span
            result["decode_miss_sum"] += int(m.group(6))
            result["decode_hit_sum"] += int(m.group(7))
            result["decode_pread_wall_ms"] += float(m.group(9))
            result["decode_demand_mib"] += float(m.group(11))
            result["decode_readall_mib"] += float(m.group(12))
            result["decode_pmgmt_ms"] += float(m.group(16))
            result["decode_pfskip_sum"] += int(m.group(17))
            result["decode_pfread_sum"] += int(m.group(20))
            result["decode_usedpf_max"] = max(result["decode_usedpf_max"], int(m.group(27)))

    total_dec_lookups = result["decode_miss_sum"] + result["decode_hit_sum"]
    result["decode_cache_hit_pct"] = (
        round(100.0 * result["decode_hit_sum"] / total_dec_lookups, 2) if total_dec_lookups > 0 else 0.0
    )
    return result


def parse_sweep_file(sweep_path: Path, prewarm_k: int = 24) -> tuple[dict, list[list[int]]]:
    layer_freq: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    layer_steps = collections.Counter()
    recall_at_k = collections.Counter()
    total_used = 0
    max_layer = -1

    for raw in sweep_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith("L"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        layer_id = int(parts[0][1:])
        max_layer = max(max_layer, layer_id)
        used = [int(x) for x in parts[1][2:].split(",") if x] if parts[1].startswith("E:") else []
        pred = [int(x) for x in parts[2][2:].split(",") if x] if parts[2].startswith("P:") else []
        used_set = set(used)
        layer_steps[layer_id] += 1
        for e in used:
            layer_freq[layer_id][e] += 1
        total_used += len(used_set)
        for k in (4, 8, 12, 16):
            recall_at_k[k] += len(used_set.intersection(pred[:k]))

    prewarm_rows: list[list[int]] = []
    top_cov_hits = 0
    top_cov_total = 0
    for lid in range(max_layer + 1):
        cnt = layer_freq.get(lid, collections.Counter())
        prewarm_rows.append([eid for eid, _ in cnt.most_common(prewarm_k)])
        if cnt:
            top_cov_hits += sum(freq for _, freq in cnt.most_common(prewarm_k))
            top_cov_total += sum(cnt.values())

    summary = {
        "sweep_file": str(sweep_path),
        "decode_steps_recorded": max(layer_steps.values()) if layer_steps else 0,
        "moe_layers_recorded": len(layer_steps),
        "total_expert_activations": total_used,
        "predictor_recall_pct": {
            f"top_{k}": round(100.0 * recall_at_k[k] / total_used, 2) if total_used else 0.0
            for k in (4, 8, 12, 16)
        },
        f"static_hot_top{prewarm_k}_coverage_pct": (
            round(100.0 * top_cov_hits / top_cov_total, 2) if top_cov_total else 0.0
        ),
    }
    return summary, prewarm_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--sweep-file", type=Path, default=None)
    ap.add_argument("--prewarm-out", type=Path, default=None)
    ap.add_argument("--prewarm-k", type=int, default=24)
    ap.add_argument("--json-out", required=True, type=Path)
    ap.add_argument("--md-out", required=True, type=Path)
    args = ap.parse_args()

    runs = []
    for meta_file in sorted(args.runs_dir.glob("*.meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        parsed = parse_run_log(Path(meta["log_file"]), Path(meta["out_file"]))
        parsed["arm"] = meta["arm"]
        parsed["description"] = meta["description"]
        runs.append(parsed)

    ref_out = runs[0]["clean_generation"] if runs else ""
    for r in runs:
        r["exact_match_vs_ref"] = bool(ref_out) and (r["clean_generation"] == ref_out)

    sweep_summary = None
    if args.sweep_file and args.sweep_file.exists():
        sweep_summary, prewarm_rows = parse_sweep_file(args.sweep_file, prewarm_k=args.prewarm_k)
        if args.prewarm_out:
            args.prewarm_out.parent.mkdir(parents=True, exist_ok=True)
            lines = ["# Auto-generated per-layer static hot-expert prewarm table"]
            for row in prewarm_rows:
                lines.append(", ".join(str(x) for x in row) if row else "0")
            args.prewarm_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {"runs": runs, "sweep_analysis": sweep_summary}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# AIHT2027 课题 7.3 端侧 MoE 专家流式推理（LES）实测对照报告",
        "",
        "## 1. 全量确定性指标（精度 / I/O 流量 / 调度计数）与端到端性能、内存矩阵",
        "",
        "| 实验臂 | 配置说明 | 逐Token一致 | Decode (t/s) | 峰值 RSS / Footprint (MiB) | `total[final]` Miss | `total[final]` MiB | `PF_armed` | 采样 `pfskip` | 采样 `pfread` | `hot_pin_skip` | `adapt_trim` |",
        "| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        match_str = "PASS (100%)" if r["exact_match_vs_ref"] else "DIFF"
        mem_str = f"{r['max_rss_mib'] or 0:.0f} / {r['peak_footprint_mib'] or 0:.0f}"
        md.append(
            f"| `{r['arm']}` | {r['description']} | {match_str} | "
            f"**{r['decode_tps'] or 0:.2f}** | {mem_str} | "
            f"{r['total_final_miss']} | {r['total_final_mib']:.1f} | "
            f"{r['lookahead_armed']} | {r['decode_pfskip_sum']} | {r['decode_pfread_sum']} | "
            f"{r['hot_pin_skipped']} | {r['adaptive_trimmed']} |"
        )

    if sweep_summary:
        md.extend([
            "",
            "## 2. 跨层预测召回率与专家热度分布（`LLAMA_MOE_SWEEP` 逐层轨迹）",
            "",
            f"- 采样规模：{sweep_summary['decode_steps_recorded']} decode steps × {sweep_summary['moe_layers_recorded']} MoE layers"
            f"（总专家激活次数：{sweep_summary['total_expert_activations']}）",
            f"- 训练预测头 Top-K 召回率：`Top-4 = {sweep_summary['predictor_recall_pct']['top_4']}%` | "
            f"`Top-8 = {sweep_summary['predictor_recall_pct']['top_8']}%` | "
            f"`Top-12 = {sweep_summary['predictor_recall_pct']['top_12']}%` | "
            f"`Top-16 = {sweep_summary['predictor_recall_pct']['top_16']}%`",
            f"- 每层静态 Top-{args.prewarm_k} 热专家覆盖率：`{sweep_summary[f'static_hot_top{args.prewarm_k}_coverage_pct']}%`",
        ])

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(args.md_out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
