#!/usr/bin/env python3
"""macOS Darwin F_NOCACHE=1 true cold-SSD pread latency & bandwidth microbenchmark.

Note: On macOS, posix_fadvise(POSIX_FADV_DONTNEED) is unavailable, so standard
benchmarks measure warm Unified Buffer Cache (~20-50 GB/s) instead of physical
NVMe flash reads. Setting fcntl(fd, F_NOCACHE, 1) (F_NOCACHE=48 on Darwin)
forces uncached I/O to measure true edge-like SSD latency (P50/P95/P99) & BW.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DARWIN_F_NOCACHE = 48
MiB = 1024 * 1024


def open_uncached(file_path: Path, nocache: bool = True) -> int:
    fd = os.open(file_path, os.O_RDONLY)
    if nocache:
        fcntl.fcntl(fd, DARWIN_F_NOCACHE, 1)
    return fd


def measure_single_thread_latencies(file_path: Path, block_bytes: int, samples: int, nocache: bool) -> dict:
    size = file_path.stat().st_size
    rng = random.Random(42)
    offsets = [(rng.randrange(0, max(1, size - block_bytes)) // 4096) * 4096 for _ in range(samples)]
    lat_us = []
    fd = open_uncached(file_path, nocache=nocache)
    try:
        for off in offsets:
            t0 = time.perf_counter_ns()
            got = 0
            while got < block_bytes:
                chunk = os.pread(fd, block_bytes - got, off + got)
                if not chunk:
                    break
                got += len(chunk)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
    finally:
        os.close(fd)
    lat_sorted = sorted(lat_us)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]
    p99 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.99))]
    mean_us = statistics.mean(lat_sorted)
    bw_gbps = (block_bytes * len(lat_sorted)) / (sum(lat_sorted) * 1e3)
    return {
        "samples": len(lat_sorted),
        "block_kib": block_bytes // 1024,
        "mean_us": round(mean_us, 1),
        "p50_us": round(p50, 1),
        "p95_us": round(p95, 1),
        "p99_us": round(p99, 1),
        "effective_gbps": round(bw_gbps, 3),
    }


def measure_threaded_random_bw(file_path: Path, block_bytes: int, budget_bytes: int, threads: int, nocache: bool) -> float:
    size = file_path.stat().st_size
    n_blocks = max(1, budget_bytes // (block_bytes * threads))
    rng = random.Random(100 + threads)
    offsets = [(rng.randrange(0, max(1, size - block_bytes)) // 4096) * 4096 for _ in range(n_blocks * threads)]

    def worker(tid: int) -> int:
        fd = open_uncached(file_path, nocache=nocache)
        try:
            done = 0
            base_idx = tid * n_blocks
            for i in range(n_blocks):
                off = offsets[base_idx + i]
                got = 0
                while got < block_bytes:
                    chunk = os.pread(fd, block_bytes - got, off + got)
                    if not chunk:
                        break
                    got += len(chunk)
                done += got
            return done
        finally:
            os.close(fd)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        total = sum(ex.map(worker, range(threads)))
    dt = time.perf_counter() - t0
    return total / dt / 1e9 if dt > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, type=Path)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--block-kb", type=int, default=1320)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    block_bytes = args.block_kb * 1024
    budget_bytes = args.mb * MiB

    lat_uncached = measure_single_thread_latencies(args.file, block_bytes, samples=200, nocache=True)
    lat_cached = measure_single_thread_latencies(args.file, block_bytes, samples=200, nocache=False)

    print(f"Single-expert random pread ({args.block_kb} KiB, 200 samples):")
    print(
        f"  F_NOCACHE=1 (cold SSD) : P50={lat_uncached['p50_us']:.1f} us | "
        f"P95={lat_uncached['p95_us']:.1f} us | P99={lat_uncached['p99_us']:.1f} us | "
        f"{lat_uncached['effective_gbps']:.2f} GB/s"
    )
    print(
        f"  F_NOCACHE=0 (OS cache) : P50={lat_cached['p50_us']:.1f} us | "
        f"P95={lat_cached['p95_us']:.1f} us | P99={lat_cached['p99_us']:.1f} us | "
        f"{lat_cached['effective_gbps']:.2f} GB/s"
    )
    print()
    print(f"{'threads':>8} {'F_NOCACHE=1 (GB/s)':>20} {'OS-Cached (GB/s)':>20}")
    print("-" * 52)
    curve = []
    for t in (1, 2, 4, 8, 16):
        bw_cold = measure_threaded_random_bw(args.file, block_bytes, budget_bytes, t, nocache=True)
        bw_warm = measure_threaded_random_bw(args.file, block_bytes, budget_bytes, t, nocache=False)
        print(f"{t:>8} {bw_cold:>18.2f}   {bw_warm:>18.2f}")
        curve.append({"threads": t, "fnocache_gbps": round(bw_cold, 3), "cached_gbps": round(bw_warm, 3)})

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"latency_fnocache": lat_uncached, "latency_cached": lat_cached, "bandwidth_curve": curve}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
