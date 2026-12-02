"""Performance, memory, and stability report for Task 10 & 11 documentation.

Measures:
  * Latency (mean, median, p95 ms/frame) & max FPS on GPU/CPU
  * Peak GPU VRAM usage (MB)
  * Full-frame vs 2x2 sliced detection comparison
  * Temporal smoothing stability (track counts, avg track lifespan) from a JSONL output

Usage:
  python tools/evaluate_pipeline.py --jsonl runs/demo_60s.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import LibraryDetector  # noqa: E402
from vision.settings import DEFAULT_MODEL, FRAMES_DIR  # noqa: E402


def bench_speed(model_name: str, use_slicing: bool, frame_paths: list[Path]) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    det = LibraryDetector(model_name=model_name, use_slicing=use_slicing)
    det.warmup()
    times, total_persons, total_items = [], 0, 0
    for p in frame_paths:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        res = det.detect(img)
        times.append(1000.0 * (time.perf_counter() - t0))
        total_persons += sum(1 for d in res if d.category == "person")
        total_items += sum(1 for d in res if d.category == "item")
    vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )
    del det
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    arr = np.array(times)
    return {
        "mode": "sliced_2x2" if use_slicing else "full_frame",
        "mean_ms": round(float(arr.mean()), 1),
        "p50_ms": round(float(np.median(arr)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "max_fps": round(1000.0 / float(arr.mean()), 2),
        "peak_vram_mb": round(vram_mb, 1),
        "persons_detected": total_persons,
        "items_detected": total_items,
    }


def analyze_jsonl(path: Path) -> None:
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        print(f"Empty JSONL: {path}")
        return
    ms = np.array([r["inference_ms"] for r in lines])
    labels = Counter()
    track_spans: dict[int, int] = {}
    for r in lines:
        for d in r["detections"]:
            labels[d["label"]] += 1
            if "track_id" in d:
                track_spans[d["track_id"]] = max(track_spans.get(d["track_id"], 0), d.get("frames_seen", 1))

    print(f"\n=== JSONL Stability Summary ({path.name}, {len(lines)} frames) ===")
    print(f"Latency : mean={ms.mean():.1f} ms | p50={np.median(ms):.1f} ms | p95={np.percentile(ms, 95):.1f} ms")
    print(f"Unique confirmed tracks : {len(track_spans)}")
    if track_spans:
        print(f"Avg track persistence   : {np.mean(list(track_spans.values())):.1f} frames")
    print("Detections by label     :", dict(labels.most_common()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--jsonl", default=None)
    p.add_argument("--n-frames", type=int, default=12)
    args = p.parse_args()

    all_frames = sorted(FRAMES_DIR.glob("*.jpg"))
    step = max(1, len(all_frames) // args.n_frames)
    sample = all_frames[::step][:args.n_frames]

    print(f"Benchmarking {args.model} on {len(sample)} frames...")
    for sliced in (False, True):
        stats = bench_speed(args.model, sliced, sample)
        print(f"  {stats['mode']:12s} | mean={stats['mean_ms']:5.1f} ms  p95={stats['p95_ms']:5.1f} ms  "
              f"max_fps={stats['max_fps']:4.2f}  VRAM={stats['peak_vram_mb']:6.1f} MB  "
              f"people={stats['persons_detected']}  items={stats['items_detected']}")

    if args.jsonl and Path(args.jsonl).exists():
        analyze_jsonl(Path(args.jsonl))


if __name__ == "__main__":
    main()
