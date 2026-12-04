"""Precision / Recall / F1 evaluation on real 1080p library frames (Task 11).

Compares:
  1. yolov8n.pt              (initial lightweight COCO baseline)
  2. yolo11l.pt              (strong closed-vocabulary COCO baseline)
  3. LibraryDetector (full)  (YOLOE-11L + distractor/clothing rules, no slicing)
  4. LibraryDetector (SAHI)  (YOLOE-11L + 2x2 sliced inference + post-processing — FINAL)

Matching criterion (category-level: person vs item):
  A prediction matches a ground-truth object of the same category if IoU >= 0.25
  OR the predicted box center lies inside the ground-truth box (1-to-1 greedy match).

Usage:
  python tools/evaluate_accuracy.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import LibraryDetector  # noqa: E402
from vision.settings import FRAMES_DIR, MODELS_DIR, ROOT, RUNS_DIR, class_ids  # noqa: E402

GT_PATH = ROOT / "samples" / "eval_ground_truth.json"
OUT_JSON = RUNS_DIR / "accuracy_report.json"


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def _center_inside(pred_box: list[float], gt_box: list[float]) -> bool:
    cx = (pred_box[0] + pred_box[2]) / 2.0
    cy = (pred_box[1] + pred_box[3]) / 2.0
    return gt_box[0] <= cx <= gt_box[2] and gt_box[1] <= cy <= gt_box[3]


def _score_frame(preds: list[dict], gts: list[dict], category: str) -> tuple[int, int, int]:
    p_list = [p for p in preds if p["category"] == category]
    g_list = [g for g in gts if g["category"] == category]
    p_list.sort(key=lambda x: -x["conf"])

    matched_gt: set[int] = set()
    tp = 0
    for p in p_list:
        best_g, best_score = -1, -1.0
        for gi, g in enumerate(g_list):
            if gi in matched_gt:
                continue
            ov = _iou(p["bbox"], g["bbox"])
            inside = _center_inside(p["bbox"], g["bbox"])
            if ov >= 0.25 or inside:
                score = ov + (0.2 if inside else 0.0)
                if score > best_score:
                    best_score = score
                    best_g = gi
        if best_g >= 0:
            matched_gt.add(best_g)
            tp += 1
    fp = len(p_list) - tp
    fn = len(g_list) - tp
    return tp, fp, fn


def _prf(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def eval_coco_model(model_name: str, frames_data: dict, device) -> dict:
    model_path = MODELS_DIR / model_name
    model = YOLO(str(model_path) if model_path.exists() else model_name)
    ids = class_ids(model.names)
    first_img = cv2.imread(str(FRAMES_DIR / next(iter(frames_data))))
    model.predict(first_img, imgsz=1280, conf=0.25, classes=ids, device=device, verbose=False)

    totals = {"person": [0, 0, 0], "item": [0, 0, 0]}
    times = []
    for fname, gts in frames_data.items():
        img = cv2.imread(str(FRAMES_DIR / fname))
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=1280, conf=0.25, classes=ids, device=device, verbose=False)[0]
        times.append(1000.0 * (time.perf_counter() - t0))
        preds = []
        if len(res.boxes):
            for box, conf, cid in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
            ):
                lbl = model.names[cid]
                preds.append({
                    "category": "person" if lbl == "person" else "item",
                    "label": lbl,
                    "conf": float(conf),
                    "bbox": box.tolist(),
                })
        for cat in ("person", "item"):
            tp, fp, fn = _score_frame(preds, gts, cat)
            totals[cat][0] += tp
            totals[cat][1] += fp
            totals[cat][2] += fn

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return _summarize(model_name, totals, times)


def eval_library_detector(name: str, use_slicing: bool, frames_data: dict) -> dict:
    det = LibraryDetector(use_slicing=use_slicing)
    det.warmup()
    totals = {"person": [0, 0, 0], "item": [0, 0, 0]}
    times = []
    for fname, gts in frames_data.items():
        img = cv2.imread(str(FRAMES_DIR / fname))
        t0 = time.perf_counter()
        dets = det.detect(img)
        times.append(1000.0 * (time.perf_counter() - t0))
        preds = [
            {"category": d.category, "label": d.label, "conf": d.confidence, "bbox": d.bbox}
            for d in dets
        ]
        for cat in ("person", "item"):
            tp, fp, fn = _score_frame(preds, gts, cat)
            totals[cat][0] += tp
            totals[cat][1] += fp
            totals[cat][2] += fn

    del det
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return _summarize(name, totals, times)


def _summarize(name: str, totals: dict, times: list[float]) -> dict:
    p_m = _prf(*totals["person"])
    i_m = _prf(*totals["item"])
    all_tp = totals["person"][0] + totals["item"][0]
    all_fp = totals["person"][1] + totals["item"][1]
    all_fn = totals["person"][2] + totals["item"][2]
    o_m = _prf(all_tp, all_fp, all_fn)
    return {
        "model": name,
        "avg_ms": round(float(np.mean(times)), 1),
        "person": p_m,
        "item": i_m,
        "overall": o_m,
    }


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    frames_data = gt["frames"]
    device = 0 if torch.cuda.is_available() else "cpu"

    results = [
        eval_coco_model("yolov8n.pt", frames_data, device),
        eval_coco_model("yolo11l.pt", frames_data, device),
        eval_library_detector("YOLOE-11L (full frame)", False, frames_data),
        eval_library_detector("YOLOE-11L + 2x2 SAHI (FINAL)", True, frames_data),
    ]

    print(f"\n=== Accuracy Evaluation on {len(frames_data)} Real 1080p Library Frames ===")
    print(f"{'Model':30s} | {'ms':>6s} | {'Person P/R/F1':>17s} | {'Item P/R/F1':>17s} | {'Overall P/R/F1':>17s}")
    print("-" * 100)
    for r in results:
        pm, im, om = r["person"], r["item"], r["overall"]
        print(
            f"{r['model']:30s} | {r['avg_ms']:6.1f} | "
            f"{pm['precision']:.2f}/{pm['recall']:.2f}/{pm['f1']:.2f}      | "
            f"{im['precision']:.2f}/{im['recall']:.2f}/{im['f1']:.2f}      | "
            f"{om['precision']:.2f}/{om['recall']:.2f}/{om['f1']:.2f}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detailed report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
