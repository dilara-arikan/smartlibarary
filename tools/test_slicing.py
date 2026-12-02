"""Experiment: test refined prompts, distractor suppression, and 2x2 sliced inference (SAHI-style)
on YOLOE models (yoloe-26l-seg, yoloe-26x-seg, yoloe-11l-seg).

Usage:  python tools/test_slicing.py
Output: runs/slicing_test/
"""
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.settings import FRAMES_DIR, MODELS_DIR, RUNS_DIR  # noqa: E402

# Map each prompt -> canonical label (None = distractor class, detected only to suppress false positives)
PROMPT_TO_LABEL = {
    "person": "person",
    "backpack": "backpack",
    "handbag": "bag",
    "tote bag": "bag",
    "laptop": "laptop",
    "tablet": "tablet",
    "keyboard": "keyboard",
    "computer mouse": "mouse",
    "cell phone": "phone",
    "book": "book",
    "notebook": "notebook",
    "pen": "pen",
    "pencil case": "pencil_case",
    "bottle": "bottle",
    "thermos": "bottle",
    "cup": "cup",
    "mug": "cup",
    "jacket": "jacket",
    "coat": "jacket",
    "sweater": "jacket",
    "scarf": "scarf",
    "headphones": "headphones",
    "umbrella": "umbrella",
    "wallet": "wallet",
    # Distractors: keep background furniture from being misclassified as items
    "trash can": None,
    "garbage bag": None,
    "office chair": None,
    "desk": None,
    "power outlet": None,
}
PROMPTS = list(PROMPT_TO_LABEL.keys())

FRAMES = ["frame_0127.jpg", "frame_0250.jpg", "frame_0500.jpg", "frame_0700.jpg"]
MODELS = ["yoloe-26l-seg.pt", "yoloe-26x-seg.pt", "yoloe-11l-seg.pt"]
OUT_DIR = RUNS_DIR / "slicing_test"

# Per-label confidence thresholds (clothing/small items need slightly lower thresholds than bags)
DEFAULT_CONF = 0.22
LABEL_MIN_CONF = {
    "person": 0.30,
    "bag": 0.32,
    "backpack": 0.28,
    "jacket": 0.18,
    "bottle": 0.20,
    "phone": 0.25,
    "pen": 0.20,
    "book": 0.22,
    "notebook": 0.22,
    "laptop": 0.22,
}


def make_tiles(img: np.ndarray, rows=2, cols=2, overlap=0.15):
    """Return list of (x_offset, y_offset, crop) for overlapping grid tiles."""
    h, w = img.shape[:2]
    tw = int(w / (cols - overlap * (cols - 1)))
    th = int(h / (rows - overlap * (rows - 1)))
    sx = int(tw * (1 - overlap))
    sy = int(th * (1 - overlap))
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x1 = min(c * sx, w - tw)
            y1 = min(r * sy, h - th)
            tiles.append((x1, y1, img[y1:y1 + th, x1:x1 + tw]))
    return tiles


def predict_sliced(model: YOLOE, img: np.ndarray, device, raw_conf=0.16,
                   full_imgsz=1280, tile_imgsz=960, iou_merge=0.50):
    """Run full-frame + 2x2 overlapping tiles and merge with class-aware NMS + distractor removal."""
    tiles = make_tiles(img, rows=2, cols=2, overlap=0.15)
    boxes_all, scores_all, labels_all = [], [], []

    # 1) Full frame
    r_full = model.predict(img, imgsz=full_imgsz, conf=raw_conf, device=device, verbose=False)[0]
    for box, conf, cls_id in zip(r_full.boxes.xyxy.cpu().numpy(),
                                 r_full.boxes.conf.cpu().numpy(),
                                 r_full.boxes.cls.cpu().numpy().astype(int)):
        boxes_all.append(box)
        scores_all.append(float(conf))
        labels_all.append(PROMPTS[cls_id])

    # 2) Batched 2x2 tiles
    tile_imgs = [t[2] for t in tiles]
    r_tiles = model.predict(tile_imgs, imgsz=tile_imgsz, conf=raw_conf, device=device, verbose=False)
    for (ox, oy, _), res in zip(tiles, r_tiles):
        for box, conf, cls_id in zip(res.boxes.xyxy.cpu().numpy(),
                                     res.boxes.conf.cpu().numpy(),
                                     res.boxes.cls.cpu().numpy().astype(int)):
            b = box.copy()
            b[0::2] += ox
            b[1::2] += oy
            boxes_all.append(b)
            scores_all.append(float(conf))
            labels_all.append(PROMPTS[cls_id])

    if not boxes_all:
        return []

    boxes_t = torch.tensor(np.array(boxes_all), dtype=torch.float32)
    scores_t = torch.tensor(scores_all, dtype=torch.float32)

    # First: suppress detections heavily overlapping a high-confidence distractor (e.g. trash can)
    is_distractor = [PROMPT_TO_LABEL[p] is None for p in labels_all]
    keep_mask = [True] * len(labels_all)

    # Global NMS per canonical label, plus suppress items inside trash cans
    distractor_boxes = [boxes_t[i] for i, d in enumerate(is_distractor)
                        if d and labels_all[i] in ("trash can", "garbage bag") and scores_all[i] >= 0.20]
    if distractor_boxes:
        d_tensor = torch.stack(distractor_boxes)
        for i in range(len(labels_all)):
            if is_distractor[i] or PROMPT_TO_LABEL[labels_all[i]] == "person":
                continue
            # IoU with trash cans
            ix1 = torch.maximum(boxes_t[i, 0], d_tensor[:, 0])
            iy1 = torch.maximum(boxes_t[i, 1], d_tensor[:, 1])
            ix2 = torch.minimum(boxes_t[i, 2], d_tensor[:, 2])
            iy2 = torch.minimum(boxes_t[i, 3], d_tensor[:, 3])
            inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
            area_i = (boxes_t[i, 2] - boxes_t[i, 0]) * (boxes_t[i, 3] - boxes_t[i, 1])
            if (inter / (area_i + 1e-6)).max().item() > 0.5:
                keep_mask[i] = False

    # Group by canonical label & apply NMS + min confidence
    final = []
    by_label = {}
    for i, keep in enumerate(keep_mask):
        if not keep:
            continue
        canon = PROMPT_TO_LABEL[labels_all[i]]
        if canon is None:
            continue
        min_c = LABEL_MIN_CONF.get(canon, DEFAULT_CONF)
        if scores_all[i] < min_c:
            continue
        by_label.setdefault(canon, []).append(i)

    for canon, idxs in by_label.items():
        idx_t = torch.tensor(idxs, dtype=torch.long)
        kept = nms(boxes_t[idx_t], scores_t[idx_t], iou_merge)
        for k in kept.tolist():
            orig_i = idxs[k]
            final.append({
                "label": canon,
                "conf": scores_all[orig_i],
                "bbox": boxes_all[orig_i].tolist(),
            })

    # Also deduplicate overlapping item boxes of different labels (e.g. backpack + bag on same object)
    if len(final) > 1:
        items = [d for d in final if d["label"] != "person"]
        persons = [d for d in final if d["label"] == "person"]
        if len(items) > 1:
            ib = torch.tensor([d["bbox"] for d in items], dtype=torch.float32)
            isc = torch.tensor([d["conf"] for d in items], dtype=torch.float32)
            kept = nms(ib, isc, 0.65)
            items = [items[k] for k in kept.tolist()]
        final = persons + items

    return final


def draw_dets(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        color = (255, 100, 0) if d["label"] == "person" else (0, 220, 120)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = f"{d['label']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, txt, (x1 + 2, max(th, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return out


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images = {n: cv2.imread(str(FRAMES_DIR / n)) for n in FRAMES}
    annotated = {}

    for model_name in MODELS:
        prev_cwd = os.getcwd()
        os.chdir(MODELS_DIR)
        try:
            model = YOLOE(model_name)
            model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))
        finally:
            os.chdir(prev_cwd)
        # warm-up
        predict_sliced(model, images[FRAMES[0]], device)

        stem = Path(model_name).stem
        (OUT_DIR / stem).mkdir(exist_ok=True)
        counts, times = Counter(), []
        for fn, img in images.items():
            t0 = time.perf_counter()
            dets = predict_sliced(model, img, device)
            times.append(time.perf_counter() - t0)
            counts.update(d["label"] for d in dets)
            vis = draw_dets(img, dets)
            annotated[(stem, fn)] = vis
            cv2.imwrite(str(OUT_DIR / stem / fn), vis)

        print(f"{stem:18s} {1000 * np.mean(times):7.1f} ms/frame (sliced)  " +
              "  ".join(f"{k}={v}" for k, v in counts.most_common()))
        del model
        torch.cuda.empty_cache()

    for fn in FRAMES:
        tiles = []
        for model_name in MODELS:
            stem = Path(model_name).stem
            tile = cv2.resize(annotated[(stem, fn)], (960, 540))
            cv2.rectangle(tile, (0, 0), (360, 40), (0, 0, 0), -1)
            cv2.putText(tile, stem + " (sliced)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
            tiles.append(tile)
        tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
        cv2.imwrite(str(OUT_DIR / f"comparison_{Path(fn).stem}.jpg"), grid)
    print(f"Done -> {OUT_DIR}")


if __name__ == "__main__":
    main()
