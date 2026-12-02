"""Compare pretrained YOLO models on sample library frames.

For every model it runs class-filtered inference at high resolution, saves the
annotated frames, measures speed and counts detections per class.

Usage:  python tools/benchmark_models.py
Output: runs/benchmark/<model>/*.jpg, runs/benchmark/comparison_<frame>.jpg,
        runs/benchmark/results.csv
"""
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.settings import FRAMES_DIR, MODELS_DIR, RUNS_DIR, TARGET_CLASSES, class_ids  # noqa: E402

MODELS = ["yolov8n.pt", "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"]
FRAMES = ["frame_0000.jpg", "frame_0127.jpg", "frame_0250.jpg", "frame_0380.jpg",
          "frame_0500.jpg", "frame_0620.jpg", "frame_0700.jpg", "frame_0760.jpg"]
IMGSZ = 1280
CONF = 0.25
OUT_DIR = RUNS_DIR / "benchmark"

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}\n")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

images = {name: cv2.imread(str(FRAMES_DIR / name)) for name in FRAMES}
rows = []
annotated = {}  # (model, frame) -> image

for model_name in MODELS:
    model_path = MODELS_DIR / model_name
    # Ultralytics downloads into the CWD if the file is missing -> move it into models/
    model = YOLO(str(model_path) if model_path.exists() else model_name)
    if not model_path.exists() and Path(model_name).exists():
        Path(model_name).replace(model_path)

    ids = class_ids(model.names)
    model.predict(images[FRAMES[0]], imgsz=IMGSZ, device=device, verbose=False)  # warm-up

    counts = Counter()
    times = []
    (OUT_DIR / model_name[:-3]).mkdir(exist_ok=True)
    for frame_name, img in images.items():
        t0 = time.perf_counter()
        result = model.predict(img, imgsz=IMGSZ, conf=CONF, classes=ids,
                               device=device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        counts.update(model.names[int(c)] for c in result.boxes.cls)
        plot = result.plot(line_width=2, font_size=14)
        annotated[(model_name, frame_name)] = plot
        cv2.imwrite(str(OUT_DIR / model_name[:-3] / frame_name), plot)

    ms = 1000 * float(np.mean(times))
    rows.append({"model": model_name, "ms_per_frame": round(ms, 1),
                 **{c: counts.get(c, 0) for c in TARGET_CLASSES}})
    print(f"{model_name:12s} {ms:7.1f} ms/frame  " +
          "  ".join(f"{c}={counts[c]}" for c in TARGET_CLASSES if counts[c]))
    del model
    torch.cuda.empty_cache()

with open(OUT_DIR / "results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Side-by-side grid per frame (2 columns) for visual comparison
for frame_name in FRAMES:
    tiles = []
    for model_name in MODELS:
        tile = cv2.resize(annotated[(model_name, frame_name)], (960, 540))
        cv2.rectangle(tile, (0, 0), (260, 40), (0, 0, 0), -1)
        cv2.putText(tile, model_name[:-3], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(OUT_DIR / f"comparison_{Path(frame_name).stem}.jpg"), grid)

print(f"\nDone. Results in {OUT_DIR}")
