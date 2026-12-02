"""Compare open-vocabulary detectors (YOLOE / YOLO-World) against a COCO baseline.

Open-vocabulary models detect any object you describe with a text prompt,
WITHOUT training -> needed for jacket, coat, pen, notebook, thermos, ...

Usage:  python tools/benchmark_open_vocab.py
Output: runs/open_vocab/<model>/*.jpg, runs/open_vocab/comparison_<frame>.jpg
"""
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.settings import FRAMES_DIR, MODELS_DIR, RUNS_DIR, class_ids  # noqa: E402

PROMPTS = [
    "person", "backpack", "handbag", "laptop", "keyboard", "computer mouse",
    "cell phone", "tablet", "book", "notebook", "pen", "pencil case",
    "water bottle", "thermos", "cup", "jacket", "coat", "scarf",
    "headphones", "charger", "umbrella", "wallet",
]
MODELS = [
    ("yolo11l.pt", "coco"),           # baseline (fixed 80 COCO classes)
    ("yoloe-11l-seg.pt", "yoloe"),
    ("yoloe-26l-seg.pt", "yoloe"),
    ("yolov8x-worldv2.pt", "world"),
]
FRAMES = ["frame_0000.jpg", "frame_0127.jpg", "frame_0250.jpg", "frame_0380.jpg",
          "frame_0500.jpg", "frame_0620.jpg", "frame_0700.jpg", "frame_0760.jpg"]
IMGSZ = 1280
CONF = 0.15
OUT_DIR = RUNS_DIR / "open_vocab"

device = 0 if torch.cuda.is_available() else "cpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)
images = {n: cv2.imread(str(FRAMES_DIR / n)) for n in FRAMES}
annotated = {}


def load(model_name, kind):
    path = MODELS_DIR / model_name
    src = str(path) if path.exists() else model_name
    model = YOLOE(src) if kind == "yoloe" else YOLO(src)
    if not path.exists() and Path(model_name).exists():
        Path(model_name).replace(path)
    if kind == "yoloe":
        model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))
    elif kind == "world":
        model.set_classes(PROMPTS)
    return model


for model_name, kind in MODELS:
    model = load(model_name, kind)
    classes = class_ids(model.names) if kind == "coco" else None
    model.predict(images[FRAMES[0]], imgsz=IMGSZ, device=device, verbose=False)  # warm-up

    counts, times = Counter(), []
    stem = Path(model_name).stem
    (OUT_DIR / stem).mkdir(exist_ok=True)
    for frame_name, img in images.items():
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=CONF, classes=classes,
                          device=device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        counts.update(model.names[int(c)] for c in r.boxes.cls)
        plot = r.plot(line_width=2, font_size=14, masks=False)
        annotated[(stem, frame_name)] = plot
        cv2.imwrite(str(OUT_DIR / stem / frame_name), plot)

    print(f"{stem:20s} {1000 * np.mean(times):7.1f} ms/frame  " +
          "  ".join(f"{k}={v}" for k, v in counts.most_common()))
    del model
    torch.cuda.empty_cache()

for frame_name in FRAMES:
    tiles = []
    for model_name, _ in MODELS:
        stem = Path(model_name).stem
        tile = cv2.resize(annotated[(stem, frame_name)], (960, 540))
        cv2.rectangle(tile, (0, 0), (330, 40), (0, 0, 0), -1)
        cv2.putText(tile, stem, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(OUT_DIR / f"comparison_{Path(frame_name).stem}.jpg"), grid)

print(f"\nDone. Results in {OUT_DIR}")
