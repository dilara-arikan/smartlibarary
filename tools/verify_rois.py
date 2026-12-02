"""Draw the saved desk polygons on a frame to visually verify them.

Usage:  python tools/verify_rois.py [frame_name.jpg]
Saves the result to runs/roi_check.jpg and also shows it in a window.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config" / "desks_config.json"
FRAMES_DIR = ROOT / "data" / "frames"
OUTPUT_FILE = ROOT / "runs" / "roi_check.jpg"

config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
frame_name = sys.argv[1] if len(sys.argv) > 1 else config.get("image", "frame_0000.jpg")
image = cv2.imread(str(FRAMES_DIR / frame_name))
if image is None:
    raise SystemExit(f"Could not load frame: {frame_name}")

overlay = image.copy()
for desk in config["desks"]:
    table = np.array(desk["table_polygon"], dtype=np.int32)
    seat = np.array(desk["seating_polygon"], dtype=np.int32)
    cv2.fillPoly(overlay, [table], (0, 200, 0))
    cv2.fillPoly(overlay, [seat], (200, 0, 0))
    cv2.polylines(image, [table], True, (0, 255, 0), 2)
    cv2.polylines(image, [seat], True, (255, 0, 0), 2)

image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
for desk in config["desks"]:
    cx, cy = np.array(desk["table_polygon"]).mean(axis=0).astype(int)
    cv2.putText(image, str(desk["desk_id"]), (cx - 10, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(image, str(desk["desk_id"]), (cx - 10, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

OUTPUT_FILE.parent.mkdir(exist_ok=True)
cv2.imwrite(str(OUTPUT_FILE), image)
print(f"{len(config['desks'])} desks drawn -> {OUTPUT_FILE}")

cv2.namedWindow("ROI Verification", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ROI Verification", 1280, 720)
cv2.imshow("ROI Verification", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
