"""Extract one frame per second from the library video into data/frames/."""
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "library_video.mp4"
OUTPUT_DIR = ROOT / "data" / "frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO_PATH))
frame_interval = int(round(cap.get(cv2.CAP_PROP_FPS)))  # 1 frame per second

frame_number = 0
saved_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_number % frame_interval == 0:
        cv2.imwrite(str(OUTPUT_DIR / f"frame_{saved_count:04d}.jpg"), frame)
        saved_count += 1
    frame_number += 1

cap.release()
print("Total extracted frames:", saved_count)
