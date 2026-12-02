"""Print basic video properties and play the video (ESC to quit)."""
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "library_video.mp4"

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise SystemExit(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video Analysis")
print("----------------------")
print("FPS:", round(fps, 2))
print("Frame Count:", frame_count)
print("Resolution:", width, "x", height)
print("Duration:", round(frame_count / fps, 2), "seconds")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Library Video", frame)
    if cv2.waitKey(25) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
