"""Interactive tool to draw desk polygons and save them to config/desks_config.json.

For every desk you draw TWO polygons:
  * table polygon   (green) - the desk surface in front of the seat -> items are matched here
  * seating polygon (blue)  - the chair / seat area                 -> people are matched here

Usage:  python tools/roi_selector.py [frame_name.jpg]
If the config already contains desks, they are loaded so you can continue where you left off.

Controls (click inside the window first):
  Left click : add point to the current polygon
  T / S      : switch to Table / Seat polygon
  U          : undo last point
  R          : reset current polygon
  N          : save current desk and start the next one
  D          : delete the last saved desk
  Q          : save everything to JSON and quit
  ESC        : quit WITHOUT saving
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "frames"
CONFIG_FILE = ROOT / "config" / "desks_config.json"
WINDOW = "Desk ROI Selector"

# ---------------------------------------------------------------- load
existing = {}
if CONFIG_FILE.exists():
    existing = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))

frame_name = sys.argv[1] if len(sys.argv) > 1 else existing.get("image") or "frame_0000.jpg"
image = cv2.imread(str(FRAMES_DIR / frame_name))
if image is None:
    raise SystemExit(f"Could not load frame: {FRAMES_DIR / frame_name}")

HEIGHT, WIDTH = image.shape[:2]
scale = min(1600 / WIDTH, 900 / HEIGHT, 1.0)  # display only; saved coords are original
display_size = (int(WIDTH * scale), int(HEIGHT * scale))

desks = existing.get("desks", [])
table_points, seat_points = [], []
mode = "table"
if desks:
    print(f"Loaded {len(desks)} existing desks. Continuing from desk {len(desks) + 1}.")


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        point = [int(x / scale), int(y / scale)]
        (table_points if mode == "table" else seat_points).append(point)


def to_display(points):
    return np.array([[int(px * scale), int(py * scale)] for px, py in points], dtype=np.int32)


def draw_open_polygon(img, points, color):
    if not points:
        return
    pts = to_display(points)
    for p in pts:
        cv2.circle(img, tuple(int(v) for v in p), 4, color, -1)
    cv2.polylines(img, [pts], len(pts) >= 3, color, 2)


def label(img, text, org, size=0.6, color=(0, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def save():
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "image": frame_name,
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "total_desks": len(desks),
        "desks": desks,
    }
    CONFIG_FILE.write_text(json.dumps(config, indent=4), encoding="utf-8")
    print(f"Saved {len(desks)} desks -> {CONFIG_FILE}")


cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, *display_size)
cv2.setMouseCallback(WINDOW, on_mouse)
print(__doc__)

while True:
    canvas = cv2.resize(image, display_size)
    overlay = canvas.copy()

    # already saved desks (semi-transparent + number)
    for desk in desks:
        cv2.fillPoly(overlay, [to_display(desk["table_polygon"])], (0, 160, 0))
        cv2.fillPoly(overlay, [to_display(desk["seating_polygon"])], (160, 0, 0))
    canvas = cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0)
    for desk in desks:
        cx, cy = to_display(desk["table_polygon"]).mean(axis=0).astype(int)
        label(canvas, str(desk["desk_id"]), (int(cx) - 8, int(cy) + 8), 0.8)

    # polygons currently being drawn
    draw_open_polygon(canvas, table_points, (0, 255, 0))
    draw_open_polygon(canvas, seat_points, (255, 80, 0))

    label(canvas, f"Desk {len(desks) + 1} | Mode: {mode.upper()} | "
                  f"table pts: {len(table_points)}  seat pts: {len(seat_points)}", (15, 30), 0.7)
    label(canvas, "Click: point  T/S: table/seat  U: undo  R: reset  N: next desk  "
                  "D: delete last desk  Q: save+quit  ESC: quit", (15, display_size[1] - 15), 0.45)
    cv2.imshow(WINDOW, canvas)

    key = cv2.waitKey(20) & 0xFF
    if key == ord("t"):
        mode = "table"
    elif key == ord("s"):
        mode = "seat"
    elif key == ord("u"):
        current = table_points if mode == "table" else seat_points
        if current:
            current.pop()
    elif key == ord("r"):
        (table_points if mode == "table" else seat_points).clear()
    elif key == ord("n"):
        if len(table_points) >= 3 and len(seat_points) >= 3:
            desks.append({
                "desk_id": len(desks) + 1,
                "table_polygon": table_points.copy(),
                "seating_polygon": seat_points.copy(),
            })
            print(f"Desk {len(desks)} saved.")
            table_points.clear()
            seat_points.clear()
            mode = "table"
        else:
            print("Both table and seat polygons need at least 3 points.")
    elif key == ord("d"):
        if desks:
            removed = desks.pop()
            print(f"Desk {removed['desk_id']} deleted.")
    elif key == ord("q"):
        save()
        break
    elif key == 27:  # ESC
        print("Quit without saving.")
        break
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        print("Window closed without saving.")
        break

cv2.destroyAllWindows()
