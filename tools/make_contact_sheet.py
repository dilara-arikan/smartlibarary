"""Build contact sheets (grids of thumbnails) for a quick overview of the video."""
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "frames"
OUTPUT_DIR = ROOT / "data" / "contact_sheets"

COLUMNS, ROWS = 5, 4
THUMB_W, THUMB_H = 320, 180
PER_PAGE = COLUMNS * ROWS

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("*.jpg"))
selected = files[::10]  # every 10th frame (~10 seconds apart)
pages = math.ceil(len(selected) / PER_PAGE)

for page in range(pages):
    sheet = np.full((THUMB_H * ROWS, THUMB_W * COLUMNS, 3), 255, dtype=np.uint8)
    for i, path in enumerate(selected[page * PER_PAGE:(page + 1) * PER_PAGE]):
        img = cv2.resize(cv2.imread(str(path)), (THUMB_W, THUMB_H))
        x = (i % COLUMNS) * THUMB_W
        y = (i // COLUMNS) * THUMB_H
        sheet[y:y + THUMB_H, x:x + THUMB_W] = img
        cv2.putText(sheet, path.stem, (x + 5, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(OUTPUT_DIR / f"contact_sheet_{page + 1}.jpg"), sheet)

print("Contact sheets created:", pages)
