"""Open-vocabulary library detector with 2x2 sliced inference (SAHI-style)
and background distractor suppression.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLOE

from vision.settings import (
    CROSS_ITEM_NMS_IOU,
    DEFAULT_MIN_CONF,
    DEFAULT_MODEL,
    FULL_IMGSZ,
    LABEL_MIN_CONF,
    MAX_ITEM_AREA_RATIO,
    MODELS_DIR,
    PROMPT_TO_LABEL,
    RAW_CONF,
    SAME_LABEL_IOS_SUPPRESS,
    SAME_LABEL_NMS_IOU,
    SUPPRESSOR_DISTRACTORS,
    TILE_COLS,
    TILE_IMGSZ,
    TILE_OVERLAP,
    TILE_ROWS,
)


@dataclass
class Detection:
    """Single detected object in a frame."""
    category: str                     # "person" or "item"
    label: str                        # canonical label (e.g. "laptop", "jacket", "bottle")
    confidence: float
    bbox: list[float]                 # [x1, y1, x2, y2] in pixels
    frame_width: int
    frame_height: int
    track_id: int | None = None
    frames_seen: int = 1
    extra: dict = field(default_factory=dict)

    @property
    def anchor(self) -> list[float]:
        """Representative point for polygon mapping:
        bottom-center for people (seat contact), center for items."""
        x1, y1, x2, y2 = self.bbox
        cx = (x1 + x2) / 2.0
        cy = y2 if self.category == "person" else (y1 + y2) / 2.0
        return [cx, cy]

    def to_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        ax, ay = self.anchor
        w, h = float(self.frame_width), float(self.frame_height)
        data = {
            "category": self.category,
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            "bbox_norm": [
                round(x1 / w, 4), round(y1 / h, 4),
                round(x2 / w, 4), round(y2 / h, 4),
            ],
            "anchor": [int(round(ax)), int(round(ay))],
            "anchor_norm": [round(ax / w, 4), round(ay / h, 4)],
        }
        if self.track_id is not None:
            data["track_id"] = self.track_id
            data["frames_seen"] = self.frames_seen
        return data


def _make_tiles(
    img: np.ndarray,
    rows: int = TILE_ROWS,
    cols: int = TILE_COLS,
    overlap: float = TILE_OVERLAP,
) -> list[tuple[int, int, np.ndarray]]:
    """Split an image into an overlapping grid of crops."""
    h, w = img.shape[:2]
    tw = int(w / (cols - overlap * (cols - 1)))
    th = int(h / (rows - overlap * (rows - 1)))
    sx = int(tw * (1.0 - overlap))
    sy = int(th * (1.0 - overlap))
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x1 = min(c * sx, w - tw)
            y1 = min(r * sy, h - th)
            tiles.append((x1, y1, img[y1:y1 + th, x1:x1 + tw]))
    return tiles


def _suppress_contained(
    boxes: np.ndarray,
    scores: np.ndarray,
    ios_thresh: float = SAME_LABEL_IOS_SUPPRESS,
) -> list[int]:
    """Remove smaller boxes that are mostly contained inside a higher-scoring box
    (eliminates clipped tile-boundary fragments)."""
    order = np.argsort(-scores)
    kept: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]).clip(min=0) * (boxes[:, 3] - boxes[:, 1]).clip(min=0)

    for idx in order:
        b = boxes[idx]
        contained = False
        for k in kept:
            kb = boxes[k]
            ix1 = max(b[0], kb[0])
            iy1 = max(b[1], kb[1])
            ix2 = min(b[2], kb[2])
            iy2 = min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            denom = min(areas[idx], areas[k]) + 1e-6
            if inter / denom >= ios_thresh:
                contained = True
                break
        if not contained:
            kept.append(int(idx))
    return kept


class LibraryDetector:
    """Detects people and library belongings using a pretrained YOLOE model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        use_slicing: bool = True,
        device: str | int | None = None,
        prompt_map: dict[str, str | None] | None = None,
        label_min_conf: dict[str, float] | None = None,
        full_imgsz: int = FULL_IMGSZ,
        tile_imgsz: int = TILE_IMGSZ,
    ):
        self.model_name = model_name
        self.use_slicing = use_slicing
        self.full_imgsz = full_imgsz
        self.tile_imgsz = tile_imgsz
        self.prompt_map = prompt_map if prompt_map is not None else dict(PROMPT_TO_LABEL)
        self.prompts = list(self.prompt_map.keys())
        self.label_min_conf = label_min_conf if label_min_conf is not None else dict(LABEL_MIN_CONF)

        if device is None:
            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.model = self._load_model(model_name)

    def _load_model(self, model_name: str) -> YOLOE:
        """Load YOLOE from models/ so downloaded weights and mobileclip encoders stay organized."""
        prev_cwd = os.getcwd()
        os.chdir(MODELS_DIR)
        try:
            model = YOLOE(model_name)
            model.set_classes(self.prompts, model.get_text_pe(self.prompts))
        finally:
            os.chdir(prev_cwd)
        return model

    def warmup(self, width: int = 1920, height: int = 1080) -> None:
        """Run one dummy forward pass so subsequent timings are stable."""
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        self.detect(blank)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a BGR OpenCV frame and return filtered Detection objects."""
        h, w = frame.shape[:2]
        frame_area = float(w * h)

        boxes_all: list[np.ndarray] = []
        scores_all: list[float] = []
        prompts_all: list[str] = []

        # 1) Full-frame pass: captures people and medium/large items intact
        r_full = self.model.predict(
            frame,
            imgsz=self.full_imgsz,
            conf=RAW_CONF,
            device=self.device,
            verbose=False,
        )[0]
        if len(r_full.boxes):
            for box, conf, cls_id in zip(
                r_full.boxes.xyxy.cpu().numpy(),
                r_full.boxes.conf.cpu().numpy(),
                r_full.boxes.cls.cpu().numpy().astype(int),
            ):
                boxes_all.append(box)
                scores_all.append(float(conf))
                prompts_all.append(self.prompts[cls_id])

        # 2) Sliced 2x2 pass (items + distractors only; skip person to avoid split boxes)
        if self.use_slicing:
            tiles = _make_tiles(frame)
            r_tiles = self.model.predict(
                [t[2] for t in tiles],
                imgsz=self.tile_imgsz,
                conf=RAW_CONF,
                device=self.device,
                verbose=False,
            )
            for (ox, oy, crop), res in zip(tiles, r_tiles):
                if not len(res.boxes):
                    continue
                ch, cw = crop.shape[:2]
                for box, conf, cls_id in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.cls.cpu().numpy().astype(int),
                ):
                    prompt = self.prompts[cls_id]
                    canon = self.prompt_map[prompt]
                    if canon == "person":
                        continue
                    # Drop item boxes cut off by an internal tile seam (they are seen intact
                    # in either the full frame or the overlapping neighbor tile).
                    margin = 6.0
                    touches_internal_seam = (
                        (ox > 0 and box[0] <= margin)
                        or (oy > 0 and box[1] <= margin)
                        or (ox + cw < w and box[2] >= cw - margin)
                        or (oy + ch < h and box[3] >= ch - margin)
                    )
                    if canon is not None and touches_internal_seam:
                        continue
                    shifted = box.copy()
                    shifted[0::2] += ox
                    shifted[1::2] += oy
                    boxes_all.append(shifted)
                    scores_all.append(float(conf))
                    prompts_all.append(prompt)

        if not boxes_all:
            return []

        boxes_arr = np.asarray(boxes_all, dtype=np.float32)
        scores_arr = np.asarray(scores_all, dtype=np.float32)

        # 3) Collect strong suppressor distractor boxes (e.g. trash cans)
        suppressor_boxes = [
            boxes_arr[i]
            for i, p in enumerate(prompts_all)
            if p in SUPPRESSOR_DISTRACTORS and scores_arr[i] >= 0.20
        ]
        suppressor_arr = np.asarray(suppressor_boxes, dtype=np.float32) if suppressor_boxes else None

        # 4) Filter by canonical label, confidence, area sanity, and distractor overlap
        by_label: dict[str, list[int]] = {}
        for i, prompt in enumerate(prompts_all):
            canon = self.prompt_map[prompt]
            if canon is None:
                continue
            min_conf = self.label_min_conf.get(canon, DEFAULT_MIN_CONF)
            if scores_arr[i] < min_conf:
                continue

            b = boxes_arr[i]
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            if canon != "person" and area > frame_area * MAX_ITEM_AREA_RATIO:
                continue

            if canon != "person" and suppressor_arr is not None:
                ix1 = np.maximum(b[0], suppressor_arr[:, 0])
                iy1 = np.maximum(b[1], suppressor_arr[:, 1])
                ix2 = np.minimum(b[2], suppressor_arr[:, 2])
                iy2 = np.minimum(b[3], suppressor_arr[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                if (inter / (area + 1e-6)).max() > 0.50:
                    continue

            by_label.setdefault(canon, []).append(i)

        # 5) Per-label NMS + containment suppression (IOS)
        persons: list[Detection] = []
        items: list[Detection] = []
        for canon, idxs in by_label.items():
            sub_boxes = boxes_arr[idxs]
            sub_scores = scores_arr[idxs]
            kept_nms = nms(
                torch.from_numpy(sub_boxes),
                torch.from_numpy(sub_scores),
                SAME_LABEL_NMS_IOU,
            ).tolist()
            sub_boxes = sub_boxes[kept_nms]
            sub_scores = sub_scores[kept_nms]
            kept_ios = _suppress_contained(sub_boxes, sub_scores, SAME_LABEL_IOS_SUPPRESS)

            target_list = persons if canon == "person" else items
            category = "person" if canon == "person" else "item"
            for k in kept_ios:
                target_list.append(
                    Detection(
                        category=category,
                        label=canon,
                        confidence=float(sub_scores[k]),
                        bbox=sub_boxes[k].tolist(),
                        frame_width=w,
                        frame_height=h,
                    )
                )

        # 6) Cross-label NMS among items so one object isn't reported as both backpack & bag
        if len(items) > 1:
            ib = torch.tensor([d.bbox for d in items], dtype=torch.float32)
            isc = torch.tensor([d.confidence for d in items], dtype=torch.float32)
            kept = nms(ib, isc, CROSS_ITEM_NMS_IOU).tolist()
            items = [items[k] for k in kept]

        # 7) Suppress clothing (jacket/scarf) currently worn by a detected person;
        #    keep clothing left unattended on a chair/desk!
        if persons and items:
            p_boxes = np.asarray([p.bbox for p in persons], dtype=np.float32)
            filtered_items: list[Detection] = []
            for d in items:
                if d.label in ("jacket", "scarf"):
                    b = np.asarray(d.bbox, dtype=np.float32)
                    area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                    ix1 = np.maximum(b[0], p_boxes[:, 0])
                    iy1 = np.maximum(b[1], p_boxes[:, 1])
                    ix2 = np.minimum(b[2], p_boxes[:, 2])
                    iy2 = np.minimum(b[3], p_boxes[:, 3])
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    if (inter / (area + 1e-6)).max() > 0.65:
                        continue
                filtered_items.append(d)
            items = filtered_items

        return persons + items

    @property
    def device_label(self) -> str:
        if self.device != "cpu" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU"
