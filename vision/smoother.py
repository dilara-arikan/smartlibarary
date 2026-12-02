"""Multi-frame temporal smoothing and IoU tracking (Task 8).

Eliminates 1-frame false positives and flickering detections under varying lighting
or brief occlusions while assigning stable track_ids across frames.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from vision.detector import Detection


def _iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


@dataclass
class _Track:
    track_id: int
    category: str
    bbox: list[float]
    confidence: float
    frame_width: int
    frame_height: int
    label_history: deque[str] = field(default_factory=lambda: deque(maxlen=7))
    hits: int = 1
    frames_seen: int = 1
    misses: int = 0

    @property
    def label(self) -> str:
        """Most frequent label in recent observations."""
        return Counter(self.label_history).most_common(1)[0][0]

    def to_detection(self) -> Detection:
        return Detection(
            category=self.category,
            label=self.label,
            confidence=self.confidence,
            bbox=list(self.bbox),
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            track_id=self.track_id,
            frames_seen=self.frames_seen,
        )


class TemporalSmoother:
    """Tracks detections across consecutive frames and stabilizes boxes & labels.

    Parameters
    ----------
    min_hits:
        Number of frames an object must appear in before being emitted
        (2 = removes 1-frame glitches; set to 1 for single-image inference).
    max_misses:
        Number of consecutive missed frames a confirmed track is kept alive
        before expiring (prevents brief flickering).
    match_iou:
        Minimum IoU to associate a new detection with an existing track.
    bbox_alpha:
        EMA smoothing factor for bounding boxes (1.0 = no smoothing, 0.6 = smooth yet responsive).
    """

    def __init__(
        self,
        min_hits: int = 2,
        max_misses: int = 3,
        match_iou: float = 0.35,
        bbox_alpha: float = 0.60,
    ):
        self.min_hits = max(1, min_hits)
        self.max_misses = max(0, max_misses)
        self.match_iou = match_iou
        self.bbox_alpha = bbox_alpha
        self._tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Update tracker state with current frame detections and return stabilized detections."""
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy best-IoU association within the same category (small preference for same label)
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            for di, det in enumerate(detections):
                if tr.category != det.category:
                    continue
                ov = _iou(tr.bbox, det.bbox)
                if ov >= self.match_iou:
                    bonus = 0.05 if tr.label == det.label else 0.0
                    pairs.append((ov + bonus, ti, di))
        pairs.sort(reverse=True)

        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            tr = self._tracks[ti]
            det = detections[di]

            a = self.bbox_alpha
            tr.bbox = [a * n + (1.0 - a) * o for n, o in zip(det.bbox, tr.bbox)]
            tr.confidence = a * det.confidence + (1.0 - a) * tr.confidence
            tr.label_history.append(det.label)
            tr.hits += 1
            tr.frames_seen += 1
            tr.misses = 0

        # Age unmatched tracks
        surviving: list[_Track] = []
        for ti, tr in enumerate(self._tracks):
            if ti not in matched_tracks:
                tr.misses += 1
                tr.confidence *= 0.92  # gentle confidence decay during occlusion
            # Unconfirmed tracks expire immediately if missed; confirmed tracks survive up to max_misses
            limit = self.max_misses if tr.hits >= self.min_hits else 0
            if tr.misses <= limit:
                surviving.append(tr)
        self._tracks = surviving

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tr = _Track(
                track_id=self._next_id,
                category=det.category,
                bbox=list(det.bbox),
                confidence=det.confidence,
                frame_width=det.frame_width,
                frame_height=det.frame_height,
            )
            tr.label_history.append(det.label)
            self._next_id += 1
            self._tracks.append(tr)

        # Emit confirmed tracks (sorted: people first, then items by track_id)
        confirmed = [
            tr.to_detection()
            for tr in self._tracks
            if tr.hits >= self.min_hits
        ]
        confirmed.sort(key=lambda d: (0 if d.category == "person" else 1, d.track_id or 0))
        return confirmed
