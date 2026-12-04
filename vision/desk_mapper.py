"""Optional point-in-polygon desk mapper (Task 6).

By default the vision service outputs frame-level object detections so the
frontend/backend can manage desk polygons dynamically. If a non-empty
desks_config.json is provided, this module also computes per-desk summaries.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vision.detector import Detection


class DeskMapper:
    """Assigns detections to configured desk polygons using cv2.pointPolygonTest."""

    def __init__(self, desks: list[dict]):
        self.desks = []
        for idx, d in enumerate(desks, start=1):
            fallback = d.get("polygon")
            table = d.get("table_polygon") or fallback
            seat = d.get("seating_polygon") or fallback or table
            if not table or not seat:
                continue
            self.desks.append({
                "desk_id": d.get("desk_id", d.get("id", idx)),
                "table": np.array(table, dtype=np.int32),
                "seat": np.array(seat, dtype=np.int32),
            })

    @classmethod
    def from_file(cls, path: Path | str | None) -> "DeskMapper | None":
        if path is None:
            return None
        p = Path(path)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        desks = data.get("desks", [])
        return cls(desks) if desks else None

    def map_detections(self, detections: list[Detection]) -> list[dict]:
        """Return per-desk state list: [{desk_id, person_detected, detected_items}]."""
        results = []
        for desk in self.desks:
            person_detected = False
            items: list[str] = []
            for det in detections:
                pt = tuple(float(v) for v in det.anchor)
                if det.category == "person":
                    if cv2.pointPolygonTest(desk["seat"], pt, False) >= 0:
                        person_detected = True
                else:
                    # Items can be on the table OR draped on the chair (e.g. jacket/backpack)
                    on_table = cv2.pointPolygonTest(desk["table"], pt, False) >= 0
                    on_seat = cv2.pointPolygonTest(desk["seat"], pt, False) >= 0
                    if on_table or on_seat:
                        items.append(det.label)
            results.append({
                "desk_id": desk["desk_id"],
                "person_detected": person_detected,
                "detected_items": sorted(set(items)),
            })
        return results
