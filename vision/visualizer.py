"""Clean visualization overlay for detections, track IDs, anchor points, desk states, and HUD."""
from __future__ import annotations

import cv2
import numpy as np

from vision.detector import Detection

PERSON_COLOR = (255, 130, 30)     # blue-orange (BGR)
ITEM_COLOR = (60, 220, 100)       # green (BGR)
CLOTHING_COLOR = (220, 110, 230)  # purple-pink for jacket/scarf

DESK_STATE_COLORS = {
    "occupied": (60, 200, 60),    # green
    "reserved": (0, 185, 255),    # amber/orange
    "empty": (160, 160, 160),     # neutral grey
}


def _color_for(det: Detection) -> tuple[int, int, int]:
    if det.category == "person":
        return PERSON_COLOR
    if det.label in ("jacket", "scarf"):
        return CLOTHING_COLOR
    return ITEM_COLOR


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    inference_ms: float | None = None,
    video_time_sec: float | None = None,
    desks_config: list[dict] | None = None,
    desk_states: list[dict] | None = None,
    is_recording: bool = False,
) -> np.ndarray:
    """Return a copy of frame annotated with boxes, labels, anchor points, optional desks, and HUD."""
    out = frame.copy()

    # Optional desk polygons + occupancy state overlay (when desks_config is loaded)
    if desks_config and desk_states:
        state_by_id = {d["desk_id"]: d for d in desk_states}
        overlay = out.copy()
        for desk in desks_config:
            did = desk["desk_id"]
            st = state_by_id.get(did, {})
            if st.get("person_detected"):
                status = "occupied"
            elif st.get("detected_items"):
                status = "reserved"
            else:
                status = "empty"
            col = DESK_STATE_COLORS[status]
            table_poly = desk["table"]
            seat_poly = desk["seat"]
            cv2.fillPoly(overlay, [table_poly], col)
            cv2.polylines(out, [table_poly], True, col, 2)
            cv2.polylines(out, [seat_poly], True, (255, 120, 0), 1)
        out = cv2.addWeighted(overlay, 0.20, out, 0.80, 0)
        for desk in desks_config:
            did = desk["desk_id"]
            st = state_by_id.get(did, {})
            status = "OCC" if st.get("person_detected") else ("RES" if st.get("detected_items") else "EMPTY")
            cx, cy = desk["table"].mean(axis=0).astype(int)
            name = str(did) if isinstance(did, str) else f"D{did}"
            tag = f"{name}:{status}"
            cv2.putText(out, tag, (int(cx) - 24, int(cy) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(out, tag, (int(cx) - 24, int(cy) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        ax, ay = [int(round(v)) for v in det.anchor]
        color = _color_for(det)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.circle(out, (ax, ay), 4, (0, 255, 255), -1)

        tid = f"#{det.track_id} " if det.track_id is not None else ""
        text = f"{tid}{det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, text, (x1 + 3, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # Top status bar
    persons = sum(1 for d in detections if d.category == "person")
    items = sum(1 for d in detections if d.category == "item")
    hud_parts = [f"People: {persons}", f"Items: {items}"]
    if video_time_sec is not None:
        mins, secs = divmod(int(video_time_sec), 60)
        hud_parts.insert(0, f"Time: {mins:02d}:{secs:02d}")
    if inference_ms is not None:
        hud_parts.append(f"{inference_ms:.0f} ms")
    hud = "  |  ".join(hud_parts)

    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.rectangle(out, (12, 12), (28 + hw, 26 + hh), (20, 20, 20), -1)
    cv2.putText(out, hud, (20, 20 + hh),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

    # Recording badge (top-right)
    if is_recording:
        w = out.shape[1]
        cv2.rectangle(out, (w - 130, 12), (w - 14, 48), (20, 20, 20), -1)
        cv2.circle(out, (w - 108, 30), 7, (0, 0, 255), -1)
        cv2.putText(out, "REC", (w - 92, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    return out
