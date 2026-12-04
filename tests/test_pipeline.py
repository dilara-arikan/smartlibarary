"""Automated end-to-end verification tests for Smart Library Vision.

Run:
  D:\\venvs\\smart-library\\Scripts\\python tests\\test_pipeline.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import (  # noqa: E402
    CameraStream,
    DeskMapper,
    Detection,
    JsonPublisher,
    TemporalSmoother,
    build_payload,
    draw_detections,
)


def test_detection_and_normalization():
    p = Detection("person", "person", 0.85, [100, 200, 300, 500], 1920, 1080)
    assert p.anchor == [200.0, 500.0], f"Person anchor should be bottom-center, got {p.anchor}"
    d = p.to_dict()
    assert d["bbox"] == [100, 200, 300, 500]
    assert 0.0 <= d["anchor_norm"][0] <= 1.0 and 0.0 <= d["anchor_norm"][1] <= 1.0

    item = Detection("item", "jacket", 0.42, [400, 300, 600, 500], 1920, 1080)
    assert item.anchor == [500.0, 400.0], f"Item anchor should be center, got {item.anchor}"
    print("[PASS] test_detection_and_normalization")


def test_temporal_smoother():
    sm = TemporalSmoother(min_hits=2, max_misses=2)
    det_a = Detection("item", "laptop", 0.80, [100, 100, 200, 180], 1920, 1080)
    glitch = Detection("item", "phone", 0.40, [800, 800, 840, 840], 1920, 1080)

    # Frame 1: nothing confirmed yet (min_hits=2)
    out1 = sm.update([det_a, glitch])
    assert len(out1) == 0

    # Frame 2: det_a confirmed, 1-frame glitch dropped!
    out2 = sm.update([det_a])
    assert len(out2) == 1 and out2[0].label == "laptop" and out2[0].track_id == 1

    # Frame 3 & 4: occluded for 2 frames -> still held alive (max_misses=2)
    out3 = sm.update([])
    out4 = sm.update([])
    assert len(out3) == 1 and len(out4) == 1 and out4[0].track_id == 1

    # Frame 5: missed 3rd consecutive frame -> cleanly expired
    out5 = sm.update([])
    assert len(out5) == 0
    print("[PASS] test_temporal_smoother")


def test_desk_mapper_point_in_polygon():
    desks = [
        {
            "desk_id": 1,
            "table_polygon": [[100, 100], [300, 100], [300, 200], [100, 200]],
            "seating_polygon": [[100, 200], [300, 200], [300, 350], [100, 350]],
        },
        {
            "desk_id": 2,
            "table_polygon": [[400, 100], [600, 100], [600, 200], [400, 200]],
            "seating_polygon": [[400, 200], [600, 200], [600, 350], [400, 350]],
        },
        {
            "desk_id": 3,
            "table_polygon": [[700, 100], [900, 100], [900, 200], [700, 200]],
            "seating_polygon": [[700, 200], [900, 200], [900, 350], [700, 350]],
        },
    ]
    mapper = DeskMapper(desks)
    dets = [
        Detection("person", "person", 0.9, [150, 150, 250, 300], 1920, 1080),  # anchor=(200,300) -> Desk 1 seat
        Detection("item", "laptop", 0.8, [160, 120, 240, 180], 1920, 1080),    # anchor=(200,150) -> Desk 1 table
        Detection("item", "jacket", 0.5, [450, 220, 550, 320], 1920, 1080),    # anchor=(500,270) -> Desk 2 seat!
    ]
    mapped = mapper.map_detections(dets)
    assert mapped[0] == {"desk_id": 1, "person_detected": True, "detected_items": ["laptop"]}
    assert mapped[1] == {"desk_id": 2, "person_detected": False, "detected_items": ["jacket"]}
    assert mapped[2] == {"desk_id": 3, "person_detected": False, "detected_items": []}
    # Verify visualizer also draws desk polygons without errors
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    vis = draw_detections(canvas, dets, 120.0, 5.0, mapper.desks, mapped, is_recording=True)
    assert vis.shape == canvas.shape
    print("[PASS] test_desk_mapper_point_in_polygon")


def test_async_publisher_and_webhook():
    received = []

    class Sink(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Sink)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        with tempfile.TemporaryDirectory() as td:
            jsonl = Path(td) / "out.jsonl"
            payload = build_payload(0, 1.0, 1920, 1080, [], 100.0)
            with JsonPublisher(jsonl_path=jsonl, webhook_url=f"http://127.0.0.1:{port}/hook") as pub:
                pub.publish(payload)
            lines = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
            assert len(lines) == 1 and lines[0]["frame_index"] == 0
            assert len(received) == 1 and received[0]["frame_index"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] test_async_publisher_and_webhook")


def test_live_camera_and_clean_mp4_recording():
    """Verify live webcam opens, streams frames with zero lag, and records a valid MP4."""
    probe = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not probe.isOpened():
        probe.release()
        probe = cv2.VideoCapture(0)
    has_cam = probe.isOpened()
    probe.release()

    if not has_cam:
        print("[SKIP] test_live_camera_and_clean_mp4_recording (no webcam attached)")
        return

    with tempfile.TemporaryDirectory() as td:
        mp4 = Path(td) / "live_test.mp4"
        with CameraStream(0, width=1280, height=720) as cam:
            assert cam.width > 0 and cam.height > 0
            writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (cam.width, cam.height))
            written = 0
            try:
                for _ in range(5):
                    ok, frame, _ = cam.read()
                    assert ok and frame is not None
                    writer.write(frame)
                    written += 1
                    time.sleep(0.08)
            finally:
                writer.release()

        # Verify the recorded MP4 opens cleanly and contains all frames
        check = cv2.VideoCapture(str(mp4))
        assert check.isOpened(), "Recorded MP4 could not be opened!"
        count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        check.release()
        assert count == written, f"Expected {written} frames in MP4, got {count}"
    print("[PASS] test_live_camera_and_clean_mp4_recording")


def test_rest_api_dynamic_desks():
    """Verify serve.py /health, /desks (dynamic update), /detect, /latest, /reset."""
    py = sys.executable
    proc = subprocess.Popen(
        [py, str(ROOT / "serve.py"), "--port", "8019", "--no-slice"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = "http://127.0.0.1:8019"
    try:
        ready = False
        for _ in range(45):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                    h = json.loads(r.read().decode())
                    assert h["status"] == "ok" and h["desks_loaded"] >= 0
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        assert ready, "serve.py did not start in time"

        # Dynamically push 1 desk polygon (matching woman + laptop in frame_0700)
        desks_body = json.dumps({
            "desks": [{
                "desk_id": 1,
                "table_polygon": [[550, 170], [720, 170], [720, 270], [550, 270]],
                "seating_polygon": [[560, 260], [770, 260], [770, 360], [560, 360]],
            }]
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/desks", data=desks_body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            resp = json.loads(r.read().decode())
            assert resp["desks_loaded"] == 1

        # Send frame_0700.jpg -> should include dynamic desks output!
        img_bytes = (ROOT / "data" / "frames" / "frame_0700.jpg").read_bytes()
        req = urllib.request.Request(f"{base}/detect", data=img_bytes,
                                     headers={"Content-Type": "image/jpeg"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            det = json.loads(r.read().decode())
            assert det["summary"]["person_count"] >= 2
            assert "desks" in det and len(det["desks"]) == 1
            assert det["desks"][0]["person_detected"] is True

        # Verify /latest returns the same payload
        with urllib.request.urlopen(f"{base}/latest", timeout=5) as r:
            latest = json.loads(r.read().decode())
            assert latest["frame_index"] == det["frame_index"]

        # Verify /reset
        req = urllib.request.Request(f"{base}/reset", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read().decode())["status"] == "reset"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    print("[PASS] test_rest_api_dynamic_desks")


if __name__ == "__main__":
    test_detection_and_normalization()
    test_temporal_smoother()
    test_desk_mapper_point_in_polygon()
    test_async_publisher_and_webhook()
    test_live_camera_and_clean_mp4_recording()
    test_rest_api_dynamic_desks()
    print("\nALL TESTS PASSED.")
