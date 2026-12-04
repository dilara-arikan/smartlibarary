"""Lightweight HTTP Vision API Server for Backend/Frontend integration.

Zero extra dependencies (uses Python's built-in ThreadingHTTPServer).

Endpoints:
  GET  /health  -> {"status": "ok", "model": "...", "device": "...", "desks_loaded": N}
  GET  /latest  -> Latest detection payload (if any frames have been processed)
  POST /detect  -> Send raw JPEG/PNG bytes in request body; returns JSON detections.
                   Optional query param: ?smooth=1 to enable temporal smoothing across calls.
  POST /desks   -> Dynamically update desk polygons at runtime (JSON body: {"desks": [...]})
                   so Backend/Frontend can push librarian-drawn polygons without restarting!
  POST /reset   -> Reset temporal smoother track IDs (e.g. when switching cameras).

Usage:
  python serve.py --host 0.0.0.0 --port 8001

Test with curl:
  curl -X POST --data-binary @data/frames/frame_0700.jpg http://localhost:8001/detect
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from vision import DeskMapper, LibraryDetector, TemporalSmoother, build_payload
from vision.settings import DEFAULT_MODEL, DESKS_CONFIG


def make_handler(detector: LibraryDetector, smoother: TemporalSmoother, mapper: DeskMapper | None):
    infer_lock = threading.Lock()
    state: dict = {
        "frame_index": 0,
        "t0": time.monotonic(),
        "mapper": mapper,
        "latest": None,
    }

    class VisionHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                cur_mapper = state["mapper"]
                self._send_json(200, {
                    "status": "ok",
                    "model": detector.model_name,
                    "device": detector.device_label,
                    "sliced": detector.use_slicing,
                    "desks_loaded": len(cur_mapper.desks) if cur_mapper else 0,
                })
            elif path == "/latest":
                if state["latest"] is None:
                    self._send_json(200, {"status": "empty", "payload": None})
                else:
                    self._send_json(200, state["latest"])
            else:
                self._send_json(404, {"error": "Use GET /health, GET /latest, POST /detect, POST /desks, POST /reset"})

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""

            if parsed.path == "/reset":
                with infer_lock:
                    smoother.reset()
                    state["frame_index"] = 0
                self._send_json(200, {"status": "reset"})
                return

            if parsed.path == "/desks":
                try:
                    data = json.loads(raw.decode("utf-8"))
                    desks = data.get("desks", [])
                    new_mapper = DeskMapper(desks) if desks else None
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid desks JSON: {exc}"})
                    return
                with infer_lock:
                    state["mapper"] = new_mapper
                self._send_json(200, {
                    "status": "ok",
                    "desks_loaded": len(new_mapper.desks) if new_mapper else 0,
                })
                return

            if parsed.path != "/detect":
                self._send_json(404, {"error": "Use POST /detect, POST /desks, or POST /reset"})
                return

            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
            if frame is None:
                self._send_json(400, {"error": "Invalid image bytes. Send raw JPEG/PNG body."})
                return

            qs = parse_qs(parsed.query)
            use_smooth = qs.get("smooth", ["0"])[0] == "1"

            h, w = frame.shape[:2]
            with infer_lock:
                t0 = time.perf_counter()
                dets = detector.detect(frame)
                if use_smooth:
                    dets = smoother.update(dets)
                ms = 1000.0 * (time.perf_counter() - t0)

                cur_mapper = state["mapper"]
                desks = cur_mapper.map_detections(dets) if cur_mapper else None
                payload = build_payload(
                    frame_index=state["frame_index"],
                    video_time_sec=time.monotonic() - state["t0"],
                    frame_width=w,
                    frame_height=h,
                    detections=dets,
                    inference_ms=ms,
                    desks=desks,
                )
                state["frame_index"] += 1
                state["latest"] = payload

            self._send_json(200, payload)

        def log_message(self, fmt, *args):
            print(f"[api] {self.address_string()} - {fmt % args}")

    return VisionHandler


def main() -> None:
    p = argparse.ArgumentParser(description="Smart Library Vision HTTP API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--no-slice", action="store_true")
    p.add_argument("--desks", default=str(DESKS_CONFIG))
    args = p.parse_args()

    detector = LibraryDetector(model_name=args.model, use_slicing=not args.no_slice)
    detector.warmup()
    smoother = TemporalSmoother()
    mapper = DeskMapper.from_file(args.desks)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(detector, smoother, mapper))
    print(f"Smart Library Vision API running on http://{args.host}:{args.port} "
          f"(model={args.model}, device={detector.device_label})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
