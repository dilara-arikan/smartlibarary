"""Vision-to-Backend JSON publisher (Task 9).

Formats each 1-FPS frame's detections into a clean, resolution-independent JSON
payload and publishes it to:
  * a JSONL file (1 JSON object per line)
  * stdout (optional)
  * a Backend HTTP POST webhook (non-blocking background thread so slow/offline
    backends never freeze live camera capture or video recording)
"""
from __future__ import annotations

import json
import queue
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from vision.detector import Detection


def build_payload(
    frame_index: int,
    video_time_sec: float,
    frame_width: int,
    frame_height: int,
    detections: list[Detection],
    inference_ms: float,
    desks: list[dict] | None = None,
) -> dict:
    """Build the standardized JSON message sent to the backend every second."""
    persons = [d for d in detections if d.category == "person"]
    items = [d for d in detections if d.category == "item"]

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frame_index": frame_index,
        "video_time_sec": round(video_time_sec, 2),
        "image_size": {"width": frame_width, "height": frame_height},
        "inference_ms": round(inference_ms, 1),
        "summary": {
            "person_count": len(persons),
            "item_count": len(items),
            "item_labels": sorted({d.label for d in items}),
        },
        "detections": [d.to_dict() for d in detections],
    }
    if desks is not None:
        payload["desks"] = desks
    return payload


class JsonPublisher:
    """Writes payloads to JSONL, optional stdout, and optional async HTTP POST webhook."""

    def __init__(
        self,
        jsonl_path: Path | str | None = None,
        webhook_url: str | None = None,
        to_stdout: bool = False,
        webhook_timeout: float = 1.5,
    ):
        self.webhook_url = webhook_url
        self.to_stdout = to_stdout
        self.webhook_timeout = webhook_timeout
        self._webhook_errors = 0
        self._file = None
        self._lock = threading.Lock()

        if jsonl_path is not None:
            p = Path(jsonl_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(p, "w", encoding="utf-8")

        self._queue: queue.Queue[str | None] | None = None
        self._worker: threading.Thread | None = None
        if webhook_url:
            self._queue = queue.Queue(maxsize=4)
            self._worker = threading.Thread(
                target=self._webhook_loop, name="WebhookPublisher", daemon=True
            )
            self._worker.start()

    def _webhook_loop(self) -> None:
        assert self._queue is not None and self.webhook_url is not None
        while True:
            line = self._queue.get()
            if line is None:
                break
            req = urllib.request.Request(
                self.webhook_url,
                data=line.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.webhook_timeout):
                    pass
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._webhook_errors += 1
                if self._webhook_errors <= 3:
                    print(f"[publisher] Webhook POST failed ({self.webhook_url}): {exc}")

    def publish(self, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False)

        with self._lock:
            if self._file is not None:
                self._file.write(line + "\n")
                self._file.flush()

            if self.to_stdout:
                print(line, flush=True)

        if self._queue is not None:
            # Drop the oldest unsent payload if queue is full so live feeds never block
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(line)
            except queue.Full:
                pass

    def close(self) -> None:
        if self._queue is not None and self._worker is not None:
            try:
                self._queue.put(None, timeout=0.5)
            except queue.Full:
                pass
            self._worker.join(timeout=2.0)
            self._worker = None
            self._queue = None

        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def __enter__(self) -> "JsonPublisher":
        return self

    def __exit__(self, *args) -> None:
        self.close()
