"""Threaded live camera / RTSP stream reader with auto-reconnect and zero buffer lag.

OpenCV's synchronous cap.read() buffers old frames whenever AI inference takes a few
hundred milliseconds, causing live camera feeds to lag behind reality. CameraStream
reads continuously on a background thread and always serves the freshest frame.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class CameraStream:
    """Thread-safe wrapper around cv2.VideoCapture for webcams and RTSP streams."""

    def __init__(
        self,
        source: int | str,
        width: int | None = None,
        height: int | None = None,
        reconnect_delay: float = 2.0,
    ):
        self.source = source
        self.req_width = width
        self.req_height = height
        self.reconnect_delay = reconnect_delay

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_time: float = 0.0
        self._frame_seq: int = 0
        self._stopped = threading.Event()
        self._connected = threading.Event()

        self.width = 0
        self.height = 0
        self.fps = 20.0
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

    def _open_capture(self) -> cv2.VideoCapture | None:
        # On Windows webcams, CAP_DSHOW avoids slow MSMF startup/hangs when available.
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.req_width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        if self.req_height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            return None

        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = w
        self.height = h
        self.fps = float(fps) if fps and 5.0 <= fps <= 60.0 else 20.0
        with self._lock:
            self._frame = frame
            self._frame_time = time.monotonic()
            self._frame_seq += 1
        self._connected.set()
        return cap

    def start(self, open_timeout: float = 10.0) -> "CameraStream":
        """Open the camera and start the background reader thread."""
        self._cap = self._open_capture()
        if self._cap is None:
            raise RuntimeError(f"Could not open live camera source: {self.source}")

        self._stopped.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="CameraStream", daemon=True)
        self._thread.start()
        self._connected.wait(timeout=open_timeout)
        return self

    def _reader_loop(self) -> None:
        fail_count = 0
        while not self._stopped.is_set():
            if self._cap is None:
                time.sleep(self.reconnect_delay)
                if self._stopped.is_set():
                    break
                print(f"[camera] Reconnecting to {self.source}...")
                self._cap = self._open_capture()
                if self._cap is not None:
                    print(f"[camera] Reconnected ({self.width}x{self.height} @ {self.fps:.1f} FPS).")
                    fail_count = 0
                continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count >= 15:
                    print(f"[camera] Stream lost ({self.source}); attempting reconnect...")
                    self._connected.clear()
                    self._cap.release()
                    self._cap = None
                    fail_count = 0
                else:
                    time.sleep(0.02)
                continue

            fail_count = 0
            with self._lock:
                self._frame = frame
                self._frame_time = time.monotonic()
                self._frame_seq += 1

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        """Return (ok, latest_frame_copy, sequence_number)."""
        with self._lock:
            if self._frame is None:
                return False, None, 0
            return True, self._frame.copy(), self._frame_seq

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()
