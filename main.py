"""Smart Library Vision Pipeline — Main Entry Point.

Supports:
  * Pre-recorded video files   (--source library_video.mp4)
  * Live webcam                (--source 0 --show --save-video runs/live.mp4)
  * Live IP / RTSP cameras     (--source rtsp://... --webhook http://...)
  * Single image or folder     (--source data/frames/frame_0700.jpg)

In live camera mode:
  * Camera capture runs on a dedicated thread with auto-reconnect (zero lag).
  * AI detection + smoothing + JSON publishing run asynchronously at --fps (1 FPS).
  * Preview & video recording run smoothly at camera FPS; MP4 writers always close
    cleanly even on Ctrl+C.
  * Hotkeys while --show window is open:
      R : start / stop recording an annotated MP4 clip
      S : save an annotated JPG snapshot
      Q / ESC : quit cleanly
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from vision import (
    CameraStream,
    DeskMapper,
    Detection,
    JsonPublisher,
    LibraryDetector,
    TemporalSmoother,
    build_payload,
    draw_detections,
)
from vision.settings import DEFAULT_MODEL, DESKS_CONFIG, RUNS_DIR, VIDEO_PATH

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smart Library Vision Detection Pipeline")
    p.add_argument("--source", default=str(VIDEO_PATH),
                   help="Video file, image file, image folder, webcam index (0), or RTSP URL")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"YOLOE model weights in models/ (default: {DEFAULT_MODEL})")
    p.add_argument("--fps", type=float, default=1.0,
                   help="AI detection & JSON publish rate in FPS (default: 1.0)")
    p.add_argument("--width", type=int, default=1920,
                   help="Requested camera width for live webcam mode (default: 1920)")
    p.add_argument("--height", type=int, default=1080,
                   help="Requested camera height for live webcam mode (default: 1080)")
    p.add_argument("--no-slice", action="store_true",
                   help="Disable 2x2 sliced inference (faster, slightly weaker on tiny distant items)")
    p.add_argument("--no-smooth", action="store_true",
                   help="Disable multi-frame temporal smoothing")
    p.add_argument("--min-hits", type=int, default=2,
                   help="Frames required to confirm a new detection (default: 2)")
    p.add_argument("--max-misses", type=int, default=3,
                   help="Missed frames a confirmed detection is held before removal (default: 3)")
    p.add_argument("--output", default=str(RUNS_DIR / "detections.jsonl"),
                   help="Output JSONL file path (pass 'none' to disable)")
    p.add_argument("--webhook", default=None,
                   help="Optional Backend HTTP POST URL to receive 1-FPS JSON payloads")
    p.add_argument("--stdout", action="store_true",
                   help="Print JSON payloads to stdout")
    p.add_argument("--desks", default=str(DESKS_CONFIG),
                   help="Optional desks_config.json for built-in point-in-polygon desk mapping")
    p.add_argument("--save-video", default=None,
                   help="Optional path to save annotated MP4 video")
    p.add_argument("--save-raw", default=None,
                   help="Optional path to save clean unannotated raw camera recording (live mode)")
    p.add_argument("--save-image", default=None,
                   help="Optional path to save annotated output when --source is a single image")
    p.add_argument("--show", action="store_true",
                   help="Display live annotated preview window (R: record, S: snapshot, Q/ESC: quit)")
    p.add_argument("--start-sec", type=float, default=0.0,
                   help="Start timestamp in seconds for video files")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N processed AI frames (0 = run until stream ends or quit)")
    return p.parse_args()


def _is_live_source(source: str) -> bool:
    return source.isdigit() or source.startswith(("rtsp://", "http://", "https://"))


def _make_writer(path: str | Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(p), fourcc, max(fps, 1.0), size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {p}")
    return writer


def _run_single_image(
    args: argparse.Namespace,
    detector: LibraryDetector,
    mapper: DeskMapper | None,
) -> None:
    img_path = Path(args.source)
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise SystemExit(f"Could not read image: {img_path}")
    h, w = frame.shape[:2]

    t0 = time.perf_counter()
    dets = detector.detect(frame)
    ms = 1000.0 * (time.perf_counter() - t0)
    desks = mapper.map_detections(dets) if mapper else None
    payload = build_payload(0, 0.0, w, h, dets, ms, desks=desks)

    if args.output.lower() != "none":
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON saved -> {out_p}")
    if args.stdout:
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    save_img = Path(args.save_image) if args.save_image else RUNS_DIR / f"{img_path.stem}_detected.jpg"
    save_img.parent.mkdir(parents=True, exist_ok=True)
    vis = draw_detections(
        frame, dets, inference_ms=ms,
        desks_config=mapper.desks if mapper else None,
        desk_states=desks,
    )
    cv2.imwrite(str(save_img), vis)
    print(f"Detected {payload['summary']['person_count']} people, "
          f"{payload['summary']['item_count']} items ({payload['summary']['item_labels']}) "
          f"in {ms:.1f} ms -> {save_img}")

    if args.show:
        cv2.namedWindow("Smart Library Vision", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Smart Library Vision", 1280, 720)
        cv2.imshow("Smart Library Vision", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def _run_live_camera(
    args: argparse.Namespace,
    detector: LibraryDetector,
    smoother: TemporalSmoother | None,
    mapper: DeskMapper | None,
) -> None:
    """Real-time live camera / RTSP loop with smooth recording & async 1-FPS AI inference."""
    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cam = CameraStream(src, width=args.width, height=args.height).start()
    print(f"Live camera opened: {cam.width}x{cam.height} @ {cam.fps:.1f} FPS "
          f"(AI rate: {args.fps:.1f} FPS)")
    if args.show:
        print("Live Controls: [R] Start/Stop Recording | [S] Save Snapshot | [Q / ESC] Quit")

    jsonl_path = None if args.output.lower() == "none" else args.output
    stop_event = threading.Event()
    state_lock = threading.Lock()
    shared: dict = {
        "detections": [],
        "desks": None,
        "ms": 0.0,
        "times_ms": [],
        "processed": 0,
    }
    t_start = time.monotonic()

    def ai_worker(pub: JsonPublisher) -> None:
        interval = 1.0 / max(args.fps, 0.1)
        next_t = time.monotonic()
        idx = 0
        while not stop_event.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.05, next_t - now))
                continue
            ok, frame, _ = cam.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            raw_dets = detector.detect(frame)
            dets: list[Detection] = smoother.update(raw_dets) if smoother else raw_dets
            ms = 1000.0 * (time.perf_counter() - t0)

            desks = mapper.map_detections(dets) if mapper else None
            t_sec = time.monotonic() - t_start
            payload = build_payload(idx, t_sec, w, h, dets, ms, desks=desks)
            pub.publish(payload)

            with state_lock:
                shared["detections"] = dets
                shared["desks"] = desks
                shared["ms"] = ms
                shared["times_ms"].append(ms)
                shared["processed"] = idx + 1

            if idx == 0 or (idx + 1) % 10 == 0:
                s = payload["summary"]
                print(f"[{t_sec:6.1f}s] ai_frame={idx:4d}  {ms:5.1f} ms  "
                      f"people={s['person_count']}  items={s['item_count']} {s['item_labels']}")

            idx += 1
            next_t = max(time.monotonic(), next_t + interval)
            if args.max_frames and idx >= args.max_frames:
                stop_event.set()
                break

    rec_writer: cv2.VideoWriter | None = None
    rec_path: str | None = None
    raw_writer: cv2.VideoWriter | None = None
    rec_fps = min(max(cam.fps, 10.0), 20.0)
    frame_period = 1.0 / rec_fps

    with JsonPublisher(jsonl_path=jsonl_path, webhook_url=args.webhook, to_stdout=args.stdout) as pub:
        worker = threading.Thread(target=ai_worker, args=(pub,), name="LiveAIWorker", daemon=True)
        worker.start()

        try:
            if args.save_video:
                rec_writer = _make_writer(args.save_video, rec_fps, (cam.width, cam.height))
                rec_path = args.save_video
                print(f"[recording] Saving annotated video -> {rec_path}")
            if args.save_raw:
                raw_writer = _make_writer(args.save_raw, rec_fps, (cam.width, cam.height))
                print(f"[recording] Saving raw camera video -> {args.save_raw}")
            if args.show:
                cv2.namedWindow("Smart Library Vision (LIVE)", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Smart Library Vision (LIVE)", 1280, 720)

            last_seq = -1
            while not stop_event.is_set():
                loop_t0 = time.monotonic()
                ok, frame, seq = cam.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                if raw_writer is not None and seq != last_seq:
                    raw_writer.write(frame)

                if args.show or rec_writer is not None:
                    with state_lock:
                        dets = list(shared["detections"])
                        desks = shared["desks"]
                        ms = shared["ms"]
                    vis = draw_detections(
                        frame, dets,
                        inference_ms=ms if ms > 0 else None,
                        video_time_sec=time.monotonic() - t_start,
                        desks_config=mapper.desks if mapper else None,
                        desk_states=desks,
                        is_recording=rec_writer is not None,
                    )
                    if rec_writer is not None and seq != last_seq:
                        rec_writer.write(vis)

                    if args.show:
                        cv2.imshow("Smart Library Vision (LIVE)", vis)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            stop_event.set()
                            break
                        elif key == ord("r"):
                            if rec_writer is None:
                                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                rec_path = str(RUNS_DIR / f"live_rec_{stamp}.mp4")
                                rec_writer = _make_writer(rec_path, rec_fps, (cam.width, cam.height))
                                print(f"[recording] Started -> {rec_path}")
                            else:
                                rec_writer.release()
                                rec_writer = None
                                print(f"[recording] Saved -> {rec_path}")
                        elif key == ord("s"):
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            snap = RUNS_DIR / f"snapshot_{stamp}.jpg"
                            snap.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(snap), vis)
                            print(f"[snapshot] Saved -> {snap}")

                        if cv2.getWindowProperty("Smart Library Vision (LIVE)", cv2.WND_PROP_VISIBLE) < 1:
                            stop_event.set()
                            break
                else:
                    time.sleep(0.05)

                last_seq = seq
                elapsed = time.monotonic() - loop_t0
                if elapsed < frame_period:
                    time.sleep(frame_period - elapsed)

        except KeyboardInterrupt:
            print("\nStopping live stream safely...")
            stop_event.set()
        finally:
            stop_event.set()
            worker.join(timeout=5.0)
            if rec_writer is not None:
                rec_writer.release()
                print(f"[recording] Finalized annotated video -> {rec_path}")
            if raw_writer is not None:
                raw_writer.release()
                print(f"[recording] Finalized raw video -> {args.save_raw}")
            if args.show:
                cv2.destroyAllWindows()
            cam.stop()

    times_ms = shared["times_ms"]
    if times_ms:
        avg_ms = sum(times_ms) / len(times_ms)
        print(f"\nLive session complete: {len(times_ms)} AI frames | "
              f"avg {avg_ms:.1f} ms/frame ({1000.0 / avg_ms:.2f} max FPS) | output -> {args.output}")


def _iter_recorded_frames(source: str, target_fps: float, start_sec: float):
    """Yield (sample_idx, video_time_sec, frame) deterministically from a video file or folder."""
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is not None:
                yield i, i / max(target_fps, 0.1), img
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / max(target_fps, 0.1))))
        start_frame = int(round(start_sec * src_fps))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_no = start_frame
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_no - start_frame) % step == 0:
                yield idx, frame_no / src_fps, frame
                idx += 1
            frame_no += 1
    finally:
        cap.release()


def _run_recorded_source(
    args: argparse.Namespace,
    detector: LibraryDetector,
    smoother: TemporalSmoother | None,
    mapper: DeskMapper | None,
) -> None:
    jsonl_path = None if args.output.lower() == "none" else args.output
    writer: cv2.VideoWriter | None = None
    times_ms: list[float] = []

    if args.show:
        cv2.namedWindow("Smart Library Vision", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Smart Library Vision", 1280, 720)

    try:
        with JsonPublisher(jsonl_path=jsonl_path, webhook_url=args.webhook, to_stdout=args.stdout) as pub:
            for idx, t_sec, frame in _iter_recorded_frames(args.source, args.fps, args.start_sec):
                h, w = frame.shape[:2]
                t0 = time.perf_counter()
                raw_dets = detector.detect(frame)
                dets = smoother.update(raw_dets) if smoother else raw_dets
                ms = 1000.0 * (time.perf_counter() - t0)
                times_ms.append(ms)

                desks = mapper.map_detections(dets) if mapper else None
                payload = build_payload(idx, t_sec, w, h, dets, ms, desks=desks)
                pub.publish(payload)

                if args.save_video or args.show:
                    vis = draw_detections(
                        frame, dets, inference_ms=ms, video_time_sec=t_sec,
                        desks_config=mapper.desks if mapper else None,
                        desk_states=desks,
                    )
                    if args.save_video:
                        if writer is None:
                            writer = _make_writer(args.save_video, max(args.fps, 1.0), (w, h))
                        writer.write(vis)
                    if args.show:
                        cv2.imshow("Smart Library Vision", vis)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break

                if (idx + 1) % 30 == 0 or idx == 0:
                    s = payload["summary"]
                    print(f"[{t_sec:6.1f}s] frame={idx:4d}  {ms:5.1f} ms  "
                          f"people={s['person_count']}  items={s['item_count']} {s['item_labels']}")

                if args.max_frames and (idx + 1) >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print("\nInterrupted; finalizing output files cleanly...")
    finally:
        if writer is not None:
            writer.release()
            print(f"Annotated video saved -> {args.save_video}")
        if args.show:
            cv2.destroyAllWindows()

    if times_ms:
        avg_ms = sum(times_ms) / len(times_ms)
        print(f"\nProcessed {len(times_ms)} frames | avg {avg_ms:.1f} ms/frame "
              f"({1000.0 / avg_ms:.2f} max FPS) | output -> {args.output}")


def main() -> None:
    args = parse_args()
    detector = LibraryDetector(model_name=args.model, use_slicing=not args.no_slice)
    mapper = DeskMapper.from_file(args.desks)
    print(f"Model: {args.model} | Device: {detector.device_label} | "
          f"Sliced 2x2: {not args.no_slice} | Desks loaded: {len(mapper.desks) if mapper else 0}")
    detector.warmup()

    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        _run_single_image(args, detector, mapper)
        return

    smoother = None if args.no_smooth else TemporalSmoother(
        min_hits=args.min_hits,
        max_misses=args.max_misses,
    )
    if _is_live_source(args.source):
        _run_live_camera(args, detector, smoother, mapper)
    else:
        _run_recorded_source(args, detector, smoother, mapper)


if __name__ == "__main__":
    main()
