"""Smart Library Vision Pipeline — Main Entry Point.

Detects people and personal library belongings (laptops, backpacks, bags, jackets,
bottles, books, notebooks, pens, phones, keyboards, mice, headphones, ...) at 1 FPS,
applies multi-frame temporal smoothing to eliminate flickering, and publishes clean
JSON payloads for the Backend/Frontend modules.

Examples:
  # Run on library_video.mp4 at 1 FPS -> saves JSONL + annotated demo video
  python main.py --source library_video.mp4 --save-video runs/demo.mp4

  # Run on a single image
  python main.py --source data/frames/frame_0700.jpg --save-image runs/frame_0700_out.jpg

  # Stream from webcam / RTSP camera and POST 1-FPS JSON to backend
  python main.py --source 0 --webhook http://localhost:8000/api/vision/detections --show
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from vision import (
    DeskMapper,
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
                   help="Target sampling rate in frames per second (default: 1.0)")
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
                   help="Optional path to save annotated demo MP4 video")
    p.add_argument("--save-image", default=None,
                   help="Optional path to save annotated output when --source is a single image")
    p.add_argument("--show", action="store_true",
                   help="Display live annotated preview window (press Q or ESC to stop)")
    p.add_argument("--start-sec", type=float, default=0.0,
                   help="Start timestamp in seconds for video files")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N processed frames (0 = process entire source)")
    return p.parse_args()


def _run_single_image(args: argparse.Namespace, detector: LibraryDetector, mapper: DeskMapper | None) -> None:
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
    vis = draw_detections(frame, dets, inference_ms=ms)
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


def _iter_frames(source: str, target_fps: float, start_sec: float):
    """Yield (sample_idx, video_time_sec, frame) from a video, folder, webcam, or RTSP stream."""
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is not None:
                yield i, i / max(target_fps, 0.1), img
        return

    is_live = source.isdigit() or source.startswith(("rtsp://", "http://", "https://"))
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")

    try:
        if is_live:
            interval = 1.0 / max(target_fps, 0.1)
            next_t = time.monotonic()
            t_start = next_t
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                now = time.monotonic()
                if now >= next_t:
                    yield idx, now - t_start, frame
                    idx += 1
                    next_t = now + interval
        else:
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
    jsonl_path = None if args.output.lower() == "none" else args.output
    writer = None
    times_ms: list[float] = []

    if args.show:
        cv2.namedWindow("Smart Library Vision", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Smart Library Vision", 1280, 720)

    with JsonPublisher(jsonl_path=jsonl_path, webhook_url=args.webhook, to_stdout=args.stdout) as pub:
        for idx, t_sec, frame in _iter_frames(args.source, args.fps, args.start_sec):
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
                vis = draw_detections(frame, dets, inference_ms=ms, video_time_sec=t_sec)
                if args.save_video:
                    if writer is None:
                        vp = Path(args.save_video)
                        vp.parent.mkdir(parents=True, exist_ok=True)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(vp), fourcc, max(args.fps, 1.0), (w, h))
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

    if writer is not None:
        writer.release()
        print(f"Annotated video saved -> {args.save_video}")
    if args.show:
        cv2.destroyAllWindows()

    if times_ms:
        avg_ms = sum(times_ms) / len(times_ms)
        print(f"\nProcessed {len(times_ms)} frames | avg {avg_ms:.1f} ms/frame "
              f"({1000.0 / avg_ms:.2f} max FPS) | output -> {args.output}")


if __name__ == "__main__":
    main()
