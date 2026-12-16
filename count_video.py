"""Command-line object counter.

Examples
--------
Webcam:            python count_video.py --source 0 --show
Video file:        python count_video.py --source traffic.mp4 --output output.mp4
Only vehicles:     python count_video.py --source traffic.mp4 --classes car bus truck motorcycle
Vertical line:     python count_video.py --source door.mp4 --orientation vertical --line-pos 0.4
"""

from __future__ import annotations

import argparse
import sys

import cv2

from counter.config import (
    DEFAULT_CLASSES,
    DEFAULT_CONFIDENCE,
    DEFAULT_LINE_POSITION,
    DEFAULT_MODEL,
)
from counter.pipeline import FrameProcessor
from counter.report import save_reports, summary_dataframe


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time object detection, tracking and counting")
    p.add_argument("--source", default="0", help="Webcam index (0, 1, ...) or path to a video file")
    p.add_argument("--model", default=DEFAULT_MODEL, help="YOLO weights, e.g. yolo11n.pt / yolov8s.pt")
    p.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE, help="Confidence threshold")
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, help="Class names to detect")
    p.add_argument("--line-pos", type=float, default=DEFAULT_LINE_POSITION,
                   help="Counting line position, 0-1 of frame height/width")
    p.add_argument("--orientation", choices=["horizontal", "vertical"], default="horizontal")
    p.add_argument("--swap", action="store_true", help="Swap IN/OUT direction")
    p.add_argument("--output", help="Save the annotated video to this .mp4 path")
    p.add_argument("--report-dir", default="reports", help="Folder for CSV reports")
    p.add_argument("--show", action="store_true", help="Show a live window (press q to stop)")
    p.add_argument("--device", default=None, help="cpu, 0 (GPU) ... default: auto")
    return p.parse_args(argv)


def open_source(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open source: {source}")
    return cap


def main(argv=None, detector=None) -> int:
    args = parse_args(argv)

    if detector is None:
        from counter.detector import YoloTracker
        detector = YoloTracker(args.model, classes=args.classes, confidence=args.conf,
                               device=args.device)

    processor = FrameProcessor(detector, args.line_pos, args.orientation, args.swap)
    cap = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, _, events = processor.process(frame, fps)
            for e in events:
                print(f"[{e.time_sec:>7.2f}s] {e.direction:<3} #{e.track_id} {e.class_name}")

            if args.output:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)

            if args.show:
                cv2.imshow("Object Counter (q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    paths = save_reports(processor.counter, args.report_dir)
    print("\n" + summary_dataframe(processor.counter).to_string(index=False))
    print(f"\nReports saved: {paths['summary']}  |  {paths['events']}")
    if args.output:
        print(f"Annotated video: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
