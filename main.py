"""Detect -> Track -> Recognize objects in a video or webcam stream.

Examples:
    python main.py --mode shapes --source videos/demo_shapes.mp4
    python main.py --mode people --source videos/people.mp4
    python main.py --mode people --source 0            # webcam
Press 'q' to quit the preview window.
"""
import argparse
import os
from collections import defaultdict, deque

import cv2

from detector import PeopleDetector, ShapeDetector
from tracker import CentroidTracker

COLORS = [(0, 255, 0), (255, 128, 0), (0, 200, 255), (255, 0, 200),
          (0, 128, 255), (200, 255, 0), (255, 255, 0), (128, 0, 255)]


def crop_with_padding(frame, box, pad=0.15):
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    x1, y1 = max(0, x - px), max(0, y - py)
    x2, y2 = min(frame.shape[1], x + w + px), min(frame.shape[0], y + h + py)
    return frame[y1:y2, x1:x2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["people", "shapes"], default="shapes")
    ap.add_argument("--source", default="videos/demo_shapes.mp4",
                    help="video path or webcam index (0)")
    ap.add_argument("--model", default="models/hog_svm.joblib")
    ap.add_argument("--output", default="outputs/result.mp4")
    ap.add_argument("--no-display", action="store_true", help="don't open a window")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    if args.mode == "people":
        detector, recognizer = PeopleDetector(), None
    else:
        from recognizer import Recognizer
        detector = ShapeDetector()
        if not os.path.exists(args.model):
            raise SystemExit("Model not found. Run `python train_recognizer.py` first.")
        recognizer = Recognizer(args.model)

    tracker = CentroidTracker(max_disappeared=15, max_distance=80)
    trails = defaultdict(lambda: deque(maxlen=30))
    labels = {}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1

        boxes = detector.detect(frame)
        tracked = tracker.update(boxes)

        for obj_id, (centroid, box) in tracked.items():
            x, y, bw, bh = box
            if recognizer is not None:
                label, conf = recognizer.predict(crop_with_padding(frame, box))
                labels[obj_id] = f"{label} {conf:.0%}"
            else:
                labels[obj_id] = "person"
            color = COLORS[obj_id % len(COLORS)]
            trails[obj_id].append(centroid)

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            text = f"ID {obj_id}: {labels[obj_id]}"
            cv2.putText(frame, text, (x, max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            pts = list(trails[obj_id])
            for p, q in zip(pts[:-1], pts[1:]):
                cv2.line(frame, tuple(map(int, p)), tuple(map(int, q)), color, 2)

        cv2.putText(frame, f"Objects: {len(tracked)}  Frame: {n}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)

        if not args.no_display:
            cv2.imshow("Object detection, tracking & recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Processed {n} frames, {tracker.next_id} unique objects tracked. Saved {args.output}")


if __name__ == "__main__":
    main()
