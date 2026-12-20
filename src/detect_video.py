"""Detect masks in a video file or a webcam stream.

Usage:
    python -m src.detect_video --video examples/clip.mp4        # works in Codespaces
    python -m src.detect_video --webcam 0 --display             # on a local machine
"""
import argparse
import os
import time

import cv2

from src.detector import MaskDetector


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="path to a video file")
    src.add_argument("--webcam", type=int, help="webcam index (local machine only)")
    ap.add_argument("--output", default=None, help="default: output/<name>_result.mp4")
    ap.add_argument("--display", action="store_true", help="show a live window (needs a desktop)")
    ap.add_argument("--model", default="models/mask_detector.keras")
    ap.add_argument("--confidence", type=float, default=0.5)
    ap.add_argument("--skip", type=int, default=1, help="run detection every N frames")
    args = ap.parse_args()

    detector = MaskDetector(args.model, confidence=args.confidence)
    cap = cv2.VideoCapture(args.video if args.video else args.webcam)
    if not cap.isOpened():
        raise SystemExit("Could not open video source.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = os.path.splitext(os.path.basename(args.video))[0] if args.video else "webcam"
    out_path = args.output or os.path.join("output", f"{name}_result.mp4")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    n, last, start = 0, [], time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % args.skip == 0:
            last = detector.predict(frame)
        for (x1, y1, x2, y2), label, prob in last:
            color = (0, 200, 0) if label == "Mask" else (0, 0, 230)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label}: {prob * 100:.1f}%", (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        writer.write(frame)
        n += 1
        if args.display:
            cv2.imshow("Face Mask Detection (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if n % 50 == 0:
            print(f"[INFO] {n} frames, {n / (time.time() - start):.1f} FPS")

    cap.release()
    writer.release()
    if args.display:
        cv2.destroyAllWindows()
    print(f"[INFO] processed {n} frames, saved {out_path}")


if __name__ == "__main__":
    main()
