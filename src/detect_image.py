"""Detect masks in a still image.

Usage:
    python -m src.detect_image --image examples/people.jpg
"""
import argparse
import os

import cv2

from src.detector import MaskDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", default=None, help="default: output/<name>_result.jpg")
    ap.add_argument("--model", default="models/mask_detector.keras")
    ap.add_argument("--confidence", type=float, default=0.5)
    args = ap.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"Could not read image: {args.image}")

    detector = MaskDetector(args.model, confidence=args.confidence)
    frame, results = detector.annotate(frame)
    for box, label, prob in results:
        print(f"{label:8s} {prob * 100:5.1f}%  box={box}")
    if not results:
        print("No faces found.")

    out = args.output or os.path.join(
        "output", os.path.splitext(os.path.basename(args.image))[0] + "_result.jpg")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cv2.imwrite(out, frame)
    print(f"[INFO] saved {out}")


if __name__ == "__main__":
    main()
