"""Build a demo image and a short demo video from dataset images, so you can
test detection in Codespaces without a webcam.

Creates:
    examples/demo_group.jpg  (3 masked + 3 unmasked faces in a grid)
    examples/demo_clip.mp4   (the same faces shown one after another)
"""
import os
import random

import cv2
import numpy as np

def main(dataset="dataset", out_dir="examples", n=3, size=300):
    random.seed(7)
    faces = []
    for cls in ("with_mask", "without_mask"):
        files = sorted(os.listdir(os.path.join(dataset, cls)))
        for f in random.sample(files, n):
            img = cv2.imread(os.path.join(dataset, cls, f))
            if img is not None:
                faces.append(cv2.resize(img, (size, size)))
    os.makedirs(out_dir, exist_ok=True)
    random.shuffle(faces)
    grid = np.vstack([np.hstack(faces[:n]), np.hstack(faces[n:2 * n])])
    cv2.imwrite(os.path.join(out_dir, "demo_group.jpg"), grid)

    writer = cv2.VideoWriter(os.path.join(out_dir, "demo_clip.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (size, size))
    for face in faces:
        for _ in range(15):
            writer.write(face)
    writer.release()
    print(f"[done] wrote {out_dir}/demo_group.jpg and {out_dir}/demo_clip.mp4")

if __name__ == "__main__":
    main()
