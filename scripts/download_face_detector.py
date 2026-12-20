"""Download OpenCV's pre-trained ResNet-10 SSD face detector (Caffe model)."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/opencv/opencv"
FILES = {
    "deploy.prototxt": f"{BASE}/4.x/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
        "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    ),
}

def main(out_dir: str = "models/face_detector") -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[skip] {path} already exists")
            continue
        print(f"[download] {name}")
        urllib.request.urlretrieve(url, path)
    print(f"[done] Face detector saved to {out_dir}")

if __name__ == "__main__":
    main()
