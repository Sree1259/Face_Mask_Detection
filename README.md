# 😷 Face Mask Detection

Real-time face mask detection for live video and still images, built with
**Python, TensorFlow/Keras, OpenCV and MobileNetV2**.

- **Face detection:** OpenCV DNN (ResNet-10 SSD, Caffe) with a Haar-cascade fallback
- **Mask classification:** MobileNetV2 pretrained on ImageNet, fine-tuned with transfer learning
  on ~1,376 labeled images of masked and unmasked faces
- **Interfaces:** command-line scripts for images and videos, and a Streamlit web app
  (image upload, browser webcam snapshot, video upload)

A trained model (`models/mask_detector.keras`) is included, so you can run detection right away.

---

## 🚀 Run it in GitHub Codespaces

1. Push this folder to a new GitHub repository.
2. On the repo page click **Code → Codespaces → Create codespace on main**.
3. Wait for the container to build. It installs everything from `requirements.txt`
   and downloads the face detector automatically (takes a few minutes the first time).
4. In the Codespaces terminal:

```bash
# Try the included model on demo media (needs the dataset for the demo images)
python scripts/download_dataset.py
python scripts/make_demo_media.py
python -m src.detect_image --image examples/demo_group.jpg
python -m src.detect_video --video examples/demo_clip.mp4

# Launch the web app (Codespaces opens it in a browser tab on port 8501)
streamlit run app/streamlit_app.py
```

Results are written to `output/`. Right-click a file in the Explorer and choose
**Download** to save it, or open the image directly in VS Code.

> **Webcam note:** Codespaces runs in the cloud, so it can't open your laptop camera
> with OpenCV. Use the **Webcam snapshot** tab in the Streamlit app (it uses your
> browser's camera), upload a video, or run `--webcam 0 --display` on your own computer.

### Everything in one command

```bash
./run_all.sh            # download data, train 20 epochs, run image + video demos
EPOCHS=5 ./run_all.sh   # quicker run
```

---

## 🧠 Train the model yourself

```bash
python scripts/download_dataset.py          # -> dataset/with_mask, dataset/without_mask
python -m src.train --epochs 20             # ~5-10 min on a Codespace (CPU)
```

Outputs:
- `models/mask_detector.keras` – trained classifier
- `output/training_plot.png` – loss / accuracy curves
- a classification report printed in the terminal

**Training details**

| Setting | Value |
| --- | --- |
| Base model | MobileNetV2 (ImageNet weights, frozen) |
| Head | AveragePool 7×7 → Flatten → Dense 128 ReLU → Dropout 0.5 → Dense 2 Softmax |
| Input | 224 × 224 RGB, MobileNetV2 preprocessing |
| Augmentation | rotation, zoom, shift, shear, horizontal flip |
| Optimizer | Adam, lr 1e-4, batch 32 |
| Split | 80% train / 20% test, stratified |
| Test accuracy | ~99% |

---

## 🖥️ Command reference

```bash
# Still image
python -m src.detect_image --image path/to/photo.jpg [--output out.jpg] [--confidence 0.5]

# Video file (works in Codespaces)
python -m src.detect_video --video path/to/clip.mp4 [--skip 2]

# Live webcam (on your own computer, needs the GUI build of OpenCV)
pip install opencv-python
python -m src.detect_video --webcam 0 --display     # press q to quit

# Web app
streamlit run app/streamlit_app.py
```

---

## 📁 Project structure

```
face-mask-detection/
├── .devcontainer/devcontainer.json   # Codespaces setup (Python 3.11)
├── app/streamlit_app.py              # Web UI: image, webcam snapshot, video
├── src/
│   ├── train.py                      # MobileNetV2 transfer learning
│   ├── detector.py                   # face detection + mask classification
│   ├── detect_image.py               # CLI for still images
│   └── detect_video.py               # CLI for video files / webcam
├── scripts/
│   ├── download_dataset.py           # fetches the labeled dataset
│   ├── download_face_detector.py     # fetches the OpenCV face detector
│   └── make_demo_media.py            # builds a demo image + video
├── models/
│   ├── mask_detector.keras           # trained model
│   └── face_detector/                # OpenCV ResNet-10 SSD files
├── dataset/                          # downloaded images (git-ignored)
├── examples/                         # your test images / videos
├── output/                           # results
├── requirements.txt
└── run_all.sh
```

## 🔧 Troubleshooting

- **`mask_detector.keras not found`** – run `python -m src.train` first.
- **`Caffe importer has been removed`** – you have OpenCV 5. Run
  `pip install "opencv-python-headless<5"`. The code falls back to a Haar cascade meanwhile.
- **`libGL.so.1` error** – `sudo apt-get install -y libgl1` (done automatically in Codespaces).
- **Streamlit page doesn't open** – open the **Ports** tab in VS Code and click the globe icon
  next to port 8501.

## 📚 Credits

- Dataset: [prajnasb/observations](https://github.com/prajnasb/observations) (masked / unmasked faces)
- Face detector: [OpenCV DNN face detector](https://github.com/opencv/opencv/tree/4.x/samples/dnn/face_detector)
