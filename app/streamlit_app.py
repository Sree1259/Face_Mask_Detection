"""Web UI for the mask detector. Run: streamlit run app/streamlit_app.py

Works in GitHub Codespaces: upload an image or video, or take a
snapshot with your own browser's webcam.
"""
import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detector import MaskDetector  # noqa: E402

st.set_page_config(page_title="Face Mask Detection", page_icon="😷", layout="centered")
st.title("😷 Face Mask Detection")
st.caption("MobileNetV2 classifier + OpenCV face detector")


@st.cache_resource
def get_detector(confidence):
    return MaskDetector(confidence=confidence)


confidence = st.sidebar.slider("Face detection confidence", 0.1, 0.9, 0.5, 0.05)
try:
    detector = get_detector(confidence)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


def show_results(bgr):
    annotated, results = detector.annotate(bgr.copy())
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
    if not results:
        st.info("No faces found.")
    for _, label, prob in results:
        (st.success if label == "Mask" else st.error)(f"{label}: {prob * 100:.1f}%")


tab_img, tab_cam, tab_vid = st.tabs(["Image", "Webcam snapshot", "Video"])

with tab_img:
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if f:
        show_results(cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR))

with tab_cam:
    shot = st.camera_input("Take a photo with your browser's camera")
    if shot:
        show_results(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR))

with tab_vid:
    v = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    skip = st.number_input("Run detection every N frames", 1, 10, 2)
    if v and st.button("Process video"):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, v.name)
            with open(src, "wb") as fh:
                fh.write(v.read())
            cap = cv2.VideoCapture(src)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = os.path.join(tmp, "result.webm")
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
            bar, preview = st.progress(0.0), st.empty()
            n, last = 0, []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if n % skip == 0:
                    last = detector.predict(frame)
                for (x1, y1, x2, y2), label, prob in last:
                    color = (0, 200, 0) if label == "Mask" else (0, 0, 230)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label}: {prob * 100:.1f}%", (x1, max(15, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                writer.write(frame)
                n += 1
                if n % 10 == 0:
                    preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
                bar.progress(min(1.0, n / total))
            cap.release()
            writer.release()
            with open(out, "rb") as fh:
                data = fh.read()
        st.video(data, format="video/webm")
        st.download_button("Download result", data, file_name="result.webm")
