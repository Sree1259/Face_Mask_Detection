"""Shared face detection + mask classification logic."""
import os

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

GREEN = (0, 200, 0)
RED = (0, 0, 230)


class MaskDetector:
    def __init__(self, model_path="models/mask_detector.keras",
                 face_dir="models/face_detector", confidence=0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} not found. Train it first: python -m src.train")
        self.model = load_model(model_path)
        self.confidence = confidence
        proto = os.path.join(face_dir, "deploy.prototxt")
        weights = os.path.join(face_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        self.face_net, self.haar = None, None
        if os.path.exists(proto) and os.path.exists(weights):
            try:
                self.face_net = cv2.dnn.readNetFromCaffe(proto, weights)
            except cv2.error as e:  # e.g. OpenCV 5 dropped the Caffe importer
                print(f"[WARN] could not load DNN face detector ({e.msg.strip()})")
        else:
            print("[WARN] DNN face detector not found. "
                  "Run: python scripts/download_face_detector.py")
        if self.face_net is None:  # fallback that ships with OpenCV
            print("[WARN] using Haar cascade face detector instead")
            self.haar = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def _find_faces(self, frame):
        h, w = frame.shape[:2]
        boxes = []
        if self.face_net is not None:
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.face_net.setInput(blob)
            detections = self.face_net.forward()
            for i in range(detections.shape[2]):
                if detections[0, 0, i, 2] < self.confidence:
                    continue
                x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
                boxes.append((int(max(0, x1)), int(max(0, y1)), int(min(w - 1, x2)), int(min(h - 1, y2))))
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self.haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40)):
                boxes.append((int(x), int(y), int(x + fw), int(y + fh)))
        return [b for b in boxes if b[2] > b[0] and b[3] > b[1]]

    def predict(self, frame):
        """Return a list of (box, label, probability) for a BGR frame."""
        boxes = self._find_faces(frame)
        if not boxes:
            return []
        faces = []
        for (x1, y1, x2, y2) in boxes:
            face = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224)).astype("float32")
            faces.append(preprocess_input(face))
        preds = self.model.predict(np.array(faces), batch_size=32, verbose=0)
        results = []
        for box, (mask, no_mask) in zip(boxes, preds):
            label = "Mask" if mask > no_mask else "No Mask"
            results.append((box, label, float(max(mask, no_mask))))
        return results

    def annotate(self, frame):
        """Draw boxes and labels on the frame in place; returns (frame, results)."""
        results = self.predict(frame)
        for (x1, y1, x2, y2), label, prob in results:
            color = GREEN if label == "Mask" else RED
            text = f"{label}: {prob * 100:.1f}%"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame, results
