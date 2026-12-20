"""Train a mask / no-mask classifier with MobileNetV2 transfer learning.

Usage:
    python -m src.train --dataset dataset --epochs 20
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

IMG_SIZE = 224
CLASSES = ["with_mask", "without_mask"]


def load_dataset(dataset_dir):
    data, labels = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(dataset_dir, cls)
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = load_img(os.path.join(folder, name), target_size=(IMG_SIZE, IMG_SIZE))
            data.append(preprocess_input(img_to_array(img)))
            labels.append(idx)
    data = np.array(data, dtype="float32")
    labels = tf.keras.utils.to_categorical(labels, num_classes=len(CLASSES))
    return data, labels


def build_model(lr):
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False  # freeze the pretrained feature extractor

    x = layers.AveragePooling2D(pool_size=(7, 7))(base.output)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)

    model = models.Model(inputs=base.input, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history, path):
    plt.style.use("ggplot")
    plt.figure()
    n = len(history.history["loss"])
    for key in ("loss", "val_loss", "accuracy", "val_accuracy"):
        plt.plot(np.arange(n), history.history[key], label=key)
    plt.title("Training loss and accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / Accuracy")
    plt.legend(loc="lower left")
    plt.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--model", default="models/mask_detector.keras")
    ap.add_argument("--plot", default="output/training_plot.png")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    print("[INFO] loading images...")
    data, labels = load_dataset(args.dataset)
    print(f"[INFO] {len(data)} images loaded")

    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.20, stratify=labels, random_state=42)

    aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
                             height_shift_range=0.2, shear_range=0.15,
                             horizontal_flip=True, fill_mode="nearest")

    model = build_model(args.lr)
    print("[INFO] training head...")
    history = model.fit(
        aug.flow(x_train, y_train, batch_size=args.batch_size),
        validation_data=(x_test, y_test),
        epochs=args.epochs)

    print("[INFO] evaluating...")
    preds = np.argmax(model.predict(x_test, batch_size=args.batch_size), axis=1)
    print(classification_report(np.argmax(y_test, axis=1), preds, target_names=CLASSES))

    os.makedirs(os.path.dirname(args.model) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
    model.save(args.model)
    with open(os.path.splitext(args.model)[0] + "_classes.json", "w") as f:
        json.dump(CLASSES, f)
    plot_history(history, args.plot)
    print(f"[INFO] model saved to {args.model}, plot saved to {args.plot}")


if __name__ == "__main__":
    main()
