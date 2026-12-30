"""Train the leaf-disease CNN from a folder of class images.

Expected layout (class folder names must match configuration.DISEASE_CLASSES):

    data/plantvillage/Healthy/*.jpg
    data/plantvillage/Early Blight/*.jpg
    ...

Run from the project folder, on Python 3.10–3.12 with TensorFlow installed:

    python -m src.train_disease --data data/plantvillage --epochs 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import DISEASE_CLASSES, DISEASE_MODEL_PATH, IMAGE_SIZE
from src.disease_detection import build_cnn


def _load_folder(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    for class_index, class_name in enumerate(DISEASE_CLASSES):
        class_dir = folder / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        paths = [
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if not paths:
            raise FileNotFoundError(f"No images in {class_dir}")
        for path in paths:
            image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
            images.append(np.array(image).astype("float32") / 255.0)
            labels.append(class_index)
    return np.stack(images), np.array(labels)


def train(data_dir: Path, epochs: int) -> None:
    images, labels = _load_folder(data_dir)
    model = build_cnn(num_classes=len(DISEASE_CLASSES))
    model.fit(images, labels, epochs=epochs, validation_split=0.15, shuffle=True)
    DISEASE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(DISEASE_MODEL_PATH)
    print(f"Saved {DISEASE_MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the leaf disease CNN")
    parser.add_argument("--data", default="data/plantvillage", help="Folder of class subfolders")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    train(Path(args.data), args.epochs)


if __name__ == "__main__":
    main()
