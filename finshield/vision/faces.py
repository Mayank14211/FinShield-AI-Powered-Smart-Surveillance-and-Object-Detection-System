"""Viola–Jones cascade for the illustrated face target."""
from pathlib import Path

import cv2
import numpy as np

from .models import HAAR_SHA256, verify


class FaceDetector:
    def __init__(self) -> None:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        verify(path, HAAR_SHA256)
        self.cascade = cv2.CascadeClassifier(str(path))
        if self.cascade.empty():
            raise RuntimeError("Could not load the frontal face cascade")

    def detect(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        boxes = self.cascade.detectMultiScale(gray, 1.05, 4, minSize=(32, 32))
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]
