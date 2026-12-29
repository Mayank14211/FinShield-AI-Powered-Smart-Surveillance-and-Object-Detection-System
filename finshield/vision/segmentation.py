"""Classical foreground segmentation for staged, contrasting backgrounds."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Segmentation:
    edges: np.ndarray
    threshold: np.ndarray
    objects: np.ndarray


def segment(gray: np.ndarray) -> Segmentation:
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 50, 150)
    _, threshold = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Treat the dominant border intensity as the background.
    border = np.concatenate((threshold[0], threshold[-1], threshold[:, 0], threshold[:, -1]))
    mask = cv2.bitwise_not(threshold) if border.mean() > 127 else threshold
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = np.zeros_like(gray)
    for contour in contours:
        if cv2.contourArea(contour) >= max(16, gray.size * .001):
            cv2.drawContours(objects, [contour], -1, 255, cv2.FILLED)
    return Segmentation(edges, threshold, objects)
