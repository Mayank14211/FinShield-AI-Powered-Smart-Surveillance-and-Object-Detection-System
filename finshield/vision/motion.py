"""Per-stream background model and dense optical flow in pixels per frame."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Motion:
    foreground: np.ndarray
    flow: np.ndarray


class MotionDetector:
    def __init__(self) -> None:
        self._background = cv2.createBackgroundSubtractorMOG2(history=120, detectShadows=False)
        self._previous: np.ndarray | None = None

    def update(self, gray: np.ndarray) -> Motion:
        foreground = self._background.apply(gray)
        if self._previous is None:
            foreground.fill(0)
            flow = np.zeros((*gray.shape, 2), np.float32)
        else:
            # Suppress isolated compression noise around high-contrast static edges.
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            flow = cv2.calcOpticalFlowFarneback(
                self._previous, gray, None, .5, 4, 21, 4, 7, 1.5, 0
            )
        self._previous = gray.copy()
        return Motion(foreground, flow)
