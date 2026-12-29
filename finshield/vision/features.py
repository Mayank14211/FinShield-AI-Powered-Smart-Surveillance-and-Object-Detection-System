"""Fixed-size gradient descriptor and localized binary keypoints."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Features:
    hog: np.ndarray
    points: np.ndarray
    orb: np.ndarray


def describe(gray: np.ndarray) -> Features:
    window = cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA)
    hog = cv2.HOGDescriptor().compute(window).ravel()
    keypoints, descriptors = cv2.ORB_create(nfeatures=500).detectAndCompute(gray, None)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
    if descriptors is None:
        descriptors = np.empty((0, 32), np.uint8)
    return Features(hog, points, descriptors)
