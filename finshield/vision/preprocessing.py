"""Bounded decoding and preparation of BGR stills, clip frames and camera arrays."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

MAX_PIXELS = 12_000_000
MAX_IMAGE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Frame:
    source: str
    number: int
    time_s: float
    bgr: np.ndarray

    def __post_init__(self) -> None:
        if not self.source or self.number < 0 or not np.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Invalid frame identity or timestamp")
        if (not isinstance(self.bgr, np.ndarray) or self.bgr.dtype != np.uint8
                or self.bgr.ndim != 3 or self.bgr.shape[2] != 3
                or not 0 < self.bgr.size <= 3 * MAX_PIXELS):
            raise ValueError("Expected a bounded uint8 BGR image")


@dataclass(frozen=True)
class Prepared:
    bgr: np.ndarray
    gray: np.ndarray
    enhanced: np.ndarray


def decode_image(data: bytes, source: str) -> Frame:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image size outside supported range")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image resolution exceeds limit")
            bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, cv2.error) as exc:
        raise ValueError("Unreadable JPEG or PNG") from exc
    return Frame(source, 0, 0.0, bgr)


def video_frames(path: Path, source: str) -> Iterator[Frame]:
    if path.suffix.lower() not in {".avi", ".mp4", ".mov"} or not path.is_file():
        raise ValueError("Expected a local AVI, MP4 or MOV clip")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Unreadable clip or invalid frame rate")
        count = 0
        while True:
            ok, pixels = capture.read()
            if not ok:
                break
            yield Frame(source, count, count / fps, pixels)
            count += 1
        if count == 0:
            raise ValueError("Clip contains no readable frames")
    finally:
        capture.release()


def prepare(frame: Frame, max_side: int = 960) -> Prepared:
    """All spatial results use the returned BGR image's pixel coordinates."""
    if max_side < 1:
        raise ValueError("max_side must be positive")
    bgr = frame.bgr
    height, width = bgr.shape[:2]
    scale = max_side / max(width, height)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return Prepared(bgr, gray, enhanced)
