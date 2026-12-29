"""Decode a bounded browser frame and return an in-memory monochrome preview."""
import base64
import binascii
import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import FRAME_HEIGHT, FRAME_WIDTH, MAX_JPEG_BYTES
from .vision.preprocessing import Frame


def camera_frame(encoded: str, source: str, number: int, time_s: float) -> Frame:
    """Adapt one bounded browser JPEG to the same BGR contract as stored media."""
    if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_JPEG_BYTES + 2) // 3):
        raise ValueError("Frame exceeds probe size limit")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_JPEG_BYTES:
            raise ValueError("Frame exceeds probe size limit")
        with Image.open(io.BytesIO(raw)) as header:
            if header.format != "JPEG" or header.width > FRAME_WIDTH or header.height > FRAME_HEIGHT:
                raise ValueError("Expected a bounded JPEG frame")
    except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid camera frame") from exc
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        raise ValueError("JPEG decode failed")
    return Frame(source, number, time_s, frame)


def process_frame(encoded: str) -> str:
    """Return a grayscale JPEG for the foundation camera check."""
    frame = camera_frame(encoded, "probe", 0, 0.0)
    gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
    ok, result = cv2.imencode(".jpg", gray)
    if not ok:
        raise ValueError("JPEG encode failed")
    return base64.b64encode(result).decode("ascii")
