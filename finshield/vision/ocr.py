"""Bounded, on-demand Tesseract reads with no frame files on disk."""
import re
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import cv2
import numpy as np

from .preprocessing import Frame


@dataclass(frozen=True)
class Reading:
    source: str
    number: int
    time_s: float
    text: str
    reference: str | None
    amount_minor: int | None
    recipient: str | None
    status: str | None


def _unique(pattern: str, text: str) -> str | None:
    values = set(re.findall(pattern, text, flags=re.MULTILINE))
    return values.pop() if len(values) == 1 else None


def _receipt_panel(snapshot: np.ndarray) -> np.ndarray:
    """Isolate a bright rectangular receipt beside a QR sign on a dark counter."""
    gray = cv2.cvtColor(snapshot, cv2.COLOR_BGR2GRAY)
    if np.median(gray[0]) > 125:
        return snapshot
    found, points = cv2.QRCodeDetector().detect(gray)
    if not found:
        return snapshot
    qr_x = float(points[:, :, 0].mean())
    mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if x <= qr_x <= x+w or w*h < .18*gray.size or cv2.contourArea(contour) < .9*w*h:
            continue
        inset = round(min(w, h) * .03)
        return snapshot[y+inset:y+h-inset, x+inset:x+w-inset]
    return snapshot


def _read(source: str, number: int, time_s: float, snapshot: np.ndarray) -> Reading:
    snapshot = _receipt_panel(snapshot)
    ok, image = cv2.imencode(".png", snapshot)
    if not ok:
        raise ValueError("Could not encode OCR frame")
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6"],
            input=image.tobytes(), capture_output=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Tesseract unavailable, failed or timed out") from exc
    text = result.stdout.decode("utf-8", errors="replace").strip()
    normalized = text.upper().replace("—", "-").replace("–", "-")
    amount = _unique(r"^INR[ ]+([0-9]{1,9}\.[0-9]{2})[ ]*$", normalized)
    return Reading(
        source, number, time_s, text,
        _unique(r"^REF:[ ]*(FS[0-9]{4})[ ]*$", normalized),
        int(amount.replace(".", "")) if amount else None,
        _unique(r"^RECIPIENT:[ ]*(COUNTER-[A-Z])\.?[ ]*$", normalized),
        _unique(r"^PAYMENT[ ]+(COMPLETED|DECLINED|PENDING)[ ]*$", normalized),
    )


class OcrWorker:
    """One active request per session. Callers poll the returned Future."""
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finshield-ocr")
        self._lock = Lock()
        self._active: Future[Reading] | None = None
        self._closed = False

    def submit(self, frame: Frame) -> Future[Reading]:
        with self._lock:
            if self._closed:
                raise RuntimeError("OCR worker closed")
            if self._active is not None and not self._active.done():
                raise RuntimeError("OCR already running")
            self._active = self._pool.submit(
                _read, frame.source, frame.number, frame.time_s, frame.bgr.copy()
            )
            return self._active

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._active = None
        self._pool.shutdown(wait=False, cancel_futures=True)
