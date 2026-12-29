"""Session-local state for the Streamlit counter monitor."""
from __future__ import annotations

import base64
from concurrent.futures import Future
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4
import weakref

import cv2

from finshield.payments import Decision, Outcome, VerificationSession
from finshield.probe import camera_frame
from finshield.vision.engine import Options, VisionSession
from finshield.vision.ocr import Reading
from finshield.vision.preprocessing import Frame, decode_image, video_frames

from .examples import Examples
from .views import VIEWS, jpeg, render

MAX_BYTES = 16 * 1024 * 1024
CLIPS = {".avi", ".mov", ".mp4"}


class Monitor:
    """Only the Streamlit session that owns this instance can read its observations."""

    def __init__(self, examples: Examples) -> None:
        self.examples = examples
        self.vision = VisionSession()
        self._release_vision = weakref.finalize(self, self.vision.close)
        self._release_checks = None
        self._folder = None
        self._video = None
        self.checkout = "C1"
        self.target = "printed"
        self.view = "Tracking"
        self.clear()

    def clear(self) -> None:
        if self._release_checks:
            self._release_checks()
        self.checks = None
        if self._video is not None:
            self._video.close()
            self._video = None
        if self._folder:
            self._folder.cleanup()
            self._folder = None
        self.vision.reset()
        self.source = uuid4().hex
        self.frame: Frame | None = None
        self.previous: Frame | None = None
        self.result = None
        self._reset_evidence()
        self.kind = "empty"
        self.ended = False
        self.number = 0

    def _reset_evidence(self) -> None:
        self.vision.discard_ocr()
        self._qr: Future | None = None
        self._ocr: Future[Reading] | None = None
        self._confirmation: Future | None = None
        self._advance: Future | None = None
        self._anchor = None
        self._last_scan = -1.0
        self.evidence = None
        self.reading = None
        self._read_number = None

    def configure(self, checkout: str, target: str) -> None:
        if checkout not in self.examples.starts or target not in {"printed", "checkout"}:
            raise ValueError("Invalid counter selection")
        if self._release_checks:
            self._release_checks()
        self._reset_evidence()
        self.checkout, self.target = checkout, target
        if self.kind == "empty":
            self.checks = None
            return
        self.checks = VerificationSession(self.examples.ledger, replay=True)
        self._release_checks = weakref.finalize(self, self.checks.close)
        if self.frame is not None:
            self._scan()

    def _scan(self) -> None:
        if (self._qr is None and self._confirmation is None
                and self.frame.time_s - self._last_scan >= .45):
            order = self.checkout if self.target == "checkout" else None
            self._qr = self.checks.submit_qr(self.frame, order)
            self._last_scan = self.frame.time_s

    def _show(self, frame: Frame) -> None:
        self.previous, self.frame = self.frame, frame
        self.result = self.vision.analyze(frame, Options(motion=self.kind in {"video", "camera"}))
        self._scan()

    def _next(self) -> None:
        if self._video is None:
            raise ValueError("Select a clip first")
        try:
            self._show(next(self._video))
        except StopIteration:
            self.ended = True
            self._video.close()
            self._video = None
            self._folder.cleanup()
            self._folder = None

    def load(self, key: str, data: bytes, checkout: str, target: str) -> None:
        self.clear()
        suffix = Path(key).suffix.lower()
        if not 0 < len(data) <= MAX_BYTES:
            raise ValueError("Choose a file up to 16 MB")
        if suffix in CLIPS:
            avi = suffix == ".avi" and data[:4] == b"RIFF" and data[8:12] == b"AVI "
            movie = suffix != ".avi" and data[4:8] in {b"ftyp", b"moov", b"wide", b"mdat"}
            if not (avi or movie):
                raise ValueError("Unrecognized video container")
            self.kind = "video"
            self.configure(checkout, target)
            self._folder = TemporaryDirectory()
            path = Path(self._folder.name) / ("clip" + suffix)
            path.write_bytes(data)
            self._video = video_frames(path, self.source)
            self._next()
        elif suffix in {".png", ".jpg", ".jpeg"}:
            self.kind = "image"
            self.configure(checkout, target)
            self._show(decode_image(data, self.source))
        else:
            raise ValueError("Unsupported media")

    def _read(self, number: int) -> None:
        selected = self.frame if self.frame and self.frame.number == number else self.previous
        if selected is None or selected.number != number:
            raise ValueError("Frame expired. Select the current frame.")
        if self._ocr or self._confirmation:
            raise RuntimeError("Analysis pending")
        self._ocr = self.vision.request_ocr(selected)
        self._read_number = number
        self.reading = None
        h, w = selected.bgr.shape[:2]
        scale = min(320 / w, 240 / h)
        self.evidence = jpeg(cv2.resize(selected.bgr, (max(1, round(w*scale)), max(1, round(h*scale)))))

    def _poll(self) -> None:
        if self.checks is None:
            return
        for name in ("_qr", "_confirmation", "_advance"):
            job = getattr(self, name)
            if job is not None and job.done():
                setattr(self, name, None)
                job.result()
        if self._ocr is not None and self._ocr.done() and self._advance is None and self._qr is None:
            job, self._ocr = self._ocr, None
            reading = job.result()
            self.reading = asdict(reading)
            if self._anchor is None:
                self._anchor = monotonic()
            self._advance = self.checks.advance(self._clock())
            self._confirmation = self.checks.submit_confirmation(self.checkout, reading)
        if self._anchor is not None and self._advance is None and self._waiting():
            self._advance = self.checks.advance(self._clock())

    def _clock(self) -> float:
        return self.examples.starts[self.checkout] + monotonic() - self._anchor

    def _waiting(self) -> bool:
        return any(item.outcome == Outcome.WAITING for item in self.checks.snapshot())

    def _decisions(self) -> list[Decision]:
        if self.checks is None:
            return []
        return [d for d in self.checks.snapshot()
                if d.kind != "confirmation" or (self._ocr is None and self._confirmation is None
                                                 and d.capture.number == self._read_number)]

    def handle(self, packet: dict) -> dict:
        action = packet["action"]
        if action == "clear":
            self.clear()
        elif action == "sample":
            key = packet["key"]
            sample = self.examples.samples[key]
            self.load(key, sample.data, sample.checkout, sample.target)
        elif action == "file":
            if len(packet["data"]) > 4*((MAX_BYTES+2)//3):
                raise ValueError("Upload too large")
            self.load("upload"+packet["suffix"], base64.b64decode(packet["data"], validate=True),
                      self.checkout, self.target)
        elif action == "start":
            self.clear()
            self.kind = "camera"
            self.configure(self.checkout, self.target)
        elif action == "frame" and self.kind == "camera":
            self._poll()
            self._show(camera_frame(packet["jpeg"], self.source, self.number, packet["time"]))
            self.number += 1
        elif action == "next":
            self._poll()
            self._next()
        elif action == "settings":
            self.configure(packet["checkout"], packet["target"])
        elif action == "read":
            self._read(packet["number"])
        elif action == "view":
            if packet["view"] not in VIEWS:
                raise ValueError("Unknown view")
            self.view = packet["view"]
        elif action != "poll":
            raise ValueError("Unknown action")
        self._poll()
        reply = {
            "kind": self.kind, "ended": self.ended, "checkout": self.checkout, "target": self.target,
            "decisions": [asdict(item) for item in self._decisions()],
            "reading": self.reading, "readingBusy": bool(self._ocr or self._confirmation),
            "busy": bool(self._ocr or self._qr or self._confirmation or self._advance
                         or (self.checks and self._waiting())),
        }
        if action == "read":
            reply["thumbnail"] = self.evidence
        if self.frame is not None and action in {"sample", "file", "next", "view", "frame"}:
            preview, note = render(self.result, self.view)
            reply.update(preview=preview, note=note, number=self.frame.number, time=self.frame.time_s,
                         objects=[asdict(obj) for obj in self.result.objects])
        return reply
