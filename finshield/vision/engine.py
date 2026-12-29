"""One analysis session per ordered input stream."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass

from .detection import Detection, ObjectDetector
from .faces import FaceDetector
from .features import Features, describe
from .motion import Motion, MotionDetector
from .ocr import OcrWorker, Reading
from .preprocessing import Frame, Prepared, prepare
from .segmentation import Segmentation, segment
from .tracking import Tracker


@dataclass(frozen=True)
class Analysis:
    source: str
    number: int
    time_s: float
    image: Prepared
    objects: list[Detection]
    motion: Motion | None
    segmentation: Segmentation | None
    features: Features | None
    faces: list[tuple[int, int, int, int]] | None


@dataclass(frozen=True)
class Options:
    max_side: int = 960
    motion: bool = False
    segmentation: bool = False
    features: bool = False
    faces: bool = False


class VisionSession:
    """Keep tracking active. Extra views may be switched on per frame."""
    def __init__(self) -> None:
        self._objects = ObjectDetector()
        self._faces: FaceDetector | None = None
        self._ocr = OcrWorker()
        self._closed = False
        self.reset()

    def reset(self) -> None:
        self._tracker = Tracker()
        self._motion: MotionDetector | None = None
        self._source: str | None = None
        self._number = -1
        self._shape: tuple[int, ...] | None = None

    def analyze(self, frame: Frame, options: Options = Options()) -> Analysis:
        if self._closed:
            raise RuntimeError("Session closed")
        image = prepare(frame, options.max_side)
        if (frame.source != self._source or frame.number <= self._number
                or self._shape != image.gray.shape):
            self.reset()
        objects = self._tracker.update(self._objects.detect(image.bgr), frame.number)
        self._source = frame.source
        self._number = frame.number
        self._shape = image.gray.shape
        if options.faces and self._faces is None:
            self._faces = FaceDetector()
        if options.motion:
            if self._motion is None:
                self._motion = MotionDetector()
        else:
            self._motion = None
        return Analysis(
            frame.source, frame.number, frame.time_s, image, objects,
            self._motion.update(image.gray) if self._motion else None,
            segment(image.gray) if options.segmentation else None,
            describe(image.gray) if options.features else None,
            self._faces.detect(image.gray) if options.faces and self._faces else None,
        )

    def request_ocr(self, frame: Frame) -> Future[Reading]:
        return self._ocr.submit(frame)

    def discard_ocr(self) -> None:
        """Detach a previous selection without waiting on its subprocess."""
        self._ocr.close()
        self._ocr = OcrWorker()

    def close(self) -> None:
        self._closed = True
        self._ocr.close()
        self.reset()

    def __enter__(self) -> VisionSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
