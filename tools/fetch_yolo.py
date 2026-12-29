"""Explicit native install. Docker verifies the same artifact at build time."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from finshield.vision.models import YOLO_PATH, YOLO_SHA256, verify

URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"


def install() -> None:
    if YOLO_PATH.exists():
        verify(YOLO_PATH, YOLO_SHA256)
        return
    YOLO_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=YOLO_PATH.parent) as folder:
        staged = Path(folder) / YOLO_PATH.name
        with urlopen(URL, timeout=60) as response:
            staged.write_bytes(response.read(4_000_000))
        verify(staged, YOLO_SHA256)
        staged.replace(YOLO_PATH)


if __name__ == "__main__":
    install()
