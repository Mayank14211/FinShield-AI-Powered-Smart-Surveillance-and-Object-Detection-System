"""Load only explicitly installed and verified model artifacts."""
import hashlib
import logging
from pathlib import Path

YOLO_PATH = Path(__file__).resolve().parents[2] / "build" / "yolov5n.onnx"
YOLO_SHA256 = "04f0e55c26f58d17145b36045780fe1250d5bd2187543e11568e5141d05b3262"
HAAR_SHA256 = "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0"


def verify(path: Path, expected: str) -> None:
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise RuntimeError(f"Missing or inaccessible model: {path.name}") from exc
    if actual != expected:
        raise RuntimeError(f"Checksum mismatch for {path.name}")
    logging.getLogger(__name__).info("Verified model %s", path.name)
