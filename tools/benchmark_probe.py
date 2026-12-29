"""Measure synthetic JPEG processing only. Never opens a camera."""
import argparse
import base64
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from finshield.probe import process_frame


def measure() -> dict:
    rng = np.random.default_rng(7103)
    pixels = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 65])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    sample = base64.b64encode(jpeg).decode("ascii")
    for _ in range(10):
        process_frame(sample)
    durations = []
    for _ in range(100):
        start = time.perf_counter_ns()
        process_frame(sample)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return dict(workload="One synthetic 640x480 JPEG to grayscale JPEG in memory",
                samples=len(durations), warmup=10, python=platform.python_version(),
                opencv=cv2.__version__, numpy=np.__version__, system=platform.platform(),
                processor=platform.processor(), median_ms=round(statistics.median(durations), 3),
                p95_ms=round(float(np.percentile(durations, 95)), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    path = parser.parse_args().report
    output = json.dumps(measure(), indent=2)
    print(output)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
