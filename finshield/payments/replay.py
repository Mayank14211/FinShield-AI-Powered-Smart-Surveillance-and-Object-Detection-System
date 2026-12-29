"""Replay synthetic checkout media through the real QR, OCR and ledger paths."""
import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from finshield.config import LEDGER_WAIT_S
from finshield.fixtures import ledger_and_labels, qr_scenes
from finshield.vision.ocr import OcrWorker
from finshield.vision.preprocessing import decode_image

from .checks import Decision
from .ledger import Ledger
from .session import VerificationSession


def replay(directory: Path) -> list[Decision]:
    """Use observation times and target IDs only. Labels are reserved for tests."""
    changes = []
    ocr = OcrWorker()
    try:
        with VerificationSession(Ledger(directory), replay=True) as session:
            with (directory / "qr_labels.csv").open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    name = row["asset"]
                    frame = decode_image((directory / name).read_bytes(), name)
                    changes.extend(session.submit_qr(frame, row["checkout"] or None).result(timeout=5))
            with (directory / "observations.csv").open(newline="", encoding="utf-8") as file:
                observations = list(csv.DictReader(file))
            # Include the scripted arrival and deadline even when no new image appears.
            timeline = {float(row["capture_at_s"]) for row in observations}
            with (directory / "ledger.csv").open(newline="", encoding="utf-8") as file:
                timeline.update(float(row["available_at_s"]) for row in csv.DictReader(file))
            timeline.update(float(row["capture_at_s"]) + LEDGER_WAIT_S for row in observations)
            for second in sorted(timeline):
                changes.extend(session.advance(second).result(timeout=5))
                for row in observations:
                    if float(row["capture_at_s"]) != second:
                        continue
                    name = row["asset"]
                    frame = decode_image((directory / name).read_bytes(), name)
                    reading = ocr.submit(frame).result(timeout=15)
                    changes.extend(session.submit_confirmation(row["checkout"], reading).result(timeout=5))
    finally:
        ocr.close()
    return changes


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        ledger_and_labels(directory)
        qr_scenes(directory)
        print(json.dumps([asdict(item) for item in replay(directory)], indent=2))
