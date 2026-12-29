"""Generate reproducible, nonpayable checkout scenarios for FinShield AI."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import CLIP_FRAMES, FIXTURE_FPS

LOG = logging.getLogger(__name__)
MERCHANT = "COUNTER-A"
SEED = 7103


def qr_payload(recipient: str, reference: str = "", amount_minor: int = 0) -> str:
    """Encode only a demonstration identifier, never a payment URI."""
    data = {"demo": "finshield-v1", "recipient": recipient}
    if reference:
        data.update(reference=reference, amount_minor=str(amount_minor))
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def qr_tile(payload: str) -> np.ndarray:
    matrix = cv2.QRCodeEncoder_create().encode(payload)
    matrix = cv2.copyMakeBorder(matrix, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(matrix, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)


def save_image(path: Path, pixels: np.ndarray) -> None:
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not write {path.name}")


def receipt(reference: str, amount: int, channel: str, blurred: bool) -> np.ndarray:
    image = np.full((440, 760, 3), (238, 244, 248), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (759, 76), (76, 58, 34), -1)
    lines = [(50, "FINSHIELD  /  " + channel + " SIMULATION"),
             (148, "Payment completed"), (225, f"INR {amount // 100}.{amount % 100:02d}"),
             (297, "Ref: " + reference), (353, "Recipient: " + MERCHANT),
             (410, "DEMO ONLY  /  NO MONEY MOVES")]
    for y, line in lines:
        color = (255, 255, 255) if y == 50 else (42, 45, 48)
        cv2.putText(image, line, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.86, color, 2, cv2.LINE_AA)
    if blurred:
        image[258:311] = cv2.GaussianBlur(image[258:311], (91, 37), 24)
    return image


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ledger_and_labels(directory: Path) -> None:
    scenarios = [
        ("matched", "FS1001", 50000, 50000, 0, "Matched"),
        ("amount_mismatch", "FS1002", 50000, 5000, 0, "Amount mismatch"),
        ("late", "FS1003", 35000, 35000, 5, "Awaiting ledger -> Matched"),
        ("missing", "FS1004", 9000, 9000, None, "Awaiting ledger -> Needs review"),
        ("unreadable", "FS1005", 18000, 18000, 0, "Needs review"),
        ("ambiguous", "FS1006", 9000, 9000, 0, "Needs review"),
        ("status_conflict", "FS1007", 32000, 32000, 0, "Status mismatch"),
    ]
    ledger, labels, orders = [], [], []
    for i, (name, ref, shown, booked, delay, expected) in enumerate(scenarios):
        time_s = i * 20
        channel = "UPI" if i % 2 == 0 else "BANK"
        asset = f"{name}.png"
        save_image(directory / asset, receipt(ref, shown, channel, name == "unreadable"))
        orders.append(dict(checkout=f"C{i+1}", reference=ref, recipient=MERCHANT, amount_minor=booked))
        if delay is not None:
            row = dict(record_id=f"L{i+1}", reference=ref, recipient=MERCHANT, amount_minor=booked,
                       currency="INR", status="declined" if name == "status_conflict" else "completed",
                       available_at_s=time_s + delay)
            ledger.append(row)
            if name == "ambiguous":
                ledger.append(dict(row, record_id="L-duplicate"))
        labels.append(dict(checkout=f"C{i+1}", asset=asset, capture_at_s=time_s, expected=expected))
    save_image(directory / "unreadable_retry.png", receipt("FS1005", 18000, "UPI", False))
    labels.append(dict(checkout="C5", asset="unreadable_retry.png", capture_at_s=82, expected="Matched"))
    write_csv(directory / "ledger.csv", ledger)
    write_csv(directory / "orders.csv", orders)
    write_csv(directory / "observations.csv", sorted(labels, key=lambda x: x["capture_at_s"]))


def transaction_sessions(directory: Path) -> None:
    rng = random.Random(SEED)
    rows = []
    for session in range(12):
        clock = 0
        for idx in range(45):
            held_out = session >= 8
            burst = held_out and 32 <= idx <= 37
            clock += 1 if burst else rng.randint(12, 40)
            large = held_out and idx == 15
            amount = 480000 if large else rng.randint(80, 550) * 100
            label = "large_amount" if large else "burst" if burst else "ordinary"
            rows.append(dict(session=f"S{session:02d}", split="evaluation" if held_out else "train",
                             event_id=f"S{session:02d}-{idx:02d}", at_s=clock, amount_minor=amount,
                             label=label))
    write_csv(directory / "transactions.csv", rows)


def qr_scenes(directory: Path) -> None:
    labels = []
    for name, recipient, ref, amount, expected in [
        ("printed", MERCHANT, "", 0, "Match"), ("printed_substitute", "COUNTER-B", "", 0, "Recipient mismatch"),
        ("checkout", MERCHANT, "FS1001", 50000, "Match"),
        ("checkout_conflict", MERCHANT, "FS1001", 5000, "Amount mismatch"),
    ]:
        payload = qr_payload(recipient, ref, amount)
        save_image(directory / f"{name}.png", qr_tile(payload))
        labels.append(dict(asset=f"{name}.png", counter=MERCHANT, checkout="C1" if ref else "",
                           expected=expected, payload=payload))
    write_csv(directory / "qr_labels.csv", labels)


def counter_clip(directory: Path) -> None:
    """A paper demonstration card traverses a counter with a fixed printed QR."""
    tile = qr_tile(qr_payload(MERCHANT))
    clip = cv2.VideoWriter(str(directory / "counter.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                           FIXTURE_FPS, (640, 480))
    if not clip.isOpened():
        raise OSError("MJPEG video writer unavailable")
    tracks = []
    try:
        for i in range(CLIP_FRAMES):
            frame = np.full((480, 640, 3), (201, 212, 219), dtype=np.uint8)
            h, w = tile.shape
            frame[12:12+h, 12:12+w] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
            x, y = 20 + 12*i, 335
            cv2.rectangle(frame, (x, y), (x+165, y+74), (117, 72, 32), -1)
            cv2.putText(frame, "DEMO CARD", (x+6, y+43), 0, .72, (255, 255, 255), 2)
            tracks.append(dict(frame=i, object_id="card-1", x=x, y=y, width=166, height=75))
            clip.write(frame)
    finally:
        clip.release()
    write_csv(directory / "clip_labels.csv", tracks)


def generate(destination: Path) -> None:
    """Publish the whole set at once. Preserve existing directories on reruns."""
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "dataset"
        folder.mkdir()
        ledger_and_labels(folder)
        transaction_sessions(folder)
        qr_scenes(folder)
        counter_clip(folder)
        folder.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        generate(args.destination)
    except (OSError, cv2.error) as exc:
        parser.exit(1, f"Dataset generation failed: {exc}\n")
    LOG.info("Generated synthetic fixtures in %s", args.destination)


if __name__ == "__main__":
    main()
