"""Generate public demonstration material once, independently of browser sessions."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from finshield.anomalies.detectors import Detectors
from finshield.anomalies.events import load_dataset
from finshield.fixtures import MERCHANT, generate, qr_payload, qr_tile
from finshield.payments import Ledger
from finshield.vision_targets import illustrated_face, objects


def counter_scene() -> bytes:
    """A nonpayable printed sign and confirmation in a single staged counter view."""
    canvas = Image.new("RGB", (1080, 610), "#172b33")
    draw = ImageDraw.Draw(canvas)
    for x in range(0, 1080, 22):
        for y in range(0, 610, 22):
            draw.point((x, y), "#517079")

    def label(x: int, y: int, text: str, size: int, color: str, bold: bool = False) -> None:
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            try:
                font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
            except OSError:
                font = ImageFont.load_default(size=size)
        draw.text((x, y), text, fill=color, font=font, anchor="mm")

    dark = "#142939"
    draw.rounded_rectangle((112, 54, 586, 551), 24, fill="#fafbf9")
    draw.ellipse((318, 95, 380, 157), fill="#d3f6e9")
    draw.line([(336, 125), (345, 134), (363, 115)], fill="#007c5b", width=6)
    label(349, 195, "Payment completed", 28, dark)
    label(349, 262, "INR 500.00", 53, dark, True)
    for x in range(151, 551, 14):
        draw.line((x, 316, x+7, 316), fill="#9eafb7", width=2)
    label(349, 369, "Ref: FS1001", 27, dark)
    label(349, 419, "Recipient: COUNTER-A", 26, dark)
    label(349, 496, "UPI SIMULATION", 19, "#546775", True)

    draw.rounded_rectangle((644, 110, 966, 493), 18, fill="#ffffff")
    tile = Image.fromarray(qr_tile(qr_payload(MERCHANT))).resize((284, 284), Image.Resampling.NEAREST)
    canvas.paste(tile, (663, 132))
    draw.rounded_rectangle((644, 413, 966, 493), 18, fill="#a3ead1")
    draw.rectangle((644, 413, 966, 439), fill="#a3ead1")
    label(805, 453, "DEMO QR", 23, dark, True)
    return cv2.imencode(".png", cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))[1].tobytes()


@dataclass(frozen=True)
class Example:
    title: str
    checkout: str
    target: str
    data: bytes


class Examples:
    def __init__(self) -> None:
        self.samples = {"counter.png": Example("Counter checkout", "C1", "printed", counter_scene())}
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "fixtures"
            generate(folder)
            self.ledger = Ledger(folder)
            self.starts: dict[str, int] = {}
            with (folder / "observations.csv").open(newline="") as file:
                for row in csv.DictReader(file):
                    key, checkout = row["asset"], row["checkout"]
                    self.starts.setdefault(checkout, int(row["capture_at_s"]))
                    title = checkout + " · " + Path(key).stem.replace("_", " ").capitalize()
                    self.samples[key] = Example(title, checkout, "printed", (folder / key).read_bytes())
            for key, title, target in [
                ("printed.png", "Printed QR", "printed"),
                ("printed_substitute.png", "Substituted sign", "printed"),
                ("checkout.png", "Checkout QR", "checkout"),
                ("checkout_conflict.png", "Checkout QR · amount conflict", "checkout"),
                ("counter.avi", "Moving card · video", "printed"),
            ]:
                self.samples[key] = Example(title, "C1", target, (folder / key).read_bytes())
            data = load_dataset(folder / "transactions.csv")

        for name, title, pixels in [("objects.png", "Clock and sign", objects()),
                                    ("face.png", "Illustrated face", illustrated_face())]:
            self.samples[name] = Example(title, "C1", "printed", cv2.imencode(".png", pixels)[1].tobytes())
        models = Detectors(data.training)
        self.sessions: dict[str, list[dict]] = {}
        for row, result in zip(data.evaluation, models.score(data.evaluation), strict=True):
            event = dict(asdict(result), at_s=row.payment.at_s, amount=row.payment.amount_minor,
                         count=row.count)
            self.sessions.setdefault(row.payment.session, []).append(event)

    def catalog(self) -> dict:
        return {
            "orders": {key: asdict(self.ledger.order(key)) for key in self.starts},
            "examples": {key: item.title for key, item in self.samples.items()},
            "sessions": self.sessions,
        }
