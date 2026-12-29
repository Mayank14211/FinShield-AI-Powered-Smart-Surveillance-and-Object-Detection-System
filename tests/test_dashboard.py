"""Integrated counter acceptance for synthetic uploads and browser frames."""
import base64
import shutil
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import cv2
import pytest

from finshield.dashboard.examples import Examples
from finshield.dashboard.monitor import Monitor
from finshield.dashboard.views import VIEWS, jpeg
from finshield.payments import Outcome
from finshield.payments import session as verification
from finshield.vision import ocr
from finshield.vision_targets import objects


@pytest.fixture(scope="module")
def examples() -> Examples:
    return Examples()


@pytest.fixture
def monitor(examples: Examples):
    instance = Monitor(examples)
    yield instance
    instance.clear()


def settled(monitor: Monitor) -> dict:
    deadline = monotonic() + 15
    while monotonic() < deadline:
        response = monitor.handle({"action": "poll"})
        if not response["busy"]:
            return response
        sleep(.01)
    pytest.fail("Background checks did not finish")


def test_shared_catalog(examples: Examples) -> None:
    catalog = examples.catalog()
    assert set(catalog["sessions"]) == {"S08", "S09", "S10", "S11"}
    events = [item for rows in catalog["sessions"].values() for item in rows]
    assert len(events) == 180
    assert sum(row["forest_flag"] for row in events) == 31
    assert sum(row["baseline_flag"] for row in events) == 21
    assert catalog["orders"]["C1"]["amount_minor"] == 50000


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Tesseract runs in Docker")
def test_combined_counter_upload(monitor: Monitor, examples: Examples) -> None:
    data = base64.b64encode(examples.samples["counter.png"].data).decode()
    monitor.handle({"action": "file", "suffix": ".png", "data": data})
    first = settled(monitor)
    assert first["reading"] is None and len(first["decisions"]) == 1
    assert first["decisions"][0]["outcome"] == Outcome.MATCHED
    assert monitor.handle({"action": "read", "number": 0})["thumbnail"]
    reply = settled(monitor)
    read = reply["reading"]
    assert (read["reference"], read["amount_minor"], read["recipient"], read["status"]) == (
        "FS1001", 50000, "COUNTER-A", "COMPLETED")
    assert len(reply["decisions"]) == 2
    assert all(item["outcome"] == Outcome.MATCHED for item in reply["decisions"])
    reset = monitor.handle({"action": "settings", "checkout": "C2", "target": "checkout"})
    assert reset["reading"] is None and monitor.evidence is None
    assert settled(monitor)["decisions"][0]["outcome"] == Outcome.REVIEW


def test_layers_and_clip_cleanup(monitor: Monitor) -> None:
    image = monitor.handle({"action": "sample", "key": "objects.png"})
    assert len(image["objects"]) >= 2
    for view in VIEWS:
        layer = monitor.handle({"action": "view", "view": view})
        assert layer["preview"] and layer["objects"] == image["objects"]
    monitor.handle({"action": "sample", "key": "counter.avi"})
    path = monitor._folder.name
    step = monitor.handle({"action": "next"})
    assert step["time"] == .125 and step["number"] == 1
    assert monitor.result.motion is not None
    monitor.clear()
    assert not Path(path).exists() and monitor.frame is None and monitor.previous is None


def test_tracking_continues_during_ocr_and_verification(monitor: Monitor, monkeypatch) -> None:
    entered, release, checking, verified = Event(), Event(), Event(), Event()
    original = verification.check_confirmation

    def slow_read(source, number, time_s, pixels):
        entered.set()
        assert release.wait(10)
        return ocr.Reading(source, number, time_s, "simulated", "FS1001", 50000,
                           "COUNTER-A", "COMPLETED")

    def slow_check(*args):
        checking.set()
        assert verified.wait(10)
        return original(*args)

    monkeypatch.setattr(ocr, "_read", slow_read)
    monkeypatch.setattr(verification, "check_confirmation", slow_check)
    monitor.handle({"action": "start"})
    frame = jpeg(cv2.resize(objects(), (640, 480)))

    def camera(t: float) -> dict:
        return monitor.handle({"action": "frame", "jpeg": frame, "time": t})

    try:
        first = camera(1.2)
        second = camera(1.3)
        assert first["objects"] and first["objects"] == second["objects"]
        monitor.handle({"action": "read", "number": 0})
        assert entered.wait(2)
        assert camera(1.4)["readingBusy"]
        release.set()
        deadline = monotonic() + 5
        while not checking.wait(.01) and monotonic() < deadline:
            monitor.handle({"action": "poll"})
        assert checking.is_set()
        assert camera(1.5)["objects"] == first["objects"]
    finally:
        release.set()
        verified.set()
    reply = settled(monitor)
    decision = next(d for d in reply["decisions"] if d["kind"] == "confirmation")
    assert decision["capture"]["time_s"] == 1.2 and decision["capture"]["number"] == 0
    assert decision["outcome"] == Outcome.MATCHED
    with pytest.raises(ValueError, match="expired"):
        monitor.handle({"action": "read", "number": 0})


def test_clear_during_read(monitor: Monitor, monkeypatch) -> None:
    started, finish = Event(), Event()

    def delayed(*args):
        started.set()
        assert finish.wait(5)
        return ocr.Reading(*args[:3], "old", None, None, None, None)

    monkeypatch.setattr(ocr, "_read", delayed)
    monitor.handle({"action": "sample", "key": "matched.png"})
    monitor.handle({"action": "read", "number": 0})
    job = monitor._ocr
    assert started.wait(2)
    try:
        reply = monitor.handle({"action": "clear"})
        assert not reply["busy"] and not reply["decisions"] and monitor.evidence is None
    finally:
        finish.set()
    job.result(timeout=2)
    monitor.handle({"action": "sample", "key": "printed_substitute.png"})
    fresh = settled(monitor)
    assert fresh["reading"] is None
    assert fresh["decisions"][0]["outcome"] == Outcome.DISCREPANCY
