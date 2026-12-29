"""Acceptance checks use only generated, nonpersonal fixtures."""
import base64
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from finshield.fixtures import counter_clip, receipt
from finshield.probe import camera_frame
from finshield.vision import ocr
from finshield.vision.detection import Detection, ObjectDetector
from finshield.vision.engine import Options, VisionSession
from finshield.vision.features import describe
from finshield.vision.preprocessing import Frame, decode_image, prepare, video_frames
from finshield.vision.tracking import Tracker, overlap
from finshield.vision_targets import illustrated_face, objects


@pytest.fixture(scope="module")
def session():
    with VisionSession() as active:
        yield active


def test_unsupported_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        decode_image(b"\x89PNG incomplete", "image")
    with pytest.raises(ValueError):
        Frame("frame", 0, 0, np.zeros((16, 16)))
    with pytest.raises(ValueError):
        list(video_frames(tmp_path / "clip.txt", "clip"))
    with pytest.raises(ValueError):
        list(video_frames(tmp_path / "absent.avi", "clip"))


@pytest.mark.regression
def test_verify_before_loading(tmp_path: Path) -> None:
    path = tmp_path / "bad.onnx"
    with pytest.raises(RuntimeError, match="Missing"):
        ObjectDetector(path)
    path.write_bytes(b"untrusted")
    with pytest.raises(RuntimeError, match="Checksum"):
        ObjectDetector(path)


def test_flat_background_has_no_orb_points() -> None:
    features = describe(np.full((160, 160), 125, np.uint8))
    assert features.points.shape == (0, 2)
    assert features.orb.shape == (0, 32)
    assert np.all(features.hog == 0)


@pytest.mark.integration
def test_still_views(session: VisionSession) -> None:
    pixels = objects()
    data = cv2.imencode(".png", pixels)[1].tobytes()
    frame = decode_image(data, "still")
    assert np.array_equal(frame.bgr, pixels)
    assert prepare(frame, 320).bgr.shape == (240, 320, 3)
    result = session.analyze(frame, Options(segmentation=True, features=True))
    assert np.array_equal(result.image.gray, cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY))
    assert np.any(result.image.gray != result.image.enhanced)
    mask = result.segmentation
    assert np.count_nonzero(mask.edges) > 100
    assert set(np.unique(mask.threshold)) == {0, 255}
    assert mask.objects[220, 155] == mask.objects[210, 465] == 255
    assert mask.objects[5, 5] == 0
    assert result.features.hog.shape == (3780,)
    assert np.linalg.norm(result.features.hog) > 0
    assert len(result.features.points) > 10
    assert result.features.orb.shape == (len(result.features.points), 32)
    print("ORB points", len(result.features.points), "HOG length", result.features.hog.size)


@pytest.mark.integration
def test_browser_frame_reaches_shared_detector(session: VisionSession) -> None:
    packet = base64.b64encode(cv2.imencode(".jpg", objects())[1]).decode("ascii")
    result = session.analyze(camera_frame(packet, "camera", 51, 6.25))
    assert (result.source, result.number, result.time_s) == ("camera", 51, 6.25)
    assert {"clock", "stop sign"} <= {d.label for d in result.objects}


@pytest.mark.integration
def test_haar_illustration(session: VisionSession) -> None:
    result = session.analyze(Frame("drawing", 0, 0, illustrated_face()), Options(faces=True))
    assert any(overlap((55, 42, 210, 246), box) > .6 for box in result.faces)
    print("Illustrated target", result.faces)


@pytest.mark.integration
def test_two_class_tracking_on_clip(session: VisionSession, tmp_path: Path) -> None:
    path = tmp_path / "clock.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (640, 480))
    assert writer.isOpened()
    try:
        for offset in range(0, 64, 8):
            writer.write(objects(offset))
    finally:
        writer.release()
    ids = set()
    matches = []
    for frame in video_frames(path, "clock"):
        result = session.analyze(frame)
        observed = {item.label: item for item in result.objects}
        ids.add((observed["clock"].track_id, observed["stop sign"].track_id))
        matches.extend([overlap(observed["clock"].box, (43 + frame.number*8, 108, 225, 225)),
                        overlap(observed["stop sign"].box, (388, 98, 205, 205))])
    assert len(matches) == 16 and min(matches) > .7
    assert len(ids) == 1 and len(set(next(iter(ids)))) == 2
    print("Eight-frame clip IDs", sorted(ids), "minimum IoU", round(min(matches), 4))


@pytest.mark.integration
def test_foreground_direction_and_stream_reset(session: VisionSession, tmp_path: Path) -> None:
    counter_clip(tmp_path)
    frames = video_frames(tmp_path / "counter.avi", "card")
    options = Options(motion=True)
    start = session.analyze(next(frames), options)
    assert not start.motion.foreground.any()
    movement = session.analyze(next(frames), options).motion
    assert np.count_nonzero(movement.foreground[335:410, 20:200]) > 500
    assert not movement.foreground[:220].any()
    flow = movement.flow[350:390, 22:169]
    moving = flow[np.linalg.norm(flow, axis=2) > 2]
    assert len(moving) > 100
    dx, dy = np.median(moving, axis=0)
    print("Card median displacement", float(dx), float(dy))
    assert abs(dx - 12) < 2 and abs(dy) < 2
    frames.close()
    reset = session.analyze(Frame("another", 2, 0.25, objects()), options)
    assert not reset.motion.flow.any() and not reset.motion.foreground.any()


def test_tracker_handles_gaps_and_class_changes() -> None:
    tracker = Tracker()
    card = Detection("book", .9, (0, 0, 100, 100))
    first = tracker.update([card], 0)[0]
    assert tracker.update([card], 3)[0].track_id == first.track_id
    assert tracker.update([card], 7)[0].track_id != first.track_id
    different = Detection("clock", .9, card.box)
    pair = tracker.update([card, different], 8)
    assert pair[0].track_id != pair[1].track_id


@pytest.mark.regression
def test_ocr_does_not_block_or_reuse_camera_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = threading.Event(), threading.Event()
    def wait_for_frame(source: str, number: int, time_s: float, snapshot: np.ndarray) -> int:
        started.set()
        assert release.wait(10)
        return int(snapshot[0, 0, 0])

    monkeypatch.setattr(ocr, "_read", wait_for_frame)
    with VisionSession() as live:
        image = objects()
        frame = Frame("webcam", 0, 0, image)
        original = int(image[0, 0, 0])
        before = live.analyze(frame)
        read = live.request_ocr(frame)
        try:
            assert started.wait(3)
            image.fill(0)
            with pytest.raises(RuntimeError, match="already running"):
                live.request_ocr(frame)
            after = live.analyze(Frame("webcam", 1, .1, objects(8)))
            assert not read.done()
            assert {d.track_id for d in before.objects} == {d.track_id for d in after.objects}
        finally:
            release.set()
        assert read.result(timeout=5) == original
    with pytest.raises(RuntimeError, match="closed"):
        live.request_ocr(frame)


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Native Tesseract missing. Run Docker suite.")
def test_ocr_on_still_and_encoded_video(session: VisionSession, tmp_path: Path) -> None:
    image = receipt("FS1001", 50000, "UPI", False)
    still = decode_image(cv2.imencode(".png", image)[1].tobytes(), "receipt")
    path = tmp_path / "bank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (760, 440))
    assert writer.isOpened()
    try:
        writer.write(image)
        writer.write(receipt("FS1002", 50000, "BANK", False))
    finally:
        writer.release()
    selected = list(video_frames(path, "bank"))[1]
    for frame, expected in [(still, "FS1001"), (selected, "FS1002")]:
        reading = session.request_ocr(frame).result(timeout=15)
        assert (reading.source, reading.number, reading.time_s) == (frame.source, frame.number, frame.time_s)
        assert reading.reference == expected
        assert reading.amount_minor == 50000
        assert reading.recipient == "COUNTER-A"
        assert reading.status == "COMPLETED"
    unclear = Frame("blurred", 0, 0, receipt("FS1005", 18000, "UPI", True))
    assert session.request_ocr(unclear).result(timeout=15).reference is None
