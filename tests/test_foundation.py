import base64
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from finshield.config import CLIP_FRAMES
from finshield.fixtures import generate
from finshield.probe import process_frame


def rows(folder: Path, name: str) -> list[dict[str, str]]:
    with (folder / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("counter") / "examples"
    generate(path)
    return path


@pytest.mark.integration
def test_qr_assets_decode_to_inert_demo_labels(dataset: Path) -> None:
    for row in rows(dataset, "qr_labels.csv"):
        value, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.imread(str(dataset / row["asset"])))
        assert value == row["payload"]
        assert json.loads(value)["demo"] == "finshield-v1"
        assert "://" not in value and "@" not in value


def test_clip_has_labels_and_motion(dataset: Path) -> None:
    capture = cv2.VideoCapture(str(dataset / "counter.avi"))
    frames = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frames.append(frame)
    finally:
        capture.release()
    labels = rows(dataset, "clip_labels.csv")
    assert len(frames) == len(labels) == CLIP_FRAMES
    assert frames[0].shape == (480, 640, 3)
    assert np.mean(cv2.absdiff(frames[0], frames[-1])) > 1


@pytest.mark.regression
def test_delayed_and_missing_records_remain_distinct(dataset: Path) -> None:
    ledger = rows(dataset, "ledger.csv")
    observations = rows(dataset, "observations.csv")
    delayed = next(item for item in observations if item["asset"] == "late.png")
    arrival = next(row for row in ledger if row["reference"] == "FS1003")
    assert int(arrival["available_at_s"]) - int(delayed["capture_at_s"]) == 5
    assert all(row["reference"] != "FS1004" for row in ledger)
    assert sum(row["reference"] == "FS1006" for row in ledger) == 2
    assert all((dataset / obs["asset"]).is_file() for obs in observations)


def test_sessions_do_not_leak_evaluation_events(dataset: Path) -> None:
    events = rows(dataset, "transactions.csv")
    training = [e for e in events if e["split"] == "train"]
    evaluation = [e for e in events if e["split"] == "evaluation"]
    assert {e["label"] for e in training} == {"ordinary"}
    assert {e["label"] for e in evaluation} == {"ordinary", "burst", "large_amount"}
    assert {e["session"] for e in training}.isdisjoint(e["session"] for e in evaluation)


@pytest.mark.regression
def test_repeatable_generation_and_existing_directory(dataset: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    generate(other)
    def hashes(directory: Path) -> dict[str, str]:
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in directory.iterdir()}
    assert hashes(dataset) == hashes(other)
    with pytest.raises(FileExistsError):
        generate(other)
    assert hashes(dataset) == hashes(other)


@pytest.mark.parametrize("value", ["", "xx!", "0"*350000], ids=["empty", "invalid-base64", "oversize"])
def test_invalid_frames_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        process_frame(value)


def test_camera_pipeline_returns_grayscale() -> None:
    frame = np.full((100, 100, 3), (200, 120, 70), dtype=np.uint8)
    ok, packet = cv2.imencode(".jpg", frame)
    assert ok
    raw = base64.b64decode(process_frame(base64.b64encode(packet).decode("ascii")))
    result = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert result.shape == (100, 100)


def test_small_file_with_oversize_dimensions_is_rejected() -> None:
    ok, jpeg = cv2.imencode(".jpg", np.zeros((481, 640), dtype=np.uint8))
    assert ok
    with pytest.raises(ValueError, match="bounded JPEG"):
        process_frame(base64.b64encode(jpeg).decode("ascii"))


@pytest.mark.integration
def test_scripted_checkout_replay(dataset: Path) -> None:
    def replay() -> list[tuple[int, str, str]]:
        captures = [(int(row["capture_at_s"]), "image", row["asset"])
                    for row in rows(dataset, "observations.csv")]
        arrivals = [(int(row["available_at_s"]), "ledger", row["record_id"])
                    for row in rows(dataset, "ledger.csv")]
        return sorted(captures + arrivals)

    events = replay()
    assert events == replay()
    assert events.index((40, "image", "late.png")) < events.index((45, "ledger", "L3"))
    assert events.index((80, "image", "unreadable.png")) < events.index((82, "image", "unreadable_retry.png"))
