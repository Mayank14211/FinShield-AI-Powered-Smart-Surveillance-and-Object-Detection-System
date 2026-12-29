"""Tests for synthetic payment reconciliation, timing and worker lifecycle."""
from dataclasses import replace
from pathlib import Path
import shutil
import threading
import time

import cv2
import numpy as np
import pytest

from finshield.fixtures import counter_clip, ledger_and_labels, qr_payload, qr_scenes, qr_tile
from finshield.payments import Ledger, Outcome, VerificationSession
from finshield.payments.checks import Difference
from finshield.payments.replay import replay
from finshield.vision.ocr import Reading
from finshield.vision.preprocessing import Frame, video_frames


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    ledger_and_labels(tmp_path)
    qr_scenes(tmp_path)
    return tmp_path


@pytest.fixture
def ledger(dataset: Path) -> Ledger:
    return Ledger(dataset)


def reading(**fields: object) -> Reading:
    return replace(Reading("counter", 1, .25, "discard this text", "FS1001",
                           50000, "COUNTER-A", "COMPLETED"), **fields)


def qr_frame(payload: str, number: int = 0) -> Frame:
    return Frame("camera", number, number / 8, cv2.cvtColor(qr_tile(payload), cv2.COLOR_GRAY2BGR))


def test_ledger_is_time_scoped_and_independent_of_labels(dataset: Path) -> None:
    (dataset / "observations.csv").write_text("unused")
    ledger = Ledger(dataset)
    assert ledger.order("C3").amount_minor == 35000
    assert not ledger.visible("FS1003", 44.99)
    assert ledger.visible("FS1003", 45)[0].record_id == "L3"
    assert len(ledger.visible("FS1006", 100)) == 2
    with pytest.raises(ValueError, match="Unknown"):
        ledger.order("C99")


@pytest.mark.parametrize(("filename", "old", "new"), [
    ("ledger.csv", ",INR,", ",USD,"),
    ("ledger.csv", "L2,", "L1,"),
    ("ledger.csv", ",completed,0", ",completed,nan"),
    ("ledger.csv", ",completed,", ",unexpected,"),
    ("orders.csv", "C2,", "C1,"),
    ("orders.csv", "FS1002", "FS1001"),
    ("orders.csv", "50000", "-5"),
    ("orders.csv", "amount_minor", "amount"),
])
def test_malformed_ledger_is_rejected(dataset: Path, filename: str, old: str, new: str) -> None:
    path = dataset / filename
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        Ledger(dataset)


@pytest.mark.integration
def test_qr_on_a_video_frame(ledger: Ledger, dataset: Path) -> None:
    counter_clip(dataset)
    frames = video_frames(dataset / "counter.avi", "clip")
    with VerificationSession(ledger) as session:
        result, = session.submit_qr(next(frames)).result(timeout=5)
        frames.close()
        assert result.outcome == Outcome.MATCHED
        assert result.kind == "printed_qr"


@pytest.mark.regression
def test_qr_uses_independent_order_and_deduplicates(ledger: Ledger) -> None:
    wrong = qr_payload("COUNTER-B", "FS1002", 5000)
    with VerificationSession(ledger) as session:
        result, = session.submit_qr(qr_frame(wrong), "C1").result(timeout=5)
        assert result.outcome == Outcome.DISCREPANCY
        assert {diff.field for diff in result.differences} == {"reference", "recipient", "amount_minor"}
        assert session.submit_qr(qr_frame(wrong, 1), "C1").result(timeout=5) == ()
        assert len(session.alerts()) == 1
        assert session.alerts()[0].capture.number == 1
        good = qr_frame(qr_payload("COUNTER-A", "FS1001", 50000), 2)
        fixed, = session.submit_qr(good, "C1").result(timeout=5)
        assert fixed.outcome == Outcome.MATCHED
        assert not session.submit_qr(qr_frame(wrong), "C1").result(timeout=5)
        assert not session.alerts()


@pytest.mark.parametrize("payload", [
    "unsupported", "[]", '{"demo":"other","recipient":"COUNTER-A"}',
    '{"demo":"finshield-v1","recipient":"COUNTER-B","recipient":"COUNTER-A"}',
    '{"demo":"finshield-v1","recipient":"COUNTER-A","extra":"field"}',
    qr_payload("COUNTER-A", "FS1001", 50000),
])
def test_bad_or_wrong_type_qr_needs_review(ledger: Ledger, payload: str) -> None:
    with VerificationSession(ledger) as session:
        result, = session.submit_qr(qr_frame(payload)).result(timeout=5)
        assert result.outcome == Outcome.REVIEW
        assert payload not in repr(result)


def test_blank_frame_and_printed_code_in_checkout_mode(ledger: Ledger) -> None:
    with VerificationSession(ledger) as session:
        blank = Frame("blank", 0, 0, np.zeros((240, 320, 3), np.uint8))
        result, = session.submit_qr(blank).result(timeout=5)
        assert result.outcome == Outcome.REVIEW
        result, = session.submit_qr(qr_frame(qr_payload("COUNTER-A")), "C1").result(timeout=5)
        assert result.outcome == Outcome.REVIEW


@pytest.mark.parametrize("fields", [
    {"reference": None}, {"amount_minor": None}, {"status": None}, {"recipient": None},
    {"reference": "unknown"}, {"status": "PENDING"},
])
def test_incomplete_or_pending_confirmation_cannot_match(ledger: Ledger, fields: dict) -> None:
    with VerificationSession(ledger) as session:
        result, = session.submit_confirmation("C1", reading(**fields)).result(timeout=3)
        assert result.outcome == Outcome.REVIEW
        assert not session.alerts()
        assert "discard this text" not in repr(result)


def test_different_sale_and_recipient_conflicts(ledger: Ledger) -> None:
    with VerificationSession(ledger) as session:
        result, = session.submit_confirmation("C2", reading(recipient="COUNTER-B")).result(timeout=3)
        assert result.outcome == Outcome.DISCREPANCY
        assert Difference("recipient", "COUNTER-A", "COUNTER-B", "ledger") in result.differences
        assert Difference("reference", "FS1002", "FS1001", "order") in result.differences
        assert result.record_ids == ("L1",)


@pytest.mark.regression
def test_retries_do_not_extend_wait_or_overwrite_newer_read(ledger: Ledger) -> None:
    late = reading(reference="FS1003", amount_minor=35000)
    with VerificationSession(ledger, replay=True, wait_s=4) as session:
        session.advance(40).result(timeout=3)
        pending, = session.submit_confirmation("C3", late).result(timeout=3)
        assert pending.outcome == Outcome.WAITING
        session.advance(43).result(timeout=3)
        assert session.submit_confirmation("C3", replace(late, number=2)).result(timeout=3) == ()
        expired, = session.advance(46).result(timeout=3)
        assert expired.outcome == Outcome.REVIEW
        fresh, = session.submit_confirmation("C3", replace(late, number=3)).result(timeout=3)
        assert fresh.outcome == Outcome.MATCHED
        assert not session.submit_confirmation("C3", late).result(timeout=3)
        assert session.snapshot() == (fresh,)
        with pytest.raises(ValueError):
            session.advance(39).result(timeout=3)


def test_recapture_cancels_prior_pending_lookup(ledger: Ledger) -> None:
    with VerificationSession(ledger, replay=True) as session:
        session.advance(40).result(timeout=3)
        session.submit_confirmation("C3", reading(reference="FS1003")).result(timeout=3)
        latest, = session.submit_confirmation("C3", reading(number=2, reference=None)).result(timeout=3)
        assert latest.outcome == Outcome.REVIEW
        assert not session.advance(50).result(timeout=3)
        assert session.snapshot() == (latest,)


def test_pending_ledger_status_times_out(dataset: Path) -> None:
    path = dataset / "ledger.csv"
    path.write_text(path.read_text().replace("completed,0", "pending,0"))
    with VerificationSession(Ledger(dataset), replay=True) as session:
        pending, = session.submit_confirmation("C1", reading()).result(timeout=3)
        assert pending.outcome == Outcome.WAITING
        result, = session.advance(10).result(timeout=3)
        assert result.outcome == Outcome.REVIEW and result.record_ids == ("L1",)


def test_live_recheck_runs_without_new_frames(dataset: Path) -> None:
    path = dataset / "ledger.csv"
    path.write_text(path.read_text().replace("completed,0", "completed,0.5"))
    with VerificationSession(Ledger(dataset), wait_s=3) as session:
        first, = session.submit_confirmation("C1", reading()).result(timeout=3)
        assert first.outcome == Outcome.WAITING
        limit = time.monotonic() + 3
        while session.snapshot()[0].outcome == Outcome.WAITING and time.monotonic() < limit:
            time.sleep(.02)
        final, = session.snapshot()
        assert final.outcome == Outcome.MATCHED
        assert final.capture == first.capture


@pytest.mark.regression
def test_nonblocking_bounded_work_and_shutdown(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = threading.Event(), threading.Event()
    original = ledger.visible

    def slow_lookup(reference: str, at_s: float):
        started.set()
        assert release.wait(5)
        return original(reference, at_s)

    monkeypatch.setattr(ledger, "visible", slow_lookup)
    with VerificationSession(ledger) as session:
        running = session.submit_confirmation("C1", reading())
        try:
            assert started.wait(2)
            queued = [session.submit_confirmation("C1", reading()) for _ in range(2)]
            with pytest.raises(RuntimeError, match="full"):
                session.submit_confirmation("C1", reading())
            session.close()
            assert all(job.cancelled() for job in queued)
            assert not running.done()
            with pytest.raises(RuntimeError, match="closed"):
                session.submit_confirmation("C1", reading())
        finally:
            release.set()
        assert running.result(timeout=3) == ()
        assert session.snapshot() == ()


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Use the Docker image for real OCR")
def test_replay_matches_scripted_evidence(dataset: Path) -> None:
    decisions = replay(dataset)
    assert len(decisions) == 14
    assert [(item.capture.source, item.checked_at_s, item.outcome) for item in decisions] == [
        ("printed.png", 0, Outcome.MATCHED),
        ("printed_substitute.png", 0, Outcome.DISCREPANCY),
        ("checkout.png", 0, Outcome.MATCHED),
        ("checkout_conflict.png", 0, Outcome.DISCREPANCY),
        ("matched.png", 0, Outcome.MATCHED),
        ("amount_mismatch.png", 20, Outcome.DISCREPANCY),
        ("late.png", 40, Outcome.WAITING),
        ("late.png", 45, Outcome.MATCHED),
        ("missing.png", 60, Outcome.WAITING),
        ("missing.png", 70, Outcome.REVIEW),
        ("unreadable.png", 80, Outcome.REVIEW),
        ("unreadable_retry.png", 82, Outcome.MATCHED),
        ("ambiguous.png", 100, Outcome.REVIEW),
        ("status_conflict.png", 120, Outcome.DISCREPANCY),
    ]
    assert decisions[5].differences == (Difference("amount_minor", 5000, 50000, "ledger"),)
    assert decisions[6].capture == decisions[7].capture
    assert decisions[10].checkout == decisions[11].checkout == "C5"
    assert len(decisions[12].record_ids) == 2
    assert decisions[13].differences == (Difference("status", "declined", "completed", "ledger"),)
