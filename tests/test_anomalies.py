"""Causality, split integrity and comparative results on controlled sessions."""
from pathlib import Path

import pytest

from finshield.anomalies.detectors import Detectors
from finshield.anomalies.evaluate import evaluate, metrics
from finshield.anomalies.events import Dataset, Payment, PaymentWindow, load_dataset
from finshield.fixtures import transaction_sessions


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("sessions")
    transaction_sessions(folder)
    return folder / "transactions.csv"


def test_count_includes_current_event_and_excludes_left_boundary() -> None:
    window = PaymentWindow("S01")
    rows = [window.observe(Payment("S01", f"S01-{i}", at_s, 500))
            for i, at_s in enumerate([0, 0, 29, 30, 31, 61])]
    assert [row.count for row in rows] == [1, 2, 3, 2, 3, 1]


@pytest.mark.regression
def test_invalid_retry_cannot_change_window() -> None:
    window = PaymentWindow("S00")
    event = Payment("S00", "S00-0", 25, 41500)
    window.observe(event)
    with pytest.raises(ValueError, match="Duplicate"):
        window.observe(Payment("S00", event.event_id, 99, 41500))
    with pytest.raises(ValueError, match="Out-of-order"):
        window.observe(Payment("S00", "S00-1", 12, 41500))
    with pytest.raises(ValueError, match="session"):
        window.observe(Payment("S01", "S01-1", 30, 41500))
    assert window.observe(Payment("S00", "S00-1", 26, 41500)).count == 2


@pytest.mark.parametrize(("old", "new"), [
    ("S00,train,S00-00", "S00,evaluation,S00-00"),
    ("ordinary", "burst"),
    ("S00-00", "S00-01"),
    ("S00-00", "S01-00"),
    ("amount_minor", "amount"),
    ("evaluation", "unknown"),
    ("large_amount", "other"),
])
def test_corrupted_sessions_cannot_enter_comparison(
    sample: Path, tmp_path: Path, old: str, new: str
) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(sample.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize("amount", [-1, 0, 1.5, True])
def test_invalid_minor_units(amount: int) -> None:
    with pytest.raises(ValueError, match="amount"):
        Payment("S00", "S00-00", 2, amount)


def test_held_out_prefix_is_independent_of_future_events_and_labels(sample: Path, tmp_path: Path) -> None:
    original = load_dataset(sample)
    path = tmp_path / "replay.csv"
    lines = sample.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]).replace("large_amount", "ordinary"))
    changed = load_dataset(path)
    assert changed.training == original.training
    assert changed.evaluation == original.evaluation[:-1]
    assert changed.labels != original.labels
    detector = Detectors(original.training)
    before = detector.score(original.evaluation)
    assert before[:-1] == detector.score(changed.evaluation)
    assert before[15] == detector.score([original.evaluation[15]])[0]
    assert before[15].upper_outliers == ("amount_minor",)
    assert "4800.00" in before[15].context
    assert "30s" in before[15].context
    assert "8 of 360" in next(item.context for item in before if item.event_id == "S10-03")
    assert detector.score([]) == []


def test_tukey_fences_use_strict_upper_tail_only() -> None:
    window = PaymentWindow("S00")
    training = [window.observe(Payment("S00", f"S00-{i}", i * 40, 1000)) for i in range(10)]
    models = Detectors(training)
    assert models.fences == (1000, 1)
    case = PaymentWindow("S01")
    observed = [case.observe(Payment("S01", f"S01-{i}", i, amount))
                for i, amount in enumerate([1000, 900, 1100])]
    scores = models.score(observed)
    assert [score.upper_outliers for score in scores] == [(), ("count",), ("amount_minor", "count")]
    assert [score.baseline_flag for score in scores] == [False, True, True]


def test_episode_metrics_count_misses_and_measure_first_hit_only() -> None:
    window = PaymentWindow("S01")
    events = [window.observe(Payment("S01", f"S01-{i}", i * 2, 200))
              for i in range(6)]
    labels = dict(zip([row.payment.event_id for row in events],
                      ["burst", "burst", "burst", "ordinary", "burst", "burst"], strict=True))
    data = Dataset([], events, labels)
    result = metrics(data, {"S01-1", "S01-2", "S01-3"})
    assert result["burst_episodes_detected"] == 1
    assert result["burst_episodes_total"] == 2
    assert result["mean_first_alert_delay_s"] == 2
    assert result["burst_episodes"][1]["delay_s"] is None
    assert result["false_alert_ids"] == ["S01-3"]
    assert result["true_positives"] == 2
    assert result["false_negatives"] == 3
    assert result["precision"] == .666667
    assert result["recall"] == .4
    missed = metrics(data, set())
    assert missed["mean_first_alert_delay_s"] is None
    assert missed["precision"] is None


@pytest.mark.integration
def test_comparison_on_identical_held_out_sessions(sample: Path) -> None:
    report = evaluate(sample)
    assert report == evaluate(sample)
    cohort = report["input"]
    assert (cohort["training_events"], cohort["evaluation_events"]) == (360, 180)
    assert set(cohort["training_sessions"]).isdisjoint(cohort["evaluation_sessions"])
    assert cohort["count_range"] == [1, 3]
    assert cohort["training_count_frequency"] == {"1": 145, "2": 207, "3": 8}
    assert cohort["amount_range_minor"] == [8200, 55000]
    forest = report["isolation_forest"]["metrics"]
    baseline = report["tukey_baseline"]["metrics"]
    for result in (forest, baseline):
        assert result["large_amount_hits"] == result["large_amount_total"] == 4
        assert result["burst_episodes_detected"] == result["burst_episodes_total"] == 4
        assert result["true_negatives"] + result["false_positives"] == 152
        assert result["true_positives"] + result["false_negatives"] == 28
        assert result["false_negatives"] == len(result["missed_event_ids"])
    assert (forest["burst_payment_hits"], forest["false_positives"]) == (22, 5)
    assert (baseline["burst_payment_hits"], baseline["false_positives"]) == (17, 0)
    assert forest["mean_first_alert_delay_s"] == .5
    assert baseline["mean_first_alert_delay_s"] == 1.75
