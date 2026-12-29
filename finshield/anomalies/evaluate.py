"""Compare two frozen detectors on an identical held-out sequence of synthetic payments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import sklearn

from finshield.config import FOREST_CONTAMINATION, FOREST_SEED, FOREST_TREES, PAYMENT_WINDOW_S
from finshield.fixtures import transaction_sessions

from .detectors import Detectors
from .events import Dataset, Payment, load_dataset


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _episodes(data: Dataset, flags: set[str]) -> list[dict]:
    """Each uninterrupted run of burst labels within one session counts once."""
    sessions: dict[str, list[Payment]] = defaultdict(list)
    for row in data.evaluation:
        sessions[row.payment.session].append(row.payment)
    results = []
    for payments in sessions.values():
        for label, group in groupby(payments, key=lambda payment: data.labels[payment.event_id]):
            if label != "burst":
                continue
            events = list(group)
            first = next((event for event in events if event.event_id in flags), None)
            results.append({
                "start": events[0].event_id,
                "end": events[-1].event_id,
                "first_alert": first.event_id if first else None,
                "delay_s": first.at_s - events[0].at_s if first else None,
            })
    return results


def metrics(data: Dataset, flags: set[str]) -> dict:
    ordinary = {key for key, label in data.labels.items() if label == "ordinary"}
    large = {key for key, label in data.labels.items() if label == "large_amount"}
    bursts = {key for key, label in data.labels.items() if label == "burst"}
    positives = large | bursts
    hits = len(flags & positives)
    false_alerts = flags & ordinary
    episodes = _episodes(data, flags)
    delays = [item["delay_s"] for item in episodes if item["delay_s"] is not None]
    return {
        "true_positives": hits,
        "true_negatives": len(ordinary - flags),
        "false_positives": len(false_alerts),
        "false_negatives": len(positives - flags),
        "precision": _rate(hits, len(flags)),
        "recall": _rate(hits, len(positives)),
        "f1": _rate(2 * hits, len(flags) + len(positives)),
        "false_positive_rate": _rate(len(false_alerts), len(ordinary)),
        "false_alert_ids": sorted(false_alerts),
        "missed_event_ids": sorted(positives - flags),
        "large_amount_hits": len(large & flags),
        "large_amount_total": len(large),
        "burst_payment_hits": len(bursts & flags),
        "burst_payment_total": len(bursts),
        "burst_episodes_detected": len(delays),
        "burst_episodes_total": len(episodes),
        "mean_first_alert_delay_s": mean(delays) if delays else None,
        "burst_episodes": episodes,
    }


def evaluate(path: Path) -> dict:
    data = load_dataset(path)
    models = Detectors(data.training)
    scores = models.score(data.evaluation)
    forest = {item.event_id for item in scores if item.forest_flag}
    baseline = {item.event_id for item in scores if item.baseline_flag}
    # Keep all positives and false alerts traceable to their original synthetic rows.
    details = []
    for row, score in zip(data.evaluation, scores, strict=True):
        label = data.labels[score.event_id]
        if label == "ordinary" and not (score.forest_flag or score.baseline_flag):
            continue
        details.append({
            "id": score.event_id, "label": label, "at_s": row.payment.at_s,
            "amount_minor": row.payment.amount_minor, "count": row.count,
            "forest_score": round(score.forest_score, 8), "forest_flag": score.forest_flag,
            "baseline_flag": score.baseline_flag, "above_fence": list(score.upper_outliers),
        })
    return {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "input": {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "training_sessions": sorted({row.payment.session for row in data.training}),
            "evaluation_sessions": sorted({row.payment.session for row in data.evaluation}),
            "training_events": len(data.training), "evaluation_events": len(scores),
            "window_s": PAYMENT_WINDOW_S,
            "amount_range_minor": list(models.amount_range), "count_range": list(models.count_range),
            "training_count_frequency": {str(k): v for k, v in sorted(models.count_frequency.items())},
        },
        "isolation_forest": {
            "seed": FOREST_SEED, "trees": FOREST_TREES, "contamination": FOREST_CONTAMINATION,
            "threshold": round(models.forest_threshold, 8),
            "metrics": metrics(data, forest),
        },
        "tukey_baseline": {
            "upper_fence_amount_minor": models.fences[0], "upper_fence_count": models.fences[1],
            "metrics": metrics(data, baseline),
        },
        "labeled_anomalies_and_false_alerts": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transactions", nargs="?", type=Path, help="Generated transactions.csv")
    args = parser.parse_args()
    try:
        if args.transactions:
            report = evaluate(args.transactions)
        else:
            with TemporaryDirectory() as folder:
                transaction_sessions(Path(folder))
                report = evaluate(Path(folder) / "transactions.csv")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Could not evaluate the synthetic sessions: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
