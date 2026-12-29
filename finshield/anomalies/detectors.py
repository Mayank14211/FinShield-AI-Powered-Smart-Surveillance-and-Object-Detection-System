"""Fit a joint Isolation Forest and an upper-fence reference on identical inputs."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.ensemble import IsolationForest

from finshield.config import FOREST_CONTAMINATION, FOREST_SEED, FOREST_TREES, PAYMENT_WINDOW_S

from .events import Observation


def _matrix(rows: Sequence[Observation]) -> np.ndarray:
    return np.array([(row.payment.amount_minor, row.count) for row in rows], dtype=np.float64)


@dataclass(frozen=True)
class Assessment:
    event_id: str
    forest_score: float
    forest_flag: bool
    baseline_flag: bool
    upper_outliers: tuple[str, ...]
    context: str


def _inr(minor: int) -> str:
    return f"{minor // 100}.{minor % 100:02d}"


class Detectors:
    """Fit once per training history. Stream or batch score without refitting."""

    def __init__(self, training: Sequence[Observation]) -> None:
        if len(training) < 2:
            raise ValueError("At least two training events required")
        data = _matrix(training)
        self.forest = IsolationForest(
            n_estimators=FOREST_TREES,
            random_state=FOREST_SEED,
            contamination=FOREST_CONTAMINATION,
            n_jobs=1,
        ).fit(data)
        self.forest_threshold = float(-self.forest.offset_)
        q1, q3 = np.percentile(data, [25, 75], axis=0)
        self.fences = tuple(float(value) for value in q3 + 1.5 * (q3 - q1))
        self.amount_range = (int(data[:, 0].min()), int(data[:, 0].max()))
        self.count_range = (int(data[:, 1].min()), int(data[:, 1].max()))
        self.count_frequency = Counter(row.count for row in training)
        self.training_size = len(training)
        logging.getLogger(__name__).info("Fitted both detectors on %d ordinary payments", len(training))

    def score(self, observations: Sequence[Observation]) -> list[Assessment]:
        if not observations:
            return []
        # Negation makes larger scores more unusual. Compare before rounding for display.
        scores = -self.forest.score_samples(_matrix(observations))
        results = []
        for row, score in zip(observations, scores, strict=True):
            amount = row.payment.amount_minor
            outside = []
            if amount > self.fences[0]:
                outside.append("amount_minor")
            if row.count > self.fences[1]:
                outside.append("count")
            context = (
                f"INR {_inr(amount)} against training range "
                f"{_inr(self.amount_range[0])}–{_inr(self.amount_range[1])}. "
                f"{row.count} payments in {PAYMENT_WINDOW_S}s against training range "
                f"{self.count_range[0]}–{self.count_range[1]}. "
                f"This count occurred in {self.count_frequency[row.count]} of "
                f"{self.training_size} training observations. "
                f"Forest score {score:.4f}, alert threshold {self.forest_threshold:.4f}."
            )
            results.append(Assessment(
                event_id=row.payment.event_id,
                forest_score=float(score),
                forest_flag=bool(score > self.forest_threshold),
                baseline_flag=bool(outside),
                upper_outliers=tuple(outside),
                context=context,
            ))
        return results
