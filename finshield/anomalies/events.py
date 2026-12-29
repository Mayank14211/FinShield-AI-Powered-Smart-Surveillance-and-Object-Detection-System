"""Read the generated transaction stream and compute causal payment counts."""
from __future__ import annotations

import csv
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from finshield.config import PAYMENT_WINDOW_S


@dataclass(frozen=True)
class Payment:
    session: str
    event_id: str
    at_s: int
    amount_minor: int

    def __post_init__(self) -> None:
        if not re.fullmatch(r"S[0-9]+", self.session) or not re.fullmatch(
            self.session + r"-[0-9]+", self.event_id
        ):
            raise ValueError("Expected synthetic session and event identifiers")
        if type(self.at_s) is not int or self.at_s < 0:
            raise ValueError("Expected a nonnegative integer timestamp")
        if type(self.amount_minor) is not int or not 0 < self.amount_minor < 10**11:
            raise ValueError("Expected a positive amount in INR minor units")


@dataclass(frozen=True)
class Observation:
    payment: Payment
    count: int


class PaymentWindow:
    """One counter session. Count arrivals in (t - window, t], including this event."""

    def __init__(self, session: str) -> None:
        self.session = session
        self._times: deque[int] = deque()
        self._seen: set[str] = set()

    def observe(self, payment: Payment) -> Observation:
        if payment.session != self.session:
            raise ValueError("Unexpected counter session")
        if payment.event_id in self._seen:
            raise ValueError("Duplicate payment event")
        if self._times and payment.at_s < self._times[-1]:
            raise ValueError("Out-of-order payment event")
        while self._times and self._times[0] <= payment.at_s - PAYMENT_WINDOW_S:
            self._times.popleft()
        self._times.append(payment.at_s)
        self._seen.add(payment.event_id)
        return Observation(payment, len(self._times))


@dataclass(frozen=True)
class Dataset:
    training: list[Observation]
    evaluation: list[Observation]
    labels: dict[str, str]


def load_dataset(path: Path) -> Dataset:
    """Keep all labels and identifiers out of the detector feature matrix."""
    windows: dict[str, PaymentWindow] = {}
    partitions: dict[str, str] = {}
    training, evaluation, labels = [], [], {}
    fields = {"session", "split", "event_id", "at_s", "amount_minor", "label"}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        if set(reader.fieldnames or ()) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError("Unexpected transaction columns")
        for row in reader:
            if None in row or not all(row.values()):
                raise ValueError("Incomplete transaction row")
            session, split, label = row["session"], row["split"], row["label"]
            if split not in {"train", "evaluation"} or label not in {"ordinary", "large_amount", "burst"}:
                raise ValueError("Unknown split or transaction label")
            if partitions.setdefault(session, split) != split:
                raise ValueError("Session spans training and evaluation")
            if split == "train" and label != "ordinary":
                raise ValueError("Only ordinary training sessions are allowed")
            payment = Payment(session, row["event_id"], int(row["at_s"]), int(row["amount_minor"]))
            if session not in windows:
                windows[session] = PaymentWindow(session)
            observation = windows[session].observe(payment)
            if split == "train":
                training.append(observation)
            else:
                evaluation.append(observation)
                labels[payment.event_id] = label
    if len(training) < 2 or not evaluation:
        raise ValueError("Expected training history and held-out payments")
    return Dataset(training, evaluation, labels)
