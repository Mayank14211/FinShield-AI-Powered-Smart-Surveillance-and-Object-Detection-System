"""Deterministic comparisons for one controlled counter. All amounts are INR minor units."""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

import cv2

from finshield.vision.ocr import Reading
from finshield.vision.preprocessing import Frame

from .ledger import RECIPIENT, REFERENCE, STATUSES, Ledger, Terms, parse_terms


class Outcome(str, Enum):
    MATCHED = "Matched"
    DISCREPANCY = "Potential discrepancy"
    WAITING = "Awaiting ledger"
    REVIEW = "Needs review"


@dataclass(frozen=True)
class Capture:
    source: str
    number: int
    time_s: float


@dataclass(frozen=True)
class Difference:
    field: str
    expected: str | int
    observed: str | int
    compared_with: str


@dataclass(frozen=True)
class Decision:
    kind: str
    checkout: str | None
    capture: Capture
    outcome: Outcome
    reason: str
    differences: tuple[Difference, ...] = ()
    record_ids: tuple[str, ...] = ()
    checked_at_s: float = 0.0


@dataclass(frozen=True)
class Confirmation:
    capture: Capture
    terms: Terms | None
    status: str | None

    @classmethod
    def from_reading(cls, reading: Reading) -> Confirmation:
        # Discard raw OCR text before putting the observation in the worker queue.
        capture = Capture(reading.source, reading.number, reading.time_s)
        if not (REFERENCE.fullmatch(reading.reference or "")
                and RECIPIENT.fullmatch(reading.recipient or "")
                and type(reading.amount_minor) is int and 0 < reading.amount_minor < 10**11
                and reading.status and reading.status.lower() in STATUSES):
            return cls(capture, None, None)
        terms = Terms(reading.reference, reading.recipient, reading.amount_minor)
        return cls(capture, terms, reading.status.lower())


def _differences(expected: Terms, observed: Terms, basis: str) -> list[Difference]:
    fields = ("reference", "recipient", "amount_minor")
    return [Difference(field, getattr(expected, field), getattr(observed, field), basis)
            for field in fields if getattr(expected, field) != getattr(observed, field)]


def _unique_strings(items: list[tuple[str, object]]) -> dict[str, str]:
    result = {}
    for key, value in items:
        if key in result or not isinstance(value, str):
            raise ValueError("Unsupported demo field")
        result[key] = value
    return result


def _decode(frame: Frame) -> dict[str, str]:
    ok, payloads, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(frame.bgr)
    if not ok or len(payloads) != 1 or len(payloads[0]) > 256:
        raise ValueError("Expected one readable QR")
    data = json.loads(payloads[0], object_pairs_hook=_unique_strings)
    if not isinstance(data, dict) or data.get("demo") != "finshield-v1":
        raise ValueError("Unknown QR format")
    return data


def check_qr(ledger: Ledger, counter: str, frame: Frame, checkout: str | None) -> Decision:
    """The caller specifies which target is in view independently of the payload."""
    capture = Capture(frame.source, frame.number, frame.time_s)
    kind = "printed_qr" if checkout is None else "checkout_qr"
    order = ledger.order(checkout) if checkout is not None else None
    differences = []
    try:
        data = _decode(frame)
        if order is None:
            if set(data) != {"demo", "recipient"} or not RECIPIENT.fullmatch(data["recipient"]):
                raise ValueError("Expected a printed counter QR")
            if counter != data["recipient"]:
                differences.append(Difference("recipient", counter, data["recipient"], "counter"))
        else:
            if set(data) != {"demo", "recipient", "reference", "amount_minor"}:
                raise ValueError("Expected a checkout QR")
            differences = _differences(order, parse_terms(data), "order")
    except (ValueError, cv2.error):
        return Decision(kind, checkout, capture, Outcome.REVIEW,
                        "Capture one clear FinShield demo QR of the selected type.")
    if differences:
        return Decision(kind, checkout, capture, Outcome.DISCREPANCY,
                        "Possible QR substitution. Compare the highlighted fields.", tuple(differences))
    return Decision(kind, checkout, capture, Outcome.MATCHED, "QR matches the selected target.")


def check_confirmation(ledger: Ledger, checkout: str, observation: Confirmation,
                       now: float, deadline: float) -> Decision:
    order = ledger.order(checkout)
    capture = observation.capture
    terms = observation.terms
    if terms is None:
        return Decision("confirmation", checkout, capture, Outcome.REVIEW,
                        "Incomplete or unclear payment fields. Capture a clearer frame.")

    # A single jump in replay time must yield the same result as incremental checks.
    entries = ledger.visible(terms.reference, min(now, deadline))
    ids = tuple(row.record_id for row in entries)
    if len(entries) > 1:
        return Decision("confirmation", checkout, capture, Outcome.REVIEW,
                        "Multiple merchant records share this reference.", record_ids=ids)
    if not entries or entries[0].status == "pending":
        if now >= deadline:
            return Decision("confirmation", checkout, capture, Outcome.REVIEW,
                            "Wait expired without a unique final merchant record.", record_ids=ids)
        return Decision("confirmation", checkout, capture, Outcome.WAITING,
                        "Merchant status pending." if entries else "Waiting for the merchant record.",
                        record_ids=ids)

    entry = entries[0]
    differences = _differences(entry.terms, terms, "ledger")
    if order != entry.terms:
        differences.extend(_differences(order, terms, "order"))
    if observation.status == "pending":
        return Decision("confirmation", checkout, capture, Outcome.REVIEW,
                        "The displayed payment is still pending. Capture a final status.", record_ids=ids)
    if observation.status != entry.status:
        differences.append(Difference("status", entry.status, observation.status, "ledger"))
    if differences:
        return Decision("confirmation", checkout, capture, Outcome.DISCREPANCY,
                        "Displayed payment conflicts with the merchant record or selected order.",
                        tuple(differences), ids)
    if entry.status != "completed":
        return Decision("confirmation", checkout, capture, Outcome.REVIEW,
                        "The merchant recorded a declined payment.", record_ids=ids)
    return Decision("confirmation", checkout, capture, Outcome.MATCHED,
                    "Completed payment agrees with the order and merchant record.", record_ids=ids)
