"""Read the synthetic orders and merchant events independently of visual labels."""
from __future__ import annotations

import csv
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

REFERENCE = re.compile(r"FS[0-9]{4}")
RECIPIENT = re.compile(r"COUNTER-[A-Z]")
AMOUNT = re.compile(r"[1-9][0-9]{0,10}")
STATUSES = {"pending", "completed", "declined"}


@dataclass(frozen=True)
class Terms:
    reference: str
    recipient: str
    amount_minor: int


@dataclass(frozen=True)
class Entry:
    record_id: str
    terms: Terms
    status: str
    available_at_s: float


def _rows(path: Path, fields: set[str]) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if set(reader.fieldnames or ()) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            if None in row or not all(row.values()):
                raise ValueError(f"Malformed row in {path.name}")
            yield row


def parse_terms(row: dict[str, str]) -> Terms:
    if not (REFERENCE.fullmatch(row["reference"]) and RECIPIENT.fullmatch(row["recipient"])
            and AMOUNT.fullmatch(row["amount_minor"])):
        raise ValueError("Invalid synthetic payment fields")
    return Terms(row["reference"], row["recipient"], int(row["amount_minor"]))


class Ledger:
    """Read-only replay data. Separate record IDs may intentionally share a reference."""

    def __init__(self, directory: Path) -> None:
        self._orders: dict[str, Terms] = {}
        self._events: dict[str, list[Entry]] = {}
        shared = {"reference", "recipient", "amount_minor"}
        seen_references = set()
        for row in _rows(directory / "orders.csv", shared | {"checkout"}):
            checkout = row["checkout"]
            terms = parse_terms(row)
            if not re.fullmatch(r"C[0-9]+", checkout) or checkout in self._orders:
                raise ValueError("Invalid or duplicate checkout")
            if terms.reference in seen_references:
                raise ValueError("Orders require distinct references")
            self._orders[checkout] = terms
            seen_references.add(terms.reference)
        if not self._orders:
            raise ValueError("Missing checkout orders")

        fields = shared | {"record_id", "status", "currency", "available_at_s"}
        seen_ids = set()
        for row in _rows(directory / "ledger.csv", fields):
            record_id = row["record_id"]
            if not re.fullmatch(r"L[-a-zA-Z0-9]{1,32}", record_id) or record_id in seen_ids:
                raise ValueError("Invalid or duplicate ledger record ID")
            if row["currency"] != "INR" or row["status"] not in STATUSES:
                raise ValueError("Unsupported currency or ledger status")
            instant = float(row["available_at_s"])
            if not math.isfinite(instant) or instant < 0:
                raise ValueError("Invalid ledger arrival time")
            terms = parse_terms(row)
            entry = Entry(record_id, terms, row["status"], instant)
            self._events.setdefault(terms.reference, []).append(entry)
            seen_ids.add(record_id)
        logging.getLogger(__name__).info("Loaded %d orders and %d synthetic events",
                                         len(self._orders), len(seen_ids))

    def order(self, checkout: str) -> Terms:
        if checkout not in self._orders:
            raise ValueError("Unknown synthetic checkout")
        return self._orders[checkout]

    def visible(self, reference: str, at_s: float) -> tuple[Entry, ...]:
        return tuple(event for event in self._events.get(reference, ())
                     if event.available_at_s <= at_s)
