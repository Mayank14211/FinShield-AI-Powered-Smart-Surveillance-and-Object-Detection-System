"""One serial worker per counter. Support both wall-clock demos and deterministic replay."""
from __future__ import annotations

import logging
import math
from concurrent.futures import Future
from dataclasses import dataclass, replace
from queue import Empty, Full, Queue
from threading import Lock, Thread
from time import monotonic
from typing import Callable

from finshield.config import LEDGER_WAIT_S
from finshield.fixtures import MERCHANT
from finshield.vision.ocr import Reading
from finshield.vision.preprocessing import Frame

from .checks import Confirmation, Decision, Outcome, check_confirmation, check_qr
from .ledger import RECIPIENT, Ledger

Key = tuple[str, str | None]


@dataclass(frozen=True)
class _Pending:
    observation: Confirmation
    deadline: float


@dataclass(frozen=True)
class _Job:
    action: Callable[[], tuple[Decision, ...]]
    future: Future[tuple[Decision, ...]]


class VerificationSession:
    """The latest verdict per target is authoritative. Returned futures never block submission."""

    def __init__(self, ledger: Ledger, *, counter: str = MERCHANT,
                 wait_s: float = LEDGER_WAIT_S, replay: bool = False) -> None:
        if not RECIPIENT.fullmatch(counter) or not math.isfinite(wait_s) or wait_s <= 0:
            raise ValueError("Invalid counter or waiting period")
        self._ledger = ledger
        self._counter = counter
        self._wait_s = wait_s
        self._replay = replay
        self._now = 0.0
        self._started = monotonic()
        self._pending: dict[str, _Pending] = {}
        self._latest: dict[Key, Decision] = {}
        self._lock = Lock()
        self._closed = False
        self._queue: Queue[_Job | None] = Queue(maxsize=2)
        self._thread = Thread(target=self._run, name="finshield-verify", daemon=True)
        self._thread.start()

    def snapshot(self) -> tuple[Decision, ...]:
        with self._lock:
            return tuple(self._latest.values())

    def alerts(self) -> tuple[Decision, ...]:
        return tuple(d for d in self.snapshot() if d.outcome == Outcome.DISCREPANCY)

    def _enqueue(self, action: Callable[[], tuple[Decision, ...]]) -> Future[tuple[Decision, ...]]:
        job = _Job(action, Future())
        with self._lock:
            if self._closed:
                raise RuntimeError("Verification session closed")
            try:
                self._queue.put_nowait(job)
            except Full as exc:
                raise RuntimeError("Verification queue full") from exc
        return job.future

    def submit_qr(self, frame: Frame, checkout: str | None = None) -> Future[tuple[Decision, ...]]:
        """Omit checkout for the printed sign. Supply it for a checkout QR."""
        snapshot = replace(frame, bgr=frame.bgr.copy())

        def inspect() -> tuple[Decision, ...]:
            result = check_qr(self._ledger, self._counter, snapshot, checkout)
            return self._publish(result)

        return self._enqueue(inspect)

    def submit_confirmation(self, checkout: str, reading: Reading) -> Future[tuple[Decision, ...]]:
        observation = Confirmation.from_reading(reading)
        return self._enqueue(lambda: self._confirm(checkout, observation))

    def advance(self, at_s: float) -> Future[tuple[Decision, ...]]:
        """Move a replay forward and report the pending decisions that changed."""
        if not self._replay:
            raise RuntimeError("Live sessions advance automatically")
        return self._enqueue(lambda: self._advance(at_s))

    def _publish(self, decision: Decision) -> tuple[Decision, ...]:
        key = (decision.kind, decision.checkout)
        with self._lock:
            if self._closed:
                return ()
            old = self._latest.get(key)
            if old and old.capture.source == decision.capture.source:
                if old.capture.number > decision.capture.number:
                    return ()
            if old and replace(old, capture=decision.capture, checked_at_s=0.0) == decision:
                self._latest[key] = replace(old, capture=decision.capture)
                return ()
            decision = replace(decision, checked_at_s=self._now)
            self._latest[key] = decision
            return (decision,)

    def _confirm(self, checkout: str, observation: Confirmation) -> tuple[Decision, ...]:
        with self._lock:
            previous = self._latest.get(("confirmation", checkout))
        if previous and previous.capture.source == observation.capture.source:
            if previous.capture.number >= observation.capture.number:
                return ()
        pending = self._pending.get(checkout)
        deadline = self._now + self._wait_s
        if pending and pending.observation.terms == observation.terms:
            deadline = pending.deadline
        return self._evaluate(checkout, _Pending(observation, deadline))

    def _evaluate(self, checkout: str, item: _Pending) -> tuple[Decision, ...]:
        result = check_confirmation(self._ledger, checkout, item.observation, self._now, item.deadline)
        if result.outcome == Outcome.WAITING:
            self._pending[checkout] = item
        else:
            self._pending.pop(checkout, None)
        return self._publish(result)

    def _advance(self, at_s: float) -> tuple[Decision, ...]:
        if not math.isfinite(at_s) or at_s < self._now:
            raise ValueError("Replay time must be finite and nondecreasing")
        self._now = at_s
        changes = []
        for checkout, item in list(self._pending.items()):
            changes.extend(self._evaluate(checkout, item))
        return tuple(changes)

    def _run(self) -> None:
        try:
            while True:
                timeout = .1 if self._pending and not self._replay else None
                try:
                    job = self._queue.get(timeout=timeout)
                except Empty:
                    self._advance(monotonic() - self._started)
                    continue
                if job is None:
                    return
                if job.future.set_running_or_notify_cancel():
                    try:
                        if not self._replay:
                            self._advance(monotonic() - self._started)
                        job.future.set_result(job.action())
                    except Exception as exc:
                        logging.getLogger(__name__).warning("Verification failed: %s", type(exc).__name__)
                        job.future.set_exception(exc)
                # Release the private QR snapshot before the worker goes idle.
                del job
        finally:
            self._pending.clear()

    def close(self) -> None:
        cancelled = []
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._latest.clear()
            while True:
                try:
                    cancelled.append(self._queue.get_nowait())
                except Empty:
                    break
            self._queue.put_nowait(None)
        for job in cancelled:
            job.future.cancel()

    def __enter__(self) -> VerificationSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
