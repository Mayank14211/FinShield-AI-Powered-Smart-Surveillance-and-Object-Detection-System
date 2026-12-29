# FinShield AI development protocol

Use docs/IMPLEMENTATION_PLAN.md for milestone order and docs/PROGRESS.md for the latest gate. Implement one milestone at a time. Run its acceptance checks and record actual evidence and blockers before advancing. Keep docs/ARCHITECTURE.md aligned with the code.

Use typed Python modules and Pytest. Keep fixture generation, image processing, ledger decisions, model evaluation and UI state separate. Record experimental inputs and dependency versions. Keep generated examples deterministic, maintain independent checkout expectations, and split evaluation data by session.

Only synthetic financial data, inert QR payloads and controlled object-only camera scenes are in scope. Keep live frames in volatile session memory. Report potential indicators with evidence. Include uncertainty and never present a simulated alert as confirmed financial fraud.

Run the complete vision suite in the pinned Docker environment. Keep one vision session per input stream. Test with procedural targets, verify model digests before loading and never log frames or OCR content.

Keep merchant orders independent of decoded QR and OCR observations. Use integer INR minor units and a monotonic simulation clock. Verify delayed, expired and ambiguous cases in addition to matches. Run `python -m finshield.payments.replay` in Docker to reproduce the payment evidence after changes.

Fit anomaly detectors only on ordinary training sessions. Compute each window in arrival order within its session. Keep event IDs, timestamps, split assignments and labels out of model inputs. Run `python -m finshield.anomalies.evaluate` in Docker after detector or fixture changes. Record payment-level errors and first-alert delays for whole bursts.

Keep dashboard media, verification workers and tracking state per Streamlit session. Cache only generated public examples and aggregate model outputs. Test both upload and synthetic live capture with the locked browser script in README.md. Never use a physical camera for automation. Confirm permission handling, capture identity during background work, source changes, independent sessions and cleanup. Record actual browser observations separately from physical laptop benchmarks.
