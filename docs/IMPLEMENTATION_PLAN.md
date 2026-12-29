# Implementation plan

Each gate requires recorded evidence in [Progress](PROGRESS.md). An unsuccessful check keeps the milestone open.

Milestones 1–5 have passed. The integrated dashboard passed the Docker suite and synthetic Chrome checkout tests for both uploads and camera capture. The next gate covers research and measured laptop performance, including a separate physical trial with the full processing workload.

| Gate | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 1. Foundation and feasibility | Repository conventions, locked Python environment, independent synthetic scenarios, browser-to-container probe, hardware measurements | Repeat dataset generation, decode every QR, replay the labeled clip, inspect delayed and ambiguous records, test repeatability and session separation. Build and run Docker. Verify Chromium's synthetic camera round trip, then have the presenter authorize an object-only physical camera trial and see successive processed frames. Test stop and clear. |
| 2. Computer vision | Eight modules for preprocessing, segmentation, HOG and ORB, Haar face detection, YOLO multiclass detection, motion using background subtraction and optical flow, persistent object tracking, and OCR | Inspect labeled still and video outputs through a shared frame API. Use an illustrated or mannequin face for Haar. Demonstrate distinct nonpersonal object classes, tracking continuity, OCR field accuracy and graceful handling of unsupported files. Pin model artifact and verify its checksum before use. |
| 3. Financial verification | Printed and checkout QR comparisons, synthetic merchant ledger, nonblocking verification, reconcilable checkout state | Test matches, field and status conflicts, delayed arrivals, timeouts, unclear and duplicate references, and clearer recaptures. Check idempotent alerts and bounded background work during retries and shutdown. |
| 4. Transaction anomalies | Isolation Forest and a statistical baseline using historical sale amounts and windowed counts | Fit on ordinary training sessions and compare on identical held-out sessions. Publish event and burst metrics, missed cases, false alerts and detection delay. Explain flags using amounts and counts. |
| 5. Integrated dashboard | Shared upload and live processing, tracked objects, automatic QR checks and user-triggered OCR | Run a simulated checkout both ways. Verify responsiveness during background OCR and ledger updates, evidence timestamps, session isolation, error recovery and cleanup. |
| 6. Research and performance | Executable Jupyter and Colab notebooks, comparisons, measured performance and failure analysis | Execute the same fixtures locally and in Colab. Record settings, environment, timings, OCR errors, tracking continuity and false alerts. Run the physical laptop trial with tracking alone and during OCR. Choose performance targets after measurement. |
| 7. Release | Installation, deployment and usage guides, diagrams, licensing inventory, screenshots and demo video | Rebuild in a clean environment, run CI, exercise documented launch paths, review privacy and licenses, and verify all portfolio media depict synthetic data and authorized nonpersonal scenes. |

Record the commit or release and the tested machine at each release gate. Later performance targets and model accuracy remain open until measured.
