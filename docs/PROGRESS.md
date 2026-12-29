# Verification record

## Milestone 1 — passed

Local checkpoint `6be2d22` records the foundation and the presenter's camera acceptance. FinShield now has a deterministic synthetic dataset generator, separate expected orders and timed merchant records, an object-only replay clip, and a loopback Streamlit camera probe. See [the seven gates](IMPLEMENTATION_PLAN.md).

| Check | Observation |
| --- | --- |
| Fixture generation | 19 local files generated. Four QR codes decode to inert project JSON. The 32-frame clip has frame-level object rectangles. Eight training and four evaluation sessions contain 540 synthetic events. |
| Windows host | Intel64 Family 6 Model 154, 8 physical cores and 12 logical processors, 15.7 GiB RAM reported by the host. Native development run used Python 3.10.10, NumPy 1.24.3 and OpenCV 4.10.0. The locked deployment target uses Python 3.11.14. |
| Host microbenchmark | 100 measured repetitions after 10 warmups, processing a synthetic 640 × 480 JPEG to grayscale in memory. [Raw JSON](evidence/m1-host-probe.json) contains the median, 95th percentile and software versions. The sample excludes capture, browser transport, tracking, OCR and ledger work. |
| Docker | Docker Desktop 4.103.0, Linux engine 29.10.2 on a Windows host. The initial image passed nine foundation tests and its HTTP health check. End-to-end browser testing exposed a PyArrow import error. |
| Dependency correction | The first lock selected PyArrow 27, whose binary required NumPy 2. Pinned PyArrow 18.1.0 to retain the tested NumPy and OpenCV versions. |
| Final Pytest runs | Windows native: 11 passed in 3.75 s. Rebuilt locked Docker image: 11 passed in 2.03 s. Includes malformed and oversized frame rejection and checkout timeline regression checks. |
| Browser transport | Headless Chrome 159.0.8154.113 used a synthetic camera. The app returned successive 640-pixel-wide grayscale previews through the Docker backend. First processed result took 1,023.5 ms from Start on the recorded run. Stop cleared the preview and released the video source. [Browser test report](evidence/m1-browser-probe.json). |
| CI | GitHub Actions configuration is present. A hosted GitHub run has not been observed. |
| Physical camera | Passed, verified by the presenter on the object-only laptop webcam trial. The grayscale preview followed the object, the frame count increased, and Stop and clear cleared both previews. No camera imagery was requested for evidence. |

The transport uses the browser camera in a Streamlit component with one request in flight. This avoids forwarding a USB device into a Linux container. A controlled comparison with the full vision and OCR workloads belongs to Milestone 6. The current probe sets no performance target.

## Milestone 2 — passed

On the same laptop, the final Docker run passed **22 tests in 6.82 seconds** using Python 3.11.14, OpenCV 4.10.0 and Tesseract 5.3.0. The Windows Python 3.10.10 run passed 21 in 12.05 seconds and skipped the Tesseract integration test because the native executable was absent. The Docker run executed that test. These durations cover testing and setup. Live performance targets remain deferred.

| Acceptance check | Evidence |
| --- | --- |
| Processing and segmentation | The generated 640 × 480 PNG decoded losslessly, resized to 320 × 240, and produced grayscale and CLAHE outputs. Canny, Otsu and filled contours separated both targets from the background. |
| Descriptors | 3,780 HOG values and 500 ORB keypoints on the labeled still. A flat image returned zero ORB points. |
| Haar | One box at (51, 60), width and height 219 pixels, on the procedural illustration. |
| YOLO and tracking | The clock and stop sign retained distinct IDs across eight MJPEG frames. Minimum intersection over union across 16 boxes was 0.8836. The test also verified both classes through the browser JPEG adapter. |
| Motion | The expected displacement was 12 pixels to the right. Median flow over moving pixels in the card region was 12.001 horizontal and −0.002 vertical pixels on the first transition. The fixed QR region showed no foreground after cleanup. |
| OCR | Reference, amount, recipient and displayed status matched on one UPI still and one encoded banking clip frame. A blurred reference returned no value. A separate delayed-worker test verified frame ownership, continued tracking and rejection of concurrent OCR requests. |
| Browser regression | The updated probe passed with Chrome's synthetic device, three processed frames and a successful stop. [Browser evidence](evidence/m2-browser-probe.json) |

[Inspect the generated views](evidence/m2-views.png). Reproduction commands are in the [README](../README.md).

**Limitations and corrections.** YOLO missed a preliminary stylized bottle drawing. The two-class check uses a clock and stop sign and covers a short, unobstructed trajectory. Optical flow has outliers near textureless edges. The first motion run flagged 172 pixels in a stationary region due to MJPEG artifacts. A 3 × 3 opening suppressed that noise. The container initially denied model access to the service user. The build now grants read access and the checksum test fails closed for changed models.

## Milestone 3 — passed

The payment engine builds on vision checkpoint `9a86b2f`. On the same Windows laptop, the Linux Docker image passed **53 tests in 13.50 seconds** with no skips. This includes all 31 new payment tests. Native Windows passed 30 payment tests in 10.67 seconds and skipped the replay that requires Tesseract. Docker ran the real OCR replay.

The [recorded replay](evidence/m3-replay.json) contains 14 state changes from four generated QR images and eight simulated confirmations. Times are seconds in the scripted scenario. The demonstration uses a configurable ten-second wait, chosen to cover the five-second delayed record.

| Scenario | Observed result |
| --- | --- |
| Printed sign | The registered recipient matched. The substituted sign reported COUNTER-B in place of COUNTER-A. |
| Checkout QR | The expected code matched. The conflicting code showed INR 50.00 against the order's INR 500.00. |
| Payment confirmation | One confirmation matched. The discrepancy showed INR 500.00 against INR 50.00 recorded. A displayed completion also conflicted with a declined record. |
| Record timing | C3 waited at second 40 and matched at 45. C4 waited at 60 and moved to review at 70. |
| Evidence quality | C5 went to review at 80 and matched on recapture at 82. C6 stayed unresolved with two record IDs for the same reference. |
| Worker behavior | Verified automatic rechecking without new frames, stale-frame rejection, repeated alert suppression, bounded backlog and cancellation of queued work on shutdown. |

The demo uses one in-memory ledger per replay and retains only the latest decision for each target in its session. Tests use generated assets.

## Milestone 4 — passed

On the same laptop, the Docker suite passed **70 tests in 18.16 seconds** with no skips. The 17 new anomaly tests also passed on native Windows in 8.70 seconds. The comparison used Docker with Python 3.11.14, NumPy 1.26.4 and scikit-learn 1.7.2. Repeating the comparison reproduced the measured outcomes. [Raw comparative results](evidence/m4-comparison.json)

Both detectors trained on 360 ordinary payments from eight sessions. Four separate sessions supplied the same 152 ordinary payments, four large payments and 24 burst payments for evaluation. The 30-second window allows variation in training counts. A ten-second window would always contain one payment because ordinary gaps start at twelve seconds.

| Held-out measure | Isolation Forest | Tukey baseline |
| --- | ---: | ---: |
| True positives / false negatives | 26 / 2 | 21 / 7 |
| True negatives / false positives | 147 / 5 | 152 / 0 |
| Precision | 83.87% | 100.00% |
| Recall | 92.86% | 75.00% |
| F1 | 88.14% | 85.71% |
| False positive rate | 3.29% | 0.00% |
| Large payments detected | 4 of 4 | 4 of 4 |
| Burst payments detected | 22 of 24 | 17 of 24 |
| Burst episodes detected | 4 of 4 | 4 of 4 |
| First alert delays for S08, S09, S10, S11 | 0, 1, 0, 1 s | 2, 2, 1, 2 s |
| Mean first alert delay | 0.50 s | 1.75 s |

**Interpretation.** At the chosen cutoffs, the forest detected each burst earlier, averaging a 1.25-second lead on the simulation clock. Its five false alerts included two ordinary events with three payments in the window. This count appeared in only eight of 360 training examples. A third false alert involved INR 80, below the observed training minimum of INR 82. The other two were INR 523 and INR 534 with one payment in the window.

**Missed cases.** The forest missed the first payment of S09 and S11 bursts. The baseline triggered on the fourth payment in a rolling window, so it missed one or two early events per burst. Its other trigger was an amount above 77,512.5 minor units. The forest score cutoff was 0.58595121 rounded to eight decimals.

**Limits.** Four scripted bursts share the same timing pattern. The methods use different cutoff policies and the false alert rates differ. These findings describe this simulation at those settings. First-alert delays measure event time. Hardware latency belongs to Milestone 6.

## Milestone 5 — passed

This checkpoint integrates the engines from `6254ddd` in the local Streamlit dashboard. The final locked Linux Docker run on the Windows laptop passed **75 tests in 27.25 seconds** with no skips. The payment replay also exited successfully. [Chrome acceptance report](evidence/m5-browser.json) · [Synthetic dashboard screenshot](evidence/m5-dashboard.png)

| Check | Observed result |
| --- | --- |
| Shared pipeline | All 11 layer choices rendered while retaining detection identities. A combined checkout upload matched both the printed QR and all four OCR fields. The receipt crop resolved interference from the adjacent QR sign. |
| Background processing | With OCR and verification deliberately held open in turn, subsequent camera frames retained the same tracked objects. The result identified the original frame at 1.2 seconds. Clearing during an active read discarded its late result. |
| Upload workflow | Chrome recovered from an invalid PNG and matched C1. A checkout QR with a conflicting amount raised a potential discrepancy. The AVI advanced one frame and then played. The Docker test verified temporary clip removal on clear. |
| Camera workflow | Chrome 159.0.8154.113 recovered from simulated permission denial and returned successive 640-pixel-wide previews with its fake device. A generated canvas stream then matched the printed sign and presented the C3 receipt for manual OCR. |
| Delayed confirmation | The captured evidence was frame 4 at 5.29 s. The preview advanced from frame 7 while awaiting the ledger to frame 13 when matched with L3. Times in the report refer to source frames. |
| Isolation and cleanup | A separate browser context started with no confirmation while the first retained its match. Stop ended the synthetic video track, cleared the preview, thumbnail and OCR text, and required renewed consent. Desktop and narrow layouts were inspected at 1366 and 390 px. |
| Transaction evidence | The dashboard catalog contained all 180 held-out payments, 31 forest flags and 21 statistical flags. Chrome filtered S11 and opened detector evidence. These sessions are independent of the payment verification stream. |

The first source-switch test found that a pending QR selection could be dropped when moving from an uploaded clip to the camera. The component now resends the selected settings after a clear. The final run passed that transition. CI generates fresh synthetic upload fixtures in Docker and exercises the same browser script.

**CI correction.** [The first push](https://github.com/Mayank14211/FinShield-AI-Powered-Smart-Surveillance-and-Object-Detection-System/actions/runs/52534886485) passed all 75 tests in 14.95 seconds. Fixture generation succeeded, but Docker Compose copy could not read the tmpfs directory on the runner. The browser step now streams a tar archive from inside the container. Local extraction returned 19 files and the transferred AVI decoded all 32 frames.

**Limits.** These tests used generated imagery and simulated camera sources. The physical Milestone 1 trial covered the grayscale probe only. Processing speed depends on the hardware and browser round trip. The integrated physical trial, latency study and target selection remain open for Milestone 6. The dashboard retains only current session evidence and makes no fraud determination.
