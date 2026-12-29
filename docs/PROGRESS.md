# Verification record

## Milestone 1 — passed

The repository started empty. FinShield now has a deterministic synthetic dataset generator, separate expected orders and timed merchant records, an object-only replay clip, and a loopback Streamlit camera probe. See [the seven gates](IMPLEMENTATION_PLAN.md).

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

## Milestone 2 — in progress

The physical camera check closes the first gate. The next gate covers the eight modules and their shared frame interface.
