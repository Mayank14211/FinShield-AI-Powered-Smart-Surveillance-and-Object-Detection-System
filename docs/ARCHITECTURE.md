# FinShield AI architecture

## Foundation implemented

```mermaid
flowchart LR
  Fixtures[Seeded synthetic scenarios] --> Media[Receipts, inert QR images and labeled clip]
  Fixtures --> Ledger[Expected orders and timed ledger records]
  Fixtures --> Sessions[Separate training and evaluation sessions]
  Objects[Authorized object-only scene] --> Browser[Loopback browser camera component]
  Browser -->|One bounded JPEG in flight| Python[Streamlit in Docker]
  Python -->|Grayscale JPEG with request ID| Browser
```

The feasibility probe exercises local browser capture, container processing and display. A custom Streamlit component uses the secure localhost browser context. Camera access requires an operator action. Each acknowledged frame permits one more capture. Stop or page exit releases the media tracks. Stop sends a clearing event to replace the last frame and result. Only metadata-free grayscale conversion runs in this probe.

## Vision engine implemented

The still decoder, local video iterator and browser JPEG adapter all produce a `Frame` with an opaque source ID, sequence number, timestamp in seconds and a three-channel uint8 BGR image. Local clip times derive from the reported frame rate. Use a unique stream ID per replay. Create one `VisionSession` per stream and call `analyze` in order. Its context manager closes the worker and clears tracking state.

| Stage | Design and boundaries |
| --- | --- |
| Input | Bound PNG and JPEG decoding before pixel allocation. Limit camera frames to 640 × 480 and 256,000 encoded bytes. The local clip iterator supports AVI, MOV and MP4 using OpenCV's FFmpeg backend. |
| Frame analysis | Preserve aspect ratio and return spatial outputs in the prepared image's pixel coordinates. Produce grayscale and CLAHE views. Options enable Canny edges, Otsu thresholding, filled contours, HOG, ORB and Haar. Contour filling assumes a contrasting background dominates the border. |
| Detection | OpenCV DNN runs the checksum-verified Ultralytics YOLOv5n v7.0 ONNX model on a padded 640 × 640 tensor. Suppress overlapping boxes within each class. Boxes use left, top, width and height. |
| Temporal state | Greedy same-class overlap matching assigns one ID per detection and tolerates two missed frames. A new source, a rewind or a resolution change resets tracking and motion history. Optional MOG2 and Farnebäck flow begin with an empty motion frame. |
| On-demand text | A single worker takes a private copy of the selected image and runs Tesseract over pipes with a ten-second timeout. Callers poll the returned future. The result carries the capture identity, raw text and fields parsed from the simulated templates. Missing or conflicting fields stay empty. Closing cancels queued work. An active process can finish within the timeout. |

The probe uses the shared camera decoder for its grayscale response. The full engine is exercised by the acceptance suite and inspection tool. Future UI callers must discard results for superseded requests and release completed futures after review.

## Planned checkout workflow

```mermaid
flowchart TD
  Upload[Uploaded screenshots and clips] --> Vision[Shared vision engine]
  Live[Live object-only camera] --> Vision
  Vision --> Track[Tracking and automatic QR checks]
  Vision -->|Read confirmation| OCR[Background OCR on selected frame]
  Track --> Verify[Background checkout verification]
  OCR --> Verify
  Records[Synthetic merchant records] --> Verify
  Records --> Model[Isolation Forest and statistical baseline]
  Verify --> Display[Timestamped evidence and reason in Streamlit]
  Model --> Display
```

The scripted counter supplies the expected checkout independently of values read from its QR. Queue results carry the session, checkout and source frame identity to prevent stale results from replacing newer evidence. A delayed ledger row can resolve a pending checkout. An unreadable or ambiguous reference requires a clearer capture or review.

## Data handling

The foundation has no upload, credential, analytics, or recording endpoint. The Docker service binds to loopback, runs as an unprivileged user with a read-only root filesystem, and uses temporary memory-backed directories. The browser requests video only. Keep any people, personal documents, real QR codes, banking interfaces and identifying information outside the scene.

Frames, encoded packets and previews exist only in process/browser memory. Stop clears application references. The disconnected-session retention setting is 10 seconds; reclamation timing depends on Streamlit and the runtime. Process or container shutdown releases session memory. Logs carry errors without frame data, OCR text or payment details. Fixtures and numerical reports are synthetic persistent project outputs. Release media must come from staged examples. Never mount footage or real financial records into this probe.
