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

## Payment verification implemented

The ledger reads synthetic orders and timed merchant events from separate CSV files. Amounts are integer INR minor units. The caller supplies the registered counter and selected order independently of the media. A printed QR must contain the demonstration marker and recipient. A checkout QR also needs the expected reference and amount. Unknown formats, ambiguous images and wrong QR types require review.

The confirmation path accepts parsed OCR fields with a source ID, frame number and capture time. It drops raw text at submission. A unique final merchant record must agree with the displayed evidence and selected order for a completed match. The decision includes the frame identity, simulation time, relevant record IDs and field-level differences. Each difference identifies the comparison source and both values.

```mermaid
flowchart TD
  Read[Selected confirmation] --> Check{Readable fields?}
  Check -->|No| Review[Needs review]
  Check -->|Yes| Lookup{Visible merchant records}
  Lookup -->|Multiple| Review
  Lookup -->|Absent or pending| Wait[Awaiting ledger]
  Wait -->|Automatic recheck| Lookup
  Wait -->|Timeout| Review
  Lookup -->|Unique final record| Compare{Compare sale and display}
  Compare -->|Completed and consistent| Match[Matched]
  Compare -->|Conflicting fields| Flag[Potential discrepancy]
  Compare -->|Unresolved status| Review
  Review -->|Clearer capture| Read
```

One serial worker per session accepts one running task and two queued tasks. Callers poll futures for changes and read `snapshot()` for the latest decisions or `alerts()` for active discrepancies. Repeated equivalent frames refresh the evidence without emitting duplicate changes. Reuse a source ID only for increasing frame numbers. Use a fresh verification session for a new replay.

Live time starts at session creation. Pending confirmations recheck every 100 ms while idle and before each new job. In replay mode, `advance(seconds)` updates pending results using the scripted clock. The default waiting period is ten seconds. A row visible at the deadline qualifies. A later row requires recapture. A retry of the same terms while pending preserves the original deadline.

Closing clears current decisions, cancels queued work and discards late worker results. The worker releases the QR snapshot after decoding. Decision evidence uses IDs and structured fields. The CLI writes a synthetic replay to standard output, and the recorded example contains synthetic evidence only.

## Transaction anomaly detection

The simulation provides `transactions.csv` as a separate chronological stream. The reader checks that every session belongs to one split and all training examples are ordinary. Each session owns a `PaymentWindow` that counts payments in the preceding 30 seconds, including the current event and excluding events exactly 30 seconds old. Events at the same second enter in file order. Duplicate IDs and backward timestamps raise errors before state changes. Release the window at session end to discard the seen IDs.

`Detectors` fits both methods once on the same two columns, amount in INR minor units and recent count. A caller can pass a single new observation to `score([observation])` or replay a batch. The returned assessment includes both decisions, a forest score, the fields exceeding statistical fences, and observed values alongside their training ranges. The count frequency describes how often training payments had that count. It gives context for review without assigning a causal explanation to a tree decision.

- **Isolation Forest** uses scikit-learn 1.7.2 with 200 trees, seed 7103, one job and a 5% training contamination setting. The reported score is the negative of `score_samples`. Values strictly above the fitted threshold trigger a flag. The setting controls the training cutoff. It does not estimate the prevalence of fraud.
- **Tukey baseline** fits an upper fence of Q3 + 1.5 × (Q3 − Q1) independently on each column. Exceeding either fence triggers one flag. It targets high sales and rapid activity. The forest can also flag low amounts or unusual combinations.

The evaluator scores the same held-out rows with both methods before consulting their labels. It counts every flagged ordinary payment as a false alert. It groups consecutive burst labels within each session into episodes and records the first flagged event per episode. A missed episode has a null delay and contributes to the miss count. The report includes all labeled anomalies and every false alert with its event ID, inputs, score and flags.

## Planned dashboard connections

```mermaid
flowchart TD
  Upload[Uploaded screenshots and clips] --> Vision[Shared vision engine]
  Live[Live object-only camera] --> Vision
  Vision --> Track[Tracking and automatic QR checks]
  Vision -->|Read confirmation| OCR[Background OCR on selected frame]
  Track --> Verify[Background checkout verification]
  OCR --> Verify
  Records[Synthetic merchant records] --> Verify
  Sessions[Synthetic transaction sessions] --> Model[Isolation Forest and statistical baseline]
  Verify --> Display[Timestamped evidence and reason in Streamlit]
  Model --> Display
```

The scripted counter supplies the expected checkout independently of values read from its QR. Queue results carry the session, checkout and source frame identity to prevent stale results from replacing newer evidence. A delayed ledger row can resolve a pending checkout. An unreadable or ambiguous reference requires a clearer capture or review.

## Data handling

The foundation has no upload, credential, analytics, or recording endpoint. The Docker service binds to loopback, runs as an unprivileged user with a read-only root filesystem, and uses temporary memory-backed directories. The browser requests video only. Keep any people, personal documents, real QR codes, banking interfaces and identifying information outside the scene.

Frames, encoded packets and previews exist only in process/browser memory. Stop clears application references. The disconnected-session retention setting is 10 seconds; reclamation timing depends on Streamlit and the runtime. Process or container shutdown releases session memory. Logs carry errors without frame data, OCR text or payment details. Fixtures and numerical reports are synthetic persistent project outputs. Release media must come from staged examples. Never mount footage or real financial records into this probe.
