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
