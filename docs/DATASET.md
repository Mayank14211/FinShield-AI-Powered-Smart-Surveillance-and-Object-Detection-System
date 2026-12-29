# Synthetic dataset

Regenerate with `python -m finshield.fixtures demo-data` in an empty destination. The generator stages a complete dataset before publishing it. Seed 7103 fixes the transaction samples. Replay on relative seconds from each scenario run.

| Files | Interpretation |
| --- | --- |
| orders.csv | Expected checkout, recipient, reference and amount in integer minor units of INR. |
| ledger.csv | Independently generated records become visible at available_at_s. Duplicate references model ambiguous evidence. |
| observations.csv and receipt PNGs | Capture times, displayed payment evidence and expected reviewer outcomes. Includes a clearer capture of the same checkout. |
| qr_labels.csv and QR PNGs | Ordinary JSON with a FinShield demo marker. Covers printed and checkout-specific codes with matches and conflicts. Payloads have no payment URI, address or credential. |
| transactions.csv | 540 synthetic events across twelve sessions. Eight ordinary sessions train the models. Four evaluation sessions include ordinary sales, high amounts and bursts. Labels belong only to evaluation and scoring. |
| counter.avi and clip_labels.csv | A rendered paper card crosses a fixed QR. Each frame has a labeled card rectangle and object ID. MJPEG encodes 32 frames at eight frames per second. |

The object-only clip tests image transport, motion and label alignment. The generator creates every fixture procedurally. The project owner can select redistribution terms before release.

## Transaction experiment

Each session has 45 events. Sessions S00–S07 provide 360 ordinary training sales. S08–S11 provide 180 evaluation sales. In each evaluation session, event 15 is a sale of INR 4,800. Events 32 through 37 form a six-payment burst at one-second intervals. Ordinary gaps range from 12 to 40 seconds. Event indices start at zero.

Only the two observed features enter scoring. The labeled stream supports reproducible experiments across both detectors. Its fixed schedule and synthetic amount distribution limit generalization to other counters. The [comparison report](evidence/m4-comparison.json) records the input digest and every missed or falsely flagged payment.

## Vision acceptance targets and dependencies

`finshield/vision_targets.py` renders a clock, stop sign and illustrated face for the vision checks. The clip test shifts the clock by eight pixels per frame while the sign remains still. Expected boxes are defined independently in the tests. No photos or captured webcam images are included.

- [Ultralytics YOLOv5 v7.0](https://github.com/ultralytics/yolov5/releases/tag/v7.0) supplies the COCO-trained nano ONNX export. The Dockerfile and Python loader pin its SHA-256 digest. The local copy under `build/` is ignored by Git. See the [versioned upstream license](https://github.com/ultralytics/yolov5/blob/v7.0/LICENSE).
- [OpenCV frontal face cascade](https://github.com/opencv/opencv/blob/4.10.0/data/haarcascades/haarcascade_frontalface_default.xml) comes from the locked OpenCV wheel. Its XML contains the original license notice. The loader checks its SHA-256 digest.
- The image installs Debian Bookworm packages `tesseract-ocr=5.3.0-2` and `tesseract-ocr-eng=1:4.1.0-2`. The English data file measured SHA-256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. See [Tesseract](https://github.com/tesseract-ocr/tesseract/blob/5.3.0/LICENSE) and [language data](https://github.com/tesseract-ocr/tessdata_fast/blob/main/LICENSE).
