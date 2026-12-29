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

The object-only clip tests image transport, motion and label alignment. Multiclass detector and Haar accuracy will require additional labeled, object-only examples during the vision milestone. There are no external images, customer records, bank templates or model weights in these fixtures. Created procedurally for this project. Redistribution terms for the project's own work are for the owner to select before release. The model and dependency license inventory is a release deliverable.
