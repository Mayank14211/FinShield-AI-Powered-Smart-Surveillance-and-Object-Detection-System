# FinShield AI

FinShield AI is a computer vision and machine learning demonstration for a controlled retail payment counter. The Streamlit dashboard checks simulated confirmations and nonpayable QR codes against a synthetic merchant ledger. A separate transaction view compares Isolation Forest and statistical alerts. Every alert is a potential indicator for review.

## Run the dashboard

Install Docker Desktop with Linux containers or Docker Engine with Compose. Run from the repository root and open [FinShield on localhost](http://127.0.0.1:8501). The Compose project name retains the original local installation.

```sh
docker compose -p finshield-m1 up --build -d --wait
```

![Counter monitor with a synthetic confirmation, inert QR and separate transaction alerts](docs/evidence/m5-dashboard.png)

1. **Demo files** starts with a simulated INR 500 payment. Check the automatic QR result, click **Read confirmation** and inspect the captured evidence. Try **C3** for a delayed match, **C6** for an ambiguous reference, or the substituted sign to inspect a discrepancy.
2. **Upload** accepts a synthetic PNG, JPEG, AVI, MOV or MP4 up to 16 MiB. Choose the expected checkout and QR type. For a clip, play, pause or step to a specific frame. Use the layer selector for motion, segmentation, HOG, ORB or other vision outputs. The **Clock and sign** example demonstrates tracked objects.
3. **Live camera** is for authorized object-only scenes. Keep people, personal information and real payment codes out of view. Confirm permission and select **Start camera**. Show a printed or checkout-specific demo QR. For OCR, show a simulated receipt and select **Read confirmation**. Try a clearer frame if needed. **Stop and clear** releases the camera and clears the evidence.
4. **Transactions** lets you filter the four held-out synthetic sessions and expand detector evidence. These payments are independent of the camera and uploaded receipts.

Use **Clear session** after a demonstration. Stop the service with `docker compose -p finshield-m1 down`. See [results and limitations](docs/PROGRESS.md#milestone-5--passed) and [data handling](docs/ARCHITECTURE.md#data-handling).

![Vision engine outputs on controlled synthetic targets](docs/evidence/m2-views.png)

## Compare the anomaly detectors

Isolation Forest caught five more labeled payments and raised five more false alerts than the statistical baseline. Both caught all four large sales and all four bursts in the 180 held-out synthetic payments.

| Detector | Event precision | Event recall | False alerts on 152 ordinary payments | Mean time to first burst alert |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest | 83.87% | 92.86% | 5 | 0.50 s |
| Tukey upper fences | 100.00% | 75.00% | 0 | 1.75 s |

Delays use the simulated transaction clock. Each burst contributes one timing observation. [Method and limitations](docs/PROGRESS.md#milestone-4--passed) · [Event evidence and model settings](docs/evidence/m4-comparison.json)

```sh
docker compose -p finshield-m4 build
docker compose -p finshield-m4 run --rm --no-deps -T probe python -m finshield.anomalies.evaluate
```

The command generates the seeded sessions in a temporary directory, fits both detectors and prints JSON. To evaluate an existing generated CSV from the native environment, run `python -m finshield.anomalies.evaluate demo-data/transactions.csv`.

## Replay the payment checks

Build the image and run a deterministic checkout simulation. The command generates sample data in a temporary directory, runs OpenCV QR decoding and Tesseract, and prints the decisions as JSON.

```sh
docker compose -p finshield-m3 build
docker compose -p finshield-m3 run --rm --no-deps -T probe python -m finshield.payments.replay
```

Look for checkout C3 to move from **Awaiting ledger** at second 40 to **Matched** at 45. C4 moves to **Needs review** after ten simulated seconds. A **Potential discrepancy** records the observed and expected values for review. [Recorded decisions](docs/evidence/m3-replay.json) · [Verification workflow](docs/ARCHITECTURE.md)

## Run the acceptance suite

Run the complete acceptance suite in Docker. It includes the pinned model, Tesseract and English language data. No camera permission is needed for this suite.

```sh
docker compose -p finshield-m4 build
docker compose -p finshield-m4 run --rm --no-deps -T probe python -m pytest -q -s -p no:cacheprovider
```

For native Python, follow the environment setup below, put Tesseract 5.3.0 with English data on PATH and run `python -m tools.fetch_yolo`. To regenerate the synthetic inspection sheet, run `python -m tools.inspect_vision build/vision.png`. See the [vision interface](docs/ARCHITECTURE.md) and [model sources](docs/DATASET.md).

```python
from finshield.vision.engine import Options, VisionSession
from finshield.vision.preprocessing import Frame
from finshield.vision_targets import objects

with VisionSession() as session:
    result = session.analyze(Frame("example", 0, 0.0, objects()), Options(features=True))
    print([(item.label, item.track_id) for item in result.objects])
```

## Generate the demonstration data

For the native workflow, use Python 3.11 in a virtual environment in VS Code or a terminal:

```sh
python -m pip install --require-hashes -r requirements.lock
python -m tools.fetch_yolo
python -m finshield.fixtures demo-data
python -m pytest -q
python -m tools.benchmark_probe
```

Choose a fresh destination on repeat runs. A labeled clip, inert QR images, receipt images, orders and ledger sessions are generated together. See the [dataset guide](docs/DATASET.md).

## Verify browser transport without a physical camera

With the dashboard on port 8501, Chrome and uv installed, use the generated `demo-data` directory above and run the last command. Alternatively, run all three commands once in a clean checkout with Bash or PowerShell 7.4+ for the binary pipe.

```sh
docker compose -p finshield-m1 exec -T probe python -m finshield.fixtures /tmp/demo-data
docker compose -p finshield-m1 exec -T probe tar -C /tmp -cf - demo-data | tar -xf -
uv run --locked --script tools/browser_acceptance.py --report build/browser.json
```

Playwright exercises uploads, camera permission recovery, a simulated live checkout, ledger updates, session isolation and cleanup. Chrome uses a synthetic device and generated canvas frames. To reproduce the standalone grayscale feasibility probe separately, stop the dashboard and run `streamlit run camera_probe.py` in the native environment.

## Project documents

- [Architecture and data retention](docs/ARCHITECTURE.md)
- [Seven milestones and acceptance checks](docs/IMPLEMENTATION_PLAN.md)
- [Progress, measurements and open issues](docs/PROGRESS.md)
- [Development protocol](AGENTS.md)

Test only with synthetic records and authorized staged objects. The physical workload comparison, research notebooks and release media belong to later gates.
