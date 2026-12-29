# FinShield AI

FinShield AI is a computer vision and machine learning demonstration for a controlled retail payment counter. The planned dashboard correlates simulated payment screens, nonpayable QR codes and a synthetic merchant ledger to explain potential discrepancies and unusual transactions.

**Milestones 1–4 passed.** The Python engine processes still images, recorded video and browser frames. The payment worker checks demo QR codes and confirmations against a synthetic ledger. The anomaly detectors score sale amounts and payment frequency. The Streamlit entry point currently runs the camera feasibility probe. [Results and limitations](docs/PROGRESS.md)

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

## Run the foundation

Install Docker Desktop with Linux containers (or Docker Engine and Compose on Linux). From this directory run:

```sh
docker compose -p finshield-m1 up --build -d --wait
docker compose -p finshield-m1 exec -T probe python -m pytest -q -p no:cacheprovider
```

Open [the loopback camera probe](http://127.0.0.1:8501). Point the camera at a nonpersonal object, such as a blank card or cup. Confirm the scene in the page, choose **Start camera**, and grant camera access in the browser. Look for the object's grayscale image and an increasing processed-frame count, move the object to verify that the view updates, then select **Stop and clear**. Both previews should clear and the device should stop. This test requires the local presenter's camera and browser permission.

```sh
docker compose -p finshield-m1 down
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

With the probe running on port 8501 and Google Chrome installed, run `uv run --script tools/browser_acceptance.py`. The test launches a fresh browser context using Chromium's synthetic device, waits for processed images, and verifies stop and clear. The optional `--report` argument writes timings and status. The physical trial is a separate acceptance check.

## Project documents

- [Architecture and data retention](docs/ARCHITECTURE.md)
- [Seven milestones and acceptance checks](docs/IMPLEMENTATION_PLAN.md)
- [Progress, measurements and open issues](docs/PROGRESS.md)
- [Development protocol](AGENTS.md)

Test only with synthetic records and authorized staged objects. The final dashboard, trained models, research notebooks and portfolio media belong to later gates.
