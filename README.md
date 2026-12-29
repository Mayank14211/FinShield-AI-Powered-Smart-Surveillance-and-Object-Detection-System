# FinShield AI

FinShield AI is a computer vision and machine learning demonstration for a controlled retail payment counter. The planned dashboard correlates simulated payment screens, nonpayable QR codes and a synthetic merchant ledger to explain potential discrepancies and unusual transactions.

**Current implementation:** Milestone 1 provides reproducible synthetic inputs, an object-only camera feasibility probe, a locked Docker environment and executable acceptance tests. See [verified results and outstanding gates](docs/PROGRESS.md).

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
