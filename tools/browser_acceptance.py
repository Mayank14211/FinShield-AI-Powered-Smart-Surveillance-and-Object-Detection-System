# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.51.0"]
# ///
"""End-to-end test with Chromium's synthetic device, isolated from physical cameras."""
import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def run(report: Path | None) -> None:
    with sync_playwright() as runner:
        browser = runner.chromium.launch(channel="chrome", headless=True, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        ])
        try:
            page = browser.new_page(viewport={"width": 1100, "height": 800})
            page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
            camera = page.frame_locator('iframe[title*="local_camera"]')
            start = camera.get_by_role("button", name="Start camera")
            expect(start).to_be_disabled(timeout=30000)
            camera.get_by_role("checkbox").check()
            started = time.perf_counter()
            start.click()
            state = camera.locator("#status")
            expect(state).to_contain_text("Processed frames:", timeout=30000)
            expect(camera.locator("#preview")).to_have_js_property("naturalWidth", 640)
            first_result_ms = round(1000 * (time.perf_counter() - started), 1)
            frame_count = int(state.inner_text().split()[-1])
            expect(state).not_to_have_text(f"Processed frames: {frame_count}", timeout=10000)
            before_stop = state.inner_text()
            assert before_stop.startswith("Processed frames:")
            camera.get_by_role("button", name="Stop and clear").click()
            expect(state).to_have_text("Camera off")
            expect(start).to_be_disabled()
            expect(camera.locator("video")).to_have_js_property("srcObject", None)
            assert camera.locator("#preview").get_attribute("src") is None
            result = dict(device="Chromium synthetic camera", browser=browser.version,
                          server="Docker loopback", first_result_ms=first_result_ms,
                          before_stop=before_stop, stopped_and_cleared=True)
            print(json.dumps(result, indent=2))
            if report:
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    run(parser.parse_args().report)
