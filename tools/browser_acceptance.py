# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.51.0"]
# ///
"""Exercise the Docker dashboard in Chrome without accessing a physical camera."""
import argparse
import base64
import json
from pathlib import Path

from playwright.sync_api import Browser, FrameLocator, Page, expect, sync_playwright

DATA = Path("demo-data")
expect.set_options(timeout=20000)


def open_monitor(browser: Browser) -> tuple[Page, FrameLocator]:
    page = browser.new_page(viewport={"width": 1366, "height": 950})
    page.on("pageerror", lambda error: print("Browser error", error.name, error.message[:100]))
    page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
    ui = page.frame_locator('iframe[title*="finshield"]')
    expect(ui.locator("#qrStatus")).to_have_text("Matched", timeout=45000)
    expect(ui.locator("#receiptStatus")).to_have_text("On demand")
    return page, ui


def upload(ui: FrameLocator) -> None:
    field = ui.locator("#file")
    ui.locator('[data-mode="upload"]').click()
    field.set_input_files(dict(name="broken.png", mimeType="image/png", buffer=b"bad"))
    expect(ui.locator("#error")).to_contain_text("Analysis stopped")
    field.set_input_files(DATA / "matched.png")
    expect(ui.locator("#read")).to_be_enabled()
    ui.locator("#read").click()
    expect(ui.locator("#receiptStatus")).to_have_text("Matched")
    expect(ui.locator("#ocr")).to_contain_text("FS1001")
    field.set_input_files(DATA / "checkout_conflict.png")
    expect(ui.locator("#read")).to_be_enabled()
    ui.locator("#target").select_option("checkout")
    expect(ui.locator("#qrStatus")).to_have_text("Potential discrepancy")
    expect(ui.locator("#qr")).to_contain_text("amount")
    field.set_input_files(DATA / "counter.avi")
    expect(ui.locator("#step")).to_be_enabled()
    ui.locator("#step").click()
    expect(ui.locator("#stamp")).to_contain_text("Frame 1 ")
    ui.locator("#play").click()
    expect(ui.locator("#stamp")).to_contain_text("Frame 3 ")
    ui.locator("#play").click()
    ui.locator("#view").select_option("Optical flow")
    ui.locator("#view").select_option("Tracking")
    ui.locator("#target").select_option("printed")


def camera(ui: FrameLocator) -> dict:
    ui.locator('[data-mode="camera"]').click()
    start = ui.locator("#start")
    consent = ui.locator("#empty input")
    expect(start).to_be_disabled()
    start.evaluate("""() => {
      const device = navigator.mediaDevices;
      const original = device.getUserMedia.bind(device);
      device.getUserMedia = async () => {
        device.getUserMedia = original;
        throw new DOMException("Synthetic denial", "NotAllowedError");
      };
    }""")
    consent.check()
    start.click()
    expect(ui.locator("#error")).to_contain_text("Camera unavailable")
    expect(start).to_be_disabled()
    consent.check()
    start.click()
    stamp = ui.locator("#stamp")
    expect(stamp).to_contain_text("Frame 1 ")
    expect(ui.locator("#preview")).to_have_js_property("naturalWidth", 640)
    ui.locator("#stop").click()
    expect(start).to_be_disabled()
    expect(ui.locator("video")).to_have_js_property("srcObject", None)
    # Feed known nonpayable targets through the same video element and JPEG transport.
    scenes = [base64.b64encode((DATA / name).read_bytes()).decode()
              for name in ["printed.png", "late.png"]]
    start.evaluate("""(el, scenes) => {
      navigator.mediaDevices.getUserMedia = async options => {
        if (options.audio !== false) throw Error("audio");
        const canvas = document.createElement("canvas");
        canvas.width=640; canvas.height=480;
        const ctx=canvas.getContext("2d");
        const img=new Image();
        window.scene=index=>img.src="data:image/png;base64,"+scenes[index];
        scene(0);
        await img.decode();
        const stream=canvas.captureStream(12);
        window.testTrack=stream.getVideoTracks()[0];
        function draw(){
          if(testTrack.readyState==="ended") return;
          ctx.fillStyle="white";ctx.fillRect(0,0,640,480);
          if(img.complete){
            const scale=Math.min(640/img.width,480/img.height,1);
            const w=img.width*scale,h=img.height*scale;
            ctx.drawImage(img,(640-w)/2,(480-h)/2,w,h);
          }
          requestAnimationFrame(draw);
        }
        draw();
        return stream;
      };
    }""", scenes)
    ui.locator("#checkout").select_option("C3")
    consent.check()
    start.click()
    expect(ui.locator("#target")).to_have_value("printed")
    expect(ui.locator("#stamp")).to_contain_text("Frame 1 ")
    expect(ui.locator("#qrStatus")).to_have_text("Matched")
    start.evaluate("()=>scene(1)")
    expect(ui.locator("#qrStatus")).to_have_text("Needs review")
    ui.locator("#read").click()
    receipt = ui.locator("#receiptStatus")
    expect(receipt).to_have_text("Awaiting ledger")
    before = stamp.inner_text()
    expect(stamp).not_to_have_text(before)
    expect(receipt).to_have_text("Matched")
    captured = ui.locator("#receipt small").inner_text()
    after = stamp.inner_text()
    assert "Ledger" in captured and not captured.startswith(after)
    ui.locator("#stop").click()
    assert start.evaluate("()=>testTrack.readyState") == "ended"
    expect(stamp).to_be_empty()
    expect(ui.locator("#ocr")).to_be_empty()
    for selector in ("#preview", "#thumb"):
        assert ui.locator(selector).get_attribute("src") is None
    expect(start).to_be_disabled()
    return dict(camera="Chrome fake device and synthetic canvas", printed_qr="Matched",
                delayed="Awaiting ledger -> Matched", captured=captured,
                while_waiting=before, at_match=after, stopped_and_cleared=True,
                permission_denial_recovered=True)


def run(report: Path | None) -> None:
    with sync_playwright() as runner:
        browser = runner.chromium.launch(channel="chrome", headless=True, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        ])
        try:
            page, ui = open_monitor(browser)
            expect(page.locator('[data-testid="stHeader"]')).to_be_hidden()
            expect(ui.locator("#preview")).to_have_js_property("naturalWidth", 960)
            page.screenshot(path="build/wide.png", full_page=True)
            ui.locator("#read").click()
            expect(ui.locator("#receiptStatus")).to_have_text("Matched")
            other, second = open_monitor(browser)
            other.set_viewport_size({"width": 390, "height": 844})
            expect(second.locator("#preview")).to_be_visible()
            other.screenshot(path="build/narrow.png", full_page=True)
            assert second.locator("body").evaluate("el=>el.scrollWidth<=innerWidth")
            expect(ui.locator("#receiptStatus")).to_have_text("Matched")
            other.close()
            upload(ui)
            result = camera(ui)
            ui.locator("#txTab").click()
            ui.locator("#session").select_option("S11")
            ui.locator("#flagOnly").check()
            ui.locator("#rows summary").first.click()
            expect(ui.locator("#rows details").first).to_contain_text("Forest score")
            result.update(browser=browser.version, server="Docker loopback", isolation=True,
                          upload="Invalid PNG recovered, C1 matched, QR conflict, AVI playback",
                          transactions="S11 alert evidence", widths=[1366,390])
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
