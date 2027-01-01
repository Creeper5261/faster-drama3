"""Run the production Edge workflows against the compiled WebUI and a temporary test engine."""
import base64
import io
import os
import wave
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright
from http_service import BASE, Engine, request, serving
import workspace_books
import workspace_production

def check_mode(port):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page()
        url = f"http://127.0.0.1:{port}"
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(bytes(2 * (192 * 2048 + 1)))
        ref = dict(audio=base64.b64encode(audio.getvalue()).decode(), transcript="test")
        body = dict(BASE, response_format="pcm", sample_rate=44100, references=[ref], max_frames=1)
        assert request(port, body=body, Origin=url, **{"X-FD3-Warmup": "1"})[0] == 204
        assert request(port, body=body, Origin=url)[0] == 200
        assert page.request.post(url + "/window").status == 403
        for enabled in (False, True, False):
            page.goto(url + "/")
            page.locator("#engineSettings").click()
            toggle = page.locator("#uiGpu")
            expect(toggle).to_be_visible()
            expect(toggle).to_be_checked(checked=enabled)
            toggle.click()
            page.locator("#savePrefs").click()
            expect(page.locator("#settings")).not_to_be_visible()
        page.locator("#engineSettings").click()
        page.locator("#uiGpu").uncheck()
        page.locator("#savePrefs").click()
        expect(page.locator("#settings")).not_to_be_visible()
        browser.close()


if __name__ == "__main__":
    for suite in (workspace_books, workspace_production):
        with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as backend:
            with subprocess.Popen(
                ["node", "preview.mjs"], cwd=Path(__file__).resolve().parents[1] / "webui",
                env=dict(os.environ, PORT="0", LOCALAPPDATA=folder, FD3_PORT=str(backend)),
                stdout=subprocess.PIPE, text=True,
            ) as proc:
                try:
                    port = int(proc.stdout.readline().strip().split(":")[-1])
                    if suite is workspace_books:
                        check_mode(port)
                    suite.exercise(port)
                    print(suite.__name__, "passed", flush=True)
                finally:
                    proc.terminate()
