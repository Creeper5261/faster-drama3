"""Run the production Edge workflows against the compiled WebUI and a temporary test engine."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright
from http_service import Engine, serving
import workspace_books
import workspace_production

def check_mode(port):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page()
        url = f"http://127.0.0.1:{port}"
        assert page.request.post(url + "/window").status == 403
        # Verify both controls without launching an interactive browser on the test host.
        page.route("**/window", lambda route: route.fulfill(status=202))
        for fragment, name, mode in [("", "打开兼容窗口", "software"), ("#compat", "打开普通窗口", "normal")]:
            page.goto(url + "/" + fragment)
            page.reload()
            page.locator("#engineSettings").click()
            with page.expect_request("**/window") as sent:
                page.get_by_role("button", name=name).click()
            assert sent.value.headers["x-workspace-mode"] == mode
            expect(page.locator("#general [role=status]")).to_contain_text("已请求")
        browser.close()


if __name__ == "__main__":
    for suite in (workspace_books, workspace_production):
        with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as backend:
            with subprocess.Popen(
                ["node", "preview.mjs"], cwd=Path(__file__).resolve().parents[1] / "webui",
                env=dict(os.environ, PORT="0", FD3_PORT=str(backend)),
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
