"""Opt-in Edge smoke test against a running local workspace, using a fresh browser profile."""
import json
import sys
import wave
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright


def exercise(port):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        errors = []
        page.on("pageerror", errors.append)
        # Hold the initial health response in the startup phase even when the
        # test attaches to a running workspace. All synthesis uses the live server.
        page.route("**/health", lambda route: route.fulfill(
            status=503, json={"ready": False, "warmup": {"phase": "warming", "mode": "calibration"}}))
        page.goto(f"http://127.0.0.1:{int(port)}/")
        generate = page.locator("#generate")
        editor = page.locator("#text")
        expect(generate).to_have_text("预热中")
        expect(generate).to_be_disabled()
        expect(page.locator("#warmup")).to_be_disabled()
        expect(page.locator("#heading")).to_have_text("配音台词")
        editor.fill("今天是个好日子。")
        editor.press("Control+Enter")
        page.unroute("**/health")
        expect(generate).to_be_enabled(timeout=60000)
        expect(generate).to_have_text("生成")
        expect(editor).to_have_value("今天是个好日子。")
        editor.evaluate("el => el.setSelectionRange(0,2)")
        page.get_by_text("强调：", exact=False).first.click()
        expect(editor).to_have_value("<emphasis>今天</emphasis>是个好日子。")

        # The editor remains usable while previously submitted requests run.
        page.locator("#counts").get_by_text("3 条").click()
        for text in ("你好呀。", "明天见！", "[开心]你好呀。"):
            editor.fill(text)
            generate.click()
        expect(page.locator("#takeCount")).to_have_text("2 句 · 9 条")
        expect(page.locator("#jobs")).to_have_text("", timeout=120000)
        expect(page.locator("#contextUse")).to_contain_text("剩余")
        expect(page.locator(".wave")).to_have_count(6)
        page.locator(".groupStar").first.click()
        page.reload()
        page.locator("#savedTab").click()
        expect(page.locator("#takeCount")).to_have_text("6 条")
        page.locator("#checkAll").check()
        with page.expect_download() as download:
            page.locator("#pack").click()
        with ZipFile(download.value.path()) as archive:
            assert archive.testzip() is None
            records = json.loads(archive.read("takes.json"))
            assert {rec["text"] for rec in records} == {"你好呀。", "[开心]你好呀。"}
            assert len({rec["seed"] for rec in records}) == 6
            for rec in records:
                with archive.open(rec["file"]) as data, wave.open(data) as audio:
                    assert audio.getframerate() == 44100 and audio.getnframes()
        page.locator("#studio").click()
        page.locator(".lineMenu").first.click()
        page.locator("#trash").click()
        page.locator("#commitDelete").click()
        expect(page.locator("#takeCount")).to_have_text("1 句 · 3 条")
        page.locator("#undo").click()
        expect(page.locator("#takeCount")).to_have_text("2 句 · 9 条")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    exercise(sys.argv[1])
