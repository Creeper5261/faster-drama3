"""Exercise voice changes in Edge with a temporary library and no GPU."""
import base64
import io
from tempfile import TemporaryDirectory
import wave

from playwright.sync_api import expect, sync_playwright

from http_service import Engine, PCM, request, serving


def exercise(port):
    url = f"http://127.0.0.1:{port}"
    clip = io.BytesIO()
    with wave.open(clip, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(PCM)
    for name in ("A", "B"):
        data = dict(action="save", name=name, transcript=name, audio=base64.b64encode(clip.getvalue()).decode())
        status, _, result = request(port, path="/preview/references", body=data, Origin=url)
        assert status == 200, result

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        errors, calls = [], []
        page.on("pageerror", errors.append)

        def track(req):
            if req.url.endswith("/v1/audio/speech"):
                data = req.post_data_json
                calls.append((data.get("max_frames"), [r["transcript"] for r in data.get("references", [])]))

        page.on("request", track)
        page.goto(url)
        generate = page.locator("#generate")
        expect(generate).to_be_enabled()
        # Rebind retained rows after a search without a second hidden list.
        expect(page.locator("#favorites")).to_have_count(0)
        search = page.locator("#find-clip")
        search.fill("B")
        expect(page.locator(".clip-row")).to_have_count(1)
        expect(page.locator(".clip-use")).to_contain_text("B")
        search.fill("")
        expect(page.locator(".clip-row")).to_have_count(2)
        editor, seed = page.locator("#text"), page.locator("#seed")
        editor.fill("台词还没写完。")
        seed.fill("901")
        assert not calls

        def toggle(name):
            page.locator(".clip-row").filter(has=page.locator(f'.clip-play[title^="{name}"]')).locator(".attach").click()

        def verify(action, voices):
            n = len(calls)
            action()
            expect(generate).to_be_enabled()
            for _ in range(50):
                if len(calls) > n and generate.inner_text() == "生成":
                    break
                page.wait_for_timeout(50)
            assert calls[n:] == [(1, voices)], calls
            expect(page.locator(".wave")).to_have_count(0)
            expect(seed).to_have_value("901")
            expect(editor).to_have_value("台词还没写完。")

        verify(lambda: toggle("A"), ["A"])
        verify(lambda: toggle("B"), ["A", "B"])
        verify(lambda: toggle("A"), ["B"])
        verify(page.locator("#clearVoice").click, [])
        n = len(calls)
        toggle("A")
        expect(generate).to_be_enabled()
        page.wait_for_timeout(350)
        assert len(calls) == n, calls
        generate.click()
        expect(page.locator(".wave")).to_have_count(1)
        assert calls[-1] == (None, ["A"])
        page.locator("#engineSettings").click()
        page.locator("#seedPolicy").select_option("fixed")
        page.locator("#defaultCopies").select_option("3")
        page.locator('[data-page="compute"]').click()
        page.locator("#warmMode").select_option("off")
        page.locator("#savePrefs").click()
        expect(page.locator("#settings")).to_be_hidden()
        page.reload()
        expect(generate).to_have_text("生成 3 条")
        page.locator("#engineSettings").click()
        expect(page.locator("#seedPolicy")).to_have_value("fixed")
        expect(page.locator("#warmMode")).to_have_value("off")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
