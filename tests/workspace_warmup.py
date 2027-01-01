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
        editor, seed = page.locator("#text"), page.locator("#seed")
        editor.fill("台词还没写完。")
        seed.fill("901")
        assert not calls

        def toggle(name):
            page.locator(".clip-row").filter(has=page.locator(f'.clip-play[title^="{name}"]')).locator(".attach").click()

        def verify(action, voices):
            n = len(calls)
            action()
            expect(generate).to_have_text("预热中")
            expect(generate).to_be_disabled()
            editor.press("Control+Enter")
            expect(generate).to_be_enabled()
            assert calls[n:] == [(1, voices)], calls
            expect(page.locator(".wave")).to_have_count(0)
            expect(seed).to_have_value("901")
            expect(editor).to_have_value("台词还没写完。")

        verify(lambda: toggle("A"), ["A"])
        verify(lambda: toggle("B"), ["A", "B"])
        verify(lambda: toggle("A"), ["B"])
        verify(page.locator("#clearVoice").click, [])
        verify(lambda: toggle("A"), ["A"])
        generate.click()
        expect(page.locator(".wave")).to_have_count(1)
        assert calls[-1] == (None, ["A"])
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
