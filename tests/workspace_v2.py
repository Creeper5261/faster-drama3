"""Run the production Edge workflows against the compiled WebUI and a temporary test engine."""
import base64
import io
import os
import wave
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright
from threading import Event
from http_service import BASE, PCM, Engine, request, serving
import workspace_books
import workspace_tags
import workspace_production

def check_theme(port, folder, backend):
    from faster_drama3.server import interface_preferences
    root = Path(folder) / "Faster-Drama3"
    url = f"http://127.0.0.1:{port}/"
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page(color_scheme="dark")
        page.goto(url)
        expect(page.locator("body.dark")).to_have_count(1)
        page.click("#engineSettings")
        expect(page.locator("#playMode")).to_have_value("live")
        page.keyboard.press("Escape")
        with page.expect_response(lambda r: r.url.endswith("/window") and "theme" in r.request.post_data):
            page.click("#theme")
        page.reload()
        expect(page.locator("body.dark")).to_have_count(0)
        browser.close()
        assert interface_preferences(root, {})["theme"] == "light"
        interface_preferences(root, {"batchListen": False, "refSeconds": 3.5, "autoplay": False})
        with subprocess.Popen(
            ["node", "preview.mjs"], cwd=Path(__file__).resolve().parents[1] / "webui",
            env=dict(os.environ, PORT="0", LOCALAPPDATA=folder, FD3_PORT=str(backend)),
            stdout=subprocess.PIPE, text=True,
        ) as proc:
            try:
                browser = driver.chromium.launch(channel="msedge")
                page = browser.new_page(color_scheme="dark")
                page.goto(proc.stdout.readline().strip())
                expect(page.locator("body.dark")).to_have_count(0)
                page.click("#engineSettings")
                expect(page.locator("#refSeconds")).to_have_value("3.5")
                expect(page.locator("#batchListen")).not_to_be_checked()
                expect(page.locator("#playMode")).to_have_value("off")
                browser.close()
            finally:
                proc.terminate()


def check_stream(port, engine):
    """Keep the compute controls during a transient outage and paint partial PCM."""
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        q = page.locator
        errors = []
        page.on("pageerror", errors.append)
        online = False

        model = "sample"
        changes = []

        def configure(route):
            nonlocal model
            data = route.request.post_data_json
            changes.append(data)
            model = data["model"]
            route.fulfill(json=data)

        page.route("**/preview/engine", configure)

        def health(route):
            if not online:
                return route.abort()
            state = engine.state()
            state.update(ready=True, idle_control=True, residency={"idle_s": None},
                         placement={"positions":512, "device":"cuda", "sessions":1, "slots":37},
                         workspace=dict(device="cuda", parallel=0, vram=0, positions=512,
                                        model=model, models=["sample","default"], elastic=True))
            route.fulfill(json=state)

        page.route("**/health", health)
        page.goto(f"http://127.0.0.1:{port}/")
        q("#engineSettings").click()
        q("[data-page=compute]").click()
        for key in ("warmMode", "startup", "residency", "modelFile", "device", "budget", "lanes", "positions"):
            expect(q("#" + key)).to_be_visible()
        expect(q("#device")).to_be_disabled()
        online = True
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(q("#device")).to_be_enabled()
        expect(q("#modelFile")).to_have_value("sample")
        expect(q("#residency")).to_be_enabled()
        q("#budget").select_option("-1")
        q("#cap").fill("5000")
        q("#modelFile").select_option("default")
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        q("[data-page=general]").click()
        q("[data-page=compute]").click()
        expect(q("#cap")).to_have_value("5000")
        q("[data-page=general]").click()
        expect(q("#retrySilent")).to_be_checked()
        q("#retrySilent").uncheck()
        page.evaluate("""() => {
          const original = window.fetch;
          window.fetch = async (...args) => {
            if (args[0] === '/preview/engine')
              await new Promise(resolve => window.finishLoad = resolve);
            return original(...args);
          };
        }""")
        q("#savePrefs").click()
        expect(q("#settings")).not_to_be_visible()
        page.wait_for_function("!!window.finishLoad", timeout=3000)
        expect(q("#generate")).to_be_disabled()
        q("#text").fill("后台加载期间继续写台词")
        q("#engineSettings").click()
        q("[data-page=compute]").click()
        expect(q("#modelFile")).to_be_disabled()
        page.evaluate("window.finishLoad()")
        expect(q("#modelFile")).to_be_enabled()
        expect(q("#settings")).to_be_visible()
        expect(q("#modelFile")).to_have_value("default")
        page.keyboard.press("Escape")
        expect(q("#text")).to_have_value("后台加载期间继续写台词")
        q("#text").fill("")
        page.reload()
        q("#engineSettings").click()
        expect(q("#retrySilent")).not_to_be_checked()
        assert len(changes) == 1 and changes[0]["vram"] == 5000
        expect(q("#modelFile")).to_have_value("default")
        q("#retrySilent").check()
        q("#seedPolicy").select_option("fixed")
        expect(q("#retrySilent")).to_be_disabled()
        expect(q("#retrySilent")).not_to_be_checked()
        assert len(changes) == 1 and changes[0]["vram"] == 5000
        expect(q("#modelFile")).to_have_value("default")
        q("#seedPolicy").select_option("random")
        expect(q("#retrySilent")).to_be_checked()
        q("#seedPolicy").select_option("fixed")
        guards = []
        page.on("request", lambda r: guards.append(r.headers.get("x-fd3-guard"))
                if r.url.endswith("/v1/audio/speech") and "max_frames" not in r.post_data else None)
        q("#playMode").select_option("live")
        q("#savePrefs").click()
        expect(q("#settings")).not_to_be_visible()
        q("#seed").fill("1234")
        q("#text").fill("测试流式波形。")
        engine.pause.clear()
        try:
            q("#generate").click()
            expect(q(".growing svg")).to_be_visible()
            expect(q(".growing + .duration")).to_contain_text("s")
        finally:
            engine.pause.set()
        expect(q(".take .wave:not(.growing)")).to_have_count(1)
        page.reload()
        expect(q("#seed")).to_have_value("1234")
        q('.take button[aria-label="更多操作"]').first.click(timeout=3000)
        with page.expect_request("**/v1/audio/speech") as replay:
            q("#again").click()
        assert replay.value.post_data_json["seed"] == 1234
        expect(q(".take .wave:not(.growing)")).to_have_count(2)
        q("#booksTab").click()
        q("#bNew").click()
        q("#bPaste").fill("旁白：测试批量流式播放。")
        q("#bParse").click()
        q("#bCreate").click()
        q("#bAuto").check()
        page.evaluate("""() => {
          const start = AudioBufferSourceNode.prototype.start;
          window.played = 0;
          AudioBufferSourceNode.prototype.start = function(...args) {
            window.played++;
            return start.apply(this,args);
          };
        }""")
        engine.pause.clear()
        try:
            q("#bOne").click()
            page.wait_for_function("window.played > 0", timeout=1800)
            expect(q("#bControls .wave.growing svg")).to_be_visible()
            expect(q("#bListen")).to_have_text("停止试听")
            q("#bListen").click()
            expect(q("#bListen")).to_have_text("连续试听")
        finally:
            engine.pause.set()
        expect(q("#bTakes .row")).to_have_count(1)
        assert guards == ["stop", "stop", "stop"], guards
        q("#engineSettings").click()
        q("#seedPolicy").select_option("increment")
        q("#savePrefs").click()
        expect(q("#settings")).not_to_be_visible()
        assert not errors, errors
        browser.close()


def check_mode(port, engine):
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
        page.locator("#playMode").select_option("live")
        page.locator("#savePrefs").click()
        expect(page.locator("#settings")).not_to_be_visible()
        engine.failure = "after"
        try:
            page.locator("#text").fill("这条录音会中断。")
            page.locator("#generate").click()
            expect(page.locator("#results")).to_contain_text("重试")
            expect(page.locator(".take .wave")).to_have_count(0)
            assert any(options.get("progressive") and options.get("complete")
                       for text, _, options in engine.calls if text == "这条录音会中断。")
        finally:
            engine.failure = None
        browser.close()


def check_import(port, release):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(PCM * 8)
    files = [dict(name=name+".wav", mimeType="audio/wav", buffer=out.getvalue()) for name in "abcd"]
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page()
        q = page.locator
        page.goto(f"http://127.0.0.1:{port}/")
        expect(q("#total")).to_contain_text("0 条")
        q("#files").set_input_files(files[:2])
        expect(q("#total")).to_have_text("2 条")
        expect(q("#pause-asr")).to_be_visible()
        for button in ("#fileBtn", "#pick-folder", "#pick-notes"):
            expect(q(button)).to_be_enabled()
        q("#pause-asr").click()
        expect(q("#pause-asr")).to_have_text("继续转写")
        release.set()

        def interrupt(route):
            if route.request.post_data_json.get("action") == "enqueue":
                page.eval_on_selector("#stop-folder", "b => b.click()")
            route.continue_()

        page.route("**/preview/references", interrupt)
        q("#files").set_input_files(files[2:])
        expect(q("#import-progress")).to_contain_text("导入已停止")
        expect(q("#total")).to_have_text("3 条")
        page.unroute("**/preview/references", interrupt)
        page.reload()
        expect(q("#pause-asr")).to_have_text("继续转写")
        q("#files").set_input_files(files)
        expect(q("#import-progress")).to_contain_text("新增 1 · 已有 3")
        expect(q("#total")).to_have_text("4 条")
        single = dict(files[0], name="single.wav")
        for _ in range(2):
            q("#files").set_input_files(single)
            expect(q("#saveClip")).to_have_text("保存并排队转写")
            q("#saveClip").click()
            expect(q("#upload")).not_to_be_visible()
            expect(q("#total")).to_have_text("5 条")
        attempts = []

        def fail_upload(route):
            body = route.request.post_data_json
            if body.get("action") != "enqueue":
                return route.continue_()
            name = body["name"]
            attempts.append(name)
            assert route.request.headers.get("x-fd3-import")
            if name == "lost" and attempts.count(name) == 1:
                assert route.fetch().ok  # Committed, but the browser never sees the reply.
                return route.abort()
            if name == "offline":
                return route.fulfill(status=503, json={"error": {"code": "busy"}})
            route.continue_()

        page.route("**/preview/references", fail_upload)
        names = ["lost", "offline", "normal"]
        q("#files").set_input_files([dict(files[0], name=n+".wav") for n in names])
        expect(q("#retry-files")).to_be_visible(timeout=15000)
        assert attempts == names + ["lost", "offline", "offline", "offline"], attempts
        expect(q("#total")).to_have_text("7 条")
        expect(q("#skipped li")).to_have_count(1)
        expect(q("#skipped li")).to_contain_text("offline")
        page.unroute("**/preview/references", fail_upload)
        q("#retry-files").click()
        expect(q("#import-progress")).to_contain_text("新增 1 · 已有 0 · 失败 0")
        expect(q("#total")).to_have_text("8 条")
        expect(q("#retry-files")).to_be_hidden()
        q("#pause-asr").click()
        expect(q("#queue-info")).to_be_empty(timeout=10000)
        browser.close()


if __name__ == "__main__":
    for suite in (check_import, workspace_tags, workspace_books, workspace_production):
        engine = Engine()
        release = Event()

        def transcribe(wav):
            release.wait(15)
            return "录音"

        options = dict(transcriber=transcribe) if suite is check_import else {}
        with TemporaryDirectory() as folder, serving(engine, preview_library=folder, **options) as backend:
            with subprocess.Popen(
                ["node", "preview.mjs"], cwd=Path(__file__).resolve().parents[1] / "webui",
                env=dict(os.environ, PORT="0", LOCALAPPDATA=folder, FD3_PORT=str(backend)),
                stdout=subprocess.PIPE, text=True,
            ) as proc:
                try:
                    port = int(proc.stdout.readline().strip().split(":")[-1])
                    if suite is check_import:
                        check_import(port, release)
                        print("import passed", flush=True)
                        continue
                    if suite is workspace_books:
                        check_theme(port, folder, backend)
                        check_mode(port, engine)
                        check_stream(port, engine)
                    suite.exercise(port)
                    print(suite.__name__, "passed", flush=True)
                finally:
                    proc.terminate()
