"""Exercise batch history, script roles and sampling in Edge without a GPU."""
import base64
import io
import json
from tempfile import TemporaryDirectory
import wave
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

from http_service import Engine, PCM, request, serving


def exercise(port):
    origin = f"http://127.0.0.1:{port}"
    clip = io.BytesIO()
    with wave.open(clip, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(PCM)
    for name in ("小雨", "林晓"):
        data = dict(action="save", name=name, transcript=name, audio=base64.b64encode(clip.getvalue()).decode())
        assert request(port, path="/preview/references", body=data, Origin=origin)[0] == 200

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        errors, calls = [], []
        page.on("pageerror", errors.append)

        def track(req):
            if req.url.endswith("/v1/audio/speech") and not req.post_data_json.get("max_frames"):
                calls.append(req.post_data_json)

        page.on("request", track)
        page.goto(origin)
        q = page.locator
        expect(q("#generate")).to_be_enabled()
        q('.clip-use[title="使用 小雨"]').click()
        q('.clip-row:has(.clip-use[title="使用 林晓"]) .attach').click()
        q("#voiceChoice").click()
        expect(q("#chosenMenu .row")).to_have_count(2)
        page.keyboard.press("Escape")
        q("#savePreset").click()
        q("#presetName").fill("双参考")
        q("#keepSampling").check()
        q("#nameForm .primary").click()
        expect(q("#voiceChoice")).to_contain_text("双参考")
        page.reload()
        q("#presetsBtn").click()
        q("#voiceSearch").fill("双参")
        q("#voiceList").get_by_text("双参考", exact=True).click()
        q("#voiceChoice").click()
        expect(q("#chosenMenu .row")).to_have_count(2)
        page.keyboard.press("Escape")
        q("#presetsBtn").click()
        q("#voiceList").get_by_text("编辑", exact=True).click()
        expect(q("#presetRefs .row")).to_have_count(2)
        q("#presetRefs button").last.click()
        expect(q("#presetRefs .row")).to_have_count(1)
        page.keyboard.press("Control+z")
        expect(q("#presetRefs .row")).to_have_count(2)
        q("#edit_top_k").fill("43")
        q("#updatePreset").click()
        expect(q("#presetEdit")).to_be_hidden()
        page.reload()
        q("#presetsBtn").click()
        q("#voiceList").get_by_text("编辑", exact=True).click()
        expect(q("#edit_top_k")).to_have_value("43")
        q("#cancelPreset").click()
        q("#presetsBtn").click()
        q("#voiceList").get_by_text("双参考", exact=True).click()
        q("#clearVoice").click()
        q("#text").fill("甲：不要。\n乙：要。")
        q("#detectRoles").click()
        expect(q("#voiceWarning")).to_be_visible()
        q("#scriptBox").fill("")
        q("#txtFile").set_input_files({"name":"剧本.txt", "mimeType":"text/plain",
                                      "buffer":"小雨：好。\n林晓：好。".encode("gb18030")})
        expect(q("#scriptBox")).to_have_value("小雨：好。\n林晓：好。")
        expect(q("#voiceWarning")).to_be_hidden()
        page.keyboard.press("Escape")
        q("#engineSettings").click()
        q("#temperature").fill("0.8")
        q("#top_k").fill("42")
        q("#savePrefs").click()
        expect(q("#settings")).to_be_hidden()
        q("#openScript").click()
        q("#scriptBox").fill("小雨：")
        expect(q("#scriptForm .primary")).to_be_disabled()
        q("#scriptBox").fill("小雨：回来吧。\n林晓: 好。\n小雨：[开心]回来吧。")
        q("#copies").fill("1.5")
        expect(q("#scriptForm .primary")).to_be_disabled()
        q("#copies").fill("2")
        page.keyboard.press("Escape")
        q("#openScript").click()
        expect(q("#copies")).to_have_value("2")
        q("#copies").fill("1")
        q("#scriptForm .primary").click()
        expect(q(".wave")).to_have_count(3)
        assert [c["references"][0]["transcript"] for c in calls] == ["小雨", "林晓", "小雨"], calls
        assert [c["seed"] for c in calls] == [17, 18, 19]
        page.reload()
        expect(q(".wave")).to_have_count(3)
        expect(q(".takeID")).to_have_text(["001", "002", "003"])
        q("#manage").click()
        q("#checkAll").check()
        with page.expect_download() as merged:
            q("#mergeAudio").click()
        with wave.open(str(merged.value.path()), "rb") as audio:
            assert audio.readframes(audio.getnframes()) == PCM * 3
        with page.expect_download() as dl:
            q("#pack").click()
        with ZipFile(dl.value.path()) as archive:
            records = json.loads(archive.read("takes.json"))
            assert [r["scriptLine"] for r in records] == [1, 2, 3]
            assert all(r["sampling"]["top_k"] == 42 for r in records)
        q("#manage").click()
        q("#text").fill("尚未提交的修改")
        q("#engineSettings").click()
        q("#style").select_option(index=0)
        q("#savePrefs").click()
        expect(q("#settings")).to_be_hidden()
        q(".take [title='更多操作']").first.click()
        q("#again").click()
        expect(q("#jobs")).to_have_text("")
        expect(q("#text")).to_have_value("尚未提交的修改")
        expect(q(".takeID")).to_have_text(["001", "001", "001", "001", "002", "003"])
        q("#manage").click()
        q("#checkAll").check()
        q("#mergeAudio").click()
        expect(q("#toast")).to_contain_text("请只选一个")
        assert len(calls) == 6, calls
        assert all(c["temperature"] == 0.8 and c["top_k"] == 42 and c["input"] == "回来吧。" for c in calls[3:])
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
