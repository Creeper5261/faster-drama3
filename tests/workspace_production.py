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
        page.add_init_script("""window.starts=0;
          const play=HTMLMediaElement.prototype.play;
          HTMLMediaElement.prototype.play=function(...args) {
            this.addEventListener('playing',()=>window.starts++,{once:true});
            return play.apply(this,args);
          };""")
        page.goto(origin)
        q = page.locator
        expect(q("#generate")).to_be_enabled()
        field, menu = q("#text"), q("#completion")
        field.fill("[")
        expect(menu).to_be_visible()
        start, box = menu.bounding_box(), field.bounding_box()
        assert box["x"] < start["x"] < box["x"] + 60
        assert box["y"] < start["y"] < box["y"] + 70
        field.fill("你好。\n再见。<")
        expect(menu).to_be_visible()
        moved = menu.bounding_box()
        assert moved["y"] > start["y"] + 20 and moved["x"] > start["x"] + 30
        field.press("Escape")
        expect(menu).to_be_hidden()
        field.fill("")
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
        expect(q("#bPaste")).to_have_value("甲：不要。\n乙：要。")
        q("#bFile").set_input_files({"name":"剧本.txt", "mimeType":"text/plain",
                                      "buffer":"小雨：好。\n林晓：好。".encode("gb18030")})
        expect(q("#bPreview")).to_contain_text("小雨")
        page.keyboard.press("Escape")
        q("#studio").click()
        q("#engineSettings").click()
        expect(q("#playMode")).to_have_value("live")
        q("#playMode").select_option("after")
        expect(q("#batchListen")).to_be_checked()
        q("#batchListen").uncheck()
        q("#temperature").fill("0.8")
        q("#top_k").fill("42")
        q("#savePrefs").click()
        expect(q("#settings")).to_be_hidden()
        q("#booksTab").click()
        q("#bNew").click()
        q("#bPaste").fill("小雨：回来吧。\n林晓: 好。\n小雨：[开心]回来吧。")
        q("#bParse").click()
        q("#bCreate").click()
        q("#bSaveCast").click()
        q("#bRun").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        assert [c["references"][0]["transcript"] for c in calls] == ["小雨", "林晓", "小雨"], calls
        assert [c["seed"] for c in calls] == [17, 18, 19]
        q("#studio").click()
        q("#text").fill("回来吧。")
        q("#generate").click()
        expect(q(".take .wave")).to_have_count(1)
        page.wait_for_function("window.starts===1", timeout=4000)
        q("#generate").click()
        expect(q(".take .wave")).to_have_count(2)
        page.reload()
        expect(q(".take .wave")).to_have_count(2)
        q("#manage").click()
        q("#checkAll").check()
        with page.expect_download() as merged:
            q("#mergeAudio").click()
        with wave.open(str(merged.value.path()), "rb") as audio:
            assert audio.readframes(audio.getnframes()) == PCM * 2
        with page.expect_download() as dl:
            q("#pack").click()
        with ZipFile(dl.value.path()) as archive:
            records = json.loads(archive.read("takes.json"))
            assert len(records) == 2
            assert all(r["sampling"]["top_k"] == 42 for r in records)
        q("#manage").click()
        q("#text").fill("尚未提交的修改")
        q("#engineSettings").click()
        expect(q("#batchListen")).not_to_be_checked()
        q("#playMode").select_option("off")
        q("#style").select_option(index=0)
        q("#savePrefs").click()
        expect(q("#settings")).to_be_hidden()
        q(".take [title='更多操作']").first.click()
        expect(q("#again .retryCount")).to_have_text("1")
        page.keyboard.press("Escape")
        q("#counts").get_by_text("自定义").click()
        q("#customCount").fill("4")
        q(".take [title='更多操作']").first.click()
        expect(q("#again .retryCount")).to_have_text("4")
        q("#again").click()
        expect(q("#jobs")).to_have_text("")
        expect(q("#text")).to_have_value("尚未提交的修改")
        expect(q(".take .wave")).to_have_count(6)
        assert page.evaluate("window.starts") == 0
        assert len(calls) == 9, calls
        assert all(c["temperature"] == 0.8 and c["top_k"] == 42 and c["input"] == "回来吧。" for c in calls[3:])
        # Reopen a completed book and reroll both unchanged and with a new voice.
        q("#booksTab").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        expect(q("#bScope")).to_have_value("all")
        expect(q("#bScope option[value=missing]")).to_be_disabled()
        q("#bRun").click()
        expect(q("#bTakes .row")).to_have_count(2)
        expect(q("#bRun")).to_be_enabled()
        assert [c["input"] for c in calls[-3:]] == [c["input"] for c in calls[:3]]
        assert [c["references"][0]["transcript"] for c in calls[-3:]] == ["小雨", "林晓", "小雨"]
        q("#bClear").click()
        expect(q("#bVoice")).to_contain_text("默认音色")
        q("#bRun").click()
        expect(q("#bTakes .row")).to_have_count(3)
        expect(q("#bRun")).to_be_enabled()
        assert len(calls) == 15
        assert not calls[-3].get("references")
        assert calls[-2]["references"][0]["transcript"] == "林晓"
        expect(q("#bTakes .row").last).to_contain_text("已选")
        q("#bCopies").select_option("2")
        q("#bRun").click()
        expect(q("#bTakes .row")).to_have_count(5)
        expect(q("#bRun")).to_be_enabled()
        page.reload()
        q("#booksTab").click()
        expect(q("#bTakes .row")).to_have_count(5)
        played = []

        def audios(req):
            if req.url.endswith("/preview/books") and req.post_data_json.get("action") == "audio":
                played.append(req.post_data_json["take"])

        page.on("request", audios)
        q("#bListen").click()
        expect(q("#bPosition")).to_contain_text("003 / 3")
        expect(q("#bListen")).to_have_text("连续试听")
        assert played == [10, 12, 14], played
        q("#bList button").first.click()
        q("#bListenMode").select_option("picked")
        q("#bListen").click()
        expect(q("#bPosition")).to_contain_text("003 / 3")
        expect(q("#bListen")).to_have_text("连续试听")
        assert played[3:] == [1, 2, 3], played
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
