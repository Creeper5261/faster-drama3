"""Edge workflow test against the local server with an isolated library."""

from tempfile import TemporaryDirectory
import base64
import io
import json
import wave
import zipfile

from playwright.sync_api import expect, sync_playwright
from http_service import PCM, Engine, serving, request


def exercise(port):
    url = f"http://127.0.0.1:{port}"
    assert request(port, path="/preview/books", body={"action": "list"})[0] == 403
    sample = io.BytesIO()
    with wave.open(sample, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(PCM)
    for name in ["演员/01", "演员/02", "单条"]:
        data = dict(action="save", name=name, transcript="测试原话",
                    audio=base64.b64encode(sample.getvalue()).decode())
        assert request(port, path="/preview/references", body=data, Origin=url)[0] == 200
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")
        page = browser.new_page()
        errors = []
        page.on("pageerror", errors.append)
        q = page.locator
        page.goto(url)
        q("#booksTab").click()
        q("#bNew").click()
        q("#bPaste").fill("甲：你好。\n乙：你好。\n甲：你好。")
        q("#bParse").click()
        q("#bCreate").click()
        q("#bCast button").first.click()
        q("#bOptions summary").filter(has_text="演员").click()
        expect(q("#bOptions details[open] button")).to_have_count(2)
        q("#bOptions details[open] button").first.click()
        q("#bSaveCast").click()
        expect(q("#bAssign")).to_be_hidden()
        expect(q("#side")).to_be_visible()
        q("#directory").select_option(label="未归类")
        expect(q(".clip-row")).to_have_count(1)
        q(".clip-use").click()
        expect(q("#bVoice")).to_contain_text("未归类")
        q("#bText").click()
        q("#moods button").filter(has_text="开心").first.click()
        expect(q("#bText")).to_have_value("[开心]你好。")
        q("#bText").fill("修改中")
        q("#bNext").click()
        q("#bPrev").click()
        expect(q("#bText")).to_have_value("修改中")
        q("#bEdit").click()
        expect(q("#bStatus")).to_contain_text("已保存")
        q("#bRun").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        expect(q("#bRun")).to_be_enabled()
        q("#bNext").click()
        q("#bNext").click()
        q("#bOne").click()
        expect(q("#bTakes .row")).to_have_count(2)
        q("#bTakes .row").first.get_by_text("☆ 选用").click()
        expect(q("#bTakes .row").first).to_contain_text("已选")
        page.reload()
        q("#booksTab").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        q("#bSearch").fill("不存在")
        expect(q("#bOne")).to_be_hidden()
        q("#bSearch").fill("")
        expect(q("#bOne")).to_be_visible()
        q("#bOrder").click()
        expect(q("#bList")).to_contain_text("连听")
        q("#bStart").click()
        expect(q("#bPosition")).to_contain_text("003 / 3")
        q("#bOrder").click()
        q("#bExport").click()
        q("#bGap").fill("500")
        q("#bFolders").check()
        with page.expect_download() as ev:
            q("#bDownload").click()
        with zipfile.ZipFile(ev.value.path()) as z:
            assert z.testzip() is None
            records = json.loads(z.read("metadata.json"))
            assert [r["text"] for r in records] == ["修改中", "你好。", "你好。"]
            assert len(set(r["file"] for r in records)) == 3
            assert records[1]["from_ms"] - records[0]["to_ms"] == 500
            with wave.open(io.BytesIO(z.read("合并.wav"))) as f:
                assert round(f.getnframes() * 1000 / 44100) == records[-1]["to_ms"]
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
