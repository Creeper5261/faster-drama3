"""Edge workflow test against the local server with an isolated library."""

from tempfile import TemporaryDirectory
import base64
import io
import json
import wave
import zipfile

from playwright.sync_api import expect, sync_playwright
from http_service import PCM, Engine, serving, request


def check_cue_selection(field):
    def at(prefix):
        return field.evaluate("""(el, prefix) => {
          const s = getComputedStyle(el), ctx = document.createElement('canvas').getContext('2d');
          ctx.font = s.font;
          return {x: parseFloat(s.paddingLeft) + ctx.measureText(prefix).width + 2,
                  y: parseFloat(s.paddingTop) + parseFloat(s.fontSize)*.7};
        }""", prefix)

    def selected():
        return field.evaluate("el => el.value.slice(el.selectionStart, el.selectionEnd)")

    line = "[开心][笑声]<slow>今天</slow>好"
    field.fill(line)
    field.click(position=at("[开"))
    assert selected() == "[开心]", selected()
    field.press("Backspace")
    expect(field).to_have_value(line[4:])
    field.press("Control+z")
    expect(field).to_have_value(line)
    for prefix, marker in [("[开心][笑声]<s", "<slow>"), ("[开心][笑声]<slow>今天</s", "</slow>")]:
        field.click(position=at(prefix))
        field.page.wait_for_function("([id,tag])=>{const el=document.getElementById(id); return el.value.slice(el.selectionStart,el.selectionEnd)===tag}",
                                     arg=[field.get_attribute("id"),marker],timeout=1500)
        field.press("Delete")
        expect(field).to_have_value("[开心][笑声]今天好")
        field.press("Control+z")
        expect(field).to_have_value(line)
    field.dblclick(position=at("[开"))
    field.press("ArrowRight")
    field.press("Backspace")
    assert len(field.input_value()) == len(line)-1 and field.input_value().startswith("[")
    field.fill("<slow>今天</slow>")
    field.press("End")
    field.press("Backspace")
    expect(field).to_have_value("今天")
    field.fill("")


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
        expect(q("#booksTab")).to_be_enabled()
        def check_sidebar():
            tags = q("#guide").bounding_box()
            refs = q("#refpanel").bounding_box()
            assert tags["y"] + tags["height"] <= refs["y"]
            assert q("#moods").bounding_box()["y"] < refs["y"]

        check_sidebar()
        check_cue_selection(q("#text"))
        q("#find-clip").fill("演员")
        q(".clip-use").first.click()
        q(".attach").nth(1).click()
        tagged = "[开心][轻声]试一下。<slow>" + "长台词自动换行。" * 12 + "</slow>"
        q("#text").fill(tagged)
        colors = [q(f"#moods [data-cue={kind}]").first.evaluate("el=>getComputedStyle(el).color")
                  for kind in ("tone", "action", "local")]
        assert len(set(colors)) == 3
        assert q("#eg [data-cue=local] strong").first.evaluate("el=>getComputedStyle(el).color") == colors[2]
        q("#generate").click()
        expect(q(".take .wave")).to_have_count(1)
        expect(q(".takeinfo")).to_contain_text("种子")
        expect(q(".takeText")).to_have_text(tagged)
        expect(q(".refLines small")).to_have_count(2)
        assert q(".takeText").evaluate("el => el.clientHeight > 20 && el.scrollWidth <= el.clientWidth")
        assert q("#results .chunk").evaluate("el => el.scrollHeight <= el.clientHeight")
        q("#clearVoice").click()
        q("#renameFolder").click()
        q("#aliasFolder").select_option("演员")
        q("#aliasName").fill("小雨")
        q("#aliasForm .primary").click()
        expect(q("#folderDialog")).to_be_hidden()
        expect(q(".takeinfo")).to_contain_text("小雨 · 测试原话")
        expect(q(".takeinfo").get_by_text("详情", exact=True)).to_have_count(0)
        page.reload()
        expect(q(".takeText")).to_have_text(tagged)
        q("#clearVoice").click()
        q("#find-clip").fill("小雨")
        expect(q(".clip-use")).to_have_count(2)
        q("#find-clip").fill("演员")
        expect(q(".clip-use")).to_have_count(2)
        q("#find-clip").fill("")
        expect(q(".clip-row")).to_have_count(3)
        q(".clip-use").first.click()
        q(".attach").nth(1).click()
        q(".clip-use").nth(2).click()
        q(".clip-use").nth(2).click()
        q("#voiceChoice").click()
        expect(q("#chosenMenu .row")).to_have_count(3)
        q("#chosenMenu").get_by_text("移除", exact=True).first.click()
        expect(q("#chosenMenu .row")).to_have_count(2)
        page.keyboard.press("Escape")
        q("#clearVoice").click()
        expect(q(".clip-row.chosen")).to_have_count(0)
        q("#booksTab").click()
        check_sidebar()
        expect(q("#booksTab")).to_have_text("批量配音")
        expect(q("#openScript, #scriptDialog")).to_have_count(0)
        expect(q("#identity small a")).to_have_attribute("href", "https://github.com/Creeper5261/faster-drama3")
        bg = "(el) => getComputedStyle(el).backgroundColor"
        import_color = q("#bNew").evaluate(bg)
        q("#bNew").click()
        assert q("#bChoose").bounding_box()["x"] > q("#bName").bounding_box()["x"]
        q("#bPaste").fill("甲：你好。\n乙：你好。\n甲：你好。")
        q("#bParse").click()
        q("#bCreate").click()
        expect(q("#bCastMsg")).to_contain_text("同一个声音")
        assert q("#bCopies option").evaluate_all("xs=>xs.map(x=>+x.value)") == list(range(1,21))
        q("#bCast button").first.click()
        q("#bOptions summary").filter(has_text="小雨").click()
        expect(q("#bOptions details[open] button")).to_have_count(2)
        q("#bOptions details[open] button").first.click()
        expect(q("#bCastMsg")).to_be_empty()
        voice = q("#bCast button span").first
        expect(voice).to_contain_text("小雨 · 测试原话")
        assert voice.evaluate("""el => {
          const name = el.textContent;
          el.textContent = '赛飞儿 · ' + '很长的参考原话'.repeat(20);
          const box = el.getBoundingClientRect(), button = el.parentElement.getBoundingClientRect();
          const fits = box.left >= button.left && box.right < button.right &&
            el.scrollWidth > el.clientWidth && getComputedStyle(el).textOverflow === 'ellipsis';
          el.textContent = name;
          return fits;
        }""")
        q("#bSaveCast").click()
        expect(q("#bAssign")).to_be_hidden()
        assert q("#bNew").evaluate(bg) == import_color
        assert q("#bRun").evaluate(bg) == q("#generate").evaluate(bg) != import_color
        assert q(".bookActions button").all_text_contents() == ["分配声音", "连续试听", "导出作品"]
        expect(q("#side")).to_be_visible()
        assert q("#side").bounding_box()["x"] < q("#bWork").bounding_box()["x"] < q("#bList").bounding_box()["x"]
        q("#directory").select_option(label="未归类")
        expect(q(".clip-row")).to_have_count(1)
        q(".clip-use").click()
        expect(q("#bVoice")).to_contain_text("未归类")
        q("#directory").select_option("演员")
        q(".attach").first.click()
        q(".clip-use").nth(1).click()
        expect(q("#bVoice")).to_contain_text("3 段参考")
        q("#bVoice").click()
        expect(q("#chosenMenu .row")).to_have_count(3)
        page.keyboard.press("Escape")
        q("#bClear").click()
        expect(q("#bVoice")).to_contain_text("默认音色")
        expect(q("#bManual")).to_be_visible()
        q("#bNext").click()
        q("#bNext").click()
        expect(q("#bVoice")).to_contain_text("小雨")
        q("#bPrev").click()
        q("#bPrev").click()
        q("#bVoices").click()
        expect(q("#bOverwrite")).to_be_checked()
        q("#bOverwrite").uncheck()
        q("#bSaveCast").click()
        expect(q("#bAssign")).to_be_hidden()
        expect(q("#bVoice")).to_contain_text("默认音色")
        page.reload()
        q("#booksTab").click()
        expect(q("#bManual")).to_be_visible()
        q("#bVoices").click()
        expect(q("#bOverwrite")).to_be_checked()
        q("#bSaveCast").click()
        expect(q("#bVoice")).to_contain_text("小雨")
        expect(q("#bManual")).to_be_hidden()
        check_cue_selection(q("#bText"))
        q("#bText").fill("[")
        expect(q("#bSuggest")).to_be_visible()
        field, popup = q("#bText").bounding_box(), q("#bSuggest").bounding_box()
        assert field["x"] < popup["x"] < field["x"] + 65
        assert field["y"] < popup["y"] < field["y"] + 75
        q("#bText").fill("你好。")
        q("#bText").press("Home")
        q("#moods button").filter(has_text="开心").first.click()
        expect(q("#bText")).to_have_value("[开心]你好。")
        q("#bText").fill("修改中")
        q("#bNext").click()
        q("#bPrev").click()
        expect(q("#bText")).to_have_value("修改中")
        q("#bEdit").click()
        expect(q("#bStatus")).to_contain_text("已保存")
        width = q("#bWork").bounding_box()["width"]
        handle = q("#bSidebar").bounding_box()
        panel = q("#books").bounding_box()
        assert abs(handle["x"] + handle["width"]/2 - panel["x"]) < 1
        assert abs(handle["y"] + handle["height"]/2 - panel["y"] - panel["height"]/2) < 1
        q("#bSidebar").click()
        expect(q("#side")).to_be_hidden()
        assert q("#bSidebar").bounding_box()["x"] == 0
        assert q("#bWork").bounding_box()["width"] > width
        q("#bSidebar").click()
        expect(q("#side")).to_be_visible()
        q("#bAuto").check()
        page.evaluate("""() => {
          window.follow = [];
          const pos = document.querySelector('#bPosition');
          new MutationObserver(() => window.follow.push(pos.textContent.trim().slice(0,3)))
            .observe(pos, {childList:true});
        }""")
        q("#bRun").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        expect(q("#bRun")).to_be_enabled()
        expect(q("#bPosition")).to_contain_text("003 / 3")
        expect(q("#bListen")).to_have_text("连续试听")
        assert page.evaluate("follow") == ["002", "003"]
        expect(q("#bPlayer")).to_be_hidden()
        expect(q("#bTakes .wave svg")).to_be_visible()
        q("#bOne").click()
        expect(q("#bTakes .row")).to_have_count(2)
        expect(q("#bTakes .wave svg")).to_have_count(2)
        expect(q("#bRun")).to_be_enabled()
        expect(q("#bScope")).to_have_value("all")
        q("#bTakes .row").first.get_by_text("☆ 选用").click()
        expect(q("#bTakes .row").first).to_contain_text("已选")
        page.reload()
        q("#booksTab").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        q("#bSearch").fill("不存在")
        expect(q("#bOne")).to_be_hidden()
        q("#bSearch").fill("")
        expect(q("#bOne")).to_be_visible()
        expect(q("#bOrder, #bStart")).to_have_count(0)
        q("#bList button").first.click()
        expect(q("#bText")).to_be_visible()
        q("#bListen").click()
        expect(q("#bPosition")).to_contain_text("003 / 3")
        expect(q("#bText")).to_be_visible()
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
        page.reload()
        q("#booksTab").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        q("#bAuto").uncheck()
        q("#bList button").first.click()
        q("#bText").fill("只补这一句")
        q("#bEdit").click()
        expect(q("#bCount")).to_contain_text("已选 2 / 3")
        q("#bScope").select_option("missing")
        q("#bRun").click()
        expect(q("#bCount")).to_contain_text("已选 3 / 3")
        expect(q("#bScope")).to_have_value("all")
        q("#bNext").click()
        expect(q("#bTakes .row")).to_have_count(1)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as port:
        exercise(port)
