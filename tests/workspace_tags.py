"""Run with Playwright and Edge. Temporary library, no GPU or user recordings."""
import base64
import io
from tempfile import TemporaryDirectory
import wave

from playwright.sync_api import expect, sync_playwright

from http_service import Engine, PCM, request, serving


def exercise(port):
    url = f"http://127.0.0.1:{port}"
    path = "/preview/references"

    def call(**data):
        status, _, result = request(port, path=path, body=data, Origin=url)
        assert status == 200, result
        return result

    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(PCM)
    for k in range(2):
        call(action="save", name=f"test{k}", transcript="你好", audio=base64.b64encode(out.getvalue()).decode())

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        errors = []
        page.on("pageerror", errors.append)
        page.goto(url)
        manager = page.locator("dialog.cueManager[open]")
        form = page.locator("dialog.cueForm[open]")

        def click(root, text):
            root.get_by_text(text, exact=True).click()

        def save():
            click(manager, "保存")
            if form.count():
                click(form, "更新标签")
            expect(manager).to_have_count(0)

        def add(name):
            click(manager, "＋ 添加标签")
            form.locator("input").first.fill(name)
            click(form, "添加")

        def reference_group():
            page.get_by_role("button", name="管理参考标签").click()
            manager.locator("nav button").nth(1).click()

        for section, tag in [("管理参考标签", "干声"), ("管理表达标签", "刚睡醒")]:
            page.get_by_role("button", name=section).click()
            click(manager, "＋ 新建分组")
            form.locator("input").fill("场景")
            for dark in (True, False):
                page.evaluate("v => document.body.classList.toggle('dark', v)", dark)
                assert form.locator(".cuePrimary").evaluate(
                    "b => getComputedStyle(b).color !== getComputedStyle(b).backgroundColor")
            click(form, "新建")
            add(tag)
            save()

        page.locator(".clip-play").first.click()
        click(page.locator(".referencePicker"), "干声")
        page.locator("#update-clip").click()
        expect(page.locator("#clip-status")).to_have_text("已保存")
        page.locator("#close-ref").click()
        page.get_by_label("按参考标签筛选").select_option(label="干声")
        expect(page.locator("#total")).to_contain_text("1 / 2")
        reference_group()
        click(manager, "编辑")
        form.locator("input").fill("近讲")
        click(form, "确定")
        save()
        page.reload()
        click(page.locator("#moods"), "刚睡醒")
        expect(page.locator("#text")).to_have_value("[刚睡醒]")
        page.locator("#text").fill("[温")
        expect(page.locator("#completion")).to_contain_text("[温柔]")
        reference_group()
        click(manager, "删除")
        add("近讲")
        save()
        assert call(action="catalog")["items"][0]["tags"] == "近讲"
        reference_group()
        click(manager, "删除")
        save()
        for item in call(action="catalog")["items"]:
            assert not item["tags"] and item["transcript"] == "你好"
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as local_port:
        exercise(local_port)
