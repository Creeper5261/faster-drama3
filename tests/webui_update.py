"""Release checks for the portable WebUI. No network, private key or live model required."""
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packaging/windows"), str(ROOT / "python")]
from portable import update

# A test-only signature over this exact manifest. Its key is unrelated to production.
PUBLIC = bytes.fromhex("c9d6e2feff4495101894dc90df106ff16f7c5358b513db2e94fa7d39a3930e13")
SIGNED = dict(product=update.PRODUCT, version="1.2.3", size=42, sha256="a" * 64,
              signature="dee113e9f3031bd55d3ea581205eae71b09596187e333b8a509adfb34227f70c"
                        "e505a93edd265e405db2c4c64faa5fcc03b344b020440d4fbc9bda8402fa1305")


class Response(io.BytesIO):
    status = 200


class Check(unittest.TestCase):
    def test_only_stable_versions(self):
        self.assertGreater(update.version("0.10.1"), update.version("0.9.100"))
        for bad in ("", "1.0.0rc5", "../1.0.0", "01.0.0", "1.0", 1):
            with self.assertRaises(ValueError):
                update.version(bad)

    def test_invalid_or_unavailable_manifest(self):
        for payload in (b"<html>", b"{}", b"x" * 8193, b"null", b"[]"):
            with patch.object(update.models, "_open", side_effect=[Response(payload), OSError()]):
                with self.assertRaises(OSError):
                    update.latest(PUBLIC)

    @unittest.skipUnless(sys.platform == "win32" and
                         Path(sys.executable).with_name("libcrypto-3.dll").is_file(),
                         "requires Windows Python with OpenSSL 3")
    def test_signature_and_unreachable_github(self):
        actual = update.c.CDLL
        dll = Path(sys.executable).with_name("libcrypto-3.dll")
        with patch.object(update.c, "CDLL", side_effect=lambda _: actual(str(dll))):
            with patch.object(update.models, "_open",
                              side_effect=[Response(json.dumps(SIGNED).encode()), OSError()]) as remote:
                entry, sources = update.latest(PUBLIC)
                self.assertEqual(entry["version"], "1.2.3")
                self.assertEqual(sources, [update.HUB])
                self.assertTrue(all(call.kwargs["anonymous"] for call in remote.call_args_list))
            for delta in ({"size": 43}, {"version": "1.2.4"}, {"sha256": "b" * 64},
                          {"signature": "00" * 64}, {"product": "other"}, {"url": "https://example.org"}):
                with self.assertRaises(ValueError):
                    update.decode(json.dumps({**SIGNED, **delta}), PUBLIC)
            with self.assertRaises(ValueError):
                update.decode(json.dumps(SIGNED), bytes(32))

    def test_choose_latest_or_reject_conflicting_sources(self):
        def compare(left, right):
            with patch.object(update.models, "_open", side_effect=[Response(), Response()]), \
                 patch.object(update, "decode", side_effect=[left, right]):
                return update.latest(PUBLIC)

        older = dict(SIGNED, version="1.2.2")
        github = f"{update.RELEASES}/download/v1.2.3"
        self.assertEqual(compare(older, SIGNED), (SIGNED, [github]))
        self.assertEqual(compare(SIGNED, older), (SIGNED, [update.HUB]))
        self.assertEqual(compare(SIGNED, SIGNED), (SIGNED, [update.HUB, github]))
        with self.assertRaises(ValueError):
            compare(SIGNED, dict(SIGNED, sha256="0" * 64))

    def test_equal_or_older_version_never_installs(self):
        with TemporaryDirectory() as tmp:
            app = Path(tmp)
            (app / "version.txt").write_text("1.2.3", encoding="ascii")
            (app / "webui-ed25519.pub").write_text(PUBLIC.hex(), encoding="ascii")
            with patch.object(update, "APP", app), patch.object(update, "fetch") as fetch:
                for value in ("1.2.2", "1.2.3", "1.2.4"):
                    result = dict(SIGNED, version=value), [update.HUB]
                    with patch.object(update, "latest", return_value=result), \
                         patch("builtins.input", return_value="n") as ask:
                        update.main()
                        self.assertEqual(ask.called, value == "1.2.4")
                        fetch.assert_not_called()

    def test_mirror_falls_back_to_versioned_release(self):
        sources = [update.HUB, f"{update.RELEASES}/download/v1.2.3"]
        with TemporaryDirectory() as tmp:
            with patch.object(update.models, "_fetch", side_effect=[update.models._Interrupted(), None]) as fetch:
                update.fetch(SIGNED, Path(tmp), sources)
            first, second = [call.args[1] for call in fetch.call_args_list]
            self.assertEqual(first.url, f"{update.HUB}/{update.ARCHIVE}")
            self.assertEqual(second.url, f"{update.RELEASES}/download/v1.2.3/{update.ARCHIVE}")
            self.assertEqual(first.digest, second.digest)
            with patch.object(update.models, "_fetch", side_effect=ValueError("digest")) as fetch:
                with self.assertRaises(ValueError):
                    update.fetch(SIGNED, Path(tmp), sources)
                self.assertEqual(fetch.call_count, 1)

    def test_single_source_never_contacts_an_unconfirmed_mirror(self):
        for source in (update.HUB, f"{update.RELEASES}/download/v1.2.3"):
            with patch.object(update.models, "_fetch", side_effect=update.models._Interrupted()) as fetch:
                with self.assertRaises(update.models._Interrupted):
                    update.fetch(SIGNED, Path("unused"), [source])
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(fetch.call_args.args[1].url, f"{source}/{update.ARCHIVE}")

    def test_background_activates_only_a_complete_newer_package(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            app = root / "app"
            app.mkdir()
            (app / "version.txt").write_text("1.2.2", encoding="ascii")
            (app / "webui-ed25519.pub").write_text(PUBLIC.hex(), encoding="ascii")
            archive = root / "program.zip"
            with ZipFile(archive, "w") as z:
                for name in ("启动配音.cmd", "检查更新.cmd", "app/launch.py", "app/update.py",
                             "app/download.json", "app/bin/runtime/python.exe", "app/bin/fd3_api.dll",
                             "app/bin/fd3-server.exe", "app/webui-ed25519.pub"):
                    z.writestr(name, b"fixture")
                z.writestr("app/version.txt", "1.2.3")
            entry = dict(SIGNED, size=archive.stat().st_size)
            with patch.object(update, "latest", return_value=(entry, [update.HUB])) as latest, \
                    patch.object(update, "fetch", return_value=archive) as fetch, \
                    patch("builtins.input", side_effect=AssertionError("interactive update")):
                update.background(app)
                self.assertEqual(update.active(app), app)
                entry["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
                update.background(app)
                new = app / "versions/1.2.3/app"
                self.assertEqual(update.active(app), new)
                update.background(app)
                self.assertEqual(fetch.call_count, 2)
                latest.side_effect = OSError("offline")
                update.background(app)
                self.assertEqual(update.active(app), new)
                (app / "versions/current").write_text("../elsewhere", encoding="ascii")
                self.assertEqual(update.active(app), app)

    def test_side_by_side_install(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "旧版"
            (root / "models").mkdir(parents=True)
            model = root / "models" / update.Q4.file
            model.write_bytes(b"abc")
            q4 = update.Q4._replace(size=3, digest=hashlib.sha256(b"abc").hexdigest())
            archive = root / "download.zip"
            with ZipFile(archive, "w") as z:
                for file in ("启动配音.cmd", "检查更新.cmd", "app/launch.py", "app/update.py",
                             "app/download.json", "app/bin/runtime/python.exe", "app/bin/fd3_api.dll",
                             "app/bin/fd3-server.exe", "app/webui-ed25519.pub"):
                    z.writestr(file, b"stub")
                z.writestr("app/version.txt", "1.2.3")
            entry = dict(SIGNED, size=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
            with patch.object(update, "Q4", q4):
                with self.assertRaises(ValueError):
                    update.install(root, dict(entry, sha256="0" * 64), archive)
                with self.assertRaises(ValueError):
                    update.install(root, dict(entry, version="2.3.4"), archive)
                self.assertEqual(list(Path(tmp).iterdir()), [root])
                new = update.install(root, entry, archive)
                self.assertTrue(model.samefile(new / "models" / q4.file))
                self.assertEqual(model.read_bytes(), b"abc")
                with self.assertRaises(FileExistsError):
                    update.install(root, entry, archive)


if __name__ == "__main__":
    unittest.main()
