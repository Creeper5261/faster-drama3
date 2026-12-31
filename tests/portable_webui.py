"""Small fixtures for the Windows archive. Real hardware smoke lives alongside the builder."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging/windows"))
import build_webui
from portable import launch
from faster_drama3 import _asr, models


def fake_runtime(stage, *_):
    app = stage / "app"
    app.mkdir()
    (app / "LICENSE").write_bytes(b"MIT")
    (app / "runtime.lock.json").write_bytes(b"[]")


class Portable(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = b"GGUF" + bytes(range(128))
        self.model = self.root / "base.gguf"
        self.model.write_bytes(self.data)
        self.q4 = launch.Q4._replace(size=len(self.data), digest=sha256(self.data).hexdigest(),
                                     terms={"Notice": sha256(b"notice").hexdigest()})
        (self.root / "Notice").write_bytes(b"notice")
        for target in (build_webui, launch):
            pin = patch.object(target, "Q4", self.q4)
            pin.start()
            self.addCleanup(pin.stop)
        for item in _asr._FILES:
            (self.root / item.file).write_bytes(b"asr")
        asr = patch.object(_asr, "_FILES", tuple(
            item._replace(size=3, digest=sha256(b"asr").hexdigest()) for item in _asr._FILES))
        asr.start()
        self.addCleanup(asr.stop)
        network = patch.object(models, "_open", side_effect=AssertionError("unexpected download"))
        self.network = network.start()
        self.addCleanup(network.stop)

    def build(self, **kwargs):
        result = self.root / "result.zip"
        with patch.object(build_webui, "runtime", fake_runtime):
            build_webui.build(*(self.root,) * 5, result, **kwargs)
        with ZipFile(result) as archive:
            archive.extractall(self.root / "install")
        self.app = self.root / "install/app"
        self.folder = self.root / "install/models"
        self.cmd = (self.root / "install/启动配音.cmd").read_text("utf-8")

    def test_full_offline_even_if_incomplete(self):
        self.build(q4=self.model)
        self.assertNotIn("--download", self.cmd)
        self.assertFalse((self.app / "download.json").exists())
        path, asr = launch.prepare(self.folder, None)
        self.assertTrue(self.q4.matches(path))
        self.assertEqual(_asr._weights(asr), asr)
        path.rename(self.root / "held.gguf")
        with self.assertRaisesRegex(ValueError, "gguf"):
            launch.prepare(self.folder, None)

    def test_do_not_publish_mismatched_weights_or_terms(self):
        self.model.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.build(q4=self.model)
        (self.root / "Notice").write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.build()
        self.assertFalse((self.root / "result.zip").exists())

    def test_download_build_reuses_existing_and_does_not_overwrite(self):
        self.build()
        self.assertIn("--download", self.cmd)
        source = json.loads((self.app / "download.json").read_text())
        self.assertEqual(source, {"card": self.q4.card, "revision": self.q4.revision})
        path = self.folder / self.q4.file
        self.assertFalse(path.exists())
        path.write_bytes(b"partial")
        with self.assertRaises(ValueError):
            launch.prepare(self.folder, source)
        self.assertEqual(path.read_bytes(), b"partial")
        path.write_bytes(self.data)
        self.assertEqual(launch.prepare(self.folder, source)[0], path)
        (self.folder / "SenseVoiceSmall/tokens.txt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "tokens"):
            launch.prepare(self.folder, source)

    def test_separate_transport_same_pinned_digest(self):
        self.build(modelscope="org/repo", revision="v1")
        source = json.loads((self.app / "download.json").read_text())
        with self.assertRaisesRegex(ValueError, "下载源"):
            launch.prepare(self.folder, dict(card="https://example.com", revision="x"))
        partial = self.folder / f"{self.q4.file}.{self.q4.digest[:12]}.part"
        partial.write_bytes(self.data[:4])
        response = io.BytesIO(self.data[4:])
        response.status = 206
        response.headers = {"Content-Range": f"bytes 4-{self.q4.size-1}/{self.q4.size}"}
        self.network.side_effect = None
        self.network.return_value = response
        path, _ = launch.prepare(self.folder, source)
        self.network.assert_called_once_with(f"https://modelscope.cn/models/org/repo/resolve/v1/{self.q4.file}",
                                             anonymous=True, Range="bytes=4-")
        self.assertTrue(self.q4.matches(path))
        self.assertFalse(partial.exists())

    def test_shutdown_grace_and_bounded_recovery(self):
        child = Mock()
        launch.stop(child)
        child.stdin.close.assert_called_once()
        child.kill.assert_not_called()
        child = Mock()
        child.wait.side_effect = [subprocess.TimeoutExpired("fd3-server", 15), 1]
        launch.stop(child)
        child.stdin.close.assert_called_once()
        child.kill.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
