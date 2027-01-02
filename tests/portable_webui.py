"""Small fixtures for the Windows archive. Real hardware smoke lives alongside the builder."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging/windows"))
import build_webui
from portable import launch
from faster_drama3 import _asr, models, _portable


def fake_runtime(stage, *_):
    app = stage / "app"
    app.mkdir()
    (app / "LICENSE").write_bytes(b"MIT")
    (app / "runtime.lock.json").write_bytes(b"[]")


class Portable(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        job = patch.object(launch, "bind_lifetime")
        job.start()
        self.addCleanup(job.stop)
        self.root = Path(folder.name)
        self.data = b"GGUF" + bytes(range(128))
        self.model = self.root / "base.gguf"
        self.model.write_bytes(self.data)
        self.q4 = _portable.Q4._replace(size=len(self.data), digest=sha256(self.data).hexdigest(),
                                     terms={"Notice": sha256(b"notice").hexdigest()})
        self.mirror = self.q4._replace(card="https://modelscope.cn/models/org/repo", revision="v1")
        for key, value in (("SAMPLE", 32), ("SAMPLE_SHA", sha256(self.data[:32]).hexdigest())):
            sample = patch.object(_portable, key, value)
            sample.start()
            self.addCleanup(sample.stop)
        (self.root / "Notice").write_bytes(b"notice")
        for target in (build_webui, _portable):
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
        path, asr = _portable.prepare(self.folder, None)
        self.assertTrue(self.q4.matches(path))
        self.assertEqual(_asr._weights(asr), asr)
        path.rename(self.root / "held.gguf")
        with self.assertRaisesRegex(ValueError, "gguf"):
            _portable.prepare(self.folder, None)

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
            _portable.prepare(self.folder, source)
        self.assertEqual(path.read_bytes(), b"partial")
        path.write_bytes(self.data)
        self.assertEqual(_portable.prepare(self.folder, source)[0], path)
        (self.folder / "SenseVoiceSmall/tokens.txt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "tokens"):
            _portable.prepare(self.folder, source)

    def test_edge_rendering_preference(self):
        edge = self.root / "Microsoft/Edge/Application/msedge.exe"
        edge.parent.mkdir(parents=True)
        edge.touch()
        with patch.dict(launch.os.environ, {"ProgramFiles(x86)": str(self.root)}), \
                patch.object(launch.server, "interface_root", return_value=self.root), \
                patch.object(launch.subprocess, "Popen") as spawn:
            launch.show(50201, True)
            default = spawn.call_args.args[0]
            self.assertIn("--disable-gpu", default)
            self.assertIn(f"--user-data-dir={self.root / 'Edge-Compatibility'}", default)
            launch.server.interface_gpu(self.root, True)
            launch.show(50201, True)
            self.assertEqual(spawn.call_args.args[0], [a for a in default if a != "--disable-gpu"])
            launch.server.interface_gpu(self.root, False)
            launch.show(50201, True)
            self.assertEqual(spawn.call_args.args[0], default)

    def test_reuse_browser_origin_only_if_free(self):
        path = self.root / "last-port"
        self.assertEqual(launch.preferred_port(self.root), "0")
        path.write_text("invalid", encoding="ascii")
        self.assertEqual(launch.preferred_port(self.root), "0")
        with launch.socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = str(busy.getsockname()[1])
            path.write_text(port, encoding="ascii")
            self.assertEqual(launch.preferred_port(self.root), "0")
        self.assertEqual(launch.preferred_port(self.root), port)

    def test_separate_transport_same_pinned_digest(self):
        self.build(modelscope="org/repo", revision="v1")
        source = json.loads((self.app / "download.json").read_text())
        with self.assertRaisesRegex(ValueError, "下载源"):
            _portable.prepare(self.folder, dict(card="https://example.com", revision="x"))
        partial = self.folder / f"{self.q4.file}.{self.q4.digest[:12]}.part"
        partial.write_bytes(self.data[:4])
        response = io.BytesIO(self.data[4:])
        response.status = 206
        response.headers = {"Content-Range": f"bytes 4-{self.q4.size-1}/{self.q4.size}"}
        self.network.side_effect = None
        self.network.return_value = response
        with patch.object(_portable, "_prefer", return_value=(self.mirror, self.q4)):
            path, _ = _portable.prepare(self.folder, source)
        self.network.assert_called_once_with(f"https://modelscope.cn/models/org/repo/resolve/v1/{self.q4.file}",
                                             anonymous=True, Range="bytes=4-")
        self.assertTrue(self.q4.matches(path))
        self.assertFalse(partial.exists())

    def reply(self, body, start=0, end=None):
        response = io.BytesIO(body)
        response.status = 206
        end = len(self.data) - 1 if end is None else end
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(self.data)}"}
        return response

    def test_anonymous_race_rejects_corrupt_and_non_range_samples(self):
        for bad in ("hash", "range", "timeout"):
            calls = []

            def get(url, **kwargs):
                calls.append((url, kwargs))
                if url == self.q4.url:
                    return self.reply(self.data[:32], end=31)
                if bad == "timeout":
                    raise TimeoutError()
                response = self.reply(bytes(32) if bad == "hash" else self.data[:32], end=31)
                if bad == "range":
                    response.status = 200
                return response

            self.network.side_effect = get
            self.assertEqual(_portable._prefer(self.mirror), (self.q4, self.mirror))
            self.assertCountEqual([u for u, _ in calls], [self.q4.url, self.mirror.url])
            for _, options in calls:
                self.assertEqual(options, {"anonymous": True, "timeout": _portable.PROBE_SECONDS,
                                           "Range": "bytes=0-31"})

    def test_blocked_endpoint_does_not_hold_up_the_faster_source(self):
        for slow, fast in ((self.q4, self.mirror), (self.mirror, self.q4)):
            unblock, finished = Event(), Event()

            def get(url, **kwargs):
                if url == slow.url:
                    unblock.wait(4)
                    finished.set()
                return self.reply(self.data[:32], end=31)

            self.network.side_effect = get
            try:
                start = monotonic()
                self.assertEqual(_portable._prefer(self.mirror), (fast, slow))
                self.assertLess(monotonic() - start, 2)
            finally:
                unblock.set()
                self.assertTrue(finished.wait(2))

    def test_unavailable_probes_default_to_domestic(self):
        self.network.side_effect = TimeoutError()
        self.assertEqual(_portable._prefer(self.mirror), (self.mirror, self.q4))

    def test_mid_download_switch_preserves_bytes_and_checks_digest(self):
        self.build(modelscope="org/repo", revision="v1")
        source = json.loads((self.app / "download.json").read_text())
        for first, second in [(self.mirror, self.q4), (self.q4, self.mirror)]:
            self.network.reset_mock()
            self.network.side_effect = [self.reply(self.data[:42]), self.reply(self.data[42:], start=42)]
            with patch.object(_portable, "_prefer", return_value=(first, second)):
                path, _ = _portable.prepare(self.folder, source)
            self.assertTrue(self.q4.matches(path))
            self.assertEqual([(c.args[0], c.kwargs["Range"]) for c in self.network.call_args_list],
                             [(first.url, "bytes=0-"), (second.url, "bytes=42-")])
            self.assertFalse(list(self.folder.glob("*.part")))
            path.rename(self.root / (first.revision + ".ok"))

    def test_local_and_integrity_errors_never_switch(self):
        self.build(modelscope="org/repo", revision="v1")
        source = json.loads((self.app / "download.json").read_text())
        with patch.object(_portable, "_prefer", return_value=(self.mirror, self.q4)):
            with patch.object(models, "disk_usage") as usage:
                usage.return_value.free = 0
                with self.assertRaisesRegex(OSError, "more bytes"):
                    _portable.prepare(self.folder, source)
                self.network.assert_not_called()
            self.network.side_effect = [self.reply(bytes(len(self.data)))]
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                _portable.prepare(self.folder, source)
            self.network.assert_called_once()
            self.assertFalse((self.folder / self.q4.file).exists())

    def test_launch_is_local_even_after_an_interruption(self):
        self.build()
        partial = self.folder / f"{self.q4.file}.{self.q4.digest[:12]}.part"
        partial.write_bytes(self.data[:9])
        options = SimpleNamespace(download=True, sessions=1, cpu=False)
        with patch.object(launch, "APP", self.app), \
                patch.object(launch, "serve") as serve:
            launch.launch(options)
            args = serve.call_args.args[0]
            self.assertIn("--preview-download", args)
            self.assertNotIn("--vram", args)
            setup = _portable.Setup(self.folder, self.app / "download.json")
            self.assertEqual(setup.info()["received"], 9)
            self.assertTrue(setup.actions.empty())
            renamed = self.folder / "我的模型.gguf"
            renamed.write_bytes(self.data)
            setup.submit({"action": "scan"})
            self.assertEqual(setup.wait(Mock()), renamed)
            launch.launch(options)
            args = serve.call_args.args[0]
            self.assertIn(str(renamed), args)
            self.assertNotIn("--preview-download", args)
        self.assertEqual(partial.read_bytes(), self.data[:9])
        self.network.assert_not_called()

    def test_picker_uses_exact_external_file_and_remembers_it(self):
        self.build()
        # No standard filename or pinned size. The native loader decides compatibility.
        external = self.root / "外部模型 文件.gguf"
        external.write_bytes(b"GGUF-custom")
        (self.folder / self.q4.file).write_bytes(self.data)
        setup = _portable.Setup(self.folder, self.app / "download.json")
        with patch.object(_portable, "choose_file", side_effect=[None, external]):
            self.assertTrue(setup.submit({"action": "pick_model"})["cancelled"])
            self.assertTrue(setup.actions.empty())
            setup.submit({"action": "pick_model"})
            self.assertEqual(setup.wait(Mock()), external)
        with patch.dict(launch.os.environ, {"FD3_HOME":str(self.root)}):
            _portable.remember(external)
            self.assertEqual(_portable.selected(self.root), external)
            external.rename(self.root / "moved.gguf")
            self.assertIsNone(_portable.selected(self.root))
        self.network.assert_not_called()

    def test_editor_setup_does_not_open_an_engine(self):
        self.build()
        server = launch.server
        for device in ("cuda", "cpu"):
            args = vars(server._parser().parse_args([
                "-m", str(self.folder / self.q4.file), "--preview-startup",
                "--preview-download", str(self.app / "download.json"),
                "--preview-library", str(self.root / "voices"), "--device", device]))
            with patch.object(server, "Server") as fake, patch.object(server, "_listening") as listen, \
                    patch.object(server, "_open_pool") as pool, patch("builtins.print"):
                instance = fake.return_value.__enter__.return_value
                instance.server_port = 50201
                listen.return_value.__enter__.return_value.is_alive.return_value = False
                server._run(args)
                self.assertEqual(instance.warmup["phase"], "missing_model")
                self.assertEqual(instance.workspace.selection["vram"], 0)
                self.assertFalse(instance.setup.info()["downloading"])
                pool.assert_not_called()
        self.network.assert_not_called()

    def test_resume_only_after_explicit_request(self):
        self.build()
        partial = self.folder / f"{self.q4.file}.{self.q4.digest[:12]}.part"
        partial.write_bytes(self.data[:9])
        self.network.side_effect = [self.reply(self.data[9:], start=9)]
        setup = _portable.Setup(self.folder, self.app / "download.json")
        setup.submit({"action": "download"})
        self.assertTrue(self.q4.matches(setup.wait(Mock())))
        self.assertEqual(self.network.call_args.kwargs["Range"], "bytes=9-")

    def test_session_count_is_opt_in(self):
        for args, sessions in (([], 1), (["--sessions", "2"], 2)):
            with patch.object(sys, "argv", ["launch.py", *args]), patch.object(launch, "launch") as run:
                launch.main()
                self.assertEqual(run.call_args.args[0].sessions, sessions)

    def test_editor_opens_once_and_publishes_only_after_warmup(self):
        address = self.root / "port"
        options = SimpleNamespace(exit_on_stdin_eof=False, browser=True)
        for early in (False, True):
            child = Mock()
            messages = [b'{"port":50201,"ready":true}']
            if early:
                messages.insert(0, b'{"port":50201,"ready":false}')
            child.stdout.readline.side_effect = messages
            with patch.object(launch.subprocess, "CREATE_NEW_PROCESS_GROUP", 0, create=True), \
                    patch.object(launch.subprocess, "Popen", return_value=child) as popen, \
                    patch.object(launch, "Event") as event, patch.object(launch, "show") as show:
                def open_window(*args):
                    self.assertEqual(address.exists(), not early)
                show.side_effect = open_window
                event.return_value.is_set.return_value = False
                event.return_value.wait.side_effect = lambda _: address.read_text() == "50201"
                launch.serve([], address, options)
                self.assertIn("--preview-startup", popen.call_args.args[0])
                show.assert_called_once_with(50201, True)
                self.assertFalse(address.exists())

    def test_closing_owner_during_warmup_does_not_publish(self):
        address = self.root / "port"
        child = Mock()
        stopping = Event()
        child.stdout.readline.side_effect = [b'{"port":50201,"ready":false}', b'{"port":50201,"ready":true}']
        options = SimpleNamespace(exit_on_stdin_eof=False, browser=True)
        with patch.object(launch.subprocess, "CREATE_NEW_PROCESS_GROUP", 0, create=True), \
                patch.object(launch.subprocess, "Popen", return_value=child), \
                patch.object(launch, "Event", return_value=stopping), \
                patch.object(launch, "show", side_effect=lambda *_: stopping.set()):
            launch.serve([], address, options)
        child.stdin.close.assert_called_once()
        self.assertFalse(address.with_suffix(".tmp").exists())
        self.assertFalse(address.exists())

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
