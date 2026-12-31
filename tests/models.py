"""Model acquisition uses synthetic files and an in-memory HTTP response."""

from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import models
from faster_drama3.__main__ import main


class Distribution(unittest.TestCase):
    def test_each_download_has_an_immutable_revision_and_its_own_identity(self):
        artifacts = list(models.ARTIFACTS.values())
        self.assertEqual(models.ARTIFACTS["q4_k"].name, "drama-3")
        for field in ("name", "file", "digest"):
            self.assertEqual(len({getattr(a, field) for a in artifacts}), len(artifacts))
        for artifact in artifacts:
            self.assertRegex(artifact.revision, r"^[0-9a-f]{40}$")
            self.assertEqual(set(artifact.terms), {"LICENSE", "Notice"})
            for digest in (artifact.digest, *artifact.terms.values()):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")


class Downloads(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name) / "demo.gguf"
        self.data = b"GGUF" + bytes(range(100))
        digest = sha256(self.data).hexdigest()
        self.part = self.dest.with_name(self.dest.name + "." + digest[:12] + ".part")
        self.base = models.ARTIFACTS["q4_k"]._replace(digest=digest, size=len(self.data), terms={})
        pins = patch.dict(models.ARTIFACTS, q4_k=self.base)
        pins.start()
        self.addCleanup(pins.stop)
        settings = patch.object(models, "CHUNK", 16)
        settings.start()
        self.addCleanup(settings.stop)
        mock = patch.object(models, "build_opener")
        self.open = mock.start().return_value.open
        self.addCleanup(mock.stop)

    def reply(self, status, body, **headers):
        result = io.BytesIO(body)
        result.status = status
        result.headers = headers
        self.open.return_value = result

    def test_resume_verify_and_reuse(self):
        self.reply(200, self.data[:23])
        with self.assertRaisesRegex(OSError, "resume"):
            models.fetch(self.dest)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.part.read_bytes(), self.data[:23])
        self.reply(206, self.data[23:], **{"Content-Range": "bytes 23-103/104"})
        self.assertEqual(models.fetch(self.dest), "downloaded")
        self.assertEqual(self.open.call_args.args[0].get_header("Range"), "bytes=23-")
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertFalse(self.part.exists())
        self.assertEqual(models.fetch(self.dest), "verified existing")
        self.assertEqual(self.open.call_count, 2)

    def test_progress_rate_excludes_bytes_from_an_earlier_run(self):
        mib = 1024 * 1024
        data = b"x" * (3 * mib)
        artifact = self.base._replace(size=len(data))
        stream = io.BytesIO(data[:mib])
        log = io.StringIO()
        with patch.object(models, "_remote_chunks", return_value=[data[:mib], data[:mib]]), \
                patch.object(models, "monotonic", side_effect=[0, 5, 7]), redirect_stderr(log):
            models._download(stream, artifact, self.dest.parent)
        self.assertEqual(log.getvalue().splitlines(),
                         ["Downloaded 66.7%  0.20 MiB/s", "Downloaded 100.0%  0.50 MiB/s"])

    def test_q8_resume_never_uses_a_q4_partial_or_notice(self):
        model = b"GGUF optional"
        pin = models.ARTIFACTS["q8_0"]._replace(
            size=len(model), digest=sha256(model).hexdigest(),
            terms={"Notice": sha256(b"Q8 notice").hexdigest()})
        self.part.write_bytes(self.data[:7])
        partial = self.dest.with_name(self.dest.name + "." + pin.digest[:12] + ".part")
        partial.write_bytes(model[:5])
        self.reply(206, model[5:], **{"Content-Range": "bytes 5-12/13"})
        self.open.side_effect = [io.BytesIO(b"Q8 notice"), self.open.return_value]
        with patch.dict(models.ARTIFACTS, q8_0=pin):
            self.assertEqual(models.fetch(self.dest, experts="q8_0"), "downloaded")
            with self.assertRaises(FileExistsError):
                models.fetch(self.dest)
        notice, model_request = (call.args[0] for call in self.open.call_args_list)
        self.assertEqual(notice.full_url, f"{models.CARD}/resolve/{pin.revision}/Notice")
        self.assertEqual(model_request.full_url, pin.url)
        self.assertEqual(model_request.get_header("Range"), "bytes=5-")
        self.assertEqual(self.dest.read_bytes(), model)
        self.assertEqual(self.part.read_bytes(), self.data[:7])
        self.assertFalse(partial.exists())

    def test_resume_space_is_checked_before_network(self):
        self.part.write_bytes(self.data[:23])
        with patch.object(models, "disk_usage") as usage:
            usage.return_value.free = 80
            with self.assertRaisesRegex(OSError, "81 more bytes"):
                models.fetch(self.dest)
            self.open.assert_not_called()
            self.assertEqual(self.part.read_bytes(), self.data[:23])
            usage.return_value.free = 81
            self.reply(206, self.data[23:], **{"Content-Range": "bytes 23-103/104"})
            self.assertEqual(models.fetch(self.dest), "downloaded")
            usage.assert_called_with(self.dest.parent)

    def test_refuse_overwrite_and_wrong_range(self):
        self.part.write_bytes(self.data[:2])
        for status in (200, 206):
            self.reply(status, self.data, **{"Content-Range": "bytes 0-103/104"})
            with self.assertRaises(ValueError):
                models.fetch(self.dest)
            self.assertEqual(self.part.read_bytes(), b"GG")
        self.dest.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            models.fetch(self.dest)
        self.assertEqual(self.dest.read_bytes(), b"preserve")

    def test_reject_corruption_or_wrong_size(self):
        self.reply(200, self.data, **{"Content-Length": "500"})
        with self.assertRaisesRegex(ValueError, "length"):
            models.fetch(self.dest)
        self.reply(200, self.data[::-1])
        with self.assertRaisesRegex(ValueError, "digest"):
            models.fetch(self.dest)
        self.assertFalse(self.dest.exists())

    def test_licensed_download(self):
        docs = {"LICENSE": b"terms", "Notice": b"changes"}
        terms = {k: sha256(v).hexdigest() for k, v in docs.items()}
        replies = [io.BytesIO(x) for x in (*docs.values(), self.data)]
        for reply in replies:
            reply.status, reply.headers = 200, {}
        self.open.side_effect = replies
        with patch.dict(models.ARTIFACTS, q4_k=self.base._replace(terms=terms)), patch.dict(os.environ, HF_TOKEN="test"):
            models.fetch(self.dest)
            for name, content in docs.items():
                self.assertEqual((self.dest.parent / "demo.gguf.license" / name).read_bytes(), content)
            for call in self.open.call_args_list:
                request = call.args[0]
                self.assertTrue(request.has_header("Authorization"))
                redirected = models._HTTPS().redirect_request(request, None, 302, "", {},
                                                               "https://cdn.example/file")
                self.assertFalse(redirected.has_header("Authorization"))
            self.assertEqual(self.dest.read_bytes(), self.data)

    def test_public_download_without_login(self):
        self.reply(200, self.data)
        with patch.object(models, "_hub_token", return_value=None):
            self.assertEqual(models.fetch(self.dest), "downloaded")
        self.open.assert_called_once()
        self.assertFalse(self.open.call_args.args[0].has_header("Authorization"))

    def test_optional_transcriber_download_is_pinned_anonymous_and_offline_reusable(self):
        from faster_drama3 import _asr
        asset = _asr._FILES[0]._replace(digest=self.base.digest, size=len(self.data))
        self.reply(200, self.data)
        with patch.object(_asr, "_FILES", (asset,)), patch.object(models, "_hub_token") as token, \
                patch.dict(os.environ, FD3_HOME=str(self.dest.parent / "home")):
            folder = _asr._weights("")
            self.assertEqual(self.open.call_args.args[0].full_url, asset.url)
            token.assert_not_called()
            self.assertEqual(_asr._weights(""), folder)
            self.assertEqual(_asr._weights(str(folder)), folder)
            (folder / asset.file).write_bytes(bytes(len(self.data)))
            with self.assertRaises(ValueError):
                _asr._weights(str(folder))
            with self.assertRaises(FileExistsError):
                _asr._weights("")
            self.open.assert_called_once()

    def test_expired_token_retries_public_range_once(self):
        url = self.base.url
        self.part.write_bytes(self.data[:2])
        self.reply(206, self.data[2:], **{"Content-Range": "bytes 2-103/104"})
        self.open.side_effect = [HTTPError(url, 401, "Expired", {}, None), self.open.return_value]
        with patch.object(models, "_hub_token", return_value="expired"):
            self.assertEqual(models.fetch(self.dest), "downloaded")
        first, second = [call.args[0] for call in self.open.call_args_list]
        self.assertTrue(first.has_header("Authorization"))
        self.assertFalse(second.has_header("Authorization"))
        self.assertEqual(second.get_header("Range"), "bytes=2-")
        self.assertEqual(second.full_url, url)
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_public_access_failure_is_bounded(self):
        url = f"{models.CARD}/resolve/{self.base.revision}/Notice"
        self.open.side_effect = [HTTPError(url, 403, "Forbidden", {}, None) for _ in range(2)]
        with patch.object(models, "_hub_token", return_value="expired"):
            with self.assertRaisesRegex(ValueError, "HTTP 403") as error:
                models._open(url)
        self.assertEqual(self.open.call_count, 2)
        self.assertNotIn("HF_TOKEN", str(error.exception))

    def test_hub_auth_scope(self):
        with patch.dict(
                os.environ, HF_TOKEN="", HF_HUB_DISABLE_IMPLICIT_TOKEN="1"):
            self.assertIsNone(models._hub_token())
            os.environ["HF_TOKEN"] = "test"
            models._open("https://huggingface.co.example/file")
            self.assertFalse(self.open.call_args.args[0].has_header("Authorization"))
            models._open("https://huggingface.co/file")
            self.assertTrue(self.open.call_args.args[0].has_header("Authorization"))

    def test_terms_fail_closed(self):
        with patch.dict(models.ARTIFACTS, q4_k=self.base._replace(terms={"LICENSE": "invalid"})):
            with self.assertRaisesRegex(ValueError, "official"):
                models.fetch(self.dest, mirror=True)
            self.open.assert_not_called()
            self.reply(200, b"wrong license")
            with self.assertRaisesRegex(ValueError, "Invalid LICENSE"):
                models.fetch(self.dest)
            self.assertFalse(self.dest.exists())
            self.assertFalse(self.part.exists())

    def test_unexpected_input_before_native_load(self):
        self.dest.write_bytes(b"<html>")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            models.check(self.dest)
        self.dest.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "pinned"):
            models.check(self.dest, verify=True)


class Registry(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.source = self.root / "test model.gguf"
        self.source.write_bytes(b"GGUFdemo")
        self.home = self.root / "registry"
        env = patch.dict(os.environ, FD3_HOME=str(self.home))
        env.start()
        self.addCleanup(env.stop)
        session = patch("faster_drama3.session.Session")
        self.loader = session.start()
        self.addCleanup(session.stop)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            main(list(map(str, args)))
        return out.getvalue()

    def test_import_list_check_and_remove_in_place(self):
        self.cli("model", "import", self.source)
        self.loader.assert_called_once_with(self.source, library=None)
        self.assertIn(f"drama-3\tpresent\t{self.source}", self.cli("model", "list"))
        self.cli("model", "check", "drama-3", "--library", "lib")
        self.loader.assert_called_with(self.source, library="lib")
        self.assertEqual(list(self.home.glob("*.gguf")), [])
        with patch.object(models.os.path, "lexists", return_value=True):
            self.assertEqual(models.resolve_model("drama-3"), "drama-3")
        self.cli("model", "remove", "drama-3")
        self.assertEqual(self.cli("model", "list"), "")
        self.assertEqual(self.source.read_bytes(), b"GGUFdemo")

    def test_reject_bad_source_before_registration(self):
        self.loader.side_effect = RuntimeError("invalid model")
        with self.assertRaises(SystemExit):
            self.cli("model", "import", self.source)
        self.assertEqual(self.cli("model", "list"), "")
        with self.assertRaises(SystemExit):
            self.cli("model", "import", self.source, "--name", "../escape")

    def test_conflicts_and_stale_aliases(self):
        self.cli("model", "import", self.source, "--name", "local")
        moved = self.root / "new.gguf"
        self.source.rename(moved)
        self.assertIn("missing", self.cli("model", "list"))
        with self.assertRaisesRegex(ValueError, "Missing model"):
            models.resolve_model("local")
        with self.assertRaises(SystemExit):
            self.cli("model", "import", moved, "--name", "local")
        self.assertIn(str(self.source), self.cli("model", "list"))

    def test_invalid_registry_preserved(self):
        self.home.mkdir()
        registry = self.home / "models.json"
        registry.write_text("invalid", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.cli("model", "import", self.source)
        self.assertEqual(registry.read_text(encoding="utf-8"), "invalid")
        self.assertEqual(models.resolve_model(self.source), str(self.source))

    def test_tools_resolve_before_opening_the_pool(self):
        self.cli("model", "import", self.source)
        lines = self.root / "lines.txt"
        lines.write_text("Hello", encoding="utf-8")
        for action, extra in [("batch", [lines, "-o", self.root / "audio"]), ("bench", [])]:
            with patch("faster_drama3._tools._open_pool", side_effect=RuntimeError("stop")) as pool:
                with self.assertRaises(SystemExit):
                    self.cli(action, "-m", "drama-3", *extra)
                self.assertEqual(pool.call_args.args[0]["model"], str(self.source))

    def test_reuse_pinned_hub_and_registered_weights(self):
        hub = self.root / "hub"
        digest = sha256(self.source.read_bytes()).hexdigest()
        blob = hub / ("models--" + models.REPO.replace("/", "--")) / "blobs" / digest
        blob.parent.mkdir(parents=True)
        blob.write_bytes(self.source.read_bytes())
        base = models.ARTIFACTS["q4_k"]._replace(size=8, digest=digest)
        with patch.dict(os.environ, HF_HUB_CACHE=str(hub)), patch.dict(
                models.ARTIFACTS, q4_k=base), patch.object(models, "_download") as download:
            self.assertEqual(models.pull(), blob)
            self.assertIn('"present": true', self.cli("model", "list", "--json"))
            with patch.object(models, "_hub_file", side_effect=AssertionError):
                self.assertEqual(models.pull(), blob)
            blob.write_bytes(b"GGUFxxxx")
            with self.assertRaises(FileExistsError):
                models.pull()
            blob.rename(self.root / "removed")
            with self.assertRaisesRegex(ValueError, "Missing model"):
                models.pull()
            download.assert_not_called()

    def test_plan_releases_after_allocation_error(self):
        import json
        self.loader.return_value.__enter__.return_value.cuda.side_effect = RuntimeError("allocation failed")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["plan", "-m", "demo", "--vram", "4G"]), 1)
        self.assertFalse(json.loads(out.getvalue())["ok"])
        self.loader.return_value.__enter__.return_value.cuda.assert_called_once_with(
            positions=384, sessions=1, compact_tower=False, vram_mib=4096)
        self.loader.return_value.__exit__.assert_called_once()

    def test_diagnose_missing_abi(self):
        import json
        with patch("faster_drama3._native.load", side_effect=OSError("missing")), \
                patch.object(models, "_tool", return_value="tool"), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["doctor", "--json"]), 1)
            self.assertEqual(json.loads(out.getvalue())["errors"], {"abi": "missing"})

    def test_pull_and_generate(self):
        base = models.ARTIFACTS["q4_k"]._replace(size=8, digest=sha256(b"GGUFdemo").hexdigest())
        with patch.dict(models.ARTIFACTS, q4_k=base):
            self.cli("model", "pull", "drama-3", "-o", self.source)
        with patch.object(models, "_tool", return_value="exe"), patch.object(models.subprocess, "run") as run:
            run.return_value.returncode = 9
            self.assertEqual(main(["generate", "-t", "two words", "-m", "drama-3", "-o", "out.wav"]), 9)
            run.assert_called_once_with(["exe", "-m", str(self.source), "-t", "two words", "-o", "out.wav"])

    def test_q8_pull_uses_its_own_cache_name_and_digest(self):
        hub = self.root / "hub"
        q8 = b"GGUF1234"
        a = models.ARTIFACTS["q4_k"]._replace(size=8, digest=sha256(self.source.read_bytes()).hexdigest())
        b = models.ARTIFACTS["q8_0"]._replace(size=8, digest=sha256(q8).hexdigest())
        folder = hub / ("models--" + models.REPO.replace("/", "--")) / "snapshots" / b.revision
        folder.mkdir(parents=True)
        cached = folder / b.file
        cached.write_bytes(q8)
        with patch.dict(models.ARTIFACTS, q4_k=a, q8_0=b), patch.dict(
                os.environ, HF_HUB_CACHE=str(hub)), patch.object(models, "_open") as op:
            self.cli("model", "pull", "-o", self.source)
            self.assertIn(b.url, self.cli("model", "info", "--experts", "q8_0"))
            self.assertIn("Registered drama-3-q8", self.cli("model", "pull", "--experts", "q8_0"))
            self.cli("model", "pull", "drama-3-q8")
            self.assertEqual(models.resolve_model("drama-3"), str(self.source))
            self.assertEqual(models.resolve_model("drama-3-q8"), str(cached))
            for name in ("drama-3", "drama-3-q8"):
                self.cli("model", "check", name, "--verify")
            with self.assertRaises(SystemExit):
                self.cli("model", "pull", "drama-3", "--experts", "q8_0")
            cached.write_bytes(self.source.read_bytes())
            with self.assertRaises(FileExistsError):
                models.pull(experts="q8_0")
            op.assert_not_called()

    def test_q8_fetch_and_info_have_no_registry_side_effects(self):
        pin = models.ARTIFACTS["q8_0"]
        info = self.cli("model", "info", "--experts", "q8_0")
        self.assertEqual(self.cli("model", "info", "drama-3-q8"), info)
        for field in (pin.url, pin.digest, str(pin.size)):
            self.assertIn(field, info)
        with patch.object(models, "fetch") as fetch:
            self.cli("model", "fetch", "--experts", "q8_0", self.source)
            fetch.assert_called_once_with(self.source, mirror=False, experts="q8_0")
        self.assertEqual(self.cli("model", "list"), "")

    def test_expert_format_only_applies_to_checkpoint_import(self):
        with self.assertRaises(SystemExit):
            self.cli("model", "import", self.source, "--experts", "q8_0")
        output = self.root / "q8.gguf"
        with patch.object(models, "_tool", return_value="convert"), patch.object(models.subprocess, "run") as run:
            run.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                self.cli("model", "import", self.root, "--resume", "--experts", "q8_0", "-o", output)
            run.assert_called_once_with(["convert", "--resume", "--experts", "q8_0", self.root, output])
            self.assertEqual(self.cli("model", "list"), "")

    def test_optional_conversion_keeps_the_default_registration(self):
        self.cli("model", "import", self.source)
        output = self.root / "optional.gguf"
        with patch.object(models, "_tool", return_value="convert"), patch.object(models.subprocess, "run") as run:
            def convert(args):
                output.write_bytes(b"GGUFdemo")
                return run.return_value

            run.return_value.returncode = 0
            run.side_effect = convert
            self.cli("model", "import", self.root, "--experts", "q8_0", "-o", output)
        self.assertEqual(models.resolve_model("drama-3"), str(self.source))
        self.assertEqual(models.resolve_model("drama-3-q8"), str(output))

    def test_convert_before_registering(self):
        output = self.root / "converted.gguf"
        command = ["model", "import", self.root, "-o", output]
        with patch.object(models, "_tool", return_value="convert"), patch.object(models.subprocess, "run") as run:
            run.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                self.cli(*command)
            self.assertEqual(self.cli("model", "list"), "")
            run.assert_called_once_with(["convert", self.root, output])
            run.return_value.returncode = 0

            def convert(args):
                output.write_bytes(b"GGUFdemo")
                return run.return_value

            run.side_effect = convert
            self.cli(*command)
            self.assertEqual(models.resolve_model("drama-3"), str(output))
            self.loader.assert_called_once_with(output, library=None)
            with self.assertRaises(SystemExit):
                self.cli(*command)
            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
