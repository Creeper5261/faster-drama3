"""Model acquisition uses synthetic files and an in-memory HTTP response."""

from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import models


class Downloads(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name) / "demo.gguf"
        self.data = b"GGUF" + bytes(range(100))
        digest = sha256(self.data).hexdigest()
        self.part = self.dest.with_name(self.dest.name + "." + digest[:12] + ".part")
        settings = patch.multiple(models, DIGEST=digest, SIZE=len(self.data), CHUNK=16)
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

    def test_unexpected_input_before_native_load(self):
        self.dest.write_bytes(b"<html>")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            models.check(self.dest)
        self.dest.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "V2"):
            models.check(self.dest, verify=True)


if __name__ == "__main__":
    unittest.main()
