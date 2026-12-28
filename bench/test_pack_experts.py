from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pack_experts as pack


class Packing(unittest.TestCase):
    def setUp(self):
        # A partial second tile catches accidental per-tile padding.
        constants = patch.multiple(pack, LAYERS=2, EXPERTS=9, PROJECTION_BYTES=32)
        constants.start()
        self.addCleanup(constants.stop)
        self.raw = bytearray(64)
        self.rows = []
        self.expected = []
        for i in range(2):
            planes = {}
            for plane, name in enumerate(("down", "gate", "up")):
                shape = "2048 512" if name == "down" else "512 2048"
                self.rows.append(f"model_weights/model.language_model.layers.{i}.mlp.experts."
                                 f"{name}_proj.weight type=12 offset={len(self.raw)} 256 {shape}")
                planes[name] = [bytes([i * 64 + plane * 16 + e]) * 32 for e in range(9)]
                self.raw.extend(b"".join(planes[name]))
            self.expected.append(b"".join(planes[name][e] for e in range(9)
                                          for name in ("gate", "up", "down")))

    def test_byte_order_and_hash(self):
        rows = pack.layout(reversed(self.rows), len(self.raw))
        source = BytesIO(self.raw)
        for offsets, expected in zip(rows, self.expected):
            dest = BytesIO()
            digest = pack.transpose(source, dest, offsets, False)
            self.assertEqual(dest.getvalue(), expected)
            self.assertEqual(digest, sha256(expected).hexdigest())
            dest.seek(0)
            self.assertEqual(pack.transpose(source, dest, offsets, True), digest)

    def test_reject_invalid_ranges_and_types(self):
        first = self.rows[0]
        for bad in (first.replace("type=12", "type=11"), first.replace("256", "64"),
                    first.replace("2048 512", "512 2048"), first.replace("offset=64", "offset=65"),
                    first.replace("offset=64", "offset=96"), self.rows[1]):
            with self.assertRaises(ValueError):
                pack.layout([bad, *self.rows[1:]], len(self.raw))
        with self.assertRaises(ValueError):
            pack.layout(self.rows, len(self.raw) - 1)

    def test_reject_corruption_and_short_reads(self):
        offsets = pack.layout(self.rows, len(self.raw))[1]
        data = self.expected[1]
        for bad in (data[:-1], data + b"x", data[:50] + b"x" + data[51:]):
            with self.assertRaises(ValueError):
                pack.transpose(BytesIO(self.raw), BytesIO(bad), offsets, True)
        with self.assertRaises(ValueError):
            pack.transpose(BytesIO(self.raw[:-1]), BytesIO(), offsets, False)

    @patch("pack_experts.identity")
    @patch("pack_experts.subprocess.run")
    @patch.object(Path, "glob")
    def test_verify_selected_layer(self, glob, inspect, identity):
        packed = Path("pack")
        model = Path("model")
        binary = packed / "layer-01.bin"
        identity.return_value = (0, 0, 0, len(self.raw))
        inspect.return_value.stdout = "\n".join(self.rows).encode()
        glob.return_value = [binary]
        record = dict(layer=1, offsets=pack.layout(self.rows, len(self.raw))[1],
                      sha256=sha256(self.expected[1]).hexdigest())
        meta = dict(version=1, model_sha256=sha256(self.raw).hexdigest(), model_bytes=len(self.raw),
                    experts=9, projection_bytes=32, order=list(pack.ORDER), layers=[record])

        def source(path, *args, **kwargs):
            return BytesIO({model: self.raw, packed / "manifest.json": json.dumps(meta).encode(),
                            binary: self.expected[1]}[path])

        with patch.object(Path, "open", source):
            self.assertEqual(pack.pack(model, packed, "inspect", verify=True), meta)
            record["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "digest"):
                pack.pack(model, packed, "inspect", verify=True)
            meta["model_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "source model"):
                pack.pack(model, packed, "inspect", verify=True)
            glob.return_value.append(packed / "layer-02.bin")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                pack.pack(model, packed, "inspect", verify=True)

    @patch("pack_experts.os.path.lexists")
    def test_refuse_existing_directory_or_invalid_selection_before_inspection(self, exists):
        directory = Path("pack")
        exists.return_value = True
        with self.assertRaises(FileExistsError):
            pack.pack(None, directory, None, [0])
        exists.return_value = False
        for layers in ([], [1, 1], [-1], [2], [False]):
            with self.assertRaises(ValueError):
                pack.pack(None, directory, None, layers)
        exists.assert_called_with(directory)


if __name__ == "__main__":
    unittest.main()
