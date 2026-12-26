import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_dispatch import verify, verify_rank


class DispatchTests(unittest.TestCase):
    def test_rank_complement(self):
        row = dict(cap=4, threshold=4, resident=253, gpu=29, cpu=226, l2=1, audio=0)
        counts = verify_rank(range(8), {0, 2, 3, 5, 6, 7}, {4}, 0, row)
        self.assertEqual((counts["moved"], counts["leased"]), (3, 1))
        for key in ("cpu", "gpu", "resident", "l2"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_rank(range(8), {0, 2, 3, 5, 6, 7}, {4}, 0, dict(row, **{key: row[key] ^ 1}))

    def test_crossing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"demo.trace"
            plan = dict(positions=512, slots=1, scheduling=4096)
            (root/"manifest.json").write_text(json.dumps(dict(plan=plan, inputs=["测试"]), ensure_ascii=False), encoding="utf-8")
            row = dict(finish="EOS", prompt=79, metrics=dict(frames=2))
            path.with_suffix(".json").write_text(json.dumps(row))
            data = [f"expert layer={i} slots=1 hot_ids=20" for i in range(40)]
            for pos in (79, 80):
                data.append("kv_lease 79 active=1 next=80 keys=0" if pos == 79 else
                            "kv_lease 80 active=0 next=512 keys=")
                for layer in range(40):
                    bit = int(layer == 0 and pos == 79)
                    data.append(f"dispatch {pos} {layer} resident={bit} gpu={bit} cpu={255-bit}"
                                f" cap=8 threshold=4 l2={int(layer < 39)} audio=0")
                    data.append(f"route {pos} {layer} "+" ".join(f"{i} 0.125" for i in range(8)))
            path.write_text("\n".join(data))
            self.assertEqual(verify(path)["leased"], 1)
            path.write_text("\n".join(data).replace("cap=8", "cap=5"))
            with self.assertRaises(ValueError):
                verify(path)
            for field in ("kv_lease 80", "dispatch 80 1 ", "route 79 2 "):
                path.write_text("\n".join(r for r in data if not r.startswith(field)))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    verify(path)
