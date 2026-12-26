from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
import wave

if __package__:
    from .icl_evidence import check_capacity, check_run, cohort, read_reference, reference_diff
    from .icl_matrix import schedule
    from .stream_metrics import FRAME
else:
    from icl_evidence import check_capacity, check_run, cohort, read_reference, reference_diff
    from icl_matrix import schedule
    from stream_metrics import FRAME


class EvidenceTests(unittest.TestCase):
    def test_reference_order_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference"
            path.write_text("0 1 2 3 4 5 6 7 8 9\n10 11 12 13 14 15 16 17 18 19\n")
            values = read_reference(path)
            self.assertEqual(values[:4], [0, 10, 1, 11])
            wrong = values[:-1] + [17]
            self.assertEqual(reference_diff("wav", wrong, values), [0]*9 + [1])
            for source, used in [("none", values), ("codes", wrong),
                                 ("wav", values[:-1]), ("wav", [-1] * 20)]:
                with self.assertRaises(ValueError):
                    reference_diff(source, used, values)

    def test_capacity_before_first_reference(self):
        row = dict(phase="warmup", frames=65)
        check_capacity(row, "0 0 30 EOS 482".split(), 512, 256)
        for bad in ("0 0 30 EOS", "0 0 30 EOS 256", "0 0 30 LIMIT 482"):
            with self.assertRaises(ValueError):
                check_capacity(row, bad.split(), 512, 256)
        row = dict(phase="wav", frames=87)
        check_capacity(row, "780 5 139 EOS 256".split(), 512, 256)
        for bad in ("780 5 257 EOS 256", "780 5 139 EOS 255"):
            with self.assertRaises(ValueError):
                check_capacity(row, bad.split(), 512, 256)

    def test_replay_and_cohort(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job = dict(seed=[1], warmup="warm", targets=["one", "two"], frames_limit=20)
            plan = schedule(job["warmup"], job["targets"])
            spec = dict(engine="test", cfg=[2], seed=1, plan=[asdict(r) for r in plan])
            (root / "spec.json").write_text(json.dumps(spec))
            (root / "exit.json").write_text('{"returncode": 0}')
            (root / "gpu.csv").write_text("t,m\n0,125\n1,250\n")
            lines = []
            for index, req in enumerate(plan, 1):
                ref = [] if req.source == "none" else list(range(10))
                (root / f"ref{index}.txt").write_text(" ".join(map(str, ref)))
                lines.append(f"REF {len(ref)} {int(req.source == 'wav')}")
                lines.append(f"RESULT {index} {2*FRAME} 100 {FRAME} 20 {FRAME} 80")
                with wave.open(str(root / f"audio{index}.wav"), "wb") as out:
                    out.setparams((1, 2, 44100, 0, "NONE", ""))
                    out.writeframes(b"\x01\x00" * 2 * FRAME)
            (root / "log").write_text("\n".join(lines))
            run = check_run(root, job, list(range(10)))
            self.assertEqual(run["delta_mib"], 125)
            self.assertEqual(cohort([run], [1])["summary"]["codes"]["count"], 1)
            with self.assertRaises(ValueError):
                cohort([run, run], [1, 2])
            with self.assertRaises(ValueError):
                cohort([run, dict(run, seed=2, config=[1])], [1, 2])
            (root / "ref6.txt").write_text("0 " * 10)
            with self.assertRaises(ValueError):
                check_run(root, job, list(range(10)))


if __name__ == "__main__":
    unittest.main()
