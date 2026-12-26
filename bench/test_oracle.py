from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from oracle_trace import load


def example():
    lines = ["cuda cpu_layers=40 slots=1 compact=1", "prompt 0 1", "schedule 127 reused 1",
             "prefill 2 2048 0.2"]
    for layer in range(40):
        lines += [f"expert layer={layer} slots=1 hot_ids=0",
                  f"timing phase=decode layer={layer} rows=5 hot_hits=5"]
        for t in range(2, 7):
            lines.append(f"route {t} {layer} " + " ".join(f"{k} 0.125" for k in range(8)))
    for f in range(5):
        if f >= 3:
            lines.append(f"pipeline {f} c01_s=0.002 tail_wait_s=0")
        lines += [f"step_s {f} 0.02 0.007", f"frame {f}", "dac_s 0.003", f"pcm 2048 0.{3+f}"]
    return "\n".join(lines + ["finish eos"])


class TraceTests(unittest.TestCase):
    def test_eos_and_local_ids(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "sample.trace"
            path.write_text(example())
            t = load(path)
            self.assertEqual(t.routes.shape, (5, 40, 8))
            self.assertEqual(t.routes[0, 1, 0], 256)
            self.assertEqual(t.hits.sum(), 200)
            for before, after in [("finish eos", "finish length"), ("route 4 1 ", "route 4 0 "),
                                  ("hot_hits=5", "hot_hits=4"), ("pcm 2048", "pcm 512")]:
                path.write_text(example().replace(before, after, 1))
                with self.assertRaises(ValueError):
                    load(path)
