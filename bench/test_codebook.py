import unittest

from codebook import compare, read


def example():
    rows = ["cuda cpu_layers=40 slots=0 compact=1", "request 17 4 0 0.7 30 0.7 -1",
            "prompt 100", "schedule 0 reused 0 prefix_s 0"]
    for t in range(2):
        for i in range(40):
            rows.append(f"layer_bits {t} {i} 123 456")
            rows.append(f"route {t} {i}" + "".join(f" {j} 0.125" for j in range(8)))
        for j in range(2 if t else 11):
            rows.append(f"draw {t} {j} 1 2 3 4 {0 if t else j+1}")
        rows.append(f"step_s {t} 0 0")
        if not t:
            rows.extend(["frame 0 0 3 4 5 6 7 8 9 10 11 0.01", "pcm 2048 0.01"])
    return rows + ["host_q3_percent=0 activation_bits=15", "finish eos"]


class CodebookTest(unittest.TestCase):
    def test_reference_identity_and_prefix(self):
        rows = [r.replace("prompt 100", "prompt 248132 248046 198 248045 846 198 100")
                .replace("schedule 0 reused 0", "schedule 1 reused 6")
                .replace("route 1 ", "route 7 ").replace("route 0 ", "route 6 ")
                .replace("layer_bits 1 ", "layer_bits 7 ").replace("layer_bits 0 ", "layer_bits 6 ")
                for r in example()]
        ref = "ref 0 33 3 4 5 6 7 8 9 10 11"
        with self.assertRaises(ValueError):
            read(rows)
        self.assertEqual(read([ref]+rows)["reused"], 6)
        with self.assertRaisesRegex(ValueError, "invalid prefix"):
            read([ref]+[r.replace("198 100", "198 15 100").replace("reused 6", "reused 7")
                        for r in rows])
        with self.assertRaises(ValueError):
            compare(read([ref]+rows), read([ref[:-2]+"12"]+rows))
        with self.assertRaises(ValueError):
            read([ref, ref]+rows)

    def test_plain_prefix_excludes_the_speaker_tag(self):
        prompt = "prompt " + "11 "*9 + "248046 198 248045 846 198 248083 220 100"
        rows = []
        for line in example():
            if line.startswith(("layer_bits 0 ", "route 0 ")):
                rows.extend(line.replace(" 0 ", f" {pos} ", 1) for pos in range(14, 17))
            elif line.startswith(("layer_bits 1 ", "route 1 ")):
                rows.append(line.replace(" 1 ", " 17 ", 1))
            else:
                rows.append(line.replace("prompt 100", prompt)
                            .replace("schedule 0 reused 0", "schedule 1 reused 14"))
        self.assertEqual(read(rows)["reused"], 14)
        with self.assertRaisesRegex(ValueError, "invalid prefix"):
            read([r.replace("reused 14", "reused 16") for r in rows])

    def test_last_book(self):
        left = read(example())
        right = read([line.replace(" 11 0.01", " 22 0.01").replace(" 4 11", " 4 22")
                      for line in example()])
        self.assertEqual(compare(left, right)["first_code"], [0, 9, 11, 22])
        self.assertFalse(compare(left, right)["equal"])

    def test_incomplete(self):
        for prefix in ("finish", "frame", "draw 1 0 ", "route 1 39 ", "layer_bits 0 0 ",
                       "pcm", "step_s 1"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                read([line for line in example() if not line.startswith(prefix)])
        with self.assertRaises(ValueError):
            read(example()[:-1] + ["finish length"], allow_limit=True)

    def test_invalid_route(self):
        for value in ("999 0.125", "2 0.125", "0 nan", "0 0.25"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read([r.replace("0 0.125", value) for r in example()])

    def test_invalid_decision(self):
        for value in ("0 2", "4 4097", "4 -1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read([r.replace("draw 0 1 1 2 3 4 2", "draw 0 1 1 2 3 " + value) for r in example()])

    def test_argmax_retry(self):
        rows = [r.replace("4 0 0.7", "4 1 0.7").replace("prompt 100", "prompt 248046")
                .replace("draw 0 0 1 2 3 4 1", "draw 0 0 1 2 3 4 0")
                .replace("draw 0 1 1 2 3 4 2", "draw 0 1 1 2 2 1 1")
                .replace("draw 1 1 1 2 3 4 0", "draw 1 1 1 2 2 1 0")
                for r in example()]
        self.assertEqual(read(rows)["finish"], "eos")
        with self.assertRaises(ValueError):
            read([r.replace("draw 1 1 1 2 2 1 0", "draw 1 1 1 2 2 1 1") for r in rows])

    def test_physical_vs_logical(self):
        a = read(example())
        b = read([row.replace("slots=0", "slots=10") for row in example()])
        self.assertTrue(compare(a, b)["equal"])
        for change in (("request 17", "request 19"), ("prompt 100", "prompt 101"),
                       ("compact=1", "compact=0")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(a, read([row.replace(*change) for row in example()]))
