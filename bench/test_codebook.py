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

    def test_physical_vs_logical(self):
        a = read(example())
        b = read([row.replace("slots=0", "slots=10") for row in example()])
        self.assertTrue(compare(a, b)["equal"])
        for change in (("request 17", "request 19"), ("prompt 100", "prompt 101"),
                       ("compact=1", "compact=0")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(a, read([row.replace(*change) for row in example()]))
