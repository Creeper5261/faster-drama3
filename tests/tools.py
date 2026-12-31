"""End-to-end loopback tests of installed commands without a model."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import wave
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Finish, _community, _resources
from faster_drama3.__main__ import main
from faster_drama3.server import Server


class Source:
    capacity = 2

    def __init__(self):
        self.calls = []
        self.revision = 0

    def state(self):
        return dict(placement={"sessions": self.capacity}, max_queue=1, retired=0, closed=False,
                    voices={"revision": self.revision})

    def speak(self, text, sink, **settings):
        self.calls.append((text, settings))
        if text in ("update", "remove"):
            self.revision += 1
        if text == "remove":
            raise KeyError("removed")
        if text != "limit" or not settings.get("complete"):
            sink(b"\x01\x00" * 2048)
        return Finish.LIMIT if text == "limit" else Finish.EOS


class Tools(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = Source()
        server = Server(self.engine)
        self.target = ["--port", str(server.server_port)]
        worker = Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

    def test_delivery_and_repeats(self):
        report = self.root / "details.json"
        with redirect_stdout(StringIO()) as out:
            main(["bench", *self.target, "--clients", "2", "--report", str(report)])
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["requests"], 6)
        self.assertEqual(summary["repeated_inputs"], 3)
        self.assertEqual(summary["placement"]["sessions"], 2)
        self.assertIsNone(summary["startup_s"])
        self.assertIsNone(summary["steady_x"])
        self.assertEqual(json.loads(report.read_text())["summary"], summary)
        with self.assertRaises(SystemExit):
            main(["bench", *self.target, "--report", str(report)])
        self.assertEqual(len(self.engine.calls), 7)

    def phase_run(self, *options, explicit=True):
        model = self.root / "model.gguf"
        model.touch()
        port = int(self.target[1])
        from faster_drama3 import _tools
        target = (port, _tools._health(port), 0.0)
        with (patch.object(_tools, "endpoint", return_value=nullcontext(target)),
              patch.object(_resources, "_single_gpu", return_value=(None, "unavailable")),
              patch.object(_resources._host, "inventory", return_value={}),
              redirect_stdout(StringIO()) as out):
            main(["bench", "-m", str(model), *(["--phases"] if explicit else []), *options])
        return out.getvalue()

    def test_phases_are_disjoint_and_keep_single_packet_metrics(self):
        path = self.root / "run.json"
        summary = json.loads(self.phase_run("--report", str(path), "--repeat", "1",
                                            "-t", "a", "-t", "b"))
        self.assertEqual([t for t, _ in self.engine.calls], ["a", "a", "b", "a", "b"])
        self.assertEqual(summary["pcm_verified_inputs"], 2)
        report = json.loads(path.read_text())
        self.assertEqual(summary, report["summary"])
        self.assertEqual([m["phase"] for m in report["telemetry"]["marks"]], ["cold", "warm", "hot", "end"])
        self.assertEqual(summary["resources"]["gpu_probe"], "unavailable")
        self.assertNotIn("board", summary["resources"])
        self.assertEqual(set(summary["resources"]["phases"]), {"cold", "warm", "hot"})
        for name, count in (("cold", 1), ("warm", 2), ("hot", 2)):
            stage = summary["phases"][name]
            self.assertEqual(stage["requests"], count)
            self.assertIsNone(stage["steady_x"])
            self.assertAlmostEqual(stage["throughput_x"], count*2048/44100/stage["elapsed_s"])
            self.assertEqual(len(report["trials"][name]), count)
        cold = summary["phases"]["cold"]
        first = report["trials"]["cold"][0]
        self.assertAlmostEqual(cold["to_first_ms"], first["begin_ms"]+first["first_ms"])
        self.assertAlmostEqual(cold["to_ready_ms"], first["begin_ms"]+first["wall_ms"])
        self.assertGreaterEqual(summary["total_elapsed_s"], sum(
            m["elapsed_s"] for m in summary["phases"].values()))

    def test_phases_reject_change_even_on_last_hot_input(self):
        original = self.engine.speak
        def changed(text, sink, **kwargs):
            if text == "b" and len(self.engine.calls) == 4:
                sink(b"xx")
            return original(text, sink, **kwargs)

        self.engine.speak = changed
        report = self.root / "result.json"
        with self.assertRaises(SystemExit):
            self.phase_run("--repeat", "1", "-t", "a", "-t", "b", "--report", str(report))
        self.assertFalse(report.exists())

    def test_shareable_report_and_private_trace(self):
        report = self.root / "local.json"
        share = self.root / "public.md"
        original = self.engine.state
        self.engine.state = lambda: {**original(), "placement": {"sessions": 2, "slots": "PRIVATE_SLOT",
                                                                  "notes": "PRIVATE_NOTES"}}
        output = self.phase_run("-t", "PRIVATE_TEXT", "--voice", "PRIVATE_VOICE", "--warmup", "PRIVATE_PROMPT",
                                "--repeat", "1", "--vram", "6G", "--community", str(share),
                                "--report", str(report), explicit=False)
        data = json.loads(report.read_text(encoding="utf-8"))
        summary = data["summary"]
        self.assertEqual(json.loads(output), summary)
        self.assertEqual(summary["configuration"]["vram_mib"], 6144)
        table = share.read_text(encoding="utf-8")
        for field in ["Cold", "Warm", "Hot", "6144 MiB", "custom voice", "sample fingerprints", "OS file cache"]:
            self.assertIn(field, table)
        for private in ("PRIVATE", str(self.root), data["trials"]["cold"][0]["pcm_sha256"]):
            self.assertNotIn(private, table)
        summary["resources"]["hardware"]["cpu"] = "private/path|<b>hidden"
        summary["resources"]["phases"]["warm"]["system_read_mib_s"] = float("nan")
        table = _community.markdown(summary)
        self.assertNotIn("private", table)
        self.assertNotIn("nan", table)

    def test_calibrated_budget_in_all_formats(self):
        original = self.engine.state
        retry = dict(reason="post_calibration_headroom", lane=2, slots=8, retry_mib=3928,
                     free_mib=525, required_mib=590)
        plan = dict(sessions=2, positions=512, slots=6, device="cuda", requested_vram_mib=4096,
                    vram_mib=3928, estimated_mib=3928, fallbacks=[retry], expert_format="Q8_0")
        self.engine.state = lambda: {**original(), "placement": plan}
        report, share = self.root / "local.json", self.root / "public.md"
        brief = self.phase_run("--vram", "4G", "--positions", "385", "--sessions", "2", "--brief",
                               "--report", str(report), "--community", str(share))
        summary = json.loads(report.read_text(encoding="utf-8"))["summary"]
        self.assertEqual(summary["placement"], plan)
        self.assertEqual(summary["configuration"]["positions"], 385)
        with redirect_stdout(StringIO()) as classic:
            main(["bench", *self.target, "--brief"])
        for output in (brief, classic.getvalue(), share.read_text(encoding="utf-8")):
            for field in ("Routed expert weights Q8_0", "requested 4096 MiB", "effective cap 3928 MiB", "plan estimate 3928 MiB",
                          "6 slots, 512 positions", "lane 2", "after calibration", "525 MiB free",
                          "590 MiB needed including reserve", "Previous slots 8"):
                self.assertIn(field, output)
        retry.update(free_mib=None, required_mib=None, retry_mib=3935)
        plan.update(vram_mib=3935, requested_vram_mib=0)
        lines = " ".join(_community.placement_lines(plan))
        self.assertIn("requested auto, effective cap 3935 MiB, plan estimate 3928 MiB", lines)
        self.assertIn("live headroom unavailable", lines)
        self.assertNotIn("525", lines)
        self.assertEqual(_community.placement_lines({"device": "cpu", "vram_mib": 0}), [])
        self.assertEqual(_community.placement_lines({"device": "cpu", "expert_format": "Q4_K"}),
                         ["Routed expert weights Q4_K"])
        plan["expert_format"] = "PRIVATE_PATH"
        plan["fallbacks"] = [{"reason": "PRIVATE_NOTE", "lane": "PRIVATE_LANE"}, None]
        self.assertNotIn("PRIVATE", " ".join(_community.placement_lines(plan)))
        self.assertNotIn("Fallback", " ".join(_community.placement_lines(dict(plan, fallbacks=[]))))

    def test_invalid_telemetry_does_not_break_brief(self):
        original = self.engine.state
        self.engine.state = lambda: {**original(), "placement": dict(
            sessions=2, slots=10**320, vram_mib=10**320, estimated_mib=10**320)}
        with redirect_stdout(StringIO()) as out:
            main(["bench", *self.target, "--brief"])
        self.assertIn("effective cap n/a, plan estimate n/a MiB, n/a slots", out.getvalue())

    def test_changed_placement_is_never_silently_mixed(self):
        original = self.engine.state
        def state():
            cap = 3928 if self.engine.calls else 4096
            return {**original(), "placement": dict(sessions=2, vram_mib=cap)}
        self.engine.state = state
        with self.assertRaises(SystemExit):
            self.phase_run("--brief")
        self.engine.calls.clear()
        with redirect_stdout(StringIO()) as out:
            main(["bench", *self.target])
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["initial_placement"]["vram_mib"], 4096)
        self.assertEqual(summary["placement"]["vram_mib"], 3928)

    def test_community_refuses_conflicts_and_failed_generation(self):
        share = self.root / "report.md"
        for options in (["--report", str(share)], ["-t", "limit"]):
            with self.assertRaises(SystemExit):
                self.phase_run("--community", str(share), *options)
            self.assertFalse(share.exists())
        self.assertEqual(len(self.engine.calls), 1)
        share.write_bytes(b"existing")
        with self.assertRaises(SystemExit):
            self.phase_run("--community", str(share))
        self.assertEqual(share.read_bytes(), b"existing")
        self.assertEqual(len(self.engine.calls), 1)

    @unittest.skipUnless(os.name == "nt", "Windows output path aliases")
    def test_report_rejects_windows_aliases_before_sampling(self):
        public = self.root / "public.md"
        for name in ("public.md.", "public.md ", "public.md:stream", "NUL", "PUBLIC.MD"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.phase_run("--community", str(public), "--report", str(self.root / name))
        self.assertFalse(public.exists())
        self.assertFalse(self.engine.calls)

    def test_phases_require_private_resident_pool(self):
        for settings in [self.target, ["-m", "demo.gguf", "--idle-seconds", "0"]]:
            with self.assertRaises(SystemExit):
                main(["bench", "--phases", *settings])
        self.assertFalse(self.engine.calls)

    def test_phase_samples_do_not_bleed_across_boundaries(self):
        trace = _resources.Timeline()
        trace.marks = [("cold", 1, 0), ("warm", 3, 6), ("hot", 4, 7), ("end", 6, 9)]
        trace.host = [(0, 999, 0, 0), (1, 5, 23, 0), (2, 7, 21, 2**20), (3, 4, 22, 9*2**20)]
        trace.board = [(1, 400, 55), (2, 401, 65), (4, 601, None), (6, 999, 99)]
        sampled = trace.summaries(100)
        self.assertEqual(sampled["cold"]["average_cpu_cores"], 3)
        self.assertEqual(sampled["cold"]["sampled_peak_rss_mib"], 7)
        self.assertEqual(sampled["cold"]["min_available_mib"], 21)
        self.assertEqual(sampled["cold"]["system_read_mib_s"], 1)
        self.assertEqual(sampled["cold"]["gpu_util_median_pct"], 60)
        self.assertEqual(sampled["warm"]["host_samples"], 1)
        self.assertIsNone(sampled["warm"]["system_read_mib_s"])
        self.assertIsNone(sampled["warm"]["board_peak_mib"])
        self.assertIsNone(sampled["hot"]["gpu_util_median_pct"])
        self.assertEqual(sampled["hot"]["board_increase_mib"], 501)
        self.assertEqual([r["ms"] for r in trace.trace()["board"]], [0, 1000, 3000])

    def test_auto_board_ambiguity_and_missing_counters(self):
        with patch.object(_resources.subprocess, "run") as command:
            command.return_value.stdout = b"0\n1\n"
            self.assertIsNone(_resources._single_gpu()[0])
            command.return_value.stdout = b"2\n"
            self.assertEqual(_resources._single_gpu(), (2, "auto"))
            command.side_effect = FileNotFoundError()
            self.assertIsNone(_resources._single_gpu()[0])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            with _resources.measure(True, -1):
                self.fail("negative explicit index was accepted")

    def test_auto_board_with_only_baseline_never_claims_zero_change(self):
        def baseline(index, data, timeline):
            data.update(baseline_mib=14, peak_mib=14, samples=1)
            timeline.board.append((0, 14, 0))
            return nullcontext()

        timeline = _resources.Timeline()
        with (patch.object(_resources._host, "inventory", return_value={}),
              patch.object(_resources, "_single_gpu", return_value=(0, "auto")),
              patch.object(_resources, "_board", side_effect=baseline),
              _resources.measure(True, None, timeline) as metrics):
            timeline.mark("cold")
            timeline.mark("end")
        self.assertEqual(metrics["board"]["samples"], 0)
        self.assertIsNone(metrics["board"]["increase_mib"])
        self.assertIsNone(metrics["board"]["peak_mib"])
        self.assertIsNone(metrics["phases"]["cold"]["board_peak_mib"])

    def test_capacity_with_a_reserved_burst_session(self):
        from faster_drama3._tools import _capacity

        state = dict(placement={"sessions": 3}, max_queue=0)
        self.assertEqual(_capacity(state), 3)
        state["burst_after_ms"] = 1900
        self.assertEqual(_capacity(state), 2)
        self.assertEqual(_capacity(dict(state, retired=1)), 2)
        self.assertEqual(_capacity(dict(state, retired=2, max_queue=2)), 3)
        for invalid in (-1, True, "0", 60001):
            with self.assertRaises(ValueError):
                _capacity(dict(state, burst_after_ms=invalid))

    def test_requested_clients_are_distinct_from_actual_overlap(self):
        report = self.root / "one.json"
        with redirect_stdout(StringIO()):
            main(["bench", *self.target, "-t", "one", "--clients", "2", "--repeat", "1", "--report", str(report)])
        result = json.loads(report.read_text())
        self.assertEqual(result["summary"]["clients"], 2)
        self.assertEqual(result["summary"]["peak_outstanding"], 1)
        trial, = result["trials"]
        self.assertLess(trial["begin_ms"], trial["end_ms"])

    def test_brief_keeps_detailed_report(self):
        path = self.root / "bench.json"
        with redirect_stdout(StringIO()) as output:
            main(["bench", *self.target, "--brief", "--report", str(path)])
        self.assertIn("First PCM median", output.getvalue())
        self.assertIn("after first packet unavailable", output.getvalue())
        self.assertEqual(len(json.loads(path.read_text())["trials"]), 6)

    def test_batch_partial_resume_and_corruption(self):
        source = self.root / "jobs.jsonl"
        out = self.root / "results"
        cmd = ["batch", *self.target, "--clients", "4", str(source), "-o", str(out)]
        jobs = ['{"input":"begin"}', '{"input":"limit"}', '{"input":"end","seed":94}', "bad"]
        source.write_text("\n".join(jobs), encoding="utf-8-sig")
        with redirect_stdout(StringIO()) as results:
            self.assertEqual(main(cmd), 1)
        self.assertEqual(json.loads(results.getvalue().splitlines()[-1])["summary"]["failed"], 2)
        self.assertTrue(all(opts["complete"] for _, opts in self.engine.calls))
        self.assertIn("HTTP 422", results.getvalue())
        self.assertFalse((out / "000002.wav").exists())
        last = out / "000003.wav"
        with wave.open(str(last)) as audio:
            self.assertEqual((audio.getframerate(), audio.getnframes()), (44100, 2048))
        jobs[1] = '{"input":"fixed"}'
        source.write_text("\n".join(jobs[:3]), encoding="utf-8")
        self.engine.calls.clear()
        with redirect_stdout(StringIO()):
            self.assertEqual(main(cmd + ["--resume"]), 0)
        self.assertEqual([t for t, _ in self.engine.calls], ["fixed"])
        last.write_bytes(b"external")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(cmd + ["--resume"]), 1)
        self.assertEqual(last.read_bytes(), b"external")

    def test_resume_rejects_removed_takes_without_erasing_audio(self):
        source = self.root / "script.txt"
        source.write_text("first\nsecond\n", encoding="utf-8")
        (self.root / "704812.wav").write_bytes(b"unrelated recording")
        (self.root / "704812.json").write_text('{"recorded":true}', encoding="utf-8")
        (self.root / "704813.wav").write_bytes(b"unrelated recording")
        (self.root / "704813.json").mkdir()
        cmd = ["batch", *self.target, str(source), "-o", str(self.root), "--resume"]
        with redirect_stdout(StringIO()):
            self.assertEqual(main(cmd), 0)
            take = self.root / "000002.wav"
            original = take.read_bytes()
            for shorter in ("first\n", "first\n  \nthird\n"):
                source.write_text(shorter, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    main(cmd)
                self.assertEqual(take.read_bytes(), original)
            self.assertEqual(len(self.engine.calls), 2)

    def test_local_resume_skips_startup_only_after_complete_verification(self):
        from faster_drama3 import _tools
        library = self.root / "library"
        model = self.root / "demo.gguf"
        source = self.root / "jobs.txt"
        library.write_bytes(b"build")
        model.write_bytes(b"model")
        source.write_text("one\n\nthree", encoding="utf-8")
        cmd = ["batch", "-m", str(model), "--library", str(library), "--resume",
               str(source), "-o", str(self.root)]
        port = int(self.target[1])
        local = (port, _tools._health(port), None)
        with patch.object(_tools, "endpoint", return_value=nullcontext(local)) as endpoint:
            with redirect_stdout(StringIO()):
                self.assertEqual(main(cmd), 0)
            endpoint.assert_called_once()
            endpoint.reset_mock()
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main(cmd), 0)
            endpoint.assert_not_called()
            self.assertEqual([json.loads(line)["line"] for line in out.getvalue().splitlines()[:-1]], [1, 3])
            with self.assertRaises(SystemExit):
                main(cmd + ["--device", "cpu", "--vram", "4G"])
            for option, value in (("--sessions", "0"), ("--positions", "0"), ("--max-queue", "-1"),
                                  ("--cache-mib", "-1"), ("--idle-seconds", "nan"), ("--vram", "4194304G")):
                with self.subTest(option=option), self.assertRaises(SystemExit):
                    main(cmd + [option, value])
            endpoint.assert_not_called()
            with redirect_stdout(StringIO()):
                self.assertEqual(main(cmd + ["--positions", "1024"]), 1)
            endpoint.assert_called_once()
            endpoint.reset_mock()
            library.write_bytes(b"other build")
            with redirect_stdout(StringIO()):
                self.assertEqual(main(cmd), 1)
            endpoint.assert_called_once()
            self.assertEqual(len(self.engine.calls), 2)

    def test_text_lines_and_serial_workers(self):
        source = self.root / "test.txt"
        source.write_text("first\n\nlast\n", encoding="utf-8")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["batch", *self.target, str(source), "-o", str(self.root)]), 0)
        self.assertEqual([t for t, _ in self.engine.calls], ["first", "last"])
        self.assertTrue((self.root / "000003.wav").is_file())

    def test_fail_closed_on_voice_change(self):
        source = self.root / "test.txt"
        source.write_text("first\nupdate\nlast\n", encoding="utf-8")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["batch", *self.target, str(source), "-o", str(self.root)]), 1)
        self.assertTrue((self.root / "000001.wav").is_file())
        self.assertFalse((self.root / "000002.wav").exists())
        self.assertFalse((self.root / "000003.wav").exists())

        self.assertEqual([t for t, _ in self.engine.calls], ["first", "update"])

    def test_stop_when_voice_change_breaks_speech(self):
        source = self.root / "removed.txt"
        source.write_text("first\nremove\nlast\n", encoding="utf-8")
        with redirect_stdout(StringIO()) as results:
            self.assertEqual(main(["batch", *self.target, str(source), "-o", str(self.root)]), 1)
        self.assertTrue(json.loads(results.getvalue().splitlines()[1])["aborted"])
        self.assertEqual([t for t, _ in self.engine.calls], ["first", "remove"])
        self.assertFalse((self.root / "000002.wav").exists())

    def test_invalid_server_state(self):
        state = self.engine.state()
        for change in (dict(placement={}), dict(max_queue=-1), dict(voices={}),
                       dict(placement={"sessions": True}), dict(voices=None)):
            self.engine.state = lambda: {**state, **change}
            with self.subTest(change=change), self.assertRaises(SystemExit):
                main(["bench", *self.target])
        self.assertFalse(self.engine.calls)

    def test_validate_before_speech(self):
        for args in (["--port", "0"], [*self.target, "--sessions", "3"],
                     [*self.target, "--clients", "0"], [*self.target, "--seed", "-1"],
                     [*self.target, "--clients", "4"], [*self.target, "--report", str(self.root/"a"/"b")]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                main(["bench", *args])
        self.assertFalse(self.engine.calls)


if __name__ == "__main__":
    unittest.main()
