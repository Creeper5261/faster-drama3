"""Model-free regression for TTS arriving during background ASR admission."""

from contextlib import closing
from pathlib import Path
import sys
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3._references import TranscriptionQueue


class ImportPriority(unittest.TestCase):
    def test_generation_arrives_while_import_waits_for_asr(self):
        released, recognized = Event(), Event()
        calls = []

        class AsrLock:
            def __enter__(self):
                if not released.is_set():
                    with server.priority_lock:
                        server.foreground += 1

            def __exit__(self, *exc):
                released.set()

        def decode(wav):
            calls.append((wav, server.foreground, server.priority_lock.locked()))
            recognized.set()
            return "voice"

        server = SimpleNamespace(preview_library=None, auto_asr=True, warming=False, priming=False,
                                 pool=SimpleNamespace(state=dict), foreground=0, priority_lock=Lock(),
                                 asr_lock=AsrLock(), transcriber=decode)
        def library(directory, action, item):
            if action == "next" and not calls:
                return "id", b"clip", False

        with patch("faster_drama3._references._run", library), \
                closing(TranscriptionQueue(server)) as queue:
            queue.wake.set()
            self.assertTrue(released.wait(2))
            self.assertFalse(calls)
            with server.priority_lock:
                server.foreground -= 1
            self.assertTrue(recognized.wait(2))
            self.assertEqual(calls, [(b"clip", 0, False)])


if __name__ == "__main__":
    unittest.main()
