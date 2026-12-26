"""Deadline-based admission to the independent lanes of one loaded model."""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import heapq
import itertools
import math
from pathlib import Path
from threading import Condition
from time import monotonic

from ._native import Error
from .session import Session, _int
from .voices import Voices, voice_id


class Busy(RuntimeError):
    """All lanes and queue positions are occupied, or a waiting deadline expired."""


class Pool:
    """Borrow one lane per request. A running utterance is never preempted."""

    def __init__(self, sessions, max_queue):
        self._idle = list(sessions)
        if not self._idle or len(set(map(id, self._idle))) != len(self._idle):
            raise ValueError("Expected distinct sessions")
        self.capacity = len(self._idle)
        self.placement = self._idle[0].placement
        if not self.placement or any(s.placement != self.placement for s in self._idle):
            raise ValueError("Expected identically planned CUDA sessions")
        self._closed = False
        self._retired = 0
        self._limit = _int("max_queue", max_queue)
        self._condition = Condition()
        self._waiting = []
        self._order = itertools.count()
        self._voices = Voices()

    def state(self):
        with self._condition:
            return dict(active=self.capacity-len(self._idle)-self._retired,
                        retired=self._retired, closed=self._closed, waiting=len(self._waiting),
                        max_queue=self._limit, placement=asdict(self.placement),
                        voices=self._voices.stats())

    def voices(self):
        return self._voices.names()

    def register_voice(self, name, wav, transcript, *, wait_s=0.0, cancelled=None):
        """Encode locally and atomically replace one name. A failed update keeps the old value."""
        with self.reserve(wait_s, cancelled) as lane:
            return self._voices.register(lane, name, wav, transcript, cancelled)

    def delete_voice(self, name):
        return self._voices.remove(name)

    def load_voices(self, directory):
        """Load operator-selected WAV files with same-stem UTF-8 transcripts."""
        root = Path(directory)
        if not root.is_dir():
            raise ValueError("Voice directory not found")
        for path in sorted(root.iterdir()):
            if path.suffix.lower() != ".wav":
                continue
            name = voice_id(path.stem)
            transcript = path.with_suffix(".txt")
            if (not transcript.is_file() or transcript.stat().st_size > 32768
                    or path.stat().st_size > 16 << 20):
                raise ValueError(f"Invalid, missing or oversized voice files for {name}")
            self.register_voice(name, path.read_bytes(), transcript.read_text(encoding="utf-8-sig").strip())

    def speak(self, text, sink, *, voice="default", references=(), wait_s=0.0,
              cancelled=None, **settings):
        """Reserve, condition and synthesize with one decoder, then drop the binding."""
        with self.reserve(wait_s, cancelled) as lane:
            self._voices.condition(lane, voice, references, cancelled)
            try:
                spare = lane.placement.positions - lane.prompt_rows(text)
            except Error as exc:
                raise ValueError("Invalid prompt") from exc
            if spare < 1:
                raise ValueError("No generation positions left after the prompt")
            limit = settings.get("max_frames")
            if limit is None:
                limit = min(4096, spare)
            settings["max_frames"] = _int("max_frames", limit, 1, min(4096, spare))

            def receive(data):
                if cancelled and cancelled():
                    return False
                return sink(data)

            if cancelled and cancelled():
                raise ConnectionAbortedError("Client left before generation")
            return lane.speak(text, receive, **settings)

    def close(self):
        """Stop admitting requests. Borrowers keep their lane until they return it."""
        with self._condition:
            self._closed = True
            release, self._idle = self._idle, []
            self._retired += len(release)
            self._condition.notify_all()
        for session in release:
            session.close()

    def _check(self, cancelled):
        if self._closed or self._retired == self.capacity:
            raise Busy("Pool unavailable")
        if cancelled and cancelled():
            raise ConnectionAbortedError("Client left before admission")

    @contextmanager
    def reserve(self, wait_s=0.0, cancelled=None):
        """Use the earliest queue deadline first, then insertion order."""
        if not math.isfinite(wait_s) or wait_s < 0 or wait_s > 3600:
            raise ValueError("Expected a queue timeout between 0 and 3600 seconds")
        deadline = monotonic() + wait_s
        with self._condition:
            self._check(cancelled)
            if not self._idle or self._waiting:
                if not wait_s or len(self._waiting) >= self._limit:
                    raise Busy("No free lane or queue position")
                ticket = (deadline, next(self._order))
                heapq.heappush(self._waiting, ticket)
                try:
                    while True:
                        remaining = deadline - monotonic()
                        if remaining <= 0:
                            raise Busy("Queue deadline expired")
                        self._check(cancelled)
                        if self._waiting[0] == ticket and self._idle:
                            break
                        self._condition.wait(min(remaining, 0.1) if cancelled else remaining)
                finally:
                    self._waiting.remove(ticket)
                    heapq.heapify(self._waiting)
                    self._condition.notify_all()
            session = self._idle.pop()
        try:
            yield session
        finally:
            # A lane's cached prompt may survive, a borrower's reference must not.
            retire = not session.reusable or session.placement != self.placement
            if not retire:
                try:
                    session._reset_conditioning()
                except Exception:
                    retire = True
            with self._condition:
                retire = retire or self._closed
                if retire:
                    self._retired += 1
                else:
                    self._idle.append(session)
                self._condition.notify_all()
            if retire:
                session.close()


@contextmanager
def cuda_pool(model, *, positions, sessions=1, vram_mib=0, compact_tower=False,
              max_queue=0, library=None, preload=False, cache_mib=512, warmup="Can we take a short break?"):
    """Prepare, calibrate and share the model before accepting requests."""
    _int("max_queue", max_queue)
    with ExitStack() as stack:
        first = stack.enter_context(Session(model, library=library, preload=preload))
        if hasattr(first._lib, "fd3_prefix_cache_reset") or cache_mib != 512:
            first.reset_cache(cache_mib)
        rows = first.prompt_rows(warmup)
        plan = first.cuda(positions=positions, sessions=sessions, vram_mib=vram_mib,
                          compact_tower=compact_tower)
        frames = min(64, plan.positions-rows)
        if frames < 2:
            raise ValueError("Not enough positions for the warm-up prompt")
        produced = 0

        def discard(data):
            nonlocal produced
            produced += len(data)

        first.speak(warmup, discard, max_frames=frames)
        if produced < 2 * 2048 * 2:
            raise RuntimeError("Warm-up ended before feedback, choose a longer prompt")
        lanes = [first] + [stack.enter_context(first.fork()) for _ in range(sessions-1)]
        if sessions == 1 and plan.slots:
            # A fork freezes unfilled expert slots. Do so before advertising
            # readiness even when no second consumer will attach.
            first.speak(warmup, discard, max_frames=1)
        pool = Pool(lanes, max_queue)
        stack.pop_all()  # the pool now owns even the still-borrowed handles
        try:
            yield pool
        finally:
            pool.close()
