"""Deadline-based admission to the independent lanes of one loaded model."""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import heapq
import itertools
import math
from threading import Condition
from time import monotonic

from .session import Session, _int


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

    def state(self):
        with self._condition:
            return dict(active=self.capacity-len(self._idle)-self._retired,
                        retired=self._retired, closed=self._closed, waiting=len(self._waiting),
                        max_queue=self._limit, placement=asdict(self.placement))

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
              max_queue=0, library=None, preload=False, warmup="Can we take a short break?"):
    """Prepare, calibrate and share the model before accepting requests."""
    _int("max_queue", max_queue)
    with ExitStack() as stack:
        first = stack.enter_context(Session(model, library=library, preload=preload))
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
