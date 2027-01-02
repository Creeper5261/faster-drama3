"""Deadline-based admission to the independent lanes of one loaded model."""

from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, replace
import heapq
import itertools
import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Thread
from time import monotonic, perf_counter
from typing import NamedTuple

from ._native import Error
from .session import Finish, Placement, PoolRetry, Session, _int
from .voices import Voices, voice_id


_FAIR_WINDOW = 1.0  # seconds
_LIMIT_HINT = "Split the text into shorter sentences or increase --positions"


class _Ticket(NamedTuple):
    deadline: float
    order: int
    client: str | None
    admitted: int


class Busy(RuntimeError):
    """All lanes and queue positions are occupied, or a waiting deadline expired."""


def _burst_threshold(milliseconds, sessions):
    value = _int("burst_after_ms", milliseconds, 0, 60000)
    if value and sessions < 2:
        raise ValueError("A burst lane requires at least two sessions")
    return value


class Pool:
    """Borrow one lane per request. A running utterance is never preempted."""

    def __init__(self, sessions, max_queue, *, burst_after_ms=0):
        self._idle = list(sessions)
        if not self._idle or len(set(map(id, self._idle))) != len(self._idle):
            raise ValueError("Expected distinct sessions")
        self.capacity = len(self._idle)
        self.placement = self._idle[0].placement
        if not self.placement or any(s.placement != self.placement for s in self._idle):
            raise ValueError("Expected identically planned sessions")
        self._closed = False
        self._retired = 0
        self._limit = _int("max_queue", max_queue)
        self._burst_ms = _burst_threshold(burst_after_ms, self.capacity)
        self._primed = set()
        self._condition = Condition()
        self._waiting = []
        self._clients = Counter()
        self._admissions = 0
        self._registrations = []
        self._registering = False
        self._order = itertools.count()
        self._voices = Voices()
        self._active = 0
        self._phase = "resident"
        self._factory = None
        self._owner = None
        self._last_use = monotonic()
        self._idle_s = None
        self._idle_watcher = None
        self._elastic = False
        self._single = None
        self._releases = self._restores = 0
        self._release_ms = self._restore_ms = None

    def _manage(self, owner, factory, idle_s, elastic=False):
        # Called once before publishing the pool. The owner retains the
        # host model, tokenizer and reference cache across GPU generations.
        self._owner, self._factory = owner, factory
        self._elastic = elastic
        self._set_idle_timeout(idle_s)

    def _set_idle_timeout(self, delay):
        """Reset the idle countdown without touching running or queued work."""
        with self._condition:
            if self._closed or self._factory is None:
                raise ValueError("Expected a managed CUDA pool")
            if (delay or self._elastic) and self._idle_watcher is None:
                watcher = Thread(target=self._watch_idle, daemon=True, name="fd3-idle")
                watcher.start()
                self._idle_watcher = watcher
            self._idle_s = delay
            self._last_use = monotonic()
            self._condition.notify_all()

    def state(self):
        with self._condition:
            host = self._owner
            cache = (host.cache_stats() if host and not self._closed and self._phase != "restoring"
                     and hasattr(host._lib, "fd3_prefix_cache_stats") else None)
            placement = asdict(self.placement)
            if self.placement.device == "cuda":
                placement["requested_vram_mib"] = self.placement.requested_vram_mib
            return dict(active=self._active, retired=self._retired, closed=self._closed,
                        waiting=len(self._waiting), max_queue=self._limit, placement=placement,
                        burst_after_ms=self._burst_ms, primed=len(self._primed),
                        voices=self._voices.stats(), prefix_cache=cache,
                        residency=dict(phase=self._phase, idle_s=self._idle_s, releases=self._releases,
                                       restores=self._restores, release_ms=self._release_ms,
                                       restore_ms=self._restore_ms))

    def _can_suspend(self):
        return (self._factory is not None and not self._closed and self._phase == "resident"
                and not self._waiting and not self._active)

    def resize(self, target):
        """Change an idle desktop pool only. Never replan a live utterance."""
        _int("lanes", target, 1, 8)
        with self._condition:
            if not self._elastic or not self._can_suspend() or self._retired:
                return self.capacity
            self._last_use = monotonic()
            previous = self.capacity
            if target == 1:
                self._trim()
            elif self.capacity == 1:
                first = self._idle[0]
                extra = first._lib.fd3_sibling_mib(self.placement.positions)
                while self.capacity < target:
                    try:
                        peer = first.fork()
                    except Error as exc:
                        logging.getLogger(__name__).info("Keeping %d session(s): %s", self.capacity, exc)
                        # Budget or live device headroom refused this sibling.
                        # Keep the original bank and every admitted lane.
                        break
                    if self.capacity == 1:
                        self._single = (first, self.placement)
                    self._idle.append(peer)
                    self.capacity += 1
                    self.placement = replace(self.placement, sessions=self.capacity,
                                             estimated_mib=self.placement.estimated_mib + extra)
                    for lane in self._idle:
                        lane.placement = self.placement
            if self.capacity != previous:
                # Keep hardware probes and profile I/O off the live resize path.
                schedules = next((s._schedules for s in self._idle if getattr(s, "_schedules", None)), {})
                if schedules:
                    from ._autotune import activate, DEFAULT
                    for lane in self._idle:
                        lane._schedules = schedules
                        activate(lane, schedules.get(self.capacity, DEFAULT))
            self._condition.notify_all()
            return self.capacity

    def _trim(self):
        if self._single is None:
            return
        first, self.placement = self._single
        for lane in self._idle:
            if lane is not first:
                lane.close()
        first.placement = self.placement
        self._idle = [first]
        self._single = None
        self.capacity = 1

    def _watch_idle(self):
        while True:
            with self._condition:
                if self._closed:
                    return
                if self._single and self._can_suspend() and not self._retired:
                    # A closed tab cannot send the normal end-of-batch signal.
                    remaining = 5 - (monotonic() - self._last_use)
                    if remaining <= 0:
                        self._trim()
                    elif not self._idle_s or self._idle_s > 5:
                        self._condition.wait(remaining)
                        continue
                if not self._idle_s or not self._can_suspend():
                    self._condition.wait()
                    continue
                remaining = self._idle_s - (monotonic() - self._last_use)
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                cutoff = self._last_use
            self._suspend(cutoff)

    def suspend(self):
        """Release all CUDA lanes if idle. A new borrower will recreate them."""
        return self._suspend(None)

    def _suspend(self, cutoff):
        with self._condition:
            if not self._can_suspend():
                return False
            if cutoff is not None and (not self._idle_s or self._last_use != cutoff):
                return False
            self._phase = "releasing"
            self._retired = 0
            lanes, self._idle = self._idle, []
            if self._single:
                _, self.placement = self._single
                self._single = None
                self.capacity = 1
        start = perf_counter()
        try:
            for lane in lanes:
                lane.close()
        finally:
            with self._condition:
                self._phase = "suspended"
                self._releases += 1
                self._release_ms = (perf_counter() - start) * 1000
                self._condition.notify_all()
        return True

    def _restore(self):
        # Exactly one admitted request runs the factory. Other callers may
        # still see health, leave the queue or reach their own deadlines.
        start = perf_counter()
        try:
            lanes = self._factory()
        except BaseException:
            with self._condition:
                self._phase = "suspended"
                self._active -= 1
                self._condition.notify_all()
            raise
        with self._condition:
            self.placement = lanes[0].placement
            self._phase = "resident"
            self._restores += 1
            self._restore_ms = (perf_counter() - start) * 1000
            session = lanes.pop()
            self._idle = lanes
            self._condition.notify_all()
            return session

    def voices(self):
        return self._voices.names()

    @contextmanager
    def _voice_lane(self, wait_s=0.0, cancelled=None):
        if self._owner is None:
            with self.reserve(wait_s, cancelled) as lane:
                yield lane
            return
        # The model owner is a CPU handle. Fork it under the admission lock
        # (also used by cache_stats), excluding the restore factory. The
        # independent fork owns the weights even if the pool closes meanwhile.
        with self._condition:
            self._wait(self._registrations, wait_s, cancelled,
                       lambda: not self._registering and self._phase != "restoring")
            encoder = self._owner.fork()
            self._registering = True
        try:
            with encoder as lane:
                yield lane
        finally:
            with self._condition:
                self._registering = False
                self._condition.notify_all()

    def register_voice(self, name, wav, transcript, *, wait_s=0.0, cancelled=None):
        """Encode locally and atomically replace one name. A failed update keeps the old value."""
        with self._voice_lane(wait_s, cancelled) as lane:
            return self._voices.register(lane, name, wav, transcript, cancelled)

    def delete_voice(self, name):
        return self._voices.remove(name)

    def load_voices(self, directory):
        """Load operator-selected WAV files with same-stem UTF-8 transcripts."""
        root = Path(directory)
        if not root.is_dir():
            raise ValueError("Voice directory not found")
        with self._voice_lane() as lane:
            for path in sorted(root.iterdir()):
                if path.suffix.lower() != ".wav":
                    continue
                name = voice_id(path.stem)
                transcript = path.with_suffix(".txt")
                if (not transcript.is_file() or transcript.stat().st_size > 32768
                        or path.stat().st_size > 16 << 20):
                    raise ValueError(f"Invalid, missing or oversized voice files for {name}")
                self._voices.register(lane, name, path.read_bytes(),
                                      transcript.read_text(encoding="utf-8-sig").strip(), None)

    def stream(self, text, **settings):
        """Yield PCM16 through the same bounded stream adapter as Session."""
        from .stream import stream
        return stream(self, text, settings, cancellable=True)

    def save(self, text, output, **settings):
        """Publish a new mono WAV only after synthesis and WAV finalization."""
        import wave
        path = Path(output)
        if os.path.lexists(path):
            raise FileExistsError(f"Output already exists: {path}")
        trace = settings.get("trace_path")
        if trace is not None:
            trace = Path(trace)
            if os.name == "nt" and any(":" in p.name or p.name.endswith((".", " ")) for p in (path, trace)):
                raise ValueError("Choose unambiguous Windows filenames for trace_path and WAV output")
            if trace.resolve() == path.resolve():
                raise ValueError("Use different paths for trace_path and WAV output")
        with TemporaryDirectory(dir=path.parent) as folder:
            take = Path(folder) / "take.wav"
            with wave.open(str(take), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                settings["complete"] = True
                finish = self.speak(text, wav.writeframesraw, **settings)
                empty = not wav.getnframes()
            cancelled = settings.get("cancelled")
            if finish == Finish.CANCELLED or (cancelled and cancelled()):
                return Finish.CANCELLED
            if finish == Finish.LIMIT and settings.get("max_frames") is None:
                raise ValueError(_LIMIT_HINT)
            if empty:
                raise RuntimeError("No audio produced")
            # Windows rename never replaces a concurrent writer, even on non-NTFS volumes.
            if os.name == "nt":
                os.rename(take, path)
            else:
                os.link(take, path)
            return finish

    def speak(self, text, sink, *, voice="default", references=(), wait_s=0.0,
              cancelled=None, client_id=None, complete=False, progressive=False, _context=None, _guard=False, **settings):
        """Use one lane. With complete=True, plan long takes and buffer until EOS.

        With progressive=True, stream immediately and hold later segments
        only while ahead of playback. Discard the take unless the result is EOS.
        Explicit frame limits and trace files always use a single pass.
        """
        with self.reserve(wait_s, cancelled, client_id=client_id) as lane:
            self._voices.condition(lane, voice, references, cancelled)
            limit = settings.pop("max_frames", None)
            complete = (complete or progressive) and limit is None and settings.get("trace_path") is None

            # Count only PCM accepted by the sink. The native callback
            # supplies mono signed 16-bit audio at 44100 Hz.
            remaining = (self._burst_ms * 44100 + 999) // 1000 * 2

            def receive(data):
                nonlocal remaining
                if cancelled and cancelled():
                    return False
                accepted = sink(data)
                if remaining > 0 and accepted is not False:
                    remaining -= len(data)
                    if remaining <= 0:
                        with self._condition:
                            self._primed.add(id(lane))
                            self._condition.notify_all()
                return accepted

            from ._audio import available_frames, render_file
            if complete:
                return render_file(lane, text, receive, settings, cancelled=cancelled,
                                   use_first=voice == "default" and not references, context=_context,
                                   progressive=progressive, guard=_guard)
            spare = available_frames(lane, text, _context)
            if cancelled and cancelled():
                return Finish.CANCELLED
            if spare < 1:
                raise ValueError("No generation positions left after the prompt")
            cap = spare if limit is None else _int("max_frames", limit, 1, spare)
            return lane.speak(text, receive, max_frames=cap, **settings)

    def close(self):
        """Stop admitting requests. Borrowers keep their lane until they return it."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            while self._phase in ("restoring", "releasing"):
                self._condition.wait()
            self._single = None
            release, self._idle = self._idle, []
            self._retired += len(release)
            self._phase = "closed"
            self._condition.notify_all()
        for session in release:
            session.close()

    def _check(self, cancelled):
        if self._closed or self._retired == self.capacity:
            raise Busy("Pool unavailable")
        if cancelled and cancelled():
            raise ConnectionAbortedError("Client left before admission")

    def _next(self, queue):
        head = queue[0]
        # Preserve earliest deadline for anonymous traffic, urgent calls,
        # and tickets that have already waited through a full wave.
        if (head.client is None or self._admissions - head.admitted >= self.capacity
                or head.deadline - monotonic() <= _FAIR_WINDOW or not self._clients[head.client]):
            return head
        # The heap is only partially ordered. No caller can jump across
        # an anonymous or short-deadline ticket, even away from the root.
        fence = min((t for t in queue if t.client is None), default=None)
        return min((t for t in queue if (fence is None or t < fence)
                    and t.deadline <= head.deadline + _FAIR_WINDOW),
                   key=lambda t: (self._clients[t.client], t.deadline, t.order))

    def _wait(self, queue, wait_s, cancelled, ready, client=None):
        # Called with the condition held. Registration and generation use
        # separate bounded queues but the same deadline and cancellation rules.
        if not math.isfinite(wait_s) or wait_s < 0 or wait_s > 3600:
            raise ValueError("Expected a queue timeout between 0 and 3600 seconds")
        deadline = monotonic() + wait_s
        self._check(cancelled)
        if not queue and ready():
            return
        if not wait_s or len(queue) >= self._limit:
            raise Busy("No free lane or queue position")
        # Clients with a short initial timeout get strict deadline priority.
        ticket = _Ticket(deadline, next(self._order), client if wait_s > _FAIR_WINDOW else None,
                         self._admissions)
        heapq.heappush(queue, ticket)
        try:
            # A new fence may change the winner between the previous
            # release notification and the chosen thread taking the lock.
            if len(queue) > 1 and ready():
                self._condition.notify_all()
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise Busy("Queue deadline expired")
                self._check(cancelled)
                if ready() and self._next(queue) == ticket:
                    return
                # The head becomes urgent even without a release or an
                # arrival. Wake at that boundary to avoid stranding a lane.
                delay = remaining
                if ticket.client is not None and queue[0] == ticket and remaining > _FAIR_WINDOW:
                    delay -= _FAIR_WINDOW
                self._condition.wait(min(delay, 0.1) if cancelled else delay)
        finally:
            queue.remove(ticket)
            heapq.heapify(queue)
            self._condition.notify_all()

    def _available(self):
        if self._phase == "suspended":
            return True
        # Only the last lane is elastic. A retired lane must not also
        # withhold a healthy one. Re-evaluate on progress and on release.
        return bool(self._idle) and (not self._burst_ms or self._active < self.capacity - 1
                                    or len(self._primed) == self._active)

    def _admit(self, wait_s, cancelled, client):
        with self._condition:
            self._wait(self._waiting, wait_s, cancelled, self._available, client)
            self._admissions += 1
            if client is not None:
                self._clients[client] += 1
            self._active += 1
            if self._idle:
                return self._idle.pop()
            self._phase = "restoring"
            return None

    def _release_client(self, client):
        if client is not None:
            self._clients[client] -= 1
            if not self._clients[client]:
                del self._clients[client]

    @contextmanager
    def reserve(self, wait_s=0.0, cancelled=None, *, client_id=None):
        """Optional client_id shares lanes fairly across nearby deadlines."""
        if client_id is not None and (not isinstance(client_id, str) or not 1 <= len(client_id) <= 128):
            raise ValueError("Expected a client identifier of 1 to 128 characters")
        try:
            session = self._admit(wait_s, cancelled, client_id)
        except BaseException:
            # A returning lane can defer release to the next ticket. If that
            # ticket leaves instead, no borrower remains to trigger cleanup.
            # Recheck under the lock and destroy lanes outside the lock.
            with self._condition:
                refresh = self._retired or self._idle_s == 0
            if refresh:
                self.suspend()
            raise
        if session is None:
            try:
                session = self._restore()
            except BaseException:
                with self._condition:
                    self._release_client(client_id)
                    self._condition.notify_all()
                raise
        try:
            with self._condition:
                self._check(cancelled)
            yield session
        finally:
            # A lane's cached prompt may survive, a borrower's reference must not.
            retire = not session.reusable or session.placement != self.placement
            if not retire:
                try:
                    session._reset_conditioning()
                except Exception:
                    retire = True
            # Account for retiring lanes until native destruction finishes.
            # Never schedule a replacement while their GPU memory is live.
            if retire:
                session.close()
            with self._condition:
                self._release_client(client_id)
                self._primed.discard(id(session))
                self._active -= 1
                self._last_use = monotonic()
                closed = self._closed
                if retire or closed:
                    self._retired += 1
                else:
                    self._idle.append(session)
                if not closed and self._factory and self._retired == self.capacity:
                    if self._single:
                        _, self.placement = self._single
                        self._single = None
                        self.capacity = 1
                    self._retired = 0
                    self._phase = "suspended"
                refresh = self._retired or self._idle_s == 0
                self._condition.notify_all()
            if closed and not retire:
                session.close()
            elif refresh:
                self.suspend()


def _warm_cuda(first, plan, warmup, expert_profile):
    rows = first.prompt_rows(warmup)
    if expert_profile is not None:
        first.rank_experts(expert_profile)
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
    if plan.sessions == 1 and plan.slots:
        # A fork freezes unfilled expert slots. Do so before advertising
        # readiness even when no second consumer will attach.
        first.speak(warmup, discard, max_frames=1)


def _pool_retry(plan, number, pressure, profile, attempts):
    if pressure is None:
        # Pre-diagnostic runtimes only report the failed budget check. Step
        # down two 67.5 MiB slots, or just one when the bank is small.
        free = required = None
        cap = plan.estimated_mib - (128 if plan.slots > 2 else 1)
        detail = ""
    else:
        free, required, cap = pressure.free_mib, pressure.required_mib, pressure.retry_mib
        detail = f", {free} MiB free, {required} MiB required including reserve"
    if (attempts >= 2 or not 0 < cap < plan.estimated_mib or not plan.slots
            or (profile is not None and plan.slots == 1)):
        raise Error(f"insufficient CUDA budget for another session "
                    f"(lane {number}/{plan.sessions} after calibration{detail}, {attempts} retries). "
                    "Free GPU memory or reduce sessions or positions.")
    return PoolRetry(number, plan.vram_mib, plan.slots, plan.estimated_mib, free, required, cap)


def _cuda_lanes(host, positions, sessions, vram_mib, compact_tower, warmup, expert_profile, elastic=False, policy=None):
    retries = []
    loaded_policy = policy or 0
    while True:
        # All unpublished lanes must close before the next calibration.
        with ExitStack() as stack:
            first = stack.enter_context(host.fork())
            flags = 16384 if elastic else loaded_policy
            plan = first.cuda(positions=positions, sessions=sessions, vram_mib=vram_mib,
                              compact_tower=compact_tower, **({"feedback": flags} if flags else {}))
            # Resolve the profile before the first speak allocates weights and
            # captures graphs. Replanning must never warm the model twice.
            tuning = policy is None and hasattr(first._lib, "fd3_cuda_tune")
            if tuning:
                from ._autotune import startup, configure, activate, DEFAULT
                config, mode = startup(first, elastic)
                if not elastic and expert_profile is None and mode != loaded_policy:
                    if loaded_policy:
                        policy = loaded_policy = 0
                    else:
                        loaded_policy = mode
                    continue
            _warm_cuda(first, plan, warmup, expert_profile)
            lanes = [first]
            for number in range(2, sessions + 1):
                peer, pressure = first._fork_pool()
                if peer is None:
                    retry = _pool_retry(plan, number, pressure, expert_profile, len(retries))
                    retries.append(retry)
                    vram_mib = retry.retry_mib
                    break
                lanes.append(stack.enter_context(peer))
            else:
                if retries:
                    placement = replace(plan, fallbacks=tuple(retries))
                    for lane in lanes:
                        lane.placement = placement
                if tuning:
                    if loaded_policy == 1024 and hasattr(first, "_gpu_cap"):
                        for lane in lanes:
                            configure(lane, config, 7+first._gpu_cap)
                    if config != DEFAULT:
                        for lane in lanes:
                            activate(lane, config)
                stack.pop_all()
                return lanes


@contextmanager
def cuda_pool(model, *, positions, sessions=1, vram_mib=0, compact_tower=False,
              max_queue=0, library=None, preload=False, cache_mib=512, idle_s=None,
              warmup="Can we take a short break?", expert_profile=None, burst_after_ms=0, elastic=False, _policy=None):
    """A resident model by default. idle_s=0 releases lanes after the last borrower.
    elastic=True opts a single desktop session into idle resize() support on
    compatible runtimes. Strict budgets can leave no room for extra sessions.

    If the live CUDA budget shrinks before a sibling can fork, the pool can
    replan twice with fewer expert slots. placement.vram_mib reports the
    effective cap, requested_vram_mib the original limit (0 means auto), and
    fallbacks the rejected attempts. Session count and precision stay fixed.
    """
    _int("max_queue", max_queue)
    _burst_threshold(burst_after_ms, sessions)
    if idle_s is not None and (type(idle_s) not in (int, float) or not 0 <= idle_s <= 86400):
        raise ValueError("Expected an idle delay between 0 and 86400 seconds")
    if expert_profile is not None:
        expert_profile = tuple(expert_profile)
    with Session(model, library=library, preload=preload) as host:
        if hasattr(host._lib, "fd3_prefix_cache_reset") or cache_mib != 512:
            host.reset_cache(cache_mib)

        elastic = elastic and sessions == 1 and hasattr(host._lib, "fd3_sibling_mib")

        def create():
            return _cuda_lanes(host, positions, sessions, vram_mib, compact_tower, warmup, expert_profile, elastic, _policy)

        pool = Pool(create(), max_queue, burst_after_ms=burst_after_ms)
        try:
            pool._manage(host, create, idle_s, elastic)
            yield pool
        finally:
            pool.close()


@contextmanager
def cpu_pool(model, *, positions, sessions=1, max_queue=0, library=None, preload=False):
    """Reference CPU execution, with shared weights and per-request voice bindings."""
    _int("positions", positions, 1, 12288)
    _int("sessions", sessions, 1, 64)
    _int("max_queue", max_queue)
    with ExitStack() as stack:
        first = stack.enter_context(Session(model, library=library, preload=preload))
        first.placement = Placement(positions, sessions, 0, False, 0, 0, 0, 0, "cpu",
                                    expert_format=first.expert_format)
        lanes = [first] + [stack.enter_context(first.fork()) for _ in range(sessions-1)]
        pool = Pool(lanes, max_queue)
        stack.pop_all()
        try:
            yield pool
        finally:
            pool.close()
