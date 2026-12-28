"""Bounded pull adapter. Leaving the context cancels a pending native call."""

from contextlib import contextmanager
from queue import Full, Queue
from threading import Event, Thread


class _Packets:
    def __init__(self):
        self.stop = Event()
        self.queue = Queue(maxsize=2)
        self.finish = None
        self.error = None

    def send(self, packet):
        while not self.stop.is_set():
            try:
                self.queue.put(packet, timeout=0.05)
                return True
            except Full:
                pass
        return False

    def __iter__(self):
        while not self.stop.is_set():
            item = self.queue.get()
            if item is None:
                self.stop.set()
                if self.error is not None:
                    raise self.error
                return
            yield item


@contextmanager
def stream(session, text, settings):
    packets = _Packets()

    def generate():
        try:
            packets.finish = session.speak(text, packets.send, **settings)
        except BaseException as exc:
            packets.error = exc
        finally:
            packets.send(None)

    worker = Thread(target=generate, name="fd3-stream")
    worker.start()
    try:
        yield packets
    finally:
        packets.stop.set()
        worker.join()
