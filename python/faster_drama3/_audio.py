"""Per-utterance transport conversion. Only PCM is sent during inference."""

import io
import wave

from . import SAMPLE_RATE


class CodecUnavailable(RuntimeError):
    """The optional server audio dependencies are missing or incomplete."""


def _resampler(rate):
    import numpy as np
    import soxr

    # One filter history per request. Avoid int16 dithering between identical runs.
    stream = soxr.ResampleStream(SAMPLE_RATE, rate, 1, dtype="float32")

    def convert(data, last=False):
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
        result = stream.resample_chunk(samples, last=last)
        return np.rint(result).clip(-32768, 32767).astype("<i2").tobytes()

    return convert


def _wav(data, rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(data)
    return buffer.getvalue()


def _mp3(data, rate):
    import soundfile as sf

    buffer = io.BytesIO()
    with sf.SoundFile(buffer, "w", samplerate=rate, channels=1, format="MP3",
                      subtype="MPEG_LAYER_III") as file:
        file.buffer_write(data, dtype="int16")
    return buffer.getvalue()


class Audio:
    """Stream raw samples or collect them for a seekable, length-correct file."""

    def __init__(self, fmt, rate, send):
        self.rate = rate
        self.received = False
        self.encode = {"pcm": None, "wav": _wav, "mp3": _mp3}[fmt]
        self.buffer = bytearray()
        self.emit = self.buffer.extend if self.encode else send
        # Fail before acquiring a lane if this installation cannot encode the reply.
        try:
            self.convert = _resampler(rate) if rate != SAMPLE_RATE else None
            if fmt == "mp3":
                import soundfile as sf
                if not sf.check_format("MP3", "MPEG_LAYER_III"):
                    raise CodecUnavailable("libsndfile lacks MP3 support")
        except (ImportError, OSError) as exc:
            raise CodecUnavailable("Install faster-drama3[server] for MP3 or 24 kHz") from exc

    def write(self, data):
        if not data:
            return
        self.received = True
        packet = self.convert(data) if self.convert else data
        if packet:
            self.emit(packet)

    def finish(self):
        if self.convert:
            tail = self.convert(b"", last=True)
            if tail:
                self.emit(tail)
        if self.encode:
            return self.encode(self.buffer, self.rate)
