"""Complete takes for file output and per-utterance transport conversion."""

import io
import re
import wave
from time import monotonic

from . import Error, Finish, SAMPLE_RATE


_MAX_FRAMES = 4096
_FRAME_SAMPLES = 2048
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|[a-z]\.[a-z])\.\s+", re.I)
_CLOSERS = r"""[”’」』）)]*["']?\s*"""
_SENTENCE = r"""(?:[。！？!?…]|(?<!\.)\.+(?=[\s"'”’]))[。！？!?.…]*""" + _CLOSERS + r"|\n+"
_CLAUSE = r"""(?:[，；、：]|[,;:](?=[\s"'”’]))""" + _CLOSERS
_SPEAKER = re.compile(r"<\|speaker:(?:[0-9]|1[0-5])\|>\s*")
# Keep a cue with its next word, even across whitespace, quotes and ellipses.
_CUE = r"\[[^\[\]]*\][^\w<\[]*"
_DIRECTION = re.compile(_CUE + r"|<([a-zA-Z][\w-]*)>(.*?)</\1>", re.S)


class CodecUnavailable(RuntimeError):
    """The optional server audio dependencies are missing or incomplete."""


class SilentStart(RuntimeError):
    """A short preview started with sustained decoder noise only."""


class EmptyAudio(RuntimeError):
    """The decoder finished a piece without emitting any samples."""


def reference_samples(wav):
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise ValueError("Expected WAV")
    import numpy as np
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(wav)) as audio:
            rate = audio.samplerate
            if (not 8000 <= rate <= 192000 or not 1 <= audio.channels <= 8
                    or not 0 < audio.frames <= 30 * rate
                    or audio.subtype not in {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT"}):
                raise ValueError("Unsupported reference WAV")
            samples = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    except sf.SoundFileError as exc:
        raise ValueError("Invalid WAV") from exc
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Invalid samples")
    return samples, rate


def reference_frames(seconds, positions, count):
    """Keep room for transcript, instructions and output across a reference set."""
    if (type(seconds) not in (float, int) or not 1 <= seconds <= 8.9
            or type(count) is not int or not 1 <= count <= 16):
        raise ValueError("Invalid reference bounds")
    frames = min(192, int(seconds * SAMPLE_RATE / _FRAME_SAMPLES), positions // (2 * count))
    if not frames:
        raise ValueError("Insufficient context for references")
    return frames


def clip_reference(wav, frames):
    """Keep short files byte-identical. A cut needs a new transcript."""
    # Imports are validated on save. Avoid decoding short PCM on a cache miss.
    try:
        with wave.open(io.BytesIO(wav)) as source:
            if source.getnframes() * SAMPLE_RATE <= frames * _FRAME_SAMPLES * source.getframerate():
                return wav
    except (wave.Error, EOFError):
        pass  # Float WAV and other formats handled by libsndfile below.
    import numpy as np

    samples, rate = reference_samples(wav)
    limit = frames * _FRAME_SAMPLES * rate // SAMPLE_RATE
    if len(samples) <= limit:
        return wav
    end, best = limit, float("inf")
    for i in range(limit, limit * 3 // 4, -max(1, rate // 100)):
        window = samples[max(0, i - 3 * rate // 100):i]
        energy = float(np.mean(window * window))
        if energy < best:
            end, best = i, energy
        if energy < 0.003 / 1323:
            break
    pcm = np.clip(samples[:end] * 32768, -32768, 32767).astype("<i2")
    return _wav(pcm.tobytes(), rate)


def available_frames(lane, text, context=None):
    try:
        used = lane.prompt_rows(text)
        if context is not None:
            context(lane.placement.positions, used)
        return min(_MAX_FRAMES, lane.placement.positions - used)
    except Error as exc:
        # The native tokenizer reports its own capacity limit before returning a count.
        if str(exc) == "prompt exceeds 8192 rows":
            return 0
        raise ValueError("Invalid prompt") from exc


def _mask_direction(match):
    if "<|speaker:" in match[0]:
        return match[0]  # A turn change inside a protected span cannot be split safely.
    # Preserve offsets and move a sentence boundary just outside its closing tag.
    width = len(match[0])
    if not match[1] or not re.search(r"\w", re.sub(_CUE, "", match[2])):
        return "~" * width
    if match[2].rstrip().endswith(("。", "！", "？", "…", ".", "!", "?")):
        return "_" * (width - 1) + "。"
    return "_" * width


def _split(text, target):
    text = text.strip()
    visible = _DIRECTION.sub(_mask_direction, text)
    # Split turns first. A further split inside a turn repeats its speaker.
    if "<" in _SPEAKER.sub("", visible) or "[" in visible:
        return []
    cuts = [m.start() for m in _SPEAKER.finditer(visible) if m.start()]
    if cuts:
        turns = list(zip([0, *cuts], [*cuts, len(text)]))
        if any(not re.search(r"\w", _SPEAKER.sub("", visible[a:b])) for a, b in turns):
            return []  # Never use a standalone cue as the voice reference.
        return [text[a:b].strip() for a, b in turns]
    if "[audio tokens:" in text:
        return []  # The duration hint belongs to this entire turn.
    tag = _SPEAKER.match(visible)
    start = tag.end() if tag else 0
    parts = _split_body(text[start:], visible[start:], target)
    return [text[:start] + part for part in parts]


def _split_body(text, visible, target):
    first = re.search(r"\w", visible)
    if not first:
        return []
    protected = {m.end() for m in _ABBREVIATION.finditer(visible)}
    # Keep closing quotes with the preceding sentence. Pack short turns together.
    for boundary in (_SENTENCE, _CLAUSE):
        start, parts = 0, []
        for match in re.finditer(boundary + r"|\Z", visible):
            if match.end() <= first.start() or match.end() in protected:
                continue
            part = text[start:match.end()]
            # Keep a directed sentence separate so its delivery doesn't spill over.
            if parts and (not re.search(r"\w", visible[start:match.end()])
                          or ("<" not in part and "<" not in parts[-1] and len((parts[-1] + part).encode()) <= target)):
                parts[-1] += part
            else:
                parts.append(part)
            start = match.end()
        if len(parts) > 1:
            return [s.strip() for s in parts]
    last = re.search(r"\w\W*$", visible)
    gaps = [m for m in re.finditer(r"\s+", visible)
            if first.start() < m.start() and m.end() <= last.start() and m.end() not in protected]
    if not gaps:
        # Unpunctuated Chinese has no spaces. Keep numbers and Latin words intact.
        gaps = list(re.finditer(r"(?<=[\u3400-\u9fff])(?=[\u3400-\u9fff])", visible))
    if not gaps:
        return []
    mid = gaps[len(gaps) // 2]
    return [text[:mid.start()], text[mid.end():]]


def render_file(lane, text, sink, settings, *, use_first, cancelled, context=None, progressive=False, guard=False):
    """Buffer files atomically. Stream the first segment and retry unpublished continuations."""
    published = 0
    capture = False
    playback_start = None
    # Per-request pace, in native frames per UTF-8 byte. Start with the
    # existing 15 bytes/s estimate, then learn from completed speech.
    default_pace = SAMPLE_RATE / (15 * _FRAME_SAMPLES)
    pace = default_pace
    spoken_bytes = 0
    buffering = False
    pcm = bytearray()
    pending = [text]
    wasted = 0
    positions = lane.placement.positions
    chunk = positions // 3

    # Only gate near-zero PCM before the first audible packet of a short
    # preview. Preserve intentional pauses, long narration and raw API output.
    checking = guard and len(text) <= 32 and not re.search(r'pause|停顿|沉默|静默|等待|无声|silence|…|\.\.\.', text, re.I)
    prefix = bytearray()
    silent_limit = 32 * _FRAME_SAMPLES * 2

    def collect(data):
        nonlocal published, playback_start, buffering, checking
        if cancelled and cancelled():
            return False
        if checking:
            # Reject isolated noise spikes. A clearly audible sample exits
            # immediately, otherwise check each frame against -66 dBFS RMS.
            samples = memoryview(data).cast("h")
            if not any(abs(x) > 128 for x in samples) and not any(
                    sum(x*x for x in frame) > len(frame)*16**2
                    for frame in (samples[i:i+_FRAME_SAMPLES]
                                  for i in range(0, len(samples), _FRAME_SAMPLES))):
                prefix.extend(data)
                return len(prefix) < silent_limit
            checking = False
            if prefix:
                data = bytes(prefix) + data
                prefix.clear()
        if not progressive:
            pcm.extend(data)
            return
        if buffering:
            # Only hold a tentative continuation while there is audio ahead.
            # Release it before playback catches up, including on slower GPUs.
            ahead = published / (2 * SAMPLE_RATE) - (monotonic() - playback_start)
            if ahead > 0.5:
                pcm.extend(data)
                return
            buffering = False
            data = bytes(pcm) + data
            pcm.clear()
        if capture:
            pcm.extend(data)
        if playback_start is None:
            playback_start = monotonic()
        if sink(data) is False:
            return False
        published += len(data)

    while pending:
        part = pending.pop()
        start = published if progressive else len(pcm)
        remaining = _MAX_FRAMES - start // (_FRAME_SAMPLES * 2)
        if remaining <= 0:
            return Finish.LIMIT
        frames = min(remaining, available_frames(lane, part, context if not start else None))
        # Aim for a short voice reference, but let an indivisible word finish.
        first = use_first and not start
        estimate = min(frames, chunk) if first and pending else frames
        # Estimate ~15 UTF-8 bytes/s for plain speech. Actual pace varies, so
        # keep the native frame limit and retry only the piece that hits it.
        size = len(_SPEAKER.sub("", part).encode())
        target = min((size + 1) // 2, chunk)
        if cancelled and cancelled():
            return Finish.CANCELLED
        if size * pace > estimate:
            parts = _split(part, target)
            if parts:
                pending.extend(reversed(parts))
                continue
        if frames < 1:
            return Finish.LIMIT
        # Even a short line can be delivered slowly. Leave room after the reference.
        if first and pending and frames > positions // 2 and _split(part, target):
            frames = positions // 2
        anchor = getattr(lane, "_speak_as_reference", None) if first and pending else None
        buffering = progressive and start > 0
        capture = first and bool(pending) and not anchor
        finish = (anchor or lane.speak)(part, collect, max_frames=frames, **settings)
        if checking and prefix and (len(prefix) >= silent_limit or finish == Finish.EOS):
            if not (cancelled and cancelled()):
                raise SilentStart()
        if finish == Finish.CANCELLED or (cancelled and cancelled()):
            return Finish.CANCELLED
        if finish == Finish.LIMIT:
            # A listener may already have heard this segment. Do not splice a
            # replay onto it. The checked transport rejects the partial take.
            if published > start:
                return Finish.LIMIT
            prefix.clear()
            wasted += frames
            if progressive:
                pcm.clear()
            else:
                del pcm[start:]
            # Stop retrying once we have discarded a full file's worth of frames.
            parts = _split(part, target) if wasted <= _MAX_FRAMES else []
            if not parts:
                return Finish.LIMIT
            pending.extend(reversed(parts))
            continue
        if buffering and pcm:
            if sink(bytes(pcm)) is False:
                return Finish.CANCELLED
            published += len(pcm)
            pcm.clear()
        emitted = (published if progressive else len(pcm)) - start
        if not emitted:
            raise EmptyAudio("No audio produced for a sentence")
        if pending and size:
            spoken_bytes += size
            pace = max(default_pace, (start + emitted) / (2 * _FRAME_SAMPLES * spoken_bytes))
        if capture:  # Older runtimes only return PCM.
            lane.set_references([(part, lane.encode_wav_bytes(_wav(pcm, SAMPLE_RATE)))])
            if progressive:
                pcm.clear()
    if not progressive and sink(bytes(pcm)) is False:
        return Finish.CANCELLED
    return Finish.EOS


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
