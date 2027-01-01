"""Parse local and OpenAI-style speech requests without touching the model."""

import base64
import binascii
from dataclasses import dataclass
import json

from . import SAMPLE_RATE
from .session import _int
from .voices import voice_id


MODEL = "drama-3"
MAX_BODY = 32 * 1024 * 1024
_LEGACY = {"input", "seed", "max_frames", "wait_ms"}
_EXTENSIONS = {"seed", "temperature", "top_p", "top_k", "max_frames", "sample_rate",
               "wait_ms", "timeout_ms", "references"}
_FIELDS = {"input", "model", "voice", "response_format", "stream_format", "speed"} | _EXTENSIONS


class Problem(Exception):
    def __init__(self, message, param=None, *, status=400, code="invalid_request"):
        super().__init__(message)
        self.param = param
        self.status = status
        self.code = code


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Problem("Duplicate JSON keys")
    return obj


def parse_json(data):
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise Problem("Expected valid UTF-8 JSON") from exc
    if not isinstance(obj, dict):
        raise Problem("Expected a JSON object")
    return obj


def _text(value, name):
    if (not isinstance(value, str) or not value.strip() or "\0" in value
            or len(value) > 32768):
        raise Problem(f"Expected nonempty {name} without NUL (max 32768 bytes)", name)
    try:
        if len(value.encode("utf-8")) > 32768:
            raise Problem(f"{name} exceeds 32768 bytes", name)
    except UnicodeError as exc:
        raise Problem(f"Invalid UTF-8 in {name}", name) from exc
    return value


def _integer(name, value, low, high):
    try:
        return _int(name, value, low, high)
    except ValueError as exc:
        raise Problem(str(exc), name) from exc


def voice_name(value):
    try:
        return voice_id(value)
    except ValueError as exc:
        raise Problem("Invalid voice ID", "voice") from exc


def _recording(item, decode=None):
    if not isinstance(item, dict) or set(item) != {"transcript", "audio"}:
        raise Problem("Expected audio and transcript", "references")
    transcript = _text(item["transcript"], "transcript")
    return (decode or decode_wav)(item["audio"]), transcript


def decode_wav(audio):
    if not isinstance(audio, str) or not audio:
        raise Problem("Expected base64 WAV", "audio")
    try:
        wav = base64.b64decode(audio, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise Problem("Invalid base64 WAV", "audio") from exc
    if len(wav) > 16 * 1024 * 1024:
        raise Problem("WAV exceeds 16 MiB", "audio", status=413)
    return wav


def registration(body):
    if set(body) - {"audio", "transcript", "wait_ms", "timeout_ms"}:
        raise Problem("Unexpected voice registration field")
    return _recording({k: body.get(k) for k in ("audio", "transcript")})


def deadlines(body, default_wait_ms=0):
    wait = _integer("wait_ms", body.get("wait_ms", default_wait_ms), 0, 60000)
    total = _integer("timeout_ms", body.get("timeout_ms", 120000), 1, 3600000)
    return wait / 1000, total / 1000


@dataclass(frozen=True)
class Speech:
    text: str
    legacy: bool
    fmt: str
    rate: int
    wait_s: float
    timeout_s: float
    settings: dict


def legacy_speech(body):
    return "input" in body and body.keys() <= _LEGACY


def speech(body, *, default_wait_ms=0, decode=decode_wav):
    legacy = legacy_speech(body)
    if "params" in body:
        # ComfyUI-TTS-Webui always sends params, including an empty object.
        body = body.copy()
        extra = body.pop("params")
        if (not isinstance(extra, dict) or extra.keys() - _EXTENSIONS
                or extra.keys() & body.keys()):
            raise Problem("Expected non-conflicting speech extensions", "params")
        body.update(extra)
    if body.keys() - _FIELDS:
        raise Problem("Unexpected speech field")
    text = _text(body.get("input"), "input")
    wait, total = deadlines(body, 0 if legacy else default_wait_ms)
    settings = {"seed": _integer("seed", body.get("seed", 17), 0, 2**32 - 1)}
    if "max_frames" in body:
        settings["max_frames"] = _integer("max_frames", body["max_frames"], 1, 4096)
    if legacy:
        # Legacy callers can bound queueing, but have no total timeout knob.
        # Keep transport deadlines without truncating a long, healthy stream.
        return Speech(text, True, "pcm", SAMPLE_RATE, wait, float("inf"), settings)

    if body.get("model") not in (MODEL, "faster-drama3", "tts-1"):
        raise Problem(f"Expected model '{MODEL}'", "model", code="invalid_model")
    voice = body.get("voice")
    if isinstance(voice, dict) and voice.keys() == {"id"}:
        voice = voice["id"]
    if voice != "default":
        settings["voice"] = voice_name(voice)
    if "references" in body:
        refs = body["references"]
        if voice != "default" or not isinstance(refs, list) or not 1 <= len(refs) <= 16:
            raise Problem("Expected 1 to 16 references with voice 'default'", "references")
        settings["references"] = tuple(voice_name(r) if isinstance(r, str) else _recording(r, decode)
                                       for r in refs)

    fmt = body.get("response_format", "mp3")
    if fmt not in ("mp3", "wav", "pcm"):
        raise Problem("Expected mp3, wav or pcm", "response_format")
    if body.get("stream_format", "audio") != "audio":
        raise Problem("Only audio streams are supported", "stream_format")
    rate = body.get("sample_rate", 24000 if fmt == "pcm" else SAMPLE_RATE)
    if type(rate) is not int or rate not in (24000, SAMPLE_RATE):
        raise Problem("Expected 24000 or 44100 Hz", "sample_rate")
    speed = body.get("speed", 1)
    if type(speed) not in (int, float) or speed != 1:
        raise Problem("Only speed=1 is supported", "speed", code="unsupported_speed")
    settings.update(sampling_settings(body))
    return Speech(text, False, fmt, rate, wait, total, settings)


def sampling_settings(body):
    settings = {}
    if "top_k" in body:
        settings["top_k"] = _integer("top_k", body["top_k"], 1, 4096)
    if "temperature" in body:
        value = body["temperature"]
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise Problem("Expected temperature in [0, 2]", "temperature")
        settings["temperature"] = value
    if "top_p" in body:
        value = body["top_p"]
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise Problem("Expected top_p in (0, 1]", "top_p")
        settings["top_p"] = value
    return settings
