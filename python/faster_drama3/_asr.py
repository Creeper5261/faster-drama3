"""Optional local transcription for the preview. The speech API always takes a transcript."""

import io
from pathlib import Path

from . import models

_CARD = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
_REV = "2365baeacb507f821a0c8120fcee3d484dba7a07"
_FILES = (
    models._Artifact("SenseVoiceSmall", _REV, "tokens.txt", 315894,
                     "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc", {}, _CARD),
    models._Artifact("SenseVoiceSmall", _REV, "model.int8.onnx", 239233841,
                     "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51", {}, _CARD),
)


def _weights(directory):
    root = (Path(directory).expanduser() if directory else
            models._registry().parent / "models" / "SenseVoiceSmall" / _REV)
    for artifact in _FILES:
        path = root / artifact.file
        if not directory:
            models._fetch(path, artifact)
        elif not artifact.matches(path):
            raise ValueError(f"Missing or different {artifact.file}. Use the INT8 files from {_CARD}")
    return root


class Transcriber:
    """Called under the server's ASR lock. Startup only stores a model location."""

    def __init__(self, directory):
        self.directory = directory
        self.recognizer = None

    def __call__(self, wav):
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
        # Silence sometimes decodes as a word. A constant signal contains no speech.
        if samples.min() == samples.max():
            return ""
        if self.recognizer is None:
            import sherpa_onnx
            try:
                root = _weights(self.directory)
                self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(root / "model.int8.onnx"), tokens=str(root / "tokens.txt"),
                    provider="cpu", num_threads=2, use_itn=True,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError("Could not load SenseVoiceSmall") from exc
        stream = self.recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        self.recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        return text if any(char.isalnum() for char in text) else ""
