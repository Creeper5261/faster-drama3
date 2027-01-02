"""Opt-in benchmark of src/main.cpp's single fd3_speak call on a borrowed lane.

Use a resident one-session pool for both arms. This shares its CUDA plan,
encoded recordings and native prefix cache. It excludes executable startup,
WAV I/O and the server's segmentation, retries and transport conversion.
"""

from faster_drama3._audio import available_frames
from faster_drama3._protocol import MODEL, speech
from faster_drama3.session import _options


def run_cli(pool, body, tick, **protocol):
    """Return Finish and synchronously deliver mono 44100 Hz s16le chunks.

    Optional tick.native_start() marks the Session.speak boundary after queue
    wait, reference preparation and prompt sizing. This includes ctypes setup
    and callback overhead. Returning False from tick cancels generation.
    """
    if pool.capacity != 1:
        raise ValueError("CLI comparison requires a single shared session")
    request = {"model": MODEL, "voice": "default", **body}
    if request.get("references") == []:
        del request["references"]
    extra = {k: request.pop(k) for k in ("sampling", "epsilon") if k in request}
    req = speech(request, **protocol)
    settings = req.settings
    settings.update(extra)
    voice = settings.pop("voice", "default")
    references = settings.pop("references", ())

    with pool.reserve(wait_s=req.wait_s) as lane:
        pool._voices.condition(lane, voice, references, None)
        spare = available_frames(lane, req.text)
        if spare < 1 or settings.get("max_frames", 1) > spare:
            raise ValueError(f"Prompt leaves {spare} frames in the shared context")
        # Unlike CLI --auto, a resident lane cannot grow to fit the default.
        if "max_frames" not in settings:
            settings["max_frames"] = min(spare, _options(lane._lib).max_frames)
        start = getattr(tick, "native_start", None)
        if start is not None:
            start()
        return lane.speak(req.text, tick, **settings)
