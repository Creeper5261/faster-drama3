"""Check the first full-bank handoff with a Q4_K GGUF and FD3_BATCH_BENCH=ON."""
import argparse
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from faster_drama3 import Session


def render(model, text, path):
    chunks = []
    end = model.speak(text, chunks.append, seed=17, temperature=.7, top_p=.7,
                      top_k=30, max_frames=360, trace_path=path)
    trace = path.read_text(encoding="utf-8")
    frames = [row.split()[2:12] for row in trace.splitlines() if row.startswith("frame ")]
    assert end.name == "EOS" and len(frames) > 90, "use a longer prompt ending before 360 frames"
    assert all(len(frame) == 10 for frame in frames)
    assert len(frames) * 4096 == sum(map(len, chunks))
    assert "expert_hot frozen=1 uploaded=40 " in trace
    calls = re.findall(r"^expert layer=\d+ calls=(\d+) ", trace, re.MULTILINE)
    assert len(calls) == 40 and len(set(calls)) == 1, calls
    pcm = hashlib.sha256(b"".join(chunks)).hexdigest()
    print(len(frames), "frames,", calls[0], "host steps, PCM", pcm)
    return int(calls[0]), (frames, list(map(len, chunks)), pcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--text", default="The train leaves in twenty minutes. "
                        "Could you check which platform we need before we go?")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, Session(args.model) as model:
        plan = model.cuda(positions=512, vram_mib=22528, compact_tower=True)
        if plan.slots != 256:
            raise RuntimeError("requires all 256 experts per layer on the GPU")
        cold, first = render(model, args.text, Path(tmp) / "first.trace")
        hot, repeat = render(model, args.text, Path(tmp) / "repeat.trace")
        assert first == repeat, "first and warm requests disagree"
        # Upload layer zero on step 32 and layer 39 on step 71.
        assert cold == hot == 32 + 39, "expected a resident graph after the last upload"


if __name__ == "__main__":
    main()
