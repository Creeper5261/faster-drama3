"""Build or verify an optional expert-major sidecar for a Drama-3 GGUF.

Use a new directory for each build. Only a published manifest.json commits a
pack. The source GGUF stays read-only. No quantization or padding is applied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

LAYERS = 40
EXPERTS = 256
PROJECTION_BYTES = 589824
ORDER = ("gate", "up", "down")
TENSOR = re.compile(
    r"model_weights/model\.language_model\.layers\.(\d+)\.mlp\.experts\."
    r"(gate|up|down)_proj\.weight type=12 offset=(\d+) 256 (\d+ \d+)"
)


def layout(lines, model_bytes):
    """Parse absolute Q4_K tensor offsets from the native GGUF loader."""
    table = {}
    for line in lines:
        match = TENSOR.fullmatch(line)
        if not match:
            continue
        index, name, position, shape = match.groups()
        key = int(index), name
        offset = int(position)
        expected = "2048 512" if name == "down" else "512 2048"
        if key in table or key[0] >= LAYERS or shape != expected or offset % 32:
            raise ValueError(f"invalid expert tensor {key}")
        table[key] = offset
    if len(table) != LAYERS * len(ORDER):
        raise ValueError("expected 40 complete layers of 256 Q4_K experts")
    end = 0
    for start in sorted(table.values()):
        if start < end or start + PROJECTION_BYTES * EXPERTS > model_bytes:
            raise ValueError("overlapping or truncated expert tensor")
        end = start + PROJECTION_BYTES * EXPERTS
    return [[table[i, name] for name in ORDER] for i in range(LAYERS)]


def transpose(source, target, offsets, verify):
    """Gather eight experts per plane at a time, in native gate/up/down order."""
    digest = hashlib.sha256()
    size = PROJECTION_BYTES
    for first in range(0, EXPERTS, 8):
        count = min(8, EXPERTS - first)
        planes = []
        for offset in offsets:
            source.seek(offset + first * size)
            block = source.read(count * size)
            if len(block) != count * size:
                raise ValueError("short read from source expert tensor")
            planes.append(memoryview(block))
        for i in range(count):
            for plane in planes:
                part = plane[i * size:(i + 1) * size]
                if verify:
                    if target.read(size) != part:
                        raise ValueError(f"expert {first + i} differs from GGUF")
                elif target.write(part) != size:
                    raise OSError("short write to expert pack")
                digest.update(part)
    if verify and target.read(1):
        raise ValueError("trailing data in expert pack")
    return digest.hexdigest()


def uncompress_new_file(stream):
    # A compressed NTFS parent propagates compression to new files. Change
    # only this empty file so that Windows can use unbuffered reads later.
    if os.name != "nt" or not Path(stream.name).stat().st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED:
        return
    import ctypes as c
    import msvcrt

    device_io = c.WinDLL("kernel32", use_last_error=True).DeviceIoControl
    handle = c.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
    mode, returned = c.c_ushort(0), c.c_uint32()
    if not device_io(handle, 0x9C040, c.byref(mode), c.sizeof(mode), None, 0, c.byref(returned), None):
        raise c.WinError(c.get_last_error())


def digest_file(source):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(8 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def identity(model):
    info = model.stat()
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def pack(model, directory, inspect, layers=None, verify=False):
    manifest = directory / "manifest.json"
    if verify:
        saved = json.loads(manifest.read_bytes())
        if layers is None:
            layers = [row["layer"] for row in saved["layers"]]
    elif os.path.lexists(directory):
        raise FileExistsError("use a new output directory")
    if layers is None:
        layers = list(range(LAYERS))
    if (not layers or any(type(i) is not int or not 0 <= i < LAYERS for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("expected distinct layer indices from 0 to 39")

    before = identity(model)
    result = subprocess.run([inspect, model], stdout=subprocess.PIPE, check=True)
    offsets = layout(result.stdout.decode("utf-8").splitlines(), before[-1])
    if verify:
        files = {p.name for p in directory.glob("layer-*.bin")}
        if files != {f"layer-{i:02}.bin" for i in layers}:
            raise ValueError("missing or unexpected layer in expert pack")
        staging = directory
    else:
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    with model.open("rb") as source:
        meta = dict(version=1, model_sha256=digest_file(source), model_bytes=before[-1],
                    experts=EXPERTS, projection_bytes=PROJECTION_BYTES, order=list(ORDER), layers=[])
        if verify and saved["model_sha256"] != meta["model_sha256"]:
            raise ValueError("source model does not match manifest")
        for layer in sorted(layers):
            path = staging / f"layer-{layer:02}.bin"
            with path.open("rb" if verify else "xb+") as target:
                if not verify:
                    uncompress_new_file(target)
                digest = transpose(source, target, offsets[layer], verify)
                if not verify:
                    target.flush()
                    os.fsync(target.fileno())
            meta["layers"].append(dict(layer=layer, offsets=offsets[layer], sha256=digest))
    if identity(model) != before:
        raise ValueError("model changed during packing or verification")
    if verify:
        if saved != meta:
            raise ValueError("expert metadata or digest mismatch")
    else:
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        if os.path.lexists(directory):
            raise FileExistsError("output directory appeared during packing")
        staging.rename(directory)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inspect", default="fd3-inspect", help="native fd3-inspect executable")
    parser.add_argument("--layers", nargs="+", type=int, help="layer indices (default: all packed layers)")
    parser.add_argument("--verify", action="store_true", help="check the entire pack against the model")
    args = parser.parse_args()
    try:
        report = pack(args.model, args.directory, args.inspect, args.layers, args.verify)
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))
