"""Run with an isolated interpreter in an otherwise empty installation."""
import ctypes as c
import json
from pathlib import Path
import platform
import subprocess
import sys

from faster_drama3 import Error, Session, _bundle, _native
from faster_drama3.server import _parser


if not __debug__ or sys.platform != "darwin" or platform.machine() != "arm64":
    raise RuntimeError("Run on native Apple Silicon with assertions enabled")
assert sys.prefix != sys.base_prefix and _bundle.BIN.is_relative_to(Path(sys.prefix))
assert _parser().parse_args(["-m", "test"]).device == "cpu"
doctor = json.loads(subprocess.check_output(["fd3", "doctor", "--json"]))
print(doctor)
assert doctor["ok"] and doctor["abi"] == 1
for tool in ("fd3-convert", "fd3-inspect", "faster-drama3"):
    binary = _bundle.BIN / tool
    assert binary == Path(doctor[tool]).resolve()
    subprocess.run([binary, "--help"], check=True)
subprocess.run(["fd3-server", "--help"], check=True)
api = _native.load()
assert api.fd3_version() == 1

# Successful startup alone might silently use another copy of a dylib.
dyld = c.CDLL(None)
dyld._dyld_image_count.restype = c.c_uint32
dyld._dyld_get_image_name.argtypes = [c.c_uint32]
dyld._dyld_get_image_name.restype = c.c_char_p
images = {Path(dyld._dyld_get_image_name(i).decode()).resolve()
          for i in range(dyld._dyld_image_count())}
for name in ("libfd3_api.dylib", "libomp.dylib"):
    matches = {p for p in images if p.name == name}
    print("loaded", matches)
    assert matches == {_bundle.BIN / name}

# Exercise the model loader through all three paths. This is not a synthesis test.
bad = Path("invalid model.gguf")
bad.write_bytes(b"GGUF" + bytes(60))
try:
    Session(bad)
except Error as e:
    assert "GGUF v3" in str(e), str(e)
else:
    raise AssertionError("SDK accepted an invalid GGUF")
for command in ([doctor["fd3-inspect"], bad],
                ["fd3", "generate", "-m", bad, "-t", "Test", "--temperature", "0.7", "-o", "out.wav"]):
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode > 0 and "GGUF v3" in result.stderr, result
assert not Path("out.wav").exists()
print("Installed wheel passed native launch, linkage, ABI and invalid model checks")
