# Apple Silicon CPU preview

The [Native CPU workflow](../.github/workflows/native.yml) builds a candidate wheel for
Apple Silicon and macOS 15 or later. Use a native arm64 Python 3.10 or newer. This is a
CPU build with OpenMP and NEON. Metal and CUDA acceleration are unavailable.

## Try a candidate

Download the `macos-arm64-wheel` artifact from a successful run and extract the ZIP.
In the directory containing the wheel, use a fresh environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index ./faster_drama3-*-macosx_15_0_arm64.whl
fd3 doctor --json
```

The wheel includes the native CLI, SDK library, model inspector, checkpoint converter
and OpenMP runtime. Weights are separate. Substitute the path to an existing compatible
GGUF in the following commands.

```sh
fd3 model check ./drama3.gguf
fd3 generate -m ./drama3.gguf -t "We leave at seven." --cpu --seed 17 -o test.wav
```

For a local server, install the optional audio dependencies in the same environment.

```sh
python -m pip install 'faster-drama3[server]'
fd3-server -m ./drama3.gguf --device cpu
```

## What CI checks

- Build the CLI, C ABI and Rust tools on macOS arm64, Windows x86-64 and Linux x86-64.
- Compare 13 fixed CPU outputs across the three machines and against reference digests.
  The fixtures cover Q4_K and Q8_0 packing, row decoding and matrix products in four
  formats, and three sampling modes with two seeds. The short FP32 dot uses a fused
  scalar tail on every host.
- Install the wheel offline on a second Mac without a checkout. Check the loaded
  library paths, command startup, ABI version and rejection of a malformed GGUF.

These checks use no model weights. They do not measure speech quality, real-time
performance or end-to-end codebook parity between machines.

## Build and check the native targets

Use an arm64 terminal with Xcode command line tools, Rust, CMake and Homebrew.
Activate a Python environment with NumPy, SciPy, SoundFile and soxr for the Python tests.

```sh
brew install libomp
export OpenMP_ROOT="$(brew --prefix libomp)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFD3_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To compare a local build with a CI reference, extract a `vectors-ubuntu-24.04`
artifact from the same revision into `reference/`. Run the following from the
repository root.

```sh
mkdir -p build/vectors
(cd build/vectors && ../fd3-vectors)
python3 tests/compare_cpu.py reference build/vectors
```

## Verify a local model

With the candidate and server extras installed, run the following from the repository
root. Choose an output directory that does not exist yet.

```sh
python -I packaging/wheels/smoke.py ./drama3.gguf ./cpu-check --device cpu
```

The script compares generated PCM and codes from the native CLI and Python SDK,
encodes the first utterance as a reference, repeats a conditioned request, then
checks the session pool and local HTTP service. Keep the traces and audio local.
