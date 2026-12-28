# faster-drama3

**English** · [简体中文](README.zh-CN.md)

Generate speech locally with Fish Audio Drama-3. Turn one line into a WAV, narrate a script with several voices, or point an existing TTS client at a local server.

The native engine runs the full 256-expert model. It keeps frequently used experts on the GPU and runs the rest on the CPU. You can choose a GPU memory budget without pruning the model. The CLI, Python SDK and HTTP server share the same C++ runtime.

[Windows preview](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.0-rc.1) · [Model](https://huggingface.co/Jmica/Drama-3-GGUF) · [Build from source](#build-from-source)

## Quick start on Windows

This private preview is for evaluation by the repository owner. Keep the package private pending redistribution review. No weights or voices are bundled.

1. Extract the Windows x64 CUDA 13 ZIP. Keep the directory structure intact.
2. Drag a compatible single-file Drama-3 GGUF onto `bin\fd3-first-run.cmd`. The script checks the model, generates a sample and prints its location.
3. For your own line, open PowerShell in `bin`. These examples use `drama3.gguf` in the current directory. Substitute your existing model path to reuse it.

```powershell
.\faster-drama3.exe -m .\drama3.gguf -t "The last train leaves at seven." --seed 17 --vram-mib 4096 --compact-tower -o hello.wav
```

The native CLI writes 44.1 kHz mono PCM16 WAV. The Windows package includes the service runtime. You do not need WSL, PyTorch, a separate Python installation or a CUDA Toolkit.

### Get a model

Use a compatible single-file conversion with the backbone, experts, speech tower and codec. Split model and projector files are unsupported. If you need a model, review the model card and terms first. The downloader pins the Jmica conversion and can resume an interrupted transfer.

```powershell
.\fd3.exe model info
.\fd3.exe model fetch .\drama3.gguf
.\fd3.exe model check .\drama3.gguf --verify
```

Omit `--verify` for other compatible files. It checks the exact pinned digest.

### Use a reference voice

Supply a recording you have permission to use. The transcript must match the recording. Put the new line in `-t`.

```powershell
.\faster-drama3.exe -m .\drama3.gguf --ref-wav .\ref.wav --ref-text "Are you still there?" -t "I saved you a seat." --seed 17 --compact-tower --vram-mib 4096 -o take.wav
```

## Narrate a script

For repeated requests, keep one server running. Create a `voices` folder in `bin` and add matching pairs such as `narrator.wav` and `narrator.txt`. Save transcripts as UTF-8. The filename stem becomes the voice ID. Omit `--voices-dir` to use only `default`.

```powershell
.\fd3-server.exe -m .\drama3.gguf --voices-dir .\voices --vram 4G --compact-tower --positions 512
```

In a second PowerShell window in `bin`, save these two lines as UTF-8 in `script.jsonl`.

```jsonl
{"input":"The platform was empty.","voice":"narrator","seed":17}
{"input":"Wait! You forgot your ticket.","voice":"default","seed":901}
```

```powershell
.\fd3.exe batch --port 8000 script.jsonl -o takes --resume
```

Each line gets a numbered WAV and receipt. You can also use a UTF-8 text file with one line per take. Retry with the same service and unchanged completed lines. Use a new output folder after changing voices or restarting the server.

## Connect an app

| Client | Setting | Value |
| --- | --- | --- |
| Open WebUI | OpenAI TTS base URL | `http://127.0.0.1:8000/v1` |
| SillyTavern | OpenAI-compatible speech endpoint | `http://127.0.0.1:8000/v1/audio/speech` |
| Custom client | Model / voice | `drama-3` / `default` or a registered ID |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/audio/voices
$body = @{ model="drama-3"; input="Ready for take two?"; voice="default"; response_format="wav"; speed=1.0 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:8000/v1/audio/speech -Method Post -ContentType "application/json" -Body $body -OutFile take2.wav
```

Use speed 1.0. The server listens on loopback without authentication. Keep it off the public internet. Inside a container, loopback points to the container itself.

## Hardware and performance

The preview was tested on Windows 11 with an RTX 4060 Laptop 8 GB. Use an x64 CPU with AVX2, FMA and F16C, and an NVIDIA driver compatible with CUDA 13. Other compiled GPU architectures have not been tested on hardware.

A 4 GiB plan covers engine allocations. Leave room for the desktop, driver and other apps. Plan for 32 GB of system RAM for the full model. A 16 GB system can page heavily. The first request includes model warm-up and a new reference adds encoding and prefill work.

```powershell
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --brief --report run01.json
```

Drag the model onto `fd3-bench.cmd` for the same workflow. Use a fresh report filename each time. For long scripts, split at sentence boundaries. The reference, text and generated audio share the context limit.

## Build from source

On Linux x86-64, install CMake 3.20+, a C++20 compiler, OpenMP and stable Rust with Cargo. For NVIDIA builds, add a CUDA toolkit with C++20 support and cuBLAS. Set the architecture for your GPU (89 for the tested laptop).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFD3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/faster-drama3 -m drama3.gguf -t "Hello." --compact-tower --vram-mib 4096 -o hello.wav
```

For the CPU reference build, omit both CUDA options and the GPU flags at generation time. To use the optional Python tools, install `python -m pip install '.[server]'` in a virtual environment and set `FD3_LIBRARY` to the built shared library.

### Optional low-memory mode

Source builds also support text-prefill reuse, delayed admission for concurrent requests and a single-session SSD expert cache. The Windows RC1 package predates these features.

For Windows CUDA builds, add `-DFD3_SSD_LAB=ON` at configuration time. Run the following in a fresh PowerShell window from the build's executable directory. The budget applies to retained expert data, not total system memory.

```powershell
$env:FD3_SSD_MAPPED = "3"
$env:FD3_SSD_MIB = "9216"
$env:FD3_SSD_EXCLUSIVE = "1"
$env:FD3_SSD_PREFIX = "1"
.\faster-drama3.exe -m .\drama3.gguf -t "One more take." --vram-mib 4096 --compact-tower -o low.wav
```

This mode uses the original GGUF. For explicit reads, build a lossless expert pack with [pack_experts.py](bench/pack_experts.py) and set `FD3_SSD_DIR` to its directory. Close the shell to reset these settings.

## Licensing

See [LICENSE](LICENSE) for the project code. Model weights, recordings and third-party runtimes have separate terms. Review the model card and the notices included with the Windows package before use.
