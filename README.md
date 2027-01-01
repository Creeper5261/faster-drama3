# faster-drama3

**English** · [简体中文](README.zh-CN.md)

**Fish Audio Drama-3 streams at 2.06× real time in steady state on an RTX 4060 Laptop with a 4 GiB VRAM budget.**

On a single RTX 4090, eight streams share one model and reach **17.09× real time in total**.

Use the CLI, Python SDK or [OpenAI-compatible speech endpoint](#connect-an-app) without installing PyTorch or the CUDA Toolkit.

## Why it’s fast

- **Run eight experts per layer.** All 256 stay available. On a laptop, the CPU runs less frequent experts alongside the GPU’s hot experts, so their weights stay in RAM.
- **Start the next frame after two codes.** Once C0 and C1 are ready, the backbone can advance while the Tower finishes C2–C9. The decoder emits audio in frame order.
- **Reuse the voice prompt.** Keep a session pool alive to restore cached reference state and process only the new line.
- **Share one model across streams.** Each session keeps its own voice, history and seed. When all experts fit on the GPU, optional dynamic batching groups ready steps across busy sessions.

[How it works · Expert placement, frame pipeline, prefix caching and GPU batching](docs/performance.md)

[Two streams](#two-streams-one-model) · [Benchmarks](#benchmarks) · [Test your GPU](#benchmark-your-gpu) · [Windows 0.1.1](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.1) · [HF downloads](https://huggingface.co/spaces/dat218/faster-drama3) · [PyPI](https://pypi.org/project/faster-drama3/) · [Model](https://huggingface.co/dat218/faster-drama3-GGUF) · [Build from source](#build-from-source)

## Quick start

```sh
pip install faster-drama3
```

We recommend Python 3.12 in a virtual environment. Use an NVIDIA driver compatible with CUDA 13 on Windows or CUDA 12 on Linux (glibc 2.38+).

For the HTTP server, use `pip install "faster-drama3[server]"` instead. Pip installs the NVIDIA runtime dependencies. Run `fd3 doctor --json` to check the installation.

For the [**Windows 0.1.1 ZIP**](https://github.com/Creeper5261/faster-drama3/releases/download/v0.1.1/faster-drama3-0.1.1-win-x64.zip) instead, extract it and run `Setup.cmd` at the root. In PowerShell run `$env:Path = "$PWD\bin;$env:Path"` from that same directory to use the CLI examples below. The SDK requires the wheel.

Choose **one** way to register the model as `drama-3`:

- **Download** — Run `fd3 model pull` to download and verify the model from [Hugging Face](https://huggingface.co/dat218/faster-drama3-GGUF). No login or token required. Repeat the command to resume.
- **Existing GGUF** — Run `fd3 model import "model.gguf"` with your file path. Keep the original file in place.
- **Official FP8 checkpoint** — Run `fd3 model import "official-folder" --resume` with the index, shards, config, tokenizer and codec.pth in that folder. Repeat the same command to resume.

**Optional Q8_0** · Run `fd3 model pull drama-3-q8` and select it with `-m drama-3-q8`. Only routed expert weights change. Both models can stay installed. The default `drama-3` uses Q4_K. [Setup and conversion](docs/runtime.md#q8_0-routed-experts)

Run `fd3 model list --json` to check registration. Set `FD3_HOME` to change the default registry and model root (`~/.faster-drama3`).

Generate speech, then clone a voice using a mono 44.1 kHz PCM16 WAV you may use. Substitute its actual transcript. The first command also makes a synthetic reference you can use for this check.

```sh
fd3 generate -m drama-3 -t "The last train leaves at seven." --auto --compact-tower --vram-mib 4096 --seed 17 -o first.wav
fd3 generate -m drama-3 -t "I saved you a seat." --ref-wav first.wav --ref-text "The last train leaves at seven." --auto --compact-tower --vram-mib 4096 --seed 17 -o clone.wav
```

## Two streams, one model

Generate two lines in parallel with one GPU memory budget. The sessions share model weights. Each keeps its own generation history and sampling state, so the two lines can progress independently.

```text
             Drama-3 weights
              /           \
   Session A               Session B
   text + seed 17          text + seed 901
   train.wav               hurry.wav
```

After registering `drama-3`, run this in a folder where both output names are unused. Submit both requests before waiting for either result.

```python
from concurrent.futures import ThreadPoolExecutor
from faster_drama3 import cuda_pool

with cuda_pool("drama-3", positions=512, sessions=2,
               vram_mib=4096, compact_tower=True) as pool:
    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(pool.save, "The last train leaves at seven.", "train.wav", seed=17)
        b = workers.submit(pool.save, "我们还有五分钟，快走吧！", "hurry.wav", seed=901)
        print(a.result().name, b.result().name)
```

Both lines use the default voice. To use different voices, register each with `pool.register_voice(name, wav_bytes, transcript)` before submitting the jobs, then pass the matching `voice=name` to each `pool.save` call.

## Service and offline setup

```sh
fd3 plan -m drama-3 --positions 512 --vram 4G --compact-tower
```

Use `plan` to test allocation for the 512-position SDK and service examples. The CLI sizes its context from the prompt, references and frame limit. Check its `cuda_auto` line for the actual position and slot counts. To troubleshoot a failed download, rerun pip with `--retries 8 --timeout 120`. For offline deployment, prepare a wheelhouse on the same platform with `python -m pip download "faster-drama3[server]" -d wheelhouse` and install with `python -m pip install --no-index --find-links wheelhouse "faster-drama3[server]"`.

Close the Python session before starting the service. Check `http://127.0.0.1:8000/health` in another terminal. See [Connect an app](#connect-an-app) to request a WAV.

```sh
fd3-server -m drama-3 --positions 512 --compact-tower --vram 4G
```

### Local WebUI

The service above includes the WebUI in both Python wheels and the Windows ZIP.

Open [the local preview](http://127.0.0.1:8000/) in your browser to try streaming speech and download a WAV. Choose a registered voice or supply a WAV and its transcript for one request.

Without a reference directory, place the cursor before a line and click **playful** to insert `[playful]`, or type your own direction. Try another seed to compare takes. This page keeps up to five previous takes. Click a line to restore its text and seed with the currently selected voice. Download any WAV you want to keep before refreshing.

Type `[` or `<` to pair brackets. Use ↑ ↓ to select, Enter or Tab to complete and Esc to dismiss. Select words and click the whisper example under **Tag examples** to wrap them in `<whisper>…</whisper>`. See the [Fish Audio demo](https://huggingface.co/spaces/fishaudio/Drama-3) and [speaker tags](https://huggingface.co/fishaudio/drama-3).

The Windows bundle opens the dubbing workspace by default. For a standalone server, add `--preview-library ./voices`. Upload a clip, check the transcript and save it. Keep your private `voices/` directory when upgrading and exclude it when sharing the bundle.

- **Trim a reference.** Drop audio or video onto the page, click the waveform or edit the start and end times, then audition the selection. Your browser decodes the file locally and sends only the selected audio to the server. Use up to 128 MiB and 10 minutes of source material and select at most 30 seconds. Try WAV if your browser cannot decode the track.
- **Import folder.** Upload clips up to 30 seconds under **Reference audio**, search by transcript or filename and click to listen. Matching UTF-8 `.txt` or `.lab` files take precedence. You can also load a JSONL file first, with one record like `{"audio":"Alex/01.wav","text":"Hello!"}` per line, then select the Alex folder.
- **Background transcription.** With `--asr`, clips without text enter a local queue. Click one to prioritize it. After upload, transcription continues with the tab closed. Open the page after a server restart to resume. You can add uploads while transcription runs. Stop import finishes the current file and drops remaining batches in this tab. Pause transcription finishes the current clip and pauses the shared queue until you resume it or restart the server. Select the folder again to resume an interrupted import. Matching paths and audio reuse existing clips and corrections. Rename conflicting files before importing them.
- **Long reference cache.** The workspace saves each trimmed clip and its transcript by recording ID and effective frame limit. Removing a recording clears its cached clips. Foreground reference preparation takes priority over pending background transcription after the current clip finishes.
- **Editing tags.** Click a tag to select it. Backspace or Delete removes both ends of a paired tag and keeps the words inside. Double-click to edit individual characters and press Escape to leave text editing.
- **Import retries.** Folder and multi-file imports finish pending uploads before retrying transient failures in up to three passes. Retry remaining failures from the same tab, or select the folder again after refreshing.
- **Tag examples.** Select words and click **Whisper**, **Slow down** or **Emphasize**. For example, selecting “today” and clicking **Emphasize** inserts `<emphasis>today</emphasis>`.
- **Manage tags.** Group prompt shortcuts under delivery controls. Reference tags are managed separately and only filter recordings. Select tags on a clip or type space-separated names. Both palettes are stored in the local reference directory.
- **Directory aliases.** Assign searchable display names without renaming folders. Edit a clip to correct the transcript or describe its delivery. Continuous dialogue assigns speaker numbers by role.
- **Combine recordings.** Click a recording and use + to add a second. Once two are selected, further clicks append unique recordings. Open the selection above the script to audition or remove individual clips. Clear the selection to start over. Save named presets with optional sampling settings and recall them from the left sidebar. Presets use the latest transcripts and are removed with their source recordings. Up to 16 recordings fit subject to request and context limits.
- **Edit presets and undo.** Choose Edit in the preset list to change clips or sampling and save under the original name. Ctrl+Z undoes reference selection or the latest take deletion. In text fields it undoes typing. Each take shows its full tagged text, references in order and seed.
- **Optional local UI diagnostics.** Start the local server with `FD3_UI_TRACE=1` to collect timing events for up to 20 minutes. The workspace sends batched operation types, UI regions and durations to the local server’s standard error stream under `UI_TRACE`. No prompt text, recording names or audio are sent in these packets. Use the stop button to stop capture early. Leave this variable unset for regular use.
- **Compare takes.** Generate 1, 3, 5 or a custom number of takes (1–20) and optionally listen to the first while the others run. Adjust playback, seed behavior and sampling in 设置 → 生成与播放. The take menu can reroll three variants with the original text, references and sampling settings without replacing your draft.
- **Batch dubbing (批量配音).** Click 导入台词 to paste text or open TXT, Markdown, CSV/TSV, JSON/JSONL or SRT/VTT/ASS. Check the preview and assign voices by role. Generate 1–20 takes per line. Selecting a reference in the sidebar changes just the current line. Saving role assignments replaces manual overrides by default. Clear 覆盖逐句手动设置 to keep them. Existing takes are preserved. The sidebar lets you filter by folder, change references and insert cues. Choose 连续试听 to play from the current line or 生成后连听 to listen after a batch. For example, two lines starting with `Mia: Hi!` and `Sam: Hi!` keep separate takes. Save edits before refreshing. Books and completed takes live in the local library. Resume interrupted batches, audition picks in order and export a ZIP with individual WAVs, a merged WAV and SRT timed to the generated audio and chosen gap. Original cue times remain in metadata.json. Multi-speaker continuous generation creates a separate clip on the first line, available for individual download.
- **Preferences.** Open 设置 to save playback, startup warmup, idle policy and background transcription preferences in your local reference directory. Smart warmup prepares recent selections when idle and yields to generation. References over 192 codec frames skip automatic warmup to avoid tying up the session during CPU encoding. Choose current-only or off to limit it. Configure JSONL field names, path or unique filename matching and individual WAV names under 参考与导出.
- **Engine settings.** On Windows, open the model directory and refresh the list after adding official weights. After generating speech, check the remaining context for the first segment in engine settings. The bundle starts one warmed session. Desktop auto placement leaves about 1.25 GiB for desktop and reference processing when feasible. Batches borrow spare VRAM for shared-weight sessions (up to two on hybrid plans or eight with full residency), falling back to sequential generation. Select single-only for native maximum placement or fix a session count to split a manual budget. Choose CPU, context length and installed standard Q4_K / Q8_0 models from the same directory or registry. Changes last for the current server process. Servers with startup voices, a fixed idle policy or burst scheduling keep their operator configuration.
- **History.** Keep the tab open until the queue finishes. History and favorites live in this browser under the local address. Export before switching browsers or ports or clearing site data.

**Warm up** silently runs the selected voice and keeps your last take. The engine status shows when it's ready. CUDA sessions stay in VRAM by default. You can switch the server to release them after 60 seconds of inactivity. An explicit `--idle-seconds` locks the policy at startup.

For a recording without a transcript, run `python -m pip install -U "faster-drama3[server,asr]"` and start the server with `--asr`. Leave the transcript blank to fill it automatically, or click **Transcribe locally** and edit the result first. Use a short speech recording (up to 30 seconds). Manual transcripts skip recognition.

The preview runs [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) from the FunAudioLLM team on CPU. With `--asr`, only the first transcription loads the recognizer. It downloads the [sherpa-onnx INT8 model and tokens](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) under `FD3_HOME`. For offline use, point `--asr DIR` at those two files (`model.int8.onnx`, `tokens.txt`). Audio stays on your machine.

For the separate [Windows WebUI bundle](packaging/windows/portable/README.md), extract the entire ZIP and double-click **启动配音.cmd**. The offline edition includes Q4_K and local transcription. The download edition retrieves Q4_K on first use or reuses the same file from `models/`.

### Serving several callers

For two simultaneous requests on a laptop, start one server and point both clients at it. Use one session if the first sound matters more than combined throughput.

```sh
fd3-server -m drama-3 --positions 512 --compact-tower --vram 4G --sessions 2
```

**GPU batching** · On a GPU that fits all experts, try grouping ready decode steps across busy sessions. Leave `FD3_DECODE_BATCH` unset on hybrid CPU/GPU setups.

```sh
FD3_DECODE_BATCH=8 fd3-server -m drama-3 --positions 512 --compact-tower --sessions 8 --max-queue 16 --max-queue-wait-ms 10000
```

Batching starts with at least three active decoders and full expert residency. A client can send a stable header such as `X-FD3-Client: editor-1` to share queue turns with other callers facing similar deadlines. This scheduling hint grants no access rights. Running streams keep their sessions.

## Benchmarks

[Results by GPU](docs/hardware.md) · [Benchmark guide](docs/benchmark.md)

**Eight streams on one RTX 4090** · HTTP streaming, one resident model, compact Tower, 1,792 positions per session and decode batches up to eight. These source-build measurements include request setup and audio delivery. Each row reports the combined rate across all clients.

| Workload | Completed | Combined throughput | Median first PCM |
|---|---:|---:|---:|
| Long passage, eight concurrent takes | 8/8 | **17.09×** | 716 ms |
| Rotating cached voices | 24/24 | **15.03×** | 87 ms |
| Mixed client arrivals with queueing | 312/312 | **13.69×** | 2,303 ms |

The long run delivered 335 seconds of audio in about 20 seconds. The mixed run includes waiting behind other users. For interactive clients, limit the queue or leave sessions available for new requests.

An RTX 4060 Laptop on Windows generated **32.3 seconds of speech in 17.3 seconds** across nine warm requests with a 4 GiB GPU plan. We retested both two-stream configurations on the same laptop under Windows and WSL2. Single-stream and RTX 4090 figures come from earlier builds. SSD mode was off.

| RTX GPU · OS | Configuration | Single · whole | Single · steady | Two · combined | Single · first PCM¹ | Single · VRAM² |
|---|---|---:|---:|---:|---:|---:|
| 4060 Laptop · Windows | 4 GiB | 1.87× | 2.06× | **2.28×** | 168 ms | 3,938 MiB |
| 4060 Laptop · Windows | 6 GiB | 2.10× | 2.30× | **2.45×** | 163 ms | 5,973 MiB |
| 4060 Laptop · WSL2 | 4 GiB | 1.83× | 1.99× | **2.23×** | 181 ms | 3,970 MiB |
| 4060 Laptop · WSL2 | 6 GiB | 2.01× | 2.19× | **2.41×** | 165 ms | 5,996 MiB |
| 4090 · Linux | GPU resident | 7.55× | 8.09× | **10.35×** | 33 ms | 20,797 MiB |

**1× is real time.** Whole request includes input processing through final audio. Steady stream measures audio after the first packet. Extra VRAM is the sampled peak above initial board usage. ¹ Median time to first PCM after warm-up. ² Additional VRAM.

**Q4_K or Q8_0?** On the same Windows build at 6 GiB, the 4060 Laptop streamed at **2.37× with Q4_K** and **1.73× with Q8_0**. For two live streams, use Q4_K. In a 200 ms buffer simulation, 8 of 12 Q8_0 requests stalled versus 0 of 12 for Q4_K. On the 4090 at 22 GiB, Q4_K and Q8_0 reached 8.13× and 4.82× steady, respectively. [Matched benchmarks](docs/benchmark.md#q4_k-and-q8_0-routed-experts)

**16 GiB process limit.** On the RTX 4060 Laptop with a 4 GiB VRAM budget, Windows RC4 reached **1.86× whole, 2.09× steady** and 165 ms median first PCM. With the [SSD cache](#optional-low-memory-mode), peak working set fell from 16.0 to 13.5 GiB at 1.56× whole and 1.80× steady. Each mode ran six hot requests on a 48 GB host. The limit applied to the process working set only. Windows could still cache the model in spare RAM.

### Benchmark your GPU

After [Quick start](#quick-start), run this command from any writable directory.

```sh
fd3 bench -m drama-3 --vram 4G --compact-tower --positions 512 --brief --community fd3-bench.md
```

The default **4 GiB, single-stream** run measures Cold, Warm and Hot over 13 requests. It records hardware, time to first audio, real-time speed and resource use. To use an existing GGUF directly, replace `drama-3` with its path.

Review **`fd3-bench.md`** and paste the full report into a [GitHub issue](https://github.com/Creeper5261/faster-drama3/issues/new?title=%5BBench%5D%20) titled, for example, `[Bench] RTX 4060 Laptop · Windows · 4 GiB`. Nothing is uploaded automatically. Include all three phases and keep raw JSON, audio and model files local.

[Two-stream test and how to read the results](docs/benchmark.md#run-a-local-check)

### Benchmark concurrent streams

**Combined throughput** is the total duration of audio from both streams divided by elapsed wall time. The two sessions share model weights and keep separate generation state.

| RTX GPU · OS | Configuration | Requests | Combined throughput | Median first PCM | Extra VRAM |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | 4 GiB | 24 | 2.28× | 251 ms | 3,976 MiB |
| 4060 Laptop · Windows | 6 GiB | 24 | 2.45× | 238 ms | 6,011 MiB |
| 4060 Laptop · WSL2 | 4 GiB | 24 | 2.23× | 244 ms | 4,489 MiB |
| 4060 Laptop · WSL2 | 6 GiB | 24 | 2.41× | 228 ms | 6,014 MiB |
| 4090 · Linux | GPU resident | 12 | 10.35× | 57 ms | 21,004 MiB |

On the RTX 4060 Laptop, we ran the bilingual workload from [`42162b6`](https://github.com/Creeper5261/faster-drama3/commit/42162b68efd887a4f2446628faf9d81963e371e2) twice per configuration. Each fresh start included one cold request, 12 warm-up requests and 12 hot requests. Throughput and first PCM cover all 24 hot requests. The 4090 result comes from six pairs in an earlier native API test.

For the laptop, extra VRAM is the largest increase in total GPU memory usage across both runs, including other processes. WSL2 read the same GGUF from a mounted Windows drive. With a 4 GiB budget, the increase peaked at 4,489 MiB during warm-up and 4,067 MiB during hot requests.

After registering the model, run these commands one at a time from the repository root on an idle GPU. Read **Aggregate x** in the **Hot** row. Choose new report names for a second run.

```sh
fd3 bench -m drama-3 --compact-tower --positions 512 --vram 4G --sessions 2 --clients 2 --repeat 4 --seed 17 --community paired-4g.md
fd3 bench -m drama-3 --compact-tower --positions 512 --vram 6G --sessions 2 --clients 2 --repeat 4 --seed 17 --community paired-6g.md
```

For a quick eight-stream check on Linux, read `throughput_x` in the report.

```sh
FD3_DECODE_BATCH=8 fd3 bench -m drama-3 --positions 1792 --compact-tower --sessions 8 --clients 8 --repeat 8 --report eight.json
```

[Replay the three 4090 HTTP workloads](docs/runtime.md#replay-the-eight-stream-http-benchmarks) with reference clips and a long passage. The quick check above uses short lines only.

[How it works](docs/performance.md) · [Benchmark details](docs/benchmark.md) · [Runtime settings](docs/runtime.md) · [Streaming from C](docs/streaming.md)

<details>
<summary>Reference reuse, long text and test setup</summary>

Three requests reused the same encoded reference and cached prefix. The long-text run generated 34 seconds of continuous audio from a single 140-character passage. Both used a 4 GiB plan on the laptop and full GPU residency on the 4090.

| RTX GPU · OS | Configuration | Whole request | Steady stream | Median first PCM | Extra VRAM |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | Cached voice | 1.75× | 1.95× | 177 ms | 3,977 MiB |
| 4060 Laptop · WSL2 | Cached voice | 1.79× | 1.96× | 191 ms | 3,994 MiB |
| 4090 · Linux | Cached voice | 6.21× | 6.61× | 35 ms | 20,822 MiB |
| 4060 Laptop · Windows | Long text | 1.77× | 1.93× | 1,656 ms | 3,973 MiB |
| 4060 Laptop · WSL2 | Long text | 1.92× | 2.00× | 722 ms | 3,987 MiB |
| 4090 · Linux | Long text | 6.46× | 6.77× | 250 ms | 20,891 MiB |

The tests used Q4_K experts and compact Tower. The single-stream test for short prompts repeated two Chinese lines and one English line three times after warm-up, without a reference. Seeds 17, 901, 17 · temperature 0.7 · top-k 30 · top-p 0.7. Excludes model loading and file writes.

RTX 4060 Laptop 8 GB · Core i7-13650HX · 48 GB RAM · Windows 11 / WSL2 · calibrated expert placement. RTX 4090 24 GB · Xeon Silver 4316 · Linux. [Run your own benchmark](#benchmark-your-gpu).

</details>

## Quick start on Windows

Use a fresh, writable folder. The first drag-and-drop downloads runtimes from their publishers, verifies SHA-256 and installs them locally. You can also run `Setup.cmd` first. Bring your own model and recordings.

1. Extract the Windows x64 CUDA 13 ZIP. Keep the directory structure intact.
2. Drag a compatible single-file Drama-3 GGUF onto `bin\fd3-first-run.cmd`. The script checks the model, generates a sample and prints its location.
3. For your own line, open PowerShell in `bin`. These examples use `drama3.gguf` in the current directory. Substitute your existing model path to reuse it.

```powershell
.\faster-drama3.exe -m .\drama3.gguf -t "The last train leaves at seven." --seed 17 --vram-mib 4096 --compact-tower -o hello.wav
```

The native CLI writes 44.1 kHz mono PCM16 WAV. You do not need WSL, PyTorch, a separate Python installation or a CUDA Toolkit.

For offline setup, save the files listed in `runtime.lock.json` under their original names and run `Setup.cmd -Cache "archive-directory"`.

### Get a model

Reuse an existing single-file GGUF that includes the backbone, all experts, speech tower and codec. Split model and projector files are unsupported.

Download and verify the pinned [Drama-3 GGUF](https://huggingface.co/dat218/faster-drama3-GGUF) with the commands below. Repeat `fetch` to resume an interrupted download.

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

Each line gets a numbered WAV and receipt. Plain UTF-8 text works too, one take per line. For `--resume`, keep the same server and leave completed lines, voices and settings (including seed and local `--positions`) unchanged. Otherwise, use a new output folder to preserve earlier takes.

## Connect an app

| Client | Setting | Value |
| --- | --- | --- |
| Open WebUI | OpenAI TTS base URL | `http://127.0.0.1:8000/v1` |
| SillyTavern | OpenAI-compatible speech endpoint | `http://127.0.0.1:8000/v1/audio/speech` |
| Custom client | Model / voice | `drama-3` / `default` or a registered ID |

Start with `default` as the voice in Open WebUI. In SillyTavern, enter `default` under **Available Voices** and assign it to your character. Names like `alloy` only work if you register them.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/audio/voices
$body = @{ model="drama-3"; input="Ready for take two?"; voice="default"; response_format="wav"; speed=1.0 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:8000/v1/audio/speech -Method Post -ContentType "application/json" -Body $body -OutFile take2.wav
```

Use speed 1.0. The server listens on loopback without authentication. Keep it off the public internet. Inside a container, loopback points to the container itself.

**Long lines.** For HTTP WAV and MP3, `pool.save()` and `fd3 batch`, FD3 estimates how much speech fits after the prompt and any voice reference. It groups short sentences and retries only the piece that hits the limit. Without a supplied voice, it reuses the first piece's generated codes as a reference.

Split turns keep their speaker tag. FD3 keeps cues like `[pause]` with the line and spans like `<whisper>stay here</whisper>` intact. For dialogue, give each speaker a reference and start its transcript with the matching `<|speaker:N|>` tag. Each file is limited to 4,096 frames (about 190 seconds). If a passage cannot fit, HTTP returns 422. Shorten it or increase `--positions`.

The WebUI live player uses the file planner. Batch auto-listening plays the first candidate per line in script order. When generation runs ahead, playback reads saved takes on demand. Stopping playback leaves generation running.

For short previews of up to 32 characters, the WebUI holds near-silent opening packets until sound arrives. Explicit pauses can bypass this check. After approximately 1.49 seconds of near silence or a silent end of speech, it retries once before playback by default. The take shows both seeds. Fixed seeds or disabling automatic retries in playback settings stop silent takes without changing the seed. This check cannot detect missing or incorrect words. Ordinary CLI and API requests retain their original behavior.

For long text, the first segment streams immediately. Later segments use the observed speaking rate and can retry before publication while the listener has audio in reserve. At half a second of playback remaining, streaming resumes packet by packet. If a published segment reaches its limit, retry the interrupted take in buffered mode. To opt in, request PCM with both `X-FD3-Complete: 1` and `X-FD3-Progressive: 1` and omit `max_frames`. Check the response for `X-FD3-Complete: 1` and discard the entire take if the transfer ends abnormally.

Ordinary live PCM streams and explicit `max_frames` previews keep their original limits. Check `X-Finish` for `eos` or `limit` (a trailer for PCM).

## Hardware and performance

Use an x86-64 CPU with AVX2, FMA and F16C.

**WSL 2.** Keep the GGUF in the Linux filesystem for faster startup. FD3 memory-maps the weights. When a page is missing from the Linux cache, reading it from a mounted Windows drive adds a trip across the filesystem boundary. Expect the largest delays at startup or under memory pressure. [How to check storage effects](docs/benchmark.md#wsl-2-and-model-location)

A 4 GiB plan covers engine allocations. Leave room for the desktop, driver and other apps. Plan for 32 GB of system RAM for Q4_K. Q8_0 was tested with 48 GB on the laptop. A 16 GB system can page heavily. The first request includes model warm-up and a new reference adds encoding and prefill work.

For a quick check with the Windows 0.1.1 ZIP, drag the GGUF onto `bin\fd3-bench.cmd`. Use [Benchmark your GPU](#benchmark-your-gpu) for a three-phase community report. The reference, text and generated audio share the context limit. Split long scripts at sentence boundaries.

## Build from source

On Linux x86-64, install CMake 3.20+, a C++20 compiler, OpenMP and stable Rust with Cargo. For NVIDIA builds, add a CUDA toolkit with C++20 support and cuBLAS. Set the architecture for your GPU.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFD3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/faster-drama3 -m drama3.gguf -t "Hello." --compact-tower --vram-mib 4096 -o hello.wav
```

For the CPU reference build, omit both CUDA options and the GPU flags at generation time. To use the optional Python tools, install `python -m pip install '.[server]'` in a virtual environment and set `FD3_LIBRARY` to the built shared library.

### Optional low-memory mode

Windows includes an optional single-session SSD expert cache. It is off by default.

When building Windows CUDA from source, add `-DFD3_SSD_LAB=ON` at configuration time. Run the following in a fresh PowerShell window from the build's executable directory. The budget applies to retained expert data, not total system memory.

```powershell
$env:FD3_SSD_MAPPED = "3"
$env:FD3_SSD_MIB = "9216"
$env:FD3_SSD_EXCLUSIVE = "1"
$env:FD3_SSD_PREFIX = "1"
.\faster-drama3.exe -m .\drama3.gguf -t "One more take." --vram-mib 4096 --compact-tower -o low.wav
```

This mode uses the original GGUF. For explicit reads, build a lossless expert pack with [pack_experts.py](bench/pack_experts.py) and set `FD3_SSD_DIR` to its directory. Close the shell to reset these settings.

## Licensing

The engine code is licensed under [MIT](LICENSE). Drama-3 weights and their quantized derivatives are subject to the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE). Review Section III before commercial use. Hosted Services as defined there require a separate written license. If you offer speech generation to others, bind users to the restrictions in Section IV(b) or stronger terms. Recordings and third-party runtimes have their own terms.
