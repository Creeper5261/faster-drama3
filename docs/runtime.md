# Choosing a runtime configuration

[First run](../README.md#quick-start) · [Benchmarks](benchmark.md) · [C streaming](streaming.md)

Start with one session. A larger VRAM budget lets the planner keep more routed experts on the GPU. Leave headroom for the display, other models and changes in their workloads. An application can fail to allocate memory even if its estimated plan fits.

| Workload | Start with | Check next |
|---|---|---|
| Interactive speech | 4 GiB, compact Tower, one session | First PCM and playback stalls |
| Long narration | Use automatic splitting for file output or increase positions for streaming | Prompt length, EOS and first-packet delay |
| Recurring characters | Keep one server running and reuse a registered voice | First use and cached requests separately |
| Two clients | Two sessions and enough context for both | Aggregate throughput and per-client latency |

## Q8_0 routed experts

Use Q4_K for the default model (`drama-3`). The optional `drama-3-q8` has its own [Hugging Face file](https://huggingface.co/dat218/faster-drama3-GGUF), pinned revision, checksums and cache entry. Both models can stay registered. See the [matched benchmarks](benchmark.md#q4_k-and-q8_0-routed-experts) before choosing a format for concurrent playback.

The wheel and Windows ZIP both support Q8_0. To upgrade and try the model, run

```sh
python -m pip install -U faster-drama3
fd3 model pull drama-3-q8
fd3 model check drama-3-q8 --verify
fd3 generate -m drama-3-q8 -t "The last train leaves at seven." --auto --compact-tower --vram-mib 6144 --seed 17 -o q8.wav
```

Run `fd3 model info drama-3-q8` to see the exact URL and SHA-256 without downloading. Repeat the pull command to resume. To register an existing file, run `fd3 model import drama3-Q8_0.gguf --name drama-3-q8`. The `--verify` check is for the two published files. Omit it for a custom conversion.

Alternatively, convert an official checkpoint locally. Use the converter from the same build.

```sh
fd3 model import "official-folder" --name drama-3-q8 --experts q8_0 --resume
fd3 bench -m drama-3-q8 --vram 4G --compact-tower --positions 512 --phases --brief
```

For a standalone conversion, run `fd3-convert --experts q8_0 --resume official-folder drama3-q8.gguf`. Add `--check` in place of `--resume` and omit the output path to validate the input first. Use `fd3-inspect drama3-q8.gguf --summary` to check for `q8_0_expert_tensors=120/120`. Import an existing compatible GGUF by path without `--experts`.

The converter reads the original FP8 experts and scales. The option changes only the gate, up and down projections for all 256 routed experts in each of the 40 Backbone layers. Dense layers, shared experts, Tower, codec and tokenizer keep their existing formats. Tower precision is a separate runtime option.

Each routed expert uses 3.1875 MiB in Q8_0 versus 1.6875 MiB in Q4_K. With a fixed GPU budget, fewer experts stay on the GPU and the CPU reads more weights. Hybrid inference requires a uniform expert format. The experimental SSD cache and KV page leasing require Q4_K. Compare repeatability within each format. Changing the weights can change the sampled codes and duration even at a fixed seed.

## One request

The [CLI](../src/main.cpp) and [Python bindings](../python/faster_drama3/_native.py) call the same [C API](../include/fd3.h). The server manages request admission and voice selection. The native session builds the prompt, runs the backbone and Tower, and decodes audio into PCM packets.

A reference adds encoded audio and its transcript to the prompt. The first use computes a prefix. After expert calibration, partial CUDA plans run this prefix in pairs of causal tiles. The GPU handles resident ranks while CPU workers compute the rest. Both paths merge the eight results in router order. Feedback scheduling and the opt-in SSD cache retain their own policies. Reusing that prefix saves work when the target line changes. A new reference needs its own state. Keep the process alive across lines to benefit from reuse.

For an automatic CUDA session, set `FD3_CUDA_REFERENCE=1` before starting the process to try GPU encoding of WAVs up to 192 codec frames (about 8.9 seconds). A fully resident expert bank needs a further 1,280 MiB in the plan. A partially resident session with at least 384 positions and no scheduling overrides streams the encoder through 77 MiB of idle Backbone history. Each fork borrows its own history, including during concurrent encoding. Set `FD3_CUDA_REFERENCE=stream` to allow only this path without reserving a resident encoder. Before the first generation it uses temporary memory instead. The session keeps its expert slots. Other plans and longer clips use the CPU encoder.

Call `Session.cuda()` before `encode_wav_bytes()` or pass inline references to a running CUDA pool. A managed pool registers named voices on its CPU owner so registration can run while the GPU is busy or suspended.

```python
from pathlib import Path
from time import perf_counter
from faster_drama3 import cuda_pool

audio = Path("reference.wav").read_bytes()
with cuda_pool("drama3.gguf", positions=512, vram_mib=4096, compact_tower=True) as pool:
    for text in ["Is the train here yet?", "I can see it now."]:
        packets = []
        start = perf_counter()

        def receive(pcm):
            if not packets:
                print("First PCM (ms)", round((perf_counter() - start) * 1000))
            packets.append(pcm)

        pool.speak(text, receive, references=[(audio, "This is my reference line.")],
                   seed=17, max_frames=192)
```

Replace the transcript with the words spoken in your WAV. This measures from an in-memory request to the first packet. The second call can reuse both the encoded audio and the reference prefix.

### Service startup

The Windows bundle starts one stream by default. Run `启动配音.cmd --sessions 2` to share the model between two streams. You can edit text during startup. The Generate button becomes available when the service is ready. Switching voices automatically runs a silent one-frame request with a fixed prompt to cache the new reference. It leaves the draft, seed and generated takes alone. The Warm up button is still available for a manual retry.

After calibration, `fd3-server` prepares the shared ICL instruction once across all CUDA sessions. The default `--icl-warmup auto` can also touch mapped Q4_K expert and encoder weights when the host has enough spare RAM. The pages are reclaimable. Use `--icl-warmup prefix` to skip the page walk or `--icl-warmup off` to keep only normal calibration. CPU, release-after-use, and caches smaller than 132 MiB skip this step. Preparation needs no reference or target text. The service defaults to streamed CUDA reference encoding on supported plans. Set `FD3_CUDA_REFERENCE=0` to use CPU encoding.

During startup, the preview can read `/health` with HTTP 503, `ready: false` and `warmup.phase: "warming"`. Premature synthesis requests receive `warming_up` with `Retry-After: 1`. Wait for HTTP 200 and `ready: true`. The final `warmup.mode` reports `prefault`, `prefix` or `off`. Its `elapsed_ms` excludes model loading and ordinary expert calibration. A standalone server still prints its first stdout line when ready.

### Calibrate local CUDA inference

Run once on an idle machine with a partially resident expert bank. The CLI and WebUI both use the installed Python package and its matching native library.

```sh
fd3 bench --autotune -m drama3-Q4_K.gguf --vram 6G --positions 512 --compact-tower
fd3 bench --autotune -m drama3-Q4_K.gguf --vram 6G --positions 512 --compact-tower --sessions 2
```

In the local WebUI, open **设置 → 推理引擎 → 开始优化**. The engine is reserved during the run. The quick pass captures up to 320 real host expert calls per lane, replays the same inputs with different worker counts and wait strategies, then checks the finalists using real audio. Two lanes replay concurrently. On one lane the prefill sweep uses a longer prompt. Supply `--tune-reference clip.wav --tune-transcript "the words in the clip"` to measure uncached reference prefill instead.

Final trials interleave three controls and two candidates (A B A B A). For each metric, the baseline is the median of the three controls. Its noise estimate is the median absolute deviation (MAD) of those controls alone. Candidate median throughput must exceed the baseline plus its MAD and both rates must exceed the baseline minus its MAD. Each first packet latency and packet interval p99 must stay within its own upper bound (median plus MAD). Zero MAD gives zero allowance. PCM and normal completion must match. Each playback deficit must be no worse than either adjacent control. Reports include decisions and observed tolerances. This small-sample rule is a conservative screen, not a confidence interval.

When a non-default worker profile passes, each lane measures steady audio delivery after the first packet, excluding caller sink time. Only completed, multi-packet utterances count. Three consecutive samples form the smallest median window robust to one outlier. A sustained slowdown outside both windows' scatter triggers a trial of the other validated worker profile at the next request boundary. A lane running the fallback can also retry the tuned profile on recovery. The new profile must beat the previous window beyond observed scatter or the lane reverts. Content changes can affect this signal. Default-only lanes skip monitoring. No model, graph, sample rate or in-flight thread budget changes are made by this mechanism.

- Add `--full` to include longer tests and compare adaptive expert placement against feedback-based dispatch and uniform per-layer slot counts at the same total budget. Each policy needs a fresh CUDA plan. The full pass can take several minutes. Fixed-session pools can restore these policies. Elastic pools apply worker settings only.
- Full calibration also probes GPU routing limits from zero through eight resident ranks. A timed CUDA graph brackets resident rank selection, projection and publication with CUDA events. It excludes dense work and subsequent lookahead. Host work and the exposed stream wait are recorded separately for the same 320 layer calls per lane. The probes bisect a sign change in host minus GPU duration, otherwise sample intermediate caps. The measured fastest candidate and its neighbors are compared using real throughput. The cap only limits already resident experts. Production comparisons use fresh graphs without timing events, with three baseline plans bracketing two trials of each alternative in opposite order.
- Add `--report local.json` to keep measurements. The report contains hardware identifiers. Host and join times measure host work and the remaining stream synchronization wait during capture. Neither measures total GPU time.
- Add `--reset` to restore defaults for the matching plan. Relaunch existing servers to rebuild frozen CUDA placement. Manual scheduling environment variables take precedence.
- Local profiles live in `~/.cache/faster-drama3/tuning` or `FD3_TUNE_DIR`. Matching checks CPU, GPU and driver inventory, CUDA visibility, native library digest, quantization, context, Tower mode, sessions, VRAM budget and slots. A missing profile or unavailable nvidia-smi keeps defaults. Calibration is explicit and never runs during ordinary startup.

#### Interleaved validation on an RTX 4060 Laptop

On a Windows Q4_K run with 6 GiB, compact Tower and 512 positions, the control first-packet MAD was 1.03 ms for a thread comparison and 5.67 ms for a short policy comparison. In the latter case the dynamic BALANCE policy produced 159.94 and 175.43 ms against a 171.24 ms control median. Both passed the measured upper bound. The policy passed the long prompt too. The worker search retained the default 12/18 budgets.

In eight decode steps the diagnostic graph processed 1,309 resident ranks at cap eight and zero at cap zero. Cumulative host time fell from 93.10 to 49.34 ms, while GPU event time rose from 6.95 to 19.48 ms. These overlapping intervals have different start points. With no sign change, the search used a coarse sweep and neighboring caps. A fixed cap of eight failed short-prompt latency validation. These are machine-specific observations. Re-run calibration for other environments.

With no profile, alternating the two native libraries in ABBA and BAAB order gave 2.0303× before and 2.0299× after the timing changes. Across 24 Hot requests per library, median first audio was 155.6 and 149.1 ms respectively. Nearest-rank p95 was 195.5 and 205.2 ms. This small sample cannot exclude a tail latency regression. Both versions had zero Warm and Hot stalls and matched PCM. A separate six-request Hot run restored BALANCE from the profile and reached 2.058×.

#### Earlier validation with the original strict ABBA gate on one RTX 4060 Laptop

Windows, Q4_K, 6 GiB, compact Tower, 512 positions, seed 17. A short-prompt sweep tested 1 through 20 decode threads in both orders with a 48-frame cap. All 40 outputs matched. Nine threads had the highest two-run mean (1.944×), followed by 11 (1.935×). This measures a fixed prefix and varies only one parameter. It cannot establish the fastest schedule for complete utterances.

The WebUI shortlisted 9 decode and 16 prefill threads. It delivered 2.192× and 2.197× against 2.115× and 2.157×, but the first comparison added 7 ms to first audio. A separate quick CLI run took 24.8 seconds including startup. It shortlisted 13 decode threads and lost its reverse comparison. Both kept defaults. A two-lane replay also failed to identify a consistent winner.

For a default-path regression check, the same Python benchmark alternated the original and tuning-enabled CUDA libraries in ABBA order. Each run measured six Hot requests. The original averaged 2.017× and the new library averaged 2.021×. Mean per-run first-packet p95 rose from 192.6 to 198.3 ms. All Hot PCM matched, with zero simulated stalls in Warm and Hot. The sample is too small to infer a speedup or rule out a small latency regression.

### Tune CPU experts on a partially resident CUDA model

Set variables before creating a team. Defaults preserve the existing schedule.

| Environment variable | Default | Effect |
| --- | --- | --- |
| `FD3_DECODE_THREADS` / `FD3_PREFILL_THREADS` | 12 / 18 | Caps including the caller. The runtime limits each cap to hardware concurrency and divides it among active lanes, with at least one participant per lane. |
| `FD3_SPINS` | 14000 | Worker pause iterations before parking. Zero parks immediately. |
| `FD3_ADAPTIVE_SPIN` | 0 | Set to 1 to halve the local budget on timeout and double it on a hit, up to the configured limit. |
| `FD3_PHYSICAL_CORES` | 0 | Set to 1 for Windows ideal processor hints on single-group systems. Workers prefer separate physical cores, starting with higher performance cores. Hints can overlap across teams. |
| `FD3_HIGH_QOS` | 0 | Set to 1 to opt worker threads out of Windows execution speed throttling. The process power plan stays unchanged. |
| `FD3_FUSE_PACK` | 0 | Set to 1 to pack each activation half on completion of its last tile, saving one team barrier during host decode. |
| `FD3_SCHEDULE_TRACE` | 0 | Set to 1 for effective settings, team sizes and hint diagnostics on stderr. |

From a checkout with the Python package installed and a matching CUDA build, compare profiles locally. Each candidate gives decode threads, prefill threads, spins, adaptive spin, physical cores, fused packing and optional Windows QoS, in that order.

```sh
python tools/tune_hybrid.py --model drama3-Q4_K.gguf --library ./libfd3_api.so --vram 6G --candidate 8,18,14000,0,0,0,0 --candidate 12,18,14000,0,0,1,0 --output local-profile.json
```

The tool runs the stock phased benchmark in fresh processes at 512 positions with compact Tower and seed 17. Use `--sessions 2` for two simultaneous clients. It runs defaults and candidates in forward and reverse order, rejecting changed Hot PCM hashes or GPU slot counts. Both passes must improve Hot throughput without increasing first packet p95 or stalled requests. An empty `recommended_environment` keeps defaults. Apply recommendations manually for the tested workload. Repeat under representative background load and check long prompts separately before changing prefill limits.

### Warm up before a voice arrives

A single Q4_K session with a calibrated, partially resident expert bank can process two panels of up to 48 prompt rows each. When several rows use the same CPU expert, up to three inputs share the work of unpacking a weight block. By default, prefill can use up to 18 hardware threads. The first Backbone decode step restores the usual limit of 12. Shared banks, SSD mode, Q8_0 and feedback modes using `OBSERVE`, `GUARD_L2` or `KV_LEASE` keep 32-row panels. Standalone `BALANCE` retains mixed prefix and wide prefill eligibility.

To use GPU reference encoding on supported plans, set `FD3_CUDA_REFERENCE=1` before starting Python. On a CUDA session with batched prefill and prefix caching, call `session.warmup_icl()` after a normal warmup utterance. It stores the text before the first speaker tag in the shared host LRU (about 66 MiB on the standard model). It does not require any recording, transcript or target. The first request for a new voice restores that checkpoint, then processes the rest of the prompt normally. A full voice hit skips this step. Resetting or evicting the entry restores the ordinary path.

```python
from faster_drama3 import Session

with Session("drama3.gguf") as session:
    session.cuda(positions=512, vram_mib=4096, compact_tower=True)
    session.speak("Warm up the engine.", lambda _: None, max_frames=48)
    session.warmup_icl()
    # The voice and the target can arrive after warmup.
    codes = session.encode_wav("reference.wav")
    session.set_references([("This is my reference line.", codes)])
    packets = []
    session.speak("A new line.", packets.append, seed=901, max_frames=160)
```

If the host has room for all routed weights, use `session.warmup_icl(prefault=True)` to touch their existing mapping and the reference encoder before accepting traffic. This can add seconds to startup and substantially increase the process working set. Pages remain reclaimable. Leave it off on memory-constrained hosts or containers. SSD mode rejects this option. The native equivalent is `fd3_warmup_icl(model, FD3_ICL_PREFAULT)`. Use `0` for the checkpoint alone.

The trace reports `icl_header reused=N` separately from reuse of the complete voice prefix. Time startup separately from the first WAV request.

Set `FD3_TRACE_REFERENCE=1` for a per-encode diagnostic on stderr. `temporary` and `history` identify streamed CUDA, `resident` uses cached CUDA weights and `cpu` identifies fallback on a CUDA handle. Run `python tests/cuda_reference.py model.gguf sample.wav --vram-mib 4096` with the built library and SDK to compare all ten books against CPU on your device. A partial plan also checks A → B → A against uncached generation, including output codes, termination and PCM packets. Add `--siblings` to test simultaneous encodes and cross-session prefix reuse.

## Plan for the prompt as well as the output

The context limit covers prompt rows and generated frames together. At 44.1 kHz, 30 seconds of audio takes about 646 frames before allowing for the prompt. A 512-position session cannot fit that request. Leave extra room for references and termination. A frame limit can truncate a line even when memory is available.

The [automatic plan](../include/fd3.h) sizes the expert pool after accounting for session state and working buffers. A shared pool avoids duplicating model weights. Each active session still needs its own recurrent and attention state. Changing the Tower representation is a separate precision choice. Keep it fixed for comparisons.

## When system memory is tight

The Windows CUDA package supports a [single-session SSD mode](../README.md#optional-low-memory-mode) using the original mapped GGUF. It tracks selected expert rows and asks Windows to release colder pages. File cache, non-expert tensors, decoding state and other applications remain outside that budget. Expect extra reads on a cold start.

The example uses a 9 GiB expert target. Test with the actual desktop workload and compare first use, repeated lines and stalls. The published laptop benchmarks used 48 GB of RAM. They do not establish a minimum RAM requirement or a throughput guarantee for a 16 GB machine.

## Replay the eight-stream HTTP benchmarks

Use a Linux GPU with room for all 256 experts per layer and eight sessions. Run from the repository root with the server wheel installed. The harness starts its own loopback service and checks full GPU residency. Stop other GPU workloads first.

Put a compatible base model at `drama3.gguf` or change the path below. In `refs/`, supply three short mono 44.1 kHz PCM16 clips named `a.wav`, `b.wav`, `c.wav` with matching UTF-8 transcripts `a.txt`, `b.txt`, `c.txt`. Add `story.txt` with a passage lasting about 42 seconds. The original clips encoded to 71, 105 and 72 frames. Use your own material. The workload is reproducible, but the audio length, routing and timings will vary.

```sh
python -m pip install "faster-drama3[server]==0.1.0"
export FD3_DECODE_BATCH=8
LIB=$(python -c 'from faster_drama3 import _bundle; print(_bundle.library())')
python bench/http_sweep.py drama3.gguf refs takes --library "$LIB" --sessions 8 --repeat 2 --scenarios same switch mixed burst long
python bench/http_sweep.py drama3.gguf refs traffic --library "$LIB" --sessions 8 --scenarios arrivals repeat varied varied_hot flood flood_hot
```

Use fresh output directory names on each run. The [harness](../bench/http_sweep.py) sets 1,792 positions per session, compact Tower, 512 MiB of prefix cache and 24 queue slots. Each run warms up separately. The long phase sends the same passage and seed 17 eight times. The switch phase rotates three cached voices over 24 requests. The [arrival schedules](../bench/arrival_schedule.py) cover four 62-request phases and two 32-request bursts.

Run this in the same directory to compute completed requests, combined throughput and median first PCM. The mixed result divides total audio by the sum of the six phase durations, including queueing and idle gaps. Warm-up is excluded. First PCM is measured from scheduled arrival for mixed traffic and from request start for simultaneous clients.

```sh
python - <<'PY'
import json
from pathlib import Path
from statistics import median

def report(folder, *phases):
    done = total = seconds = elapsed = 0
    first = []
    for phase in phases:
        rows = json.loads((Path(folder) / (phase + ".json")).read_text())["rows"]
        total += len(rows)
        start = lambda r: r.get("due", r["start"])
        elapsed += max(r["end"] for r in rows) - min(map(start, rows))
        for r in rows:
            if not r.get("busy"):
                done += 1
                seconds += r["seconds"]
                first.append(1000 * (r["packets"][0][0] - start(r)))
    print(phases[0], f"{done}/{total}", f"{seconds/elapsed:.2f}x",
          f"{median(first):.1f} ms" if first else "no audio")

report("takes", "long")
report("takes", "switch")
report("traffic", "arrivals", "repeat", "varied", "varied_hot", "flood", "flood_hot")
PY
```
