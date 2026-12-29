# Measuring speech generation

[Performance overview](performance.md) · [Published results](../README.md#benchmarks) · [Runtime settings](runtime.md)

For interactive speech, measure how long it takes to fill a playback buffer. For a batch of clips, measure elapsed time until the last clip finishes. Both can differ substantially from the speed observed after the first packet.

## Run a local check

From the Windows `bin` directory after setup, use a new report filename for each run.

```powershell
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --repeat 3 --observe-gpu 0 --brief --report single.json
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --sessions 2 --clients 2 --repeat 3 --brief --report paired.json
```

The first command samples GPU 0 with `nvidia-smi` every 200 ms. Change the index to match your GPU or omit `--observe-gpu 0`. This flag selects the monitor only. The second command requests two sessions sharing one model. Each needs its own generation state.

The [client](../python/faster_drama3/_benchmark.py) times local HTTP delivery, records one warm-up separately and checks PCM hashes on repeated inputs. Use repeated `-t` arguments to replace the three default lines. Each invocation uses one seed. This is a local service check. The historical measurements below timed native generation with per-line seeds.

## Reading the report

| Summary field | Calculation |
|---|---|
| `first_ms` | Request start to first nonempty PCM packet |
| `ready_ms` | Time to accumulate 8,820 samples (200 ms), or completion for a shorter clip |
| `whole_x` | Total audio duration divided by summed request times, including queueing |
| `steady_x` | Audio after each first packet divided by summed first-to-last packet intervals. Unavailable if any clip has only one packet |
| `throughput_x` | Total audio duration divided by elapsed time across all warm clients |
| `stalled_requests` | Requests that would exhaust a 200 ms starting buffer given the recorded arrivals |

The [playback calculation](../python/faster_drama3/_playback.py) simulates consumption at 44.1 kHz. It excludes the output device and player. At nine trials, nearest-rank P95 is the slowest observation.

## Windows HTTP measurements on an RTX 5070

These runs used the Windows x64 CUDA 13 package from [v0.1.0-rc.1](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.0-rc.1) with `drama-3-backbone-8bit-experts-Q4_K_S.gguf` (SHA-256 prefix `4ffc1028e013`). The host ran Windows 11 on a Core i5-14600KF with 32 GB RAM and a desktop RTX 5070 (12 GB, driver 621.24).

Run the two local checks above with `--observe-gpu 0` on both commands, then repeat with `--vram 6G` and fresh report names. Each row covers one warm-up followed by nine measured requests (the three default lines repeated three times, seed 17). Each input produced the same PCM hash across all repeats and configurations.

| Plan | Clients / sessions | First PCM / 200 ms ready (median ms) | Whole per request | Steady | Aggregate | Stalls at 200 ms | Extra VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | 1 / 1 | 265 / 386 | 1.67× | 1.85× | 1.67× | 0/9 | 4,096 |
| 4 GiB | 2 / 2 | 356 / 532 | 1.08× | 1.20× | 2.08× | 2/9 | 4,421 |
| 6 GiB | 1 / 1 | 201 / 307 | 1.86× | 2.09× | 1.86× | 0/9 | 6,057 |
| 6 GiB | 2 / 2 | 311 / 469 | 1.32× | 1.49× | 2.54× | 2/9 | 6,129 |

Extra VRAM is the sampled board peak minus initial board usage. With 6 GiB, two clients delivered 36.50 seconds of audio in 14.37 seconds, compared with 19.60 seconds for one client. The simulated 200 ms playback buffer ran dry on two of the nine requests with two clients.

## Historical base-model measurements

The [README tables](../README.md#benchmarks) use an earlier native build with all 256 experts per layer, Q4_K routed weights and compact Tower. The laptop used a calibrated expert profile. The 4090 held all experts on one GPU. These measurements predate RC2 and do not evaluate SSD mode.

Nine warm requests repeated the default Chinese, Chinese and English lines three times with respective seeds 17, 901 and 17. Temperature was 0.7, top-k 30 and top-p 0.7. The frame cap was 420. Model loading and file output were excluded.

| GPU and OS | Plan | Audio / elapsed (s) | First PCM / 200 ms ready (median ms) | Board peak (MiB) | Peak process RAM (MiB) | Mean CPU cores |
|---|---|---:|---:|---:|---:|---:|
| 4060 Laptop Windows | 4 GiB | 32.32 / 17.25 | 168 / 282 | 4,674 | 18,588 | 7.7 |
| 4060 Laptop Windows | 6 GiB | 32.32 / 15.38 | 163 / 277 | 6,704 | 18,596 | 8.2 |
| 4060 Laptop WSL2 | 4 GiB | 32.32 / 17.68 | 181 / 303 | 4,698 | 18,950 | 9.6 |
| 4060 Laptop WSL2 | 6 GiB | 32.32 / 16.04 | 165 / 278 | 6,726 | 18,957 | 8.9 |
| 4090 Linux | Resident | 32.32 / 4.28 | 33 / 65 | 20,804 | 21,818 | 2.8 |

Board peak includes the desktop and other GPU users. The README subtracts the starting baseline. Sampling can miss brief peaks. Process memory is peak working set on Windows and RSS on Linux. Mean cores divide CPU seconds by process lifetime including setup and teardown. These figures exclude system-wide file cache accounting. The 4060 laptop had 48 GB of RAM.

### What changes with a reference?

One synthetic 71-frame reference was encoded separately. The first request built the prefix. The following three reused it with different target text from the reference.

| Device | Register reference | First PCM on first use | Median first PCM on reuse |
|---|---:|---:|---:|
| 4060 Windows, 4 GiB | 5,128 ms | 3,790 ms | 177 ms |
| 4060 WSL2, 4 GiB | 1,761 ms | 1,400 ms | 191 ms |
| 4090 Linux, resident | 4,310 ms | 1,089 ms | 35 ms |

Register and prime frequently used voices before interactive playback. A single 140-character passage generated 34.04 seconds of audio with a cap of 1,100 frames. On Windows at 4 GiB it took 1,656 ms to first PCM and 1,806 ms to fill the playback buffer. This was one continuous request.

### What changes with two clients?

Six pairs shared a model. Aggregate speed uses each pair's earliest start and latest finish. On the 4090 the pair delivered 10.35× combined while the median first packet took 57 ms. On the 4060 under WSL2 the pair delivered 2.13× combined at 296 ms. For a single listener, use the single-stream results.
