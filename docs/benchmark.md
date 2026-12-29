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

## Windows measurements on a desktop RTX 5070

The initial runs used the Windows x64 CUDA 13 package from [v0.1.0-rc.1](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.0-rc.1) with `drama-3-backbone-8bit-experts-Q4_K_S.gguf` (SHA-256 prefix `4ffc1028e013`). The package reports build `434924f8`. SSD mode was off.

| Component | Test system |
|---|---|
| GPU | GeForce RTX 5070, 12 GB (12,227 MiB reported), 250 W limit, PCIe 4.0 ×16 under load |
| CPU | Core i5-14600KF, 6 performance and 8 efficiency cores, 20 threads, 24 MiB L3 |
| Board and RAM | MSI B760M GAMING PLUS WIFI DDR4 II, 2 × 16 GiB DDR4 in A2/B2 at 2,667 MT/s |
| Model storage | Samsung SSD 990 EVO Plus 2 TB, NVMe |
| Software | Windows 11 build 26300, Balanced power plan, NVIDIA driver 621.24 |

### RC1 local HTTP

Run the two local checks above with `--observe-gpu 0` on both commands, then repeat with `--vram 6G` and fresh report names. Each row covers one warm-up followed by nine measured requests (the three default lines repeated three times, seed 17). Each input produced the same PCM hash across all repeats and configurations.

| Plan | Clients / sessions | First PCM / 200 ms ready (median ms) | Whole per request | Steady | Aggregate | Stalls at 200 ms | Extra VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | 1 / 1 | 265 / 386 | 1.67× | 1.85× | 1.67× | 0/9 | 4,096 |
| 4 GiB | 2 / 2 | 356 / 532 | 1.08× | 1.20× | 2.08× | 2/9 | 4,421 |
| 6 GiB | 1 / 1 | 201 / 307 | 1.86× | 2.09× | 1.86× | 0/9 | 6,057 |
| 6 GiB | 2 / 2 | 311 / 469 | 1.32× | 1.49× | 2.54× | 2/9 | 6,129 |

Extra VRAM is the sampled board peak minus initial board usage. With 6 GiB, two clients delivered 36.50 seconds of audio in 14.37 seconds, compared with 19.60 seconds for one client. The simulated 200 ms playback buffer ran dry on two of the nine requests with two clients.

### RC1 single-session warm-up check

The [historical laptop results](#historical-base-model-measurements) used native generation with a different seed schedule. To explore the gap, I timed synchronous `pool.speak` calls in a fresh RC1 process per row. I used the [three-line workload](../bench/session_sweep.py) with seeds 17, 901 and 17, the sampling settings below, compact Tower, 512 positions, one session and the default voice. I used the SDK's default expert placement warm-up without an external profile.

Before timing the same nine calls, I either generated line 1 once or generated lines 1, 2 and 3 once each. All four runs produced 34.13 seconds of measured audio and identical per-line PCM hashes. The last column includes the untimed warm-up calls. All columns exclude model startup.

| Plan | Lines warmed | First PCM (median ms) | First 3 | Last 6 | All 9 | Timed calls (s) | Warm-up + timed (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 GiB | 1 | 224 | 1.49× | 1.77× | 1.67× | 20.49 | 24.45 |
| 6 GiB | 1 | 186 | 1.54× | 2.45× | 2.05× | 16.66 | 20.77 |
| 4 GiB | 1, 2, 3 | 194 | 1.96× | 2.04× | 2.01× | 16.96 | 27.64 |
| 6 GiB | 1, 2, 3 | 181 | 2.07× | 2.49× | 2.33× | 14.66 | 26.75 |

At 6 GiB, warming all three inputs cut the nine measured calls by 1.99 seconds but added 5.98 seconds to the batch including warm-up. This check measures reuse of known prompts. Each configuration ran once, with a shared OS file cache. The historical laptop used a calibrated profile and generated 32.32 seconds. Its exact build and profile were unavailable for this check, so the figures cannot isolate GPU performance.

### RC4 follow-up at DDR4-3200

The same desktop now reported 3,200 MT/s on both DIMMs. The driver, GGUF, and 512-position compact Tower settings were unchanged. I used the Windows CUDA 13 wheel from [RC4](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.0-rc.4). Each completed SDK launch created a fresh pool and ran zero, one or three extra serial requests before timing nine calls with the per-line seeds above. The SDK still performed its internal calibration. Windows file caching was shared across launches.

The three speed columns use **steady rate** for one client and **aggregate throughput** for two. The remaining columns describe the three-line warm-up. Stalls count requests that exhausted a simulated 200 ms buffer.

| Clients | Budget | No extra warm-up | One line | Three lines | Median first PCM (ms) | Stalls | Median GPU use | Min free VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 GiB | 1.92× | 2.63× | 2.67× | 152 | 0/9 | 51% | 6314 |
| 1 | 6 GiB | 3.07× | 2.99× | 3.20× | 137 | 0/9 | 60% | 4292 |
| 1 | 8 GiB | 3.37× | 3.52× | 3.57× | 122 | 0/9 | 66% | 2153 |
| 1 | 10 GiB | 3.73× | 3.89× | 3.81× | 111 | 0/9 | 73% | 165 |
| 2 | 4 GiB | 2.85× | 2.94× | 2.85× | 256 | 0/9 | 62% | 6230 |
| 2 | 6 GiB | 3.42× | 3.53× | 3.63× | 217 | 0/9 | 74% | 4246 |
| 2 | 8 GiB | 4.09× | 4.18× | 4.26× | 186 | 0/9 | 82% | 2289 |
| 2 | 9.75 GiB | 4.43× | 4.64× | 4.76× | 164 | 0/9 | 86% | 637 |

The first 4 GiB run was the first model load of this sweep. From pool creation to first PCM it took 17.84 s. A fresh process repeating that zero-warm-up test later took 4.56 s and measured 2.57× steady. The original observation stays in the table.

The 10 GiB two-session plan selected 99 slots and estimated 10,206 MiB. Only one of ten ordinary SDK launches created both sessions. That run warmed one line and reached 4.51× combined with 0/9 stalls. The other nine failed **before** application warm-up, so there is no zero- or three-line rate at this budget. The first CLI run succeeded at 4.60× combined. A later CLI run at the same cap also failed to create the second session.

At 512 positions the [fork check](../src/session.cpp#L413-L427) needs 206 MiB plus a [384 MiB reserve](../src/session.cpp#L313-L343). In two additional SDK launches, `cudaMemGetInfo` returned 530 and 514 MiB immediately before the second fork. Both failed. Separate initialization probes failed at 525 MiB and succeeded twice at 636 MiB. The 9.75 GiB (9,984 MiB) control used 95 slots and the probe showed 880 MiB free. The reserve was unchanged.

I also reran RC1 with the current memory configuration. The table compares single-client steady rates.

| Budget | Lines warmed | RC1, 2667 MT/s | RC1, 3200 MT/s | RC4, 3200 MT/s |
|---:|---:|---:|---:|---:|
| 4 GiB | 1 | 1.85× | 2.59× | 2.63× |
| 4 GiB | 3 | 2.20× | 2.67× | 2.67× |
| 6 GiB | 1 | 2.31× | 3.16× | 2.99× |
| 6 GiB | 3 | 2.60× | 3.15× | 3.20× |

The earlier RC1 checks reached 397 MiB of available host RAM. The minimum across the four RC1 repeats was 2,587 MiB. Memory pressure, the OS cache and background load also changed. These observations cannot separate a DRAM speed effect from those other changes. Each cell is a single nine-call sweep.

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
