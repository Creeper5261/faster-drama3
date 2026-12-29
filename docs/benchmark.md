# Measuring speech generation

[Performance overview](performance.md) · [Published results](../README.md#benchmarks) · [Runtime settings](runtime.md)

## Run a local check

Use the Python environment from [Quick start](../README.md#quick-start). With the wheel installed and `drama-3` registered, extract the [main branch ZIP](https://github.com/Creeper5261/faster-drama3/archive/refs/heads/main.zip) and open a terminal in its root. Run either command, or run both in sequence on an idle GPU.

```sh
python bench/community.py
python bench/community.py --sessions 2 --clients 2 --community fd3-bench-dual.md
```

The first command writes **`fd3-bench.md`** for one stream. The second measures two simultaneous clients sharing one model and one 4 GiB budget. Each command starts its own local server and closes it afterwards. Use a fresh filename on each run. To use a GGUF without registering it, append `-m "model.gguf"` with your own file path.

The [launcher](../bench/community.py) uses the checkout's Python client and the installed wheel's native library. It works with RC4 without a compiler or a separate server. The RC4 wheel and Windows ZIP predate the `--community` flag. If `fd3 bench --help` already lists it, the equivalent single-stream command works from any writable directory.

```sh
fd3 bench -m drama-3 --vram 4G --compact-tower --positions 512 --brief --community fd3-bench.md
```

### Share a result

1. Open the Markdown file and review the hardware, driver, RAM, sampled model and library fingerprints, and measurements. The command only saves files locally.
2. [Open a benchmark issue](https://github.com/Creeper5261/faster-drama3/issues/new?title=%5BBench%5D%20). Use a title such as `[Bench] RTX 5070 · Windows · 4 GiB`. Paste the full Markdown directly into the issue body so the tables render. Include both reports in one issue if you tested two configurations.
3. Mention the installation method, any non-default flags and relevant conditions such as battery power, other GPU loads or a WSL-mounted Windows drive. For a source build, include the commit if known. Keep local paths, credentials, recordings, weights and raw JSON private.

If a hardware reading shows `n/a`, add it manually if known. If a run fails, include the last error and the command with personal paths removed. For a budget failure, include the session count and any free/required MiB the error reports. A failed run has no throughput score.

### What the default run measures

The `--community` option enables `--phases`. The [client](../python/faster_drama3/_benchmark.py) runs 13 local HTTP requests on one pool with compact Tower, 512 positions, the default voice, seed 17, temperature 0.7, top-k 30 and top-p 0.7. The `bilingual-v1` workload has two Chinese lines and one English line.

| Phase | Default requests | What to look at |
|---|---:|---|
| Cold | 1 | Time from runtime start to first PCM and 200 ms of buffered audio, including model loading and calibration |
| Warm | 6 | Two passes over all three lines, including the first use of lines two and three |
| Hot | 6 | The same two passes again on the resident pool, with no intervening restart |

Cold leaves the OS file cache intact. Its wall time and aggregate rate include startup. The table's first PCM, ready and whole-request metrics start at the HTTP request. Read the separate **From start** line for the full wait. Each request must reach EOS, and repeated inputs must produce matching PCM hashes within the run.

| To change the run | Option |
|---|---|
| Test another GPU budget | `--vram 6G --community fd3-bench-6g.md` |
| Collect nine requests in each of Warm and Hot | `--repeat 3` |
| Replace the three standard lines | Repeat `-t "Your own line."` for each input. The report labels this workload custom. |
| Monitor a particular board | `--observe-gpu 0` selects the physical monitoring index. It does not select the CUDA execution device. |
| Save a private diagnostic trace | `--report fd3-bench-local.json` adds packet timings, PCM hashes and resource samples. Use a different filename from the Markdown report. |

With the direct CLI, `--phases` also works without a Markdown file. Phased measurements need a private `-m` runtime that stays resident. Use the classic check below for a running server.

## Reading the report

For a single listener, start with **Ready** and **Stalled**. For a queue of jobs, compare **Aggregate** at the same concurrency. A 4× aggregate rate for two clients describes their combined output.

| Column | JSON field | Calculation |
|---|---|---|
| First PCM | `first_ms` | Request start to first nonempty PCM packet |
| Ready | `ready_ms` | Time to accumulate 8,820 samples (200 ms), or completion for a shorter clip |
| Whole | `whole_x` | Total audio duration divided by summed request times, including queueing |
| Steady | `steady_x` | Audio after each first packet divided by summed first-to-last packet intervals. Unavailable if any clip has only one packet |
| Aggregate | `throughput_x` | Total audio duration divided by elapsed wall time across all clients in that phase |
| Stalled | `stalled_requests` | Requests that would exhaust a simulated 200 ms playback buffer |

The [playback calculation](../python/faster_drama3/_playback.py) runs at 44.1 kHz and excludes the output device. At six or nine requests, nearest-rank P95 is the slowest observation.

**GPU budget.** Compare the requested limit, effective cap and plan estimate with the sampled board delta. After the first session calibrates, the pool can make up to two more attempts with fewer expert slots to admit the remaining sessions. It keeps the session count, context and Tower precision. Retries count towards startup. A current native library reports free MiB and the requirement including reserve. The RC4 library only reports refusal, so those readings are unavailable.

**Resources.** Sampling runs about every 200 ms and can miss short spikes. CPU and resident memory cover the process. Available RAM and disk reads are system-wide. Board delta is the sampled peak minus usage before loading, including changes from other apps. The client detects a single GPU with `nvidia-smi`. Missing readings appear as `n/a`. WSL reports guest RAM.

### WSL 2 and model location

A slower Cold run is common when WSL 2 reads a GGUF from a mounted Windows drive. By default, [FD3 memory-maps the model](../src/model.cpp). When a mapped page is missing from the Linux file cache, WSL must request the data from Windows through the shared filesystem, even if the host already has it in memory. A switch to previously unused experts can trigger more reads. With enough RAM, cached pages can serve later requests directly. Under memory pressure, evicted pages may need to be read again.

To isolate this cost, keep the same WSL 2 environment, GGUF and settings. Compare a Windows mount (often `9p`) with the Linux filesystem (usually `ext4`). Use separate report names and repeat in reverse order to check cache effects. Compare startup and time to first PCM from launch, then compare Hot steady speed and stalls. A large startup gap with similar Hot speed points to loading overhead. Guest disk counters can miss Windows-side reads, even when the report shows zero. Run `findmnt -n -o FSTYPE -T model.gguf` with your GGUF path and share just the filesystem type.

[Microsoft's WSL filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems) recommends keeping files on the same operating system as the tools that read them.

## Classic check and RC4

Without `--phases` or `--community`, `fd3 bench` times one warm-up separately and reports the remaining requests as one group. Its default text differs from `bilingual-v1`. Keep these results separate from the three-phase reports. For an existing server, use `fd3 bench --port 8000 --brief` with the server's port.

The Windows RC4 ZIP also supports dragging a GGUF onto `bin\fd3-bench.cmd`. To reproduce the classic checks used in the desktop measurements below, run these commands from `bin` after setup with fresh filenames.

```powershell
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --repeat 3 --observe-gpu 0 --brief --report single.json
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --sessions 2 --clients 2 --repeat 3 --brief --report paired.json
```

## Q4_K and Q8_0 routed experts

On an RTX 4060 Laptop, Q8_0 kept up with one listener. Two simultaneous Q8_0 requests could exhaust a 200 ms playback buffer, even at a 6 GiB GPU budget. Both formats retain all 256 routed experts per layer and select eight per token.

| OS | GPU budget | Experts | Single whole | Single steady | Single first PCM¹ | Two combined | Two first PCM¹ | Two stalled² |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Windows | 4 GiB | Q4_K | 1.99× | 2.19× | 143 ms | 2.27× | 247 ms | 0/12 |
| Windows | 4 GiB | Q8_0 | 1.37× | 1.54× | 205 ms | 1.61× | 349 ms | 12/12 |
| Windows | 6 GiB | Q4_K | 2.15× | 2.37× | 142 ms | 2.46× | 230 ms | 0/12 |
| Windows | 6 GiB | Q8_0 | 1.53× | 1.73× | 209 ms | 1.83× | 325 ms | 8/12 |
| WSL2 | 4 GiB | Q4_K | 1.78× | 1.95× | 155 ms | 2.07× | 272 ms | 0/12 |
| WSL2 | 4 GiB | Q8_0 | 1.30× | 1.45× | 215 ms | 1.56× | 372 ms | 12/12 |
| WSL2 | 6 GiB | Q4_K | 1.79× | 1.97× | 166 ms | 2.23× | 254 ms | 0/12 |
| WSL2 | 6 GiB | Q8_0 | 1.45× | 1.62× | 199 ms | 1.77× | 351 ms | 8/12 |

¹ Median time to the first PCM packet. ² Requests that ran out of buffered audio at least once with a 200 ms startup buffer. The table covers the Hot phase only. No single-stream request stalled in Hot. During Warm, 2 of 12 single-stream requests stalled in two configurations (Windows Q8_0 and WSL2 Q4_K, both at 4 GiB).

Each configuration ran once on the same laptop (Core i7-13650HX, 48 GB DDR5-4800, RTX 4060 Laptop 8 GB, driver 617.42). Both formats used the same runtime (`6eee1e8`), base checkpoint, compact Tower, 15-bit expert activations and default calibration. Each run started a fresh process with the OS file cache intact. One Cold request preceded four passes each in Warm and Hot over `bilingual-v1`.

All 400 requests reached EOS. On each OS, PCM and packet lengths matched across repeats, GPU budgets and concurrency levels for each format and input. The two formats produced different durations, so each rate uses its own delivered audio. These timings do not measure audio quality.

With two sessions, the planner reserved an average of 8 and 38 GPU slots per layer at 4 and 6 GiB for Q4_K, versus 4 and 20 for Q8_0. Peak process RSS in Hot was 18.2 GiB for Q4_K and 30.0 GiB for Q8_0 on Windows, and 18.5 and 30.3 GiB on WSL2. These are observations for three short prompts. A wider variety of inputs may touch more expert pages.

### RTX 4090 with a 22 GiB budget

| Experts | Single whole | Single steady | Single first PCM | Two combined | Two first PCM | Two stalled |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K | 7.39× | 8.13× | 39 ms | 10.50× | 48 ms | 0/12 |
| Q8_0 | 4.12× | 4.82× | 96 ms | 5.36× | 160 ms | 0/12 |

At the same budget, Q4_K held all 256 experts per layer on the GPU. Q8_0 had room for an average of 148 per layer with one session and 147 with two. The CPU handled the remaining routes. In the single-stream Hot phase, CPU use averaged 1.79 cores with Q4_K and 10.71 with Q8_0. The difference in speed includes that change in placement.

This Linux run used an RTX 4090, two Xeon Silver 4316 CPUs and 256 GB of RAM. The CLI used the same bilingual prompts, seed, sampling defaults and compact Tower as the laptop comparison. We ran one pass of the three phases per configuration, 100 requests in total. Each model was staged in RAM and verified against its published SHA-256 before loading. Staging and model loading are excluded from the Hot numbers. Within each format, repeated requests and both session counts matched in PCM and packet lengths. Neither format stalled during Hot.

### Reproduce the expert comparison

To reproduce, [build the current CLI and native runtime together](runtime.md#q8_0-routed-experts). Run `fd3 model pull` and `fd3 model pull drama-3-q8`. For each command below, switch between `-m drama-3` and `-m drama-3-q8` and among `--vram 4G`, `--vram 6G` and `--vram 22G` according to the device. The brief and community reports include the expert format read from all 120 routed projections. In JSON look for `summary.placement.expert_format`. Older libraries omit the label or return `null`.

```sh
fd3 bench -m drama-3-q8 --vram 4G --compact-tower --positions 512 --sessions 1 --clients 1 --repeat 4 --seed 17 --phases --brief
fd3 bench -m drama-3-q8 --vram 4G --compact-tower --positions 512 --sessions 2 --clients 2 --repeat 4 --seed 17 --phases --brief
```

## Windows measurements on a desktop RTX 5070

The initial runs used the Windows x64 CUDA 13 package for [v0.1.0-rc.1](https://github.com/Creeper5261/faster-drama3/tree/v0.1.0-rc.1) with `drama-3-backbone-8bit-experts-Q4_K_S.gguf` (SHA-256 prefix `4ffc1028e013`). The package reports build `434924f8`. SSD mode was off.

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

At 512 positions the [RC4 fork check](https://github.com/Creeper5261/faster-drama3/blob/v0.1.0-rc.4/src/session.cpp#L413-L427) needs 206 MiB plus a [384 MiB reserve](https://github.com/Creeper5261/faster-drama3/blob/v0.1.0-rc.4/src/session.cpp#L313-L343). In two additional SDK launches, `cudaMemGetInfo` returned 530 and 514 MiB immediately before the second fork. Both failed. Separate initialization probes failed at 525 MiB and succeeded twice at 636 MiB. The 9.75 GiB (9,984 MiB) control used 95 slots and the probe showed 880 MiB free. The reserve was unchanged.

I also reran RC1 with the current memory configuration. The table compares single-client steady rates.

| Budget | Lines warmed | RC1, 2667 MT/s | RC1, 3200 MT/s | RC4, 3200 MT/s |
|---:|---:|---:|---:|---:|
| 4 GiB | 1 | 1.85× | 2.59× | 2.63× |
| 4 GiB | 3 | 2.20× | 2.67× | 2.67× |
| 6 GiB | 1 | 2.31× | 3.16× | 2.99× |
| 6 GiB | 3 | 2.60× | 3.15× | 3.20× |

The earlier RC1 checks reached 397 MiB of available host RAM. The minimum across the four RC1 repeats was 2,587 MiB. Memory pressure, the OS cache and background load also changed. These observations cannot separate a DRAM speed effect from those other changes. Each cell is a single nine-call sweep.

## Historical base-model measurements

The historical single-stream results in the [README](../README.md#benchmarks) use an earlier native build with all 256 experts per layer, Q4_K routed weights and compact Tower. The laptop used a calibrated expert profile. The 4090 held all experts on one GPU. These measurements predate RC2 and do not evaluate SSD mode.

Nine warm requests repeated two Chinese lines and one English line three times with respective seeds 17, 901 and 17. Temperature was 0.7, top-k 30 and top-p 0.7. The frame cap was 420. Model loading and file output were excluded.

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
