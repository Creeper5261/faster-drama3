# Measuring desktop streaming latency

Run from the repository root on an idle Windows CUDA host with the Python
server dependencies, Playwright, Edge, Node and the matching native library.
Set `PYTHONPATH=python`, `FD3_LIBRARY` to the built library, and make the CUDA
DLLs discoverable. Build the production assets with `npm --prefix webui run build`.
Use a private JSON config outside the checkout containing:

- `model` (GGUF path), `asr` (SenseVoiceSmall directory)
- `audio` (base64 WAV), `original` (its transcript), `text` (one utterance),
  `seed` (integer). Choose a non-silent sample that fits a single context and
  a recording long enough to keep background recognition active through a click.
- `order` (for example `AGFBCDEFGAGFAEDCBAFG`), `output` (new JSONL path).
- Optional `vram_mib` (default 6144), `idle_ms` (default 6000 after response
  completion, at least through playback), `prime` (default false). When true,
  one native frame of a separate short phrase with the same reference is run
  before **each** timed trial, including A. This measures a recently active
  device. Its cost is recorded separately. Never mix these runs with idle trials.
- Optional `fixture` exports the actual speech request including clipped WAV and
  transcript for an independent CLI check. Treat it as private.

Run `python tests/stream_sweep.py CONFIG` and then
`python tests/stream_report.py OUTPUT`. The first full desktop run prepares
the reference and primes the session, and is reported separately in the trace.
The test uses a disposable library, Edge in headless software rendering mode,
one elastic CUDA session, compact tower, 512 positions, fixed seed and live
playback. Automatic voice switching is disabled for repeatability. The test
uses the normal speech handler and Node proxy, without the portable launcher's
engine reconfiguration controls.

| Arm | Timed path |
| --- | --- |
| A | Direct CLI synthesis call through the resident session and PCM callback |
| B | Python speech HTTP endpoint |
| C | Node proxy to B |
| D | Edge fetch and read to EOF via C |
| E | D plus the production PCM parser and Web Audio player |
| F | Compiled workbench click through the last PCM read |
| G | F with active SenseVoice background recognition at click time |

A calls the same `fd3_speak` as the native executable on the same cached
session, including input validation and reference binding, without starting
a new process or writing a WAV. For a standalone cross-check, pass the
exported WAV and its transcript to `faster-drama3 --auto --compact-tower
--vram-mib 6144 --pcm`, copy the exact seed, temperature, top-k, top-p, model
and text, and set `--max-frames` to the trace's `frames`. Repeat `-t` in one
command. Verify reported positions, slots and flags and compare the raw PCM
digest. Consecutive CLI calls have no idle period. Automatic VRAM selection
can reserve extra desktop headroom, so verify the actual placement.

The JSONL clock is monotonic milliseconds. Browser stamps use the midpoint
of the shortest of eight round trips. Each event has a timestamp and byte
count. Native callback, completed socket write, client read and source.start
can have different packet boundaries. The report matches cumulative bytes.
Submit rows also contain audio-context time, scheduled start and playback
rate. First playback is estimated at the scheduled audio-context start,
not measured at the loudspeaker. The minimum lead compares each submission
with the end of its predecessor. The largest native interval includes the
intentional growth of packet sizes. A long interval alone does not imply
a gap.

For each of F and G the gate uses aggregate audio throughput relative to A,
mean onset difference from A, maximum non-native onset overhead (before
native entry plus callback to scheduled start) and count of scheduling gaps.
Thresholds are 98%, 50 ms, 50 ms and zero respectively. The mean difference
includes variation inside CUDA. Inspect individual outliers too. A run with
a different native PCM digest, a retry, missing playback, altered playback
rate or missing ASR overlap is invalid. This single-call test excludes
multi-segment planning and does not cover silent-prefix rejection on short
utterances.

## Local verification

RTX 4060 Laptop, Q4_K, 6144 MiB, one session, 41 slots. One 10.124 s
utterance, 41 native callbacks, identical PCM across paths and standalone
CLI. Each run used order BCDEAFGGFAFAGDECBGAFAGFFGA. For the active run,
the separate one-frame preheat averaged 153 ms, excluded for all arms.

| Active path | n | Mean elapsed ms | Relative throughput | Mean first ms | Max callback to submit ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 6 | 5032.63 | 100% | 339.75 | - |
| B | 2 | 4709.50 | 106.86% | 332.53 | - |
| C | 2 | 5166.76 | 97.40% | 350.28 | - |
| D | 2 | 4748.95 | 105.97% | 322.40 | - |
| E | 2 | 4738.95 | 106.20% | 333.53 | 1.94 |
| F | 6 | 5054.80 | 99.56% | 362.53 | 2.82 |
| G | 6 | 4839.77 | 103.98% | 355.88 | 2.61 |

Two separate six-second idle sweeps gave F/G throughput of 121.71/129.23%
and 96.85/99.12%. The former included three native A calls over eight
seconds. The latter missed the mean onset gate (+89.87/+58.30 ms).
Across both idle sweeps, median elapsed A/F/G was 4920/4957/4971 ms
and median onset was 527/569/540 ms. Treat apparent speedups as variability.
Maximum non-native onset cost for F/G across all three runs was 19.11 ms.
No scheduling gaps were observed, with minimum lead as low as 1.11 ms.
The first uncached long reference took about four seconds to first audio.
These measurements do not establish the cause of earlier audible glitches
or guarantee uninterrupted physical output under different system loads.
