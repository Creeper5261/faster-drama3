# How faster-drama3 streams speech

[Benchmarks](benchmark.md) · [Runtime settings](runtime.md) · [Stream PCM from C](streaming.md)

On a laptop, the goal is to finish each frame quickly with limited GPU memory. On a server, several requests can also share a GPU execution step. The [benchmark tables](../README.md#benchmarks) measure these separately. The 4060 Laptop result is the steady rate of one stream. The 4090 result sums the audio delivered to eight clients over the same wall-clock interval.

The largest part of the model is a bank of routed experts. The GPU only needs to hold a subset of those weights because the CPU can execute the rest. The time to produce the next audio frame depends on which experts the model selects and how quickly the two devices can combine their results.

## What one frame costs

Each of the 40 backbone layers scores 256 experts and selects eight. The selection can change on every frame. Each expert has gate and up matrices of 512 × 2,048 elements and a down matrix of 2,048 × 512. With Q4_K, each block of 256 weights takes 144 bytes including metadata.

| Routed weights | Count | Logical size |
|---|---:|---:|
| One expert | 3,145,728 weights | 1.6875 MiB |
| All layers | 10,240 experts | 16.875 GiB |
| One decode step | 320 expert calls | 540 MiB |

The last row assumes one read per selected weight. It does not measure DRAM or PCIe traffic. The 1-in-32 ratio applies only to routed weights. Dense projections, attention, recurrent state, shared experts, speech synthesis and waveform decoding still consume time.

## Where the work happens

In the hybrid plan, [placement](../src/hot_layout.hpp) allocates GPU slots across layers. The [expert executor](../src/experts.cu) runs resident experts on the GPU and nonresident experts on the CPU. A 2,048-element FP32 activation takes 8 KiB. Exchanging activations, routing information and results lets the CPU use a cold expert without first uploading its weight matrices.

With calibrated placement, the planner ranks experts by call count across all 40 layers. A layer with a few dominant experts can give up slots to one with a broader working set. The placement stays fixed during generation. Routing still selects from all 256 experts at each step.

Two optional memory controls address different limits.

- **GPU memory.** The [compact Tower](../src/cuda_speech.cu) packs internal FP16 projection weights into signed 8-bit groups of 128 with one FP32 scale per group. The nine acoustic output heads stay in FP16. Changing Tower precision can change sampled codes.
- **Host memory.** On Windows, the [single-session SSD cache](../README.md#optional-low-memory-mode) limits retained expert data. A miss can require a disk read. The published laptop benchmark used the normal memory-mapped path with SSD mode off.

The next layer waits for both paths. Moving another expert onto the GPU helps most when it shortens the slower path. Once the GPU is busy, a higher cache hit rate can leave frame time unchanged. Check whole-request time and playback stalls when increasing the budget.

## Why ten audio codes need one backbone pass

The [speech head](../src/cuda_speech.cu) scores 4,096 semantic codes and EOS for C0. The Tower generates C1 through C9. Once C0 and C1 are known, the next backbone input is available. With pipelining enabled, the [session](../src/session.cpp) prioritizes the initial packets, then overlaps work when another frame fits.

```text
C0, C1 of frame t
  ├─ Backbone for t+1 ─────────────────┐
  └─ Tower finishes C2…C9 for t ───────┴─ next sampling step
                  └─ complete frame t → ordered DAC → PCM
```

The dependency is explicit in `CudaSpeech::feedback`. It adds the semantic embedding for C0 to the acoustic embedding for C1 and scales the sum by 1/√2. The resulting 2,048 values are the entire feedback vector. This lets the backbone start with exact inputs, without guessing future codes or rolling back state.

The CUDA pipeline runs the first three frames serially to prioritize first audio. From frame index 3 onward, it overlaps the two branches when another frame fits within the limit. The session joins them before sampling again. With asynchronous waveform decoding enabled, the DAC can consume completed frames while generation continues. Only the overlapping portion saves time, and both branches still compete for GPU resources.

Each frame represents 2,048 samples at 44,100 Hz, or 46.44 ms. Sustaining 2× playback speed requires averaging 23.22 ms per frame after startup. A long prompt or a new reference can still delay the first sound. The [benchmark guide](benchmark.md) separates those costs.

## How a new reference reaches the first packet

Prefill runs the reference transcript, audio codes and target text through the model. Its cost grows with the number of input positions. A single request already has enough work to share expert weights across positions.

With all 40 layers resident, the [backbone](../src/cuda_backbone.cu) fills tiles of up to 32 positions. In Q4_K tiles of at least 16 positions, the [expert kernels](../src/experts.cu) pair positions routed to the same expert. Each pair reads a weight once and accumulates two independent dot products. An unpaired position takes the single-input path. Both paths preserve the original top-eight order, and the recurrent and attention updates stay causal.

For each Q4_K pair, 16 threads compute one output row. The activation packer puts the four groups read by each thread next to one another. This allows vector loads while keeping the same integer products and eight-lane floating-point reduction.

The [Tower](../src/cuda_speech.cu) needs the final layer’s keys and values for later frames. It skips the other 8,192 projection rows in that layer during prefill. During decode, one transfer supplies the five C0-conditioned embeddings for layers 0–4. Each layer normalizes its own embedding with its own weights.

For large prefix snapshots, the [cache](../src/prefix_cache.hpp) can touch the destination pages while the GPU runs prefill. The snapshot becomes visible only after both the backbone and the Tower have saved their state.

When comparing streaming services, count samples from request submission. At 44.1 kHz the first 2,048 samples cover 46.44 ms of speech. A service that buffers four frames delivers 8,192 samples in its first packet. Compare time to the same sample count and separate new references from cache hits.

## What changes when a speaker reads another line

A reference has two reusable forms. Encoded audio codes save WAV encoding. A [prefix snapshot](../src/prefix_cache.hpp) also saves the work of running the reference and transcript through the model.

1. On a miss, the [session](../src/session.cpp) processes the shared prompt up to the target text boundary. It saves the backbone’s recurrent state and attention history, plus the Tower’s attention history, in host memory.
2. Another request with the same prefix can reuse that computation, even if it arrives while the first request is building the entry. The owning model scopes the cache. Matching includes prompt tokens, audio codes and execution format.
3. On a hit, the session restores the snapshot and processes the new text. Generated audio history and sampler state stay private to the request. Eviction means the next use must rebuild the prefix.

This mainly reduces time to first audio. Each new line still needs its own decode steps.

## How one GPU serves multiple streams

Sharing weights works even on a hybrid laptop. Each stream has its own position, recurrent state, attention history and sampler. A second stream adds session memory and competes for compute, so doubling the stream count rarely doubles throughput.

With all 40 layers resident on the GPU, `FD3_DECODE_BATCH=8` lets the [CUDA backbone](../src/cuda_backbone.cu) combine up to eight ready positions from different sessions. One or two active decoders bypass batching. With three or more, the [queue](../src/ready_batch.hpp) takes the rows already waiting when the executor becomes available. It never waits to fill a batch.

A row carries its own history pointer and position. A shared CUDA graph runs the grouped backbone work, while each session continues sampling its own codes. This lets requests of different lengths join and leave independently. A burst can still increase queueing time before the first PCM packet. For interactive workloads, compare first-packet latency alongside aggregate throughput.
