# How Drama-3 runs on a laptop GPU

[Benchmarks](benchmark.md) · [Runtime settings](runtime.md) · [Stream PCM from C](streaming.md)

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

The next layer waits for both paths. Moving another expert onto the GPU helps most when it shortens the slower path. Once the GPU is busy, a higher cache hit rate can leave frame time unchanged. Check whole-request time and playback stalls when increasing the budget.

## Why ten audio codes need one backbone pass

The [speech head](../src/cuda_speech.cu) scores 4,096 semantic codes and EOS for C0. The Tower generates C1 through C9. Once C0 and C1 are known, the next backbone input is available. With pipelining enabled, the [session](../src/session.cpp) prioritizes the initial packets, then overlaps work when another frame fits.

```text
C0, C1 of frame t
  ├─ Backbone for t+1 ─────────────────┐
  └─ Tower finishes C2…C9 for t ───────┴─ next sampling step
                  └─ complete frame t → ordered DAC → PCM
```

Each frame represents 2,048 samples at 44,100 Hz, or 46.44 ms. Sustaining 2× playback speed requires averaging 23.22 ms per frame after startup. A long prompt or a new reference can still delay the first sound. The [benchmark guide](benchmark.md) separates those costs.
