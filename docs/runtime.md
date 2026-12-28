# Choosing a runtime configuration

[First run](../README.md#quick-start-on-windows) · [Benchmarks](benchmark.md) · [C streaming](streaming.md)

Start with one session. A larger VRAM budget lets the planner keep more routed experts on the GPU. Leave headroom for the display, other models and changes in their workloads. An application can fail to allocate memory even if its estimated plan fits.

| Workload | Start with | Check next |
|---|---|---|
| Interactive speech | 4 GiB, compact Tower, one session | First PCM and playback stalls |
| Long narration | Increase positions or split on sentence boundaries | Prompt length, EOS and first-packet delay |
| Recurring characters | Keep one server running and reuse a registered voice | First use and cached requests separately |
| Two clients | Two sessions and enough context for both | Aggregate throughput and per-client latency |

## One request

The [CLI](../src/main.cpp) and [Python bindings](../python/faster_drama3/_native.py) call the same [C API](../include/fd3.h). The server manages request admission and voice selection. The native session builds the prompt, runs the backbone and Tower, and decodes audio into PCM packets.

A reference adds encoded audio and its transcript to the prompt. The first use computes a prefix. Reusing that prefix saves work when the target line changes. A new reference needs its own state. Keep the process alive across lines to benefit from reuse.

## Plan for the prompt as well as the output

The context limit covers prompt rows and generated frames together. At 44.1 kHz, 30 seconds of audio takes about 646 frames before allowing for the prompt. A 512-position session cannot fit that request. Leave extra room for references and termination. A frame limit can truncate a line even when memory is available.

The [automatic plan](../include/fd3.h) sizes the expert pool after accounting for session state and working buffers. A shared pool avoids duplicating model weights. Each active session still needs its own recurrent and attention state. Changing the Tower representation is a separate precision choice. Keep it fixed for comparisons.

## When system memory is tight

Windows RC2 supports a [single-session SSD mode](../README.md#optional-low-memory-mode) using the original mapped GGUF. It tracks selected expert rows and asks Windows to release colder pages. File cache, non-expert tensors, decoding state and other applications remain outside that budget. Expect extra reads on a cold start.

The example uses a 9 GiB expert target. Test with the actual desktop workload and compare first use, repeated lines and stalls. The published laptop benchmarks used 48 GB of RAM. They do not establish a minimum RAM requirement or a throughput guarantee for a 16 GB machine.
