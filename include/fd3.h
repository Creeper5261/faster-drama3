#ifndef FD3_H
#define FD3_H

#include <stdint.h>

#if defined(_WIN32)
# if defined(FD3_BUILD)
#  define FD3_API __declspec(dllexport)
# else
#  define FD3_API __declspec(dllimport)
# endif
#else
# define FD3_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define FD3_ABI_VERSION 1
#define FD3_SAMPLE_RATE 44100
typedef struct fd3_model fd3_model;

enum fd3_result {
    FD3_ERROR = -1, FD3_OK = 0, FD3_LIMIT = 1, FD3_CANCELLED = 2
};
enum fd3_sampling {
    FD3_STANDARD = 0, FD3_ARGMAX = 1, FD3_RAS = 2
};
/* Initialize with fd3_defaults before changing individual fields.
   All text and paths are UTF-8. trace_path is optional and must not exist. */
typedef struct fd3_options {
    uint32_t size;
    uint32_t seed;
    uint32_t max_frames;
    int32_t sampling;
    float temperature;
    int32_t top_k;
    float top_p;
    float epsilon; /* -1 selects default, 0 disables cutoff */
    const char* trace_path;
} fd3_options;

/* Synchronous mono PCM16. The buffer is valid only during the call.
   Return nonzero to continue, zero to cancel. Never throw across the ABI. */
typedef int (*fd3_sink)(const int16_t* samples, uint32_t count, void* context);
FD3_API uint32_t fd3_version(void);
FD3_API int fd3_defaults(fd3_options* options, uint32_t size);
FD3_API fd3_model* fd3_open(const char* path);
/* Eager host memory load, requires a known available RAM budget. */
FD3_API fd3_model* fd3_open_preloaded(const char* path);
/* Static string describing all routed expert weights: Q4_K, Q8_0 or other.
   Returns NULL on error. Does not inspect activations or the speech Tower. */
FD3_API const char* fd3_expert_format(const fd3_model* model);
/* Create a sibling with independent stream state over the same model.
   CUDA requires 40 CPU layers and a warm-up. For a calibrated pool let
   the decoder feed back a generated frame (at least two PCM frames).
   A shorter attempt may be retried. While shared, prompt rows plus
   max_frames cannot exceed the warmed context capacity.
   Siblings may run concurrently and may be closed in either order. Each
   handle admits one operation at a time. Close only an idle handle.
   Keep the same CUDA device current on all participating threads. */
FD3_API fd3_model* fd3_fork(fd3_model* source);
/* For an unpublished automatic CUDA pool only. Check the free space
   needed by all remaining siblings while forking the next one. Initialize
   size before calling. On a live-memory refusal, required_mib includes
   the safety reserve and retry_mib is a smaller whole-pool planning cap
   (zero if no smaller plan fits). Close all attempted lanes before a new
   plan. Other failures leave required_mib zero. Never mutates live plans. */
typedef struct fd3_cuda_pressure {
    uint32_t size;
    uint32_t free_mib;
    uint32_t required_mib;
    uint32_t retry_mib;
} fd3_cuda_pressure;
FD3_API fd3_model* fd3_fork_pool(fd3_model* source, fd3_cuda_pressure* pressure);
/* Nonzero for an idle handle that can accept another request. A failed
   shared decoder must be retired. Does not clear the last error. */
FD3_API int fd3_reusable(const fd3_model* model);
enum { FD3_FP16_TOWER=0, FD3_COMPACT_TOWER=1 };
/* Configure CUDA before speaking, with no concurrent calls. Zero MiB uses
   available memory less a safety reserve. Nonzero MiB bounds the estimated
   plan including sessions, not unrelated allocations or driver memory.
   CPU layers apply to routed experts only. */
FD3_API int fd3_cuda(fd3_model*, uint32_t cpu_layers, uint32_t slots,
                     uint32_t mib, uint32_t compact_tower);
/* Optional scheduling only. With 40 CPU layers, slots 1..256 calibrate
   a frozen GPU subset for every layer on the first generation. */
enum { FD3_CACHE_PREFIX=1, FD3_BATCH_PREFILL=2, FD3_PIPELINE=4, FD3_ASYNC_DAC=8,
       FD3_SHORT_PACKETS=16,
       /* With 40 CPU layers, slots is the mean across the calibrated pool. */
       FD3_ADAPTIVE_SLOTS=32,
       /* Warm the next dense projection in L2 during host expert work.
          Requires 40 CPU layers. Also works with a zero-slot pool. */
       FD3_L2_PREFETCH=64,
       /* Extend the short-packet ramp under concurrent load. Requires
          FD3_SHORT_PACKETS. Keep this setting fixed for exact replay. */
       FD3_PACED_PACKETS=128 };
FD3_API int fd3_cuda_ex(fd3_model*, uint32_t cpu_layers, uint32_t slots,
                       uint32_t mib, uint32_t compact_tower, uint32_t scheduling);
/* Shared, model-scoped CUDA prefix cache in ordinary host memory.
   Counters cover every sibling. bytes and peak_bytes include in-flight
   writes and key storage, excluding allocator overhead. Reset clears all
   counters and entries. Call between requests. Zero disables caching.
   FD3_CACHE_PREFIX must be enabled on each participating CUDA session. */
typedef struct fd3_cache_stats {
    uint32_t size;
    uint32_t entries;
    uint64_t budget_bytes, bytes, peak_bytes;
    uint64_t hits, misses, stores, evictions, skipped;
} fd3_cache_stats;
/* After ordinary CUDA warmup, prepare the text before the first reference
   speaker in the shared prefix LRU. No reference or target is required.
   Pass 0 for just the checkpoint. FD3_ICL_PREFAULT also reads host expert
   and reference encoder pages. Use on ample-RAM hosts without SSD mode. */
enum { FD3_ICL_PREFAULT=1 };
FD3_API int fd3_warmup_icl(fd3_model*, uint32_t flags);
FD3_API int fd3_prefix_cache_reset(fd3_model*, uint32_t budget_mib);
FD3_API int fd3_prefix_cache_stats(const fd3_model*, fd3_cache_stats*);

/* Encode a WAV independently of any live synthesis state. Supply storage
   for capacity_frames * 10 int32_t values, row-major [frames,10]. Returns
   the number of complete frames or 0 on error. The caller owns the result
   and may reuse it across sessions using the same codec. */
#define FD3_MAX_REFERENCE_FRAMES 4096
FD3_API uint32_t fd3_encode_wav(const fd3_model*, const char* path, int32_t* codes,
                                uint32_t capacity_frames);

/* As above, with a borrowed RIFF/WAVE buffer instead of a file path. */
FD3_API uint32_t fd3_encode_wav_memory(const fd3_model*, const uint8_t* wav, uint32_t bytes,
                                       int32_t* codes, uint32_t capacity_frames);

/* Install a complete reference list for subsequent requests. Frames are
   row-major [frames,10], C0 through C9. Strings and codes are copied.
   Pass NULL, 0 to clear. An invalid replacement leaves the old list intact.
   Forked handles inherit the current list and may replace it independently. */
typedef struct fd3_reference {
    const char* transcript;
    const int32_t* codes;
    uint32_t frames;
} fd3_reference;
FD3_API int fd3_set_references(fd3_model*, const fd3_reference*, uint32_t count);

/* Includes installed reference rows and chat text, excludes generated
   frames. Returns zero on error. */
FD3_API uint32_t fd3_prompt_rows(const fd3_model*, const char* text);

/* Zero-initialize, set size to sizeof(fd3_cuda_plan), specify the maximum
   combined prompt rows and generated frames per session, maximum live
   session count and tower format. A zero budget uses the current free device
   memory minus a safety margin. The last four fields are outputs. */
typedef struct fd3_cuda_plan {
    uint32_t size;
    uint32_t positions; /* rounded up to a multiple of 128 on success */
    uint32_t sessions;
    uint32_t vram_mib;
    uint32_t tower;
    uint32_t slots;
    uint32_t scheduling;
    uint32_t free_mib;
    uint32_t estimated_mib;
} fd3_cuda_plan;

/* Configure a fresh handle for a frozen expert pool. Precision never
   changes automatically. Warm up once before forking. An engine with
   a fixed plan rejects requests exceeding its configured context. */
FD3_API int fd3_cuda_auto(fd3_model*, fd3_cuda_plan*);
/* Opt-in feedback controls. A zero mask selects the original plan.
   Playback estimates a continuous clock with 200 ms of initial credit. */
enum { FD3_PLAYBACK=256, FD3_OBSERVE=512, FD3_BALANCE=1024, FD3_GUARD_L2=2048, FD3_KV_LEASE=4096,
       /* Retain unreferenced text prompts in the bounded host cache.
          Sampling and decoding always run again. */
       FD3_CACHE_TEXT=8192,
       /* Opt-in desktop plan. Start with one lane, permit up to eight via
          fd3_fork subject to the budget and current device headroom. */
       FD3_ELASTIC=16384, FD3_UNIFORM_SLOTS=32768, FD3_TIME_EXPERTS=65536 };
/* Additional per-lane allowance for an existing automatic plan. */
FD3_API uint32_t fd3_sibling_mib(uint32_t positions);
/* KV leases are restricted to a single session. They borrow unused
   attention rows for expert weights until the live history reaches them. */
FD3_API int fd3_cuda_auto_ex(fd3_model*, fd3_cuda_plan*, uint32_t feedback);

/* Idle warmed lane. 0 configure, 1 capture next split routes, 2 replay
 * captured host work (returns ms), 3 clear, 4/5 captured host/join ms,
 * 6 GPU ms (TIME_EXPERTS), 7..15 force a BALANCE cap of 0..8,
 * 16 restore feedback, 17 count GPU ranks, 18 sampled layers. Config is decode, prefill,
 * spins, adaptive, physical, fused, QoS, active lanes. */
FD3_API int fd3_cuda_tune(fd3_model*, unsigned op, const uint32_t* config, uint32_t length, double* value);
/* Optional layer-major top-8 counts [40][256] from a matching model.
 * Copies the table after placement and before warmup. Changes residency
 * ranking only. The plan and live calibration still determine layer quotas. */
FD3_API int fd3_cuda_expert_profile(fd3_model*, const uint32_t* counts, uint32_t length);

/* One call per utterance. Use the same handle for consecutive calls.
   The caller owns options and context and must keep the handle alive. */
FD3_API int fd3_speak(const fd3_model* model, const char* text,
                      const fd3_options* options, fd3_sink sink, void* context);
/* Like fd3_speak, but replace the references with this text and its generated
   codes on nonempty EOS. Limits, errors and cancellation leave them intact. */
FD3_API int fd3_speak_and_reference(fd3_model* model, const char* text,
                                    const fd3_options* options, fd3_sink sink, void* context);
FD3_API void fd3_close(fd3_model* model);
/* Thread-local, valid until the next API operation on this thread. */
FD3_API const char* fd3_error(void);

#ifdef __cplusplus
}
#endif
#endif
