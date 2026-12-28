#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

namespace fd3::gpu {
// 256 threads. Tower normalization and softmax depend on this reduction tree.
template<bool maximum = false>
__device__ inline float reduce(float value) {
    __shared__ float scratch[8];
    int lane = threadIdx.x % 32;
    for (int delta = 16; delta; delta /= 2) {
        float v = __shfl_down_sync(0xffffffff, value, delta);
        value = maximum ? fmaxf(value, v) : value + v;
    }
    if (!lane) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    float out = lane < 8 ? scratch[lane] : (maximum ? -CUDART_INF_F : 0.f);
    for (int delta = 4; delta; delta /= 2) {
        float v = __shfl_xor_sync(0xffffffff, out, delta);
        out = maximum ? fmaxf(out, v) : out + v;
    }
    __syncthreads();
    return __shfl_sync(0xffffffff, out, 0);
}

// Sixteen query heads share two KV heads. Backbone interleaves each query
// with its gate. The speech tower stores all queries and then all gates.
struct DecodeRow {
    float* history;
    int position;
};
struct AttentionRows {
    const float* q;
    const float* kv;
    float* scores;
    float* output;
    const int* position;
    int start, pitch, input_stride, output_stride;
    const DecodeRow* batch=nullptr;
    size_t offset=0;
    __device__ const float* keys() const {
        return batch ? batch[blockIdx.y].history+offset : kv;
    }
    // Child B is stored after A, but occupies A's logical time slot.
    // Keep the original softmax length and reduction order.
    __device__ int skip() const {
        return 0;
    }
    __device__ int first() const { return batch ? batch[blockIdx.y].position-int(blockIdx.y) : position ? *position : start; }
    __device__ float* row(int first) const {
        // The Tower scratch is sized for the current batch, not the whole KV.
        int cols = pitch ? pitch : first + gridDim.y;
        return scores + (blockIdx.y * 16 + blockIdx.x) * cols;
    }
};

// Stripe the time dimension so a single decode position can use more
// than 16 blocks. Each score is still a single warp's ordered FP32 dot.
template<bool tower>
__global__ void score_rows(AttentionRows a) {
    int skip = a.skip(), first = a.first(), last = first + blockIdx.y - skip;
    int head = blockIdx.x, lane = threadIdx.x % 32;
    auto q = a.q + blockIdx.y * a.input_stride + head * (tower ? 256 : 512);
    auto k = a.keys() + head / 8 * 256;
    float* scores = a.row(first);
    float query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = q[lane + i * 32];
    for (int t = threadIdx.x / 32 + blockIdx.z * 8; t <= last; t += 8 * gridDim.z) {
        int source = t + (t == last ? skip : 0);
        float value = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            value += query[i] * k[source * 1024 + lane + i * 32];
        for (int d = 16; d; d /= 2) value += __shfl_xor_sync(0xffffffff, value, d);
        if (!lane) scores[t] = value / 16;
    }
}

template<bool tower, int unroll_count>
__global__ void apply_rows(AttentionRows a) {
    int skip = a.skip(), first = a.first(), last = first + blockIdx.y - skip;
    int head = blockIdx.x, lane = threadIdx.x;
    float* scores = a.row(first);
    __shared__ float local[1024];
    float* weights = last < 1024 ? local : scores;
    float peak = -CUDART_INF_F;
    for (int t = lane; t <= last; t += 256) {
        float s = scores[t];
        weights[t] = s;
        peak = fmaxf(peak, s);
    }
    peak = reduce<true>(peak);
    float total = 0;
    for (int t = lane; t <= last; t += 256) {
        float x = weights[t] - peak;
        weights[t] = tower ? expf(x) : __expf(x);
        if constexpr (tower) total += weights[t];
    }
    if constexpr (tower) total = reduce(total);
    else __syncthreads();

    // Keep the two denominators and their original accumulation orders.
    // Independent KV reads may overlap, but no partial sums are reassociated.
    const float* v = a.keys() + head / 8 * 256 + 512 + lane;
    float result = 0;
    #pragma unroll unroll_count
    for (int t = 0; t <= last; ++t) {
        float p = weights[t];
        int source = t + (t == last ? skip : 0);
        result += p * v[source * 1024];
        if constexpr (!tower) total += p;
    }
    const float* q = a.q + blockIdx.y * a.input_stride;
    float* out = a.output + blockIdx.y * a.output_stride + head * 256;
    if constexpr (tower)
        out[lane] = result * (1.f / total) / (1.f + expf(-q[4096 + head * 256 + lane]));
    else
        out[lane] = result / total * (1.f / (1.f + __expf(-q[head * 512 + 256 + lane])));
}

template<bool tower>
inline void attention(AttentionRows a, int count, cudaStream_t stream) {
    score_rows<tower><<<dim3(16, count, count == 1 ? 16 : 4), 256, 0, stream>>>(a);
    if (count == 1 || a.batch) apply_rows<tower, 16><<<dim3(16,count), 256, 0, stream>>>(a);
    else apply_rows<tower, 8><<<dim3(16, count), 256, 0, stream>>>(a);
}
} // namespace fd3::gpu
