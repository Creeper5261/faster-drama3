#include "cuda_speech.hpp"
#include "cuda_common.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace fd3 {
namespace {
using gpu::check;
using gpu::Device;
constexpr int width = 2048, vocab = 4096, layers = 13, shared = 4;
constexpr int eos = 248046, voice = 248099;
constexpr int kv_stride = 1024, heads = 16, dim = 256;
constexpr int matrix_elems = width * (4096 + 9216 + 4096 + 3 * 6144);
constexpr int scales = 5 * width + 2 * dim;

__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// One warp per output, contiguous vector loads. FP32 accumulation even for
// small residual changes. Fuse the two FFN inputs and the SiLU product.
template<int cols, bool gated = false, bool residual = false>
__global__ void project(const half* w, const float* x, float* y, const half* up = nullptr) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float a = 0, b = 0;
    #pragma unroll 2
    for (int i = lane * 8; i < cols; i += 256) {
        int idx = row * cols + i;
        int4 wa = *reinterpret_cast<const int4*>(w + idx);
        int4 wb{};
        if constexpr (gated) wb = *reinterpret_cast<const int4*>(up + idx);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 val = reinterpret_cast<const float2*>(x + i)[j];
            float2 p = __half22float2(reinterpret_cast<const half2*>(&wa)[j]);
            a += val.x * p.x + val.y * p.y;
            if constexpr (gated) {
                float2 q = __half22float2(reinterpret_cast<const half2*>(&wb)[j]);
                b += val.x * q.x + val.y * q.y;
            }
        }
    }
    a = warp_sum(a);
    if constexpr (gated) b = warp_sum(b);
    if (lane == 0) {
        if constexpr (gated) a = a * b / (1.f + expf(-a));
        if constexpr (residual) a += y[row];
        y[row] = a;
    }
}

// Keep only EOS and the semantic vocabulary resident, expanded exactly
// from Q8_0 (or other supported GGUF rows) once at load time.
__global__ void semantic_head(const float* w, const float* x, float* y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row > vocab) return;
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int j = lane; j < width; j += 32) sum += x[j] * w[row * width + j];
    sum = warp_sum(sum);
    if (!lane) y[row] = sum;
}

template<bool maximum = false>
__device__ float reduce(float value) {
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

__global__ void norm(const float* x, const float* scale, float* y) {
    x += blockIdx.x * width;
    scale += blockIdx.x * width;
    y += blockIdx.x * width;
    float v = 0;
    for (int i = threadIdx.x; i < width; i += 256) v += x[i] * x[i];
    float inv = rsqrtf(reduce(v) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += 256) y[i] = x[i] * scale[i] * inv;
}

__global__ void rotate(float* packed, const float* scale, float* cache, int pos) {
    int h = blockIdx.x, i = threadIdx.x;
    bool key = h >= heads;
    float* src = packed + h * dim + (key ? vocab : 0);
    float x = src[i];
    float v = x * scale[(key ? dim : 0) + i] * rsqrtf(reduce(x * x) / dim + 1e-6f);
    if (i < 64) {
        float angle = pos / powf(1e7f, float(i / 2) / 32.f);
        float other = __shfl_xor_sync(0xffffffff, v, 1);
        v = cosf(angle) * v + sinf(angle) * ((i & 1) ? other : -other);
    }
    if (key) {
        float* entry = cache + pos * kv_stride + (h - heads) * dim;
        entry[i] = v;
        entry[512 + i] = src[512 + i];
    } else src[i] = v;
}

// One block per query head. Scores use bounded workspace for long prompts.
__global__ void attend(const float* packed, const float* cache, float* tmp, float* out, int length) {
    int h = blockIdx.x, d = threadIdx.x;
    int lane = d % 32;
    cache += h / 8 * dim;
    float* scores = tmp + h * length;
    float peak = -CUDART_INF_F;
    for (int t = d / 32; t < length; t += 8) {
        float z = 0;
        for (int i = lane; i < dim; i += 32)
            z += packed[h * dim + i] * cache[t * kv_stride + i];
        float s = warp_sum(z) / 16.f;
        if (!lane) {
            scores[t] = s;
            peak = fmaxf(peak, s);
        }
    }
    peak = reduce<true>(peak);
    float sum = 0;
    for (int t = d; t < length; t += 256) {
        scores[t] = expf(scores[t] - peak);
        sum += scores[t];
    }
    float inv = 1.f / reduce(sum);
    float v = 0;
    for (int t = 0; t < length; ++t)
        v += scores[t] * cache[t * kv_stride + 512 + d];
    out[h * dim + d] = v * inv / (1.f + expf(-packed[vocab + h * dim + d]));
}


const Tensor& tensor(const Model& m, const std::string& name, std::vector<size_t> shape) {
    const auto& t = m["model_weights/" + name + ".weight"];
    if (t.shape != shape) throw std::runtime_error("Invalid CUDA tower shape: " + name);
    return t;
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};

// Host staging is reused only after the semantic or residual readback.
// Each shared layer needs a distinct slot because its H2D copy can overlap
// CPU preparation of subsequent embeddings.
struct Staging {
    float* data{};
    Staging() { check(cudaMallocHost(&data, ((shared + 1) * width + vocab + 1) * sizeof(float))); }
    ~Staging() { cudaFreeHost(data); }
};

struct Layer {
    const Tensor* embedding{};
    const half *mix{}, *qkv{}, *out{}, *gate{}, *up{}, *down{}, *head{};
    float *scale{}, *cache{};
};

constexpr size_t weights_count = size_t(layers) * matrix_elems + 9 * vocab * width;
constexpr size_t semantic_count = size_t(vocab + 1) * width;
constexpr size_t workspace = 2 * width + width + 9216 + vocab + 6144 + vocab + 1;

size_t capacity(size_t n) {
    if (!n || n > 12288) throw std::invalid_argument("CUDA tower capacity out of range");
    return n;
}
} // namespace

size_t CudaSpeech::budget(const Model&, size_t positions) {
    size_t per_position = layers * kv_stride + heads;
    return weights_count * sizeof(half) + sizeof(float) *
        (semantic_count + workspace + layers * scales + capacity(positions) * per_position)
        + (16u << 20);
}

struct CudaSpeech::Impl {
    const Tensor& tokens;
    const Tensor& books;
    size_t limit, pos = 0;
    Stream stream;
    Staging staging;
    Device<half> weights{weights_count};
    Device<float> semantic{semantic_count}, factors{layers * scales}, work{workspace};
    Device<float> kv, scores;
    std::array<Layer, layers> layer{};
    Sampler sampler;
    std::optional<Codes> previous;

    Impl(const Model& m, size_t positions)
        : tokens(tensor(m, "model.language_model.embed_tokens", {252288, width})),
          books(tensor(m, "audio_decoder.codebook_embeddings", {10 * vocab, width})),
          limit(capacity(positions)), kv(layers * kv_stride * limit), scores(heads * limit),
          sampler(0, {}) {
        const auto& lm = tensor(m, "lm_head", {252288, width});
        Vec rows(semantic_count);
        for (int i = 0; i <= vocab; ++i) {
            Vec r = lm.row(i ? voice + i - 1 : eos);
            std::copy(r.begin(), r.end(), rows.begin() + i * width);
        }
        check(cudaMemcpy(semantic.get(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice));

        half* next = weights.get();
        for (int i = 0; i < layers; ++i) {
            auto& l = layer[i];
            l.cache = kv.get() + i * limit * kv_stride;
            l.scale = factors.get() + i * scales;
            bool common = i < shared;
            std::string base = common ? "audio_decoder_mtp_shared.layers." : "audio_decoder_mtp.layers.";
            base += std::to_string(common ? i : i - shared) + ".";
            auto matrix = [&](const std::string& key, size_t n, size_t k) {
                const auto& t = tensor(m, key, {n, k});
                if (t.type != 1) throw std::runtime_error("CUDA tower requires FP16 projection: " + key);
                half* w = next;
                next += n * k;
                check(cudaMemcpy(w, t.data, t.bytes, cudaMemcpyHostToDevice));
                return w;
            };
            Vec norms;
            auto scale = [&](const char* key, size_t n = width) {
                for (float v : tensor(m, base + key, {n}).values()) norms.push_back(v + 1.f);
            };
            l.embedding = &tensor(m, base + (common ? "semantic_embedding" : "codebook_embedding"),
                                  {vocab, width});
            l.mix = matrix(base + "eh_proj", width, 2 * width);
            scale("enorm");
            scale("hnorm");
            scale("final_layernorm");
            base += "transformer_layer.";
            scale("attention_norm");
            scale("ffn_norm");
            scale("attention.q_norm", dim);
            scale("attention.k_norm", dim);
            check(cudaMemcpy(l.scale, norms.data(), scales * sizeof(float), cudaMemcpyHostToDevice));
            l.qkv = matrix(base + "attention.wqkv", 9216, width);
            l.out = matrix(base + "attention.wo", width, 4096);
            l.gate = matrix(base + "feed_forward.w1", 6144, width);
            l.up = matrix(base + "feed_forward.w3", 6144, width);
            l.down = matrix(base + "feed_forward.w2", width, 6144);
            if (!common)
                l.head = matrix("audio_decoder_mtp.heads." + std::to_string(i - shared), vocab, width);
        }
        check(cudaStreamSynchronize(nullptr));
    }

    void upload(float* dst, const Vec& src) {
        check(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    void read(Vec& y, const float* src) {
        check(cudaGetLastError());
        auto* dst = staging.data + (shared + 1) * width;
        check(cudaMemcpyAsync(dst, src, y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        std::copy_n(dst, y.size(), y.data());
    }

    std::optional<Codes> step(const Vec& normalized, bool generate) {
        if (pos >= limit || normalized.size() != width)
            throw std::invalid_argument("CUDA tower position or input width");
        float* input = work.get();
        float* hidden = input + width;
        float* x = hidden + width;
        float* packed = x + width;
        float* context = packed + 9216;
        float* gate = context + vocab;
        float* logits = gate + 6144;
        upload(hidden, normalized);
        Codes codes{};
        int book = 0;
        Vec host(vocab + 1);
        if (generate) {
            semantic_head<<<(vocab + 4) / 4, 128, 0, stream>>>(semantic.get(), hidden, logits);
            read(host, logits);
            codes[0] = sampler.semantic(host) - 1;
            if (codes[0] < 0) return std::nullopt;
            host.resize(vocab);
        } else check(cudaMemsetAsync(input, 0, width * sizeof(float), stream));

        for (auto& l : layer) {
            if (generate) {
                auto row = l.embedding->row(codes[book]);
                if (&l == layer.data() && previous) {
                    for (int i = 2; i < 10; ++i) {
                        Vec v = books.row(i * vocab + (*previous)[i]);
                        for (int j = 0; j < width; ++j) row[j] += v[j];
                    }
                }
                float* dst = staging.data + std::min<int>(int(&l - layer.data()), shared) * width;
                std::copy_n(row.data(), width, dst);
                check(cudaMemcpyAsync(input, dst, width * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
            norm<<<2, 256, 0, stream>>>(input, l.scale, input);
            project<4096><<<width/4, 128, 0, stream>>>(l.mix, input, x);
            norm<<<1, 256, 0, stream>>>(x, l.scale + 3 * width, hidden);
            project<width><<<9216/4, 128, 0, stream>>>(l.qkv, hidden, packed);
            rotate<<<18, 256, 0, stream>>>(packed, l.scale + 5 * width, l.cache, int(pos));
            attend<<<heads, 256, 0, stream>>>(packed, l.cache, scores.get(), context, int(pos + 1));
            project<4096, false, true><<<width/4, 128, 0, stream>>>(l.out, context, x);
            norm<<<1, 256, 0, stream>>>(x, l.scale + 4 * width, hidden);
            project<width, true><<<6144/4, 128, 0, stream>>>(l.gate, hidden, gate, l.up);
            project<6144, false, true><<<width/4, 128, 0, stream>>>(l.down, gate, x);
            norm<<<1, 256, 0, stream>>>(x, l.scale + 2 * width, hidden);
            if (generate && l.head) {
                project<width><<<vocab/4, 128, 0, stream>>>(l.head, hidden, logits);
                read(host, logits);
                codes[++book] = sampler.residual(host);
            }
        }
        check(cudaGetLastError());
        ++pos;
        if (generate) previous = codes;
        return codes;
    }
};

CudaSpeech::CudaSpeech(const Model& m, uint32_t seed, Sampling s, std::span<const int> ids, size_t positions)
    : impl_(std::make_unique<Impl>(m, positions)) {
    reset(seed, s, ids);
}
CudaSpeech::~CudaSpeech() = default;

void CudaSpeech::reset(uint32_t seed, Sampling s, std::span<const int> ids) {
    check(cudaStreamSynchronize(impl_->stream));
    impl_->sampler = Sampler(seed, s);
    for (int token : ids) impl_->sampler.observe(token == eos ? 0 : -1);
    impl_->previous.reset();
    impl_->pos = 0;
}

void CudaSpeech::prefill(const Vec& hidden) {
    if (impl_->previous) throw std::logic_error("Cannot prefill after speech generation");
    impl_->step(hidden, false);
}

std::optional<Codes> CudaSpeech::sample(const Vec& hidden) {
    return impl_->step(hidden, true);
}

Vec CudaSpeech::feedback(const Codes& codes) const {
    if (unsigned(codes[0]) >= vocab || unsigned(codes[1]) >= vocab)
        throw std::out_of_range("Invalid speech feedback code");
    Vec x = impl_->tokens.row(voice + codes[0]);
    Vec b = impl_->books.row(vocab + codes[1]);
    for (int j = 0; j < width; ++j) x[j] = (x[j] + b[j]) * (1.f / std::sqrt(2.f));
    return x;
}

} // namespace fd3
