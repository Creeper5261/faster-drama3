#ifdef FD3_PAIR_LAB
#include "trial.hpp"
#endif
#include "numeric_trace.hpp"
#include "cuda_speech.hpp"
#include "prompt_audio.hpp"
#include "cuda_common.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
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
// Keep row starts aligned for vector loads. Batch only forced text, never
// residual sampling. A bounded score arena shrinks the batch for long inputs.
constexpr int logits_offset = 3 * width + 9216 + vocab + 6144;
constexpr int stride = logits_offset + vocab + 32;
constexpr int batch_max = 32;
constexpr int score_capacity = batch_max * 512;

__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// One warp per output, contiguous vector loads. FP32 accumulation even for
// small residual changes. Fuse the two FFN inputs and the SiLU product.
template<int cols, bool gated = false, bool residual = false>
__global__ void project(const half* w, const float* x, float* y, const half* up = nullptr) {
    int lane = threadIdx.x % 32;
    int row = (blockIdx.z * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32;
    x += blockIdx.y * stride;
    y += blockIdx.y * stride;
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

// Opt-in residency format for internal projections only. Each 128 weights
// share a single FP32 multiplier. Activations and partial sums stay FP32.
struct Matrix {
    const half* dense{};
    const char4* packed{};
    const float* scales{};
};

__global__ void pack_weights(const half* src, char4* dst, float* scales_out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float vals[4], peak = 0.f;
    for (int j = 0; j < 4; ++j) {
        vals[j] = __half2float(src[i * 4 + j]);
        peak = fmaxf(peak, fabsf(vals[j]));
    }
    for (int d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!(threadIdx.x % 32)) scales_out[i / 32] = peak / 127.f;
    float inv = peak ? 127.f / peak : 0.f;
    dst[i] = make_char4(__float2int_rn(vals[0] * inv), __float2int_rn(vals[1] * inv),
                        __float2int_rn(vals[2] * inv), __float2int_rn(vals[3] * inv));
}

__device__ float dot4(char4 w, float4 v) {
    return (w.x * v.x + w.y * v.y) + (w.z * v.z + w.w * v.w);
}

template<int cols, bool gated, bool residual>
__global__ void compact_project(Matrix w, const float* x, float* y, Matrix up) {
    constexpr int groups = cols / 128;
    int row = (blockIdx.z * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32;
    x += blockIdx.y * stride;
    y += blockIdx.y * stride;
    int lane = threadIdx.x % 32;
    float a = 0.f, b = 0.f;
    // Eight lanes per group, four groups per warp.
    #pragma unroll 4
    for (int g = 0; g < groups; g += 4) {
        int i = g * 32 + lane * 4;
        int j = row * (cols / 4) + i;
        int k = j / 32;
        int4 wa = *reinterpret_cast<const int4*>(w.packed + j);
        int4 wb{};
        if constexpr (gated) wb = *reinterpret_cast<const int4*>(up.packed + j);
        float p = 0, q = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 v = reinterpret_cast<const float4*>(x)[i + h];
            p += dot4(reinterpret_cast<const char4*>(&wa)[h], v);
            if constexpr (gated) q += dot4(reinterpret_cast<const char4*>(&wb)[h], v);
        }
        a += p * w.scales[k];
        if constexpr (gated) b += q * up.scales[k];
    }
    a = warp_sum(a);
    if constexpr (gated) b = warp_sum(b);
    if (!lane) {
        if constexpr (gated) a = a * b / (1.f + expf(-a));
        if constexpr (residual) a += y[row];
        y[row] = a;
    }
}

// A warp reuses each packed weight across several prompt positions, and
// each input over a small row tile. Keep the original dot4 and group order.
template<int cols, bool gated, bool residual, int tile, int rows>
__global__ void compact_prompt(Matrix w, const float* x, float* y, Matrix up, int count) {
    int row = ((blockIdx.z * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32) * rows;
    int lane = threadIdx.x % 32;
    int start = blockIdx.y * tile;
    float a[rows][tile] = {}, b[rows][tile] = {};
    #pragma unroll 1
    for(int i = lane * 4; i < cols / 4; i += 128) {
        int4 wa[rows], wb[rows];
        float sa[rows], sb[rows];
        #pragma unroll
        for(int r=0; r<rows; ++r) {
            int j=(row+r)*(cols/4)+i;
            wa[r]=*reinterpret_cast<const int4*>(w.packed+j);
            sa[r]=w.scales[j/32];
            if constexpr(gated) {
                wb[r]=*reinterpret_cast<const int4*>(up.packed+j);
                sb[r]=up.scales[j/32];
            }
        }
        #pragma unroll
        for(int k=0; k<tile; ++k) {
            // A partial tile reads only valid activations and masks its stores.
            int t=min(start+k,count-1);
            float p[rows]={}, q[rows]={};
            #pragma unroll
            for(int h=0; h<4; ++h) {
                float4 v=reinterpret_cast<const float4*>(x+t*stride)[i+h];
                #pragma unroll
                for(int r=0; r<rows; ++r) {
                    p[r]+=dot4(reinterpret_cast<const char4*>(&wa[r])[h],v);
                    if constexpr(gated)
                        q[r]+=dot4(reinterpret_cast<const char4*>(&wb[r])[h],v);
                }
            }
            #pragma unroll
            for(int r=0; r<rows; ++r) {
                a[r][k]+=p[r]*sa[r];
                if constexpr(gated) b[r][k]+=q[r]*sb[r];
            }
        }
    }
    #pragma unroll
    for(int r=0;r<rows;++r) {
        #pragma unroll
        for(int k=0;k<tile;++k) {
            float value=warp_sum(a[r][k]);
            if constexpr (gated) value=value*warp_sum(b[r][k])/(1.f+expf(-value));
            if(!lane && start+k<count) {
                float* dst=y+(start+k)*stride+row+r;
                if constexpr(residual) value+=*dst;
                *dst=value;
            }
        }
    }
}

template<int cols, bool gated = false, bool residual = false>
void multiply(cudaStream_t stream, int rows, Matrix w, const float* x, float* y, Matrix up = {}, int count = 1) {
    if (w.packed && count >= 4) {
        constexpr int tile = 4, outputs = 4;
        const dim3 grid(64/outputs, (count+tile-1)/tile, rows/256);
        compact_prompt<cols,gated,residual,tile,outputs><<<grid,128,0,stream>>>(w,x,y,up,count);
        return;
    }
    // Adjacent groups of CTAs revisit the same 256 output rows in L2.
    const dim3 grid(64, count, rows / 256);
    if (w.packed)
        compact_project<cols, gated, residual><<<grid, 128, 0, stream>>>(w, x, y, up);
    else
        project<cols, gated, residual><<<grid, 128, 0, stream>>>(w.dense, x, y, up.dense);
}

// Keep the original scale inside the multiplication, matching Tensor::row
// followed by the FP32 dot product. Do not rescale an accumulated dot.
template<bool q8>
__global__ void semantic_head(const unsigned char* w, const float* x, float* y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row > vocab) return;
    int lane = threadIdx.x % 32;
    float sum = 0;
    const auto* scale = reinterpret_cast<const half*>(w + (vocab + 1) * width);
    for (int j = lane; j < width; j += 32) {
        const int i = row * width + j;
        float value;
        if constexpr (q8)
            value = reinterpret_cast<const signed char*>(w)[i] * __half2float(scale[i/32]);
        else
            value = reinterpret_cast<const float*>(w)[i];
        sum += x[j] * value;
    }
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
    x += blockIdx.x * width + blockIdx.y * stride;
    scale += blockIdx.x * width;
    y += blockIdx.x * width + blockIdx.y * stride;
    float v = 0;
    for (int i = threadIdx.x; i < width; i += 256) v += x[i] * x[i];
    float inv = rsqrtf(reduce(v) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += 256) y[i] = x[i] * scale[i] * inv;
}

__global__ void rotate(float* packed, const float* scale, float* cache, int pos, const int* frame) {
    if (frame) pos=*frame;
    packed += blockIdx.y * stride;
    pos += blockIdx.y;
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
__global__ void attend(const float* packed, const float* cache, float* tmp, float* out, int length, const int* frame) {
    if (frame) length=*frame+1;
    packed += blockIdx.y * stride;
    out += blockIdx.y * stride;
    tmp += blockIdx.y * heads * (length + gridDim.y - 1);
    length += blockIdx.y;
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
    explicit Staging(size_t floats=(shared+1)*width+vocab+1) {
        check(cudaMallocHost(&data, floats*sizeof(float)));
    }
    ~Staging() { cudaFreeHost(data); }
};

struct Layer {
    const Tensor* embedding{};
    Matrix mix, qkv, out, gate, up, down, head;
    float *scale{}, *cache{};
};

constexpr size_t inner = size_t(layers) * matrix_elems, heads_count = 9 * vocab * width;
constexpr size_t pack_chunk = 1u << 21;
constexpr size_t semantic_count = size_t(vocab + 1) * width;
constexpr size_t workspace = batch_max * stride;

size_t semantic_bytes(bool q8) {
    return q8 ? semantic_count / 32 * 34 : semantic_count * sizeof(float);
}

size_t capacity(size_t n) {
    if (!n || n > 12288) throw std::invalid_argument("CUDA tower capacity out of range");
    return n;
}
} // namespace

size_t CudaSpeech::budget(const Model& model, size_t positions, bool compact) {
    size_t per_position = layers * kv_stride;
    size_t matrix_bytes = compact ? inner + inner / 128 * sizeof(float) + pack_chunk * sizeof(half)
                                  : inner * sizeof(half);
    const bool q8 = tensor(model, "lm_head", {252288, width}).type == 8;
    return matrix_bytes + heads_count * sizeof(half) + semantic_bytes(q8) + sizeof(float) *
        (workspace + heads * score_capacity + layers * scales + capacity(positions) * per_position)
        + (16u << 20);
}

struct CudaSpeech::Impl {
    const Tensor& tokens;
    const Tensor& books;
    size_t limit, pos = 0;
    Stream stream;
    Staging staging;
    struct Parameters {
        Device<half> weights;
        Device<char4> packed_weights;
        Device<float> group_scales;
        Device<float> factors{layers * scales};
        Device<unsigned char> semantic;
        bool q8_head{};
        explicit Parameters(bool compact)
            : weights(heads_count + (compact ? 0 : inner)), packed_weights(compact ? inner / 4 : 0),
              group_scales(compact ? inner / 128 : 0) {}
    };
    std::shared_ptr<Parameters> params;
    Device<float> work{workspace};
    Device<float> kv, scores;
    std::array<Layer, layers> layer{};
    Sampler sampler;
    std::optional<Codes> previous, pending;
    std::unique_ptr<Staging> prompt_tile;
    Device<int> frame_position{1};
#ifdef FD3_NUMERIC_TRACE
    Device<float> snapshots{layers * width};
    std::vector<Vec> raw_heads;
#endif
    std::array<gpu::Graph,layers-shared> segments;

    Impl(const Model& m, size_t positions, bool compact)
        : tokens(tensor(m, "model.language_model.embed_tokens", {252288, width})),
          books(tensor(m, "audio_decoder.codebook_embeddings", {10 * vocab, width})),
          limit(capacity(positions)), params(std::make_shared<Parameters>(compact)),
          kv(layers * kv_stride * limit), scores(heads * score_capacity),
          sampler(0, {}) {
        const auto& lm = tensor(m, "lm_head", {252288, width});
        params->q8_head = lm.type == 8;
        std::vector<unsigned char> rows(semantic_bytes(params->q8_head));
        for (int i = 0; i <= vocab; ++i) {
            const size_t src = i ? voice + i - 1 : eos;
            if (params->q8_head) {
                constexpr size_t blocks = width / 32;
                gpu::copy_q8(rows.data(), semantic_count, i*blocks, lm.data + src*blocks*34, blocks);
            } else {
                Vec r = lm.row(src);
                std::memcpy(rows.data() + i*width*sizeof(float), r.data(), width*sizeof(float));
            }
        }
        params->semantic = Device<unsigned char>(rows.size());
        check(cudaMemcpy(params->semantic.get(), rows.data(), rows.size(), cudaMemcpyHostToDevice));

        half* next = params->weights.get();
        Device<half> scratch(compact ? pack_chunk : 0);
        size_t cursor = 0;
        for (int i = 0; i < layers; ++i) {
            auto& l = layer[i];
            l.cache = kv.get() + i * limit * kv_stride;
            l.scale = params->factors.get() + i * scales;
            bool common = i < shared;
            std::string base = common ? "audio_decoder_mtp_shared.layers." : "audio_decoder_mtp.layers.";
            base += std::to_string(common ? i : i - shared) + ".";
            auto matrix = [&](const std::string& key, size_t n, size_t k, bool head = false) {
                const auto& t = tensor(m, key, {n, k});
                if (t.type != 1) throw std::runtime_error("CUDA tower requires FP16 projection: " + key);
                if (compact && !head) {
                    auto* data = params->packed_weights.get() + cursor / 4;
                    auto* step = params->group_scales.get() + cursor / 128;
                    cursor += n * k;
                    for (size_t j = 0; j < n * k; j += pack_chunk) {
                        size_t count = std::min(pack_chunk, n * k - j);
                        check(cudaMemcpy(scratch.get(), t.data + j * sizeof(half), count * sizeof(half),
                                         cudaMemcpyHostToDevice));
                        pack_weights<<<count/1024, 256>>>(scratch.get(), data + j/4, step + j/128);
                        check(cudaGetLastError());
                    }
                    return Matrix{nullptr, data, step};
                }
                half* w = next;
                next += n * k;
                check(cudaMemcpy(w, t.data, t.bytes, cudaMemcpyHostToDevice));
                return Matrix{w};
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
                l.head = matrix("audio_decoder_mtp.heads." + std::to_string(i - shared), vocab, width, true);
        }
        check(cudaStreamSynchronize(nullptr));
        capture();
    }

    Impl(const Impl& src, ShareWeights)
        : tokens(src.tokens), books(src.books), limit(src.limit), params(src.params),
          kv(layers * kv_stride * limit), scores(heads * score_capacity), layer(src.layer),
          sampler(0, {}) {
        for (int i = 0; i < layers; ++i)
            layer[i].cache = kv.get() + i * limit * kv_stride;
        capture();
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

    enum class Step { full, begin, finish };

    void transform(const Layer& l, int count, bool kv_only = false, const int* frame = nullptr) {
        float* input = work.get();
        float* hidden = input + width;
        float* x = hidden + width;
        float* packed = x + width;
        float* context = packed + 9216;
        float* gate = context + vocab;
        const dim3 single(1, count);
        norm<<<dim3(2, count), 256, 0, stream>>>(input, l.scale, input);
        multiply<4096>(stream, width, l.mix, input, x, {}, count);
        norm<<<single, 256, 0, stream>>>(x, l.scale + 3 * width, hidden);
        multiply<width>(stream, 9216, l.qkv, hidden, packed, {}, count);
        rotate<<<dim3(18, count), 256, 0, stream>>>(packed, l.scale + 5 * width, l.cache, int(pos), frame);
        // No later text layer consumes the final hidden state.
        if (kv_only) return;
        attend<<<dim3(heads, count), 256, 0, stream>>>(packed, l.cache, scores.get(), context, int(pos + 1), frame);
        multiply<4096, false, true>(stream, width, l.out, context, x, {}, count);
        norm<<<single, 256, 0, stream>>>(x, l.scale + 4 * width, hidden);
        multiply<width, true>(stream, 6144, l.gate, hidden, gate, l.up, count);
        multiply<6144, false, true>(stream, width, l.down, gate, x, {}, count);
        norm<<<single, 256, 0, stream>>>(x, l.scale + 2 * width, hidden);
    }

    // C0 is shared by four transformer layers and the first residual
    // head. Each later graph ends at the next sampling boundary.
    void capture() {
        float* input = work.get();
        float* hidden = input + width;
        float* logits = input + logits_offset;
        float* dst = staging.data + (shared + 1) * width;
        for (int book=0; book<layers-shared; ++book) {
            segments[book].capture(stream,[&] {
                // The extra semantic logit is free after C0 is sampled.
                if (!book)
                    check(cudaMemcpyAsync(frame_position.get(),dst+vocab,sizeof(int),cudaMemcpyHostToDevice,stream));
                for (int i = book ? shared+book : 0; i<=shared+book; ++i) {
                    auto* row = staging.data + std::min(i,shared)*width;
                    check(cudaMemcpyAsync(input,row,width*sizeof(float),cudaMemcpyHostToDevice,stream));
                    transform(layer[i],1,false,frame_position.get());
#ifdef FD3_NUMERIC_TRACE
                    check(cudaMemcpyAsync(snapshots.get() + i*width, hidden, width*sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
#endif
                }
                auto head=layer[shared+book].head.dense;
                project<width><<<vocab/4,128,0,stream>>>(head,hidden,logits);
                check(cudaMemcpyAsync(dst,logits,vocab*sizeof(float),cudaMemcpyDeviceToHost,stream));
            });
        }
    }

    void prefill(std::span<const Vec> rows, std::span<const Codes> audio) {
        if (!audio.empty() && audio.size()!=rows.size()+1)
            throw std::invalid_argument("expected prompt rows plus one lookahead");
        if (previous || pending) throw std::logic_error("Cannot prefill after speech generation");
        if (rows.size() > limit - pos || std::any_of(rows.begin(), rows.end(),
                [](const Vec& r) { return r.size() != width; }))
            throw std::invalid_argument("CUDA tower position or input width");
        while (!rows.empty()) {
            size_t count = std::min<size_t>(rows.size(), batch_max);
            count = std::min(count, score_capacity / (pos + count));
            check(cudaMemset2DAsync(work.get(), stride * sizeof(float), 0, width * sizeof(float), count, stream));
            for (size_t i = 0; i < count; ++i) upload(work.get() + i * stride + width, rows[i]);
            // Causal attention reads at most pos + row + 1 keys, even though
            // all following keys in this tile are already present.
            const bool mixed = !audio.empty() && std::any_of(audio.begin(),audio.begin()+count+1,
                [](const Codes& c) { return c[0]>=0; });
            if (mixed && !prompt_tile)
                prompt_tile=std::make_unique<Staging>(layers*batch_max*width);
            for (int index=0; index<layers; ++index) {
                const auto& l=layer[index];
                if (mixed) {
                    float* tile=prompt_tile->data+index*batch_max*width;
                    for (size_t i=0; i<count; ++i) {
                        auto e=prompt_embedding(*l.embedding,books,index,audio[i],audio[i+1]);
                        std::copy(e.begin(),e.end(),tile+i*width);
                    }
                    check(cudaMemcpy2DAsync(work.get(),stride*sizeof(float),tile,width*sizeof(float),
                                            width*sizeof(float),count,cudaMemcpyHostToDevice,stream));
                }
                transform(l, int(count), &l == &layer.back());
            }
            // The per-layer host slots stay live through the last upload.
            if (mixed) check(cudaStreamSynchronize(stream));
            if (!audio.empty()) audio=audio.subspan(count);
            check(cudaGetLastError());
            pos += count;
            rows = rows.subspan(count);
        }
    }

    std::optional<Codes> step(const Vec& normalized, Step mode) {
        const bool resume = mode == Step::finish;
        if (resume != pending.has_value()) throw std::logic_error("Unpaired CUDA speech frame");
        if (pos >= limit || (!resume && normalized.size() != width))
            throw std::invalid_argument("CUDA tower position or input width");
        float* input = work.get();
        float* hidden = input + width;
        float* logits = input + logits_offset;
        if (!resume) upload(hidden, normalized);
        Codes codes = pending.value_or(Codes{});
        int book = resume ? 1 : 0;
        Vec host(resume ? vocab : vocab + 1);
        if (!resume) {
            if (params->q8_head)
                semantic_head<true><<<(vocab + 4) / 4, 128, 0, stream>>>(params->semantic.get(), hidden, logits);
            else
                semantic_head<false><<<(vocab + 4) / 4, 128, 0, stream>>>(params->semantic.get(), hidden, logits);
            read(host, logits);
#ifdef FD3_NUMERIC_TRACE
            raw_heads.clear();
            raw_heads.push_back(host);
#endif
            codes[0] = sampler.semantic(host) - 1;
            if (codes[0] < 0) return std::nullopt;
#ifdef FD3_PAIR_LAB
            if (auto* t=pair_lab::current; t && t->percent==pair_lab::Trial::stale && mode==Step::begin)
                t->semantic=host;
            if (auto* t=pair_lab::current; t && t->capture) {
                t->record(normalized);
                t->record(host);
            }
#endif
            host.resize(vocab);
        }

        for (int index = resume ? shared + 1 : 0; index < layers; ++index) {
            const auto& l = layer[index];
            auto row = l.embedding->row(codes[book]);
            if (index == 0 && previous) {
                for (int i = 2; i < 10; ++i) {
                    Vec v = books.row(i * vocab + (*previous)[i]);
                    for (int j = 0; j < width; ++j) row[j] += v[j];
                }
            }
            float* dst = staging.data + std::min(index, shared) * width;
            std::copy_n(row.data(), width, dst);
            if (l.head.dense) {
                auto* output=staging.data+(shared+1)*width;
                if (!book) {
                    int frame=int(pos);
                    std::memcpy(output+vocab,&frame,sizeof(frame));
                }
                segments[book].launch(stream);
                check(cudaStreamSynchronize(stream));
                std::copy_n(output,vocab,host.data());
#ifdef FD3_NUMERIC_TRACE
                raw_heads.push_back(host);
#endif
#ifdef FD3_PAIR_LAB
                if (auto* t=pair_lab::current; !book && t && t->capture) t->record(host);
#endif
                codes[++book] = sampler.residual(host);
                if (mode == Step::begin) {
#ifdef FD3_PAIR_LAB
                    if (auto* t=pair_lab::current; t && t->percent==pair_lab::Trial::stale)
                        t->snapshot(host,sampler);
#endif
                    pending = codes;
                    return codes;
                }
            }
        }
        check(cudaGetLastError());
        pending.reset();
        ++pos;
        previous = codes;
        return codes;
    }
};

CudaSpeech::CudaSpeech(const Model& m, uint32_t seed, Sampling s, std::span<const int> ids, size_t positions, bool compact)
    : impl_(std::make_unique<Impl>(m, positions, compact)) {
    reset(seed, s, ids);
}
CudaSpeech::CudaSpeech(CudaSpeech& source, ShareWeights tag)
    : impl_(std::make_unique<Impl>(*source.impl_,tag)) {}
CudaSpeech::~CudaSpeech() = default;

void CudaSpeech::reset(uint32_t seed, Sampling s, std::span<const int> ids) {
    check(cudaStreamSynchronize(impl_->stream));
    impl_->sampler = Sampler(seed, s);
    for (int token : ids) impl_->sampler.observe(prompt_history(token));
    impl_->previous.reset();
    impl_->pending.reset();
    impl_->pos = 0;
}

Sampler& CudaSpeech::sampler() { return impl_->sampler; }
#ifdef FD3_NUMERIC_TRACE
void CudaSpeech::dump_numeric(std::ostream& out, size_t frame) {
    const auto& heads = impl_->raw_heads;
    for (size_t i = 0; i < heads.size(); ++i)
        numeric_row(out, "head", frame, int(i), heads[i]);
    if (heads.size() == 1) return; // EOS has no residual or Tower rows.
    Vec states(layers * width);
    check(cudaMemcpy(states.data(), impl_->snapshots.get(), states.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (int i = 0; i < layers; ++i)
        numeric_row(out, "tw", frame, i, {states.data() + i*width, width});
}
#endif

void CudaSpeech::prefill(const Vec& hidden, std::span<const Codes> pair) {
    impl_->prefill(std::span<const Vec>(&hidden, 1),pair);
}

void CudaSpeech::prefill_batch(std::span<const Vec> rows, std::span<const Codes> audio) {
    impl_->prefill(rows,audio);
}

std::array<float*,13> CudaSpeech::kv_pages() const {
    static_assert(layers==13 && kv_stride==1024);
    std::array<float*,layers> pages{};
    for (int i=0;i<layers;++i) pages[i]=impl_->layer[i].cache;
    return pages;
}

size_t CudaSpeech::prefix_floats(size_t n) const {
    if (!n || n>size_t(impl_->limit)) throw std::logic_error("invalid Tower prefix length");
    return layers*n*kv_stride;
}

void CudaSpeech::save_prefix(std::span<float> dest) {
    auto& t=*impl_;
    if (t.previous || t.pending || dest.size()!=prefix_floats(t.pos))
        throw std::logic_error("invalid Tower prefix state");
    const size_t pitch=t.pos*kv_stride*sizeof(float);
    check(cudaMemcpy2DAsync(dest.data(),pitch,t.kv.get(),t.limit*kv_stride*sizeof(float),
                            pitch,layers,cudaMemcpyDeviceToHost,t.stream));
    check(cudaStreamSynchronize(t.stream));
}

void CudaSpeech::restore_prefix(size_t n, std::span<const float> src) {
    auto& t=*impl_;
    if (t.pos || t.previous || t.pending || src.size()!=prefix_floats(n))
        throw std::logic_error("expected reset and saved Tower prefix");
    const size_t pitch=n*kv_stride*sizeof(float);
    check(cudaMemcpy2DAsync(t.kv.get(),t.limit*kv_stride*sizeof(float),src.data(),pitch,
                            pitch,layers,cudaMemcpyHostToDevice,t.stream));
    check(cudaStreamSynchronize(t.stream));
    t.pos=int(n);
}

std::optional<Codes> CudaSpeech::begin_frame(const Vec& hidden) {
    return impl_->step(hidden, Impl::Step::begin);
}

Codes CudaSpeech::finish_frame() {
    return impl_->step({}, Impl::Step::finish).value();
}

std::optional<Codes> CudaSpeech::sample(const Vec& hidden) {
    return impl_->step(hidden, Impl::Step::full);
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
