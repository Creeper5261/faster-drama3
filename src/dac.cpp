// Mathematical reference: Magnitude AI Inc., Drama3 (2026, Apache-2.0),
// inference/engine/drama3/src/{dac,lib}.rs. Independent C++ implementation.
#include "dac.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>

namespace fd3 {
namespace {
constexpr size_t width = 1024;
constexpr size_t head = 64;
using std::string;
using std::to_string;

void check(bool ok, const string& name) {
    if (!ok) throw std::runtime_error("Invalid DAC shape for " + name);
}

void normalize(Vec& x, const Vec& gain, const Vec* bias = nullptr) {
    check(x.size() == width && gain.size() == width && (!bias || bias->size() == width), "norm");
    if (bias) {
        float mean = std::accumulate(x.begin(), x.end(), 0.f) / width;
        for (float& v : x) v -= mean;
    }
    float power = std::inner_product(x.begin(), x.end(), x.begin(), 0.f) / width;
    float scale = 1.f / std::sqrt(power + (bias ? 1e-6f : 1e-5f));
    for (size_t i = 0; i < width; ++i)
        x[i] = x[i] * (gain[i] * scale) + (bias ? (*bias)[i] : 0.f);
}

// Input rows before t=0 are silence. Retain raw input even if the new
// block is shorter than the receptive field.
Vec extend(Vec& tail, const Vec& x, size_t count) {
    tail.resize(count);
    Vec block;
    block.reserve(count + x.size());
    block.insert(block.end(), tail.begin(), tail.end());
    block.insert(block.end(), x.begin(), x.end());
    std::copy_n(block.data() + x.size(), count, tail.data());
    return block;
}
} // namespace

const Tensor& Dac::weight(const string& name) const {
    return model_["codec_weights/" + name];
}

Vec Dac::latent(const Codes& frame) const {
    Vec y(width);
    for (size_t i = 0; i < frame.size(); ++i) {
        string p = i ? "quantizer.quantizer.quantizers." + to_string(i - 1)
                     : "quantizer.semantic_quantizer.quantizers.0";
        const auto& table = weight(p + ".codebook.weight");
        check(table.shape.size() == 2 && table.shape[0] && table.shape[1] == 8, p);
        auto code = std::min(size_t(std::max(0, frame[i])), table.shape[0] - 1);
        Vec embedding = table.row(code);
        Vec matrix = weight(p + ".out_proj.weight").values();
        Vec bias = weight(p + ".out_proj.bias").values();
        check(embedding.size() == 8 && matrix.size() == width * 8 && bias.size() == width, p);
        for (size_t j = 0; j < width; ++j) {
            y[j] += std::inner_product(embedding.begin(), embedding.end(), matrix.data() + j * 8, 0.f);
            y[j] += bias[j];
        }
    }
    return y;
}

Vec Dac::Attention::step(Vec qkv, size_t window, std::span<const float> rotary) {
    check(qkv.size() == 3 * width, "attention.wqkv");
    check(rotary.empty() || rotary.size() == head, "attention.rotary");
    for (size_t i = 0; i < head / 2; ++i) {
        float c, s;
        if (rotary.empty()) {
            float angle = float(position) / std::pow(10000.f, float(i) / 32.f);
            c = std::cos(angle);
            s = std::sin(angle);
        } else {
            c = rotary[i*2];
            s = rotary[i*2+1];
        }
        for (size_t j = 2 * i; j < 2 * width; j += head) {
            float a = qkv[j], b = qkv[j + 1];
            qkv[j] = c * a - s * b;
            qkv[j + 1] = s * a + c * b;
        }
    }
    ++position;
    check(window && window <= 512, "attention window");
    if (kv.size() == window) kv.pop_front();
    kv.emplace_back(qkv.begin() + width, qkv.end());
    Vec out(width);
    for (size_t h = 0; h < width; h += head) {
        float scores[512];
        for (size_t t = 0; t < kv.size(); ++t)
            scores[t] = std::inner_product(qkv.data() + h, qkv.data() + h + head,
                                           kv[t].data() + h, 0.f) * 0.125f;
        float peak = *std::max_element(scores, scores + kv.size()), sum = 0;
        for (size_t t = 0; t < kv.size(); ++t) {
            scores[t] = std::exp(scores[t] - peak);
            sum += scores[t];
        }
        for (size_t t = 0; t < kv.size(); ++t) {
            float prob = scores[t] / sum;
            const auto* v = kv[t].data() + width + h;
            for (size_t j = 0; j < head; ++j) out[h + j] += prob * v[j];
        }
    }
    return out;
}

void Dac::post(Vec& frame) {
    for (size_t layer = 0; layer < attention_.size(); ++layer) {
        string p = "quantizer.post_module.layers." + to_string(layer) + ".";
        auto residual = [&](const string& key, const Vec& y) {
            auto scale = weight(p + key + "_layer_scale.gamma").values();
            check(scale.size() == width && y.size() == width, p);
            for (size_t i = 0; i < width; ++i) frame[i] += scale[i] * y[i];
        };
        Vec z = frame;
        normalize(z, weight(p + "attention_norm.weight").values());
        auto a = attention_[layer].step(weight(p + "attention.wqkv.weight").mul(z));
        residual("attention", weight(p + "attention.wo.weight").mul(a));
        z = frame;
        normalize(z, weight(p + "ffn_norm.weight").values());
        auto gate = weight(p + "feed_forward.w1.weight").mul(z);
        auto up = weight(p + "feed_forward.w3.weight").mul(z);
        check(gate.size() == up.size(), p);
        for (size_t j = 0; j < gate.size(); ++j)
            gate[j] *= up[j] / (1.f + std::exp(-gate[j]));
        residual("ffn", weight(p + "feed_forward.w2.weight").mul(gate));
    }
    normalize(frame, weight("quantizer.post_module.norm.weight").values());
}

void Dac::convnext(Vec& x, const string& p) {
    auto get = [&](const string& suffix) { return weight(p + suffix).values(); };
    auto kernel = get(".dwconv.conv.weight"), bias = get(".dwconv.conv.bias");
    auto gain = get(".norm.weight"), shift = get(".norm.bias"), gamma = get(".gamma");
    auto b1 = get(".pwconv1.bias"), b2 = get(".pwconv2.bias");
    check(kernel.size() == 7 * width && bias.size() == width &&
          gamma.size() == width && b2.size() == width, p);
    Vec input = extend(filters_[p].history, x, 6 * width);
    for (size_t t = 0; t < x.size(); t += width) {
        Vec z = bias;
        for (size_t k = 0; k < 7; ++k)
            for (size_t j = 0; j < width; ++j)
                z[j] += input[t + (6 - k) * width + j] * kernel[j * 7 + 6 - k];
        normalize(z, gain, &shift);
        auto h = weight(p + ".pwconv1.weight").mul(z);
        check(h.size() == b1.size(), p);
        for (size_t j = 0; j < h.size(); ++j) {
            float v = h[j] + b1[j];
            h[j] = v * 0.5f * (1.f + std::erf(v * 0.70710678118f));
        }
        auto y = weight(p + ".pwconv2.weight").mul(h);
        check(y.size() == width, p);
        for (size_t j = 0; j < width; ++j) x[t + j] += gamma[j] * (y[j] + b2[j]);
    }
}

Vec Dac::convolve(const Vec& x, const string& p, size_t channels, size_t dilation, size_t stride, size_t hop) {
    constexpr size_t tile = 16;
    auto& f = filters_[p];
    auto& w = weight(p + ".conv.weight");
    if (f.bias.empty()) f.bias = weight(p + ".conv.bias").values();
    size_t out = f.bias.size(), kernel = w.shape.at(w.shape.size() - 1);
    check(out && kernel && kernel % stride == 0 && x.size() % channels == 0, p);
    // GGUF may omit the leading singleton axis of the final mono projection.
    const bool squeezed = out == 1 && stride == 1 && w.shape == std::vector<size_t>{channels, kernel};
    const auto expected = stride == 1 ? std::vector<size_t>{out, channels, kernel}
                                      : std::vector<size_t>{channels, out, kernel};
    check(squeezed || w.shape == expected, p);
    size_t taps = kernel / stride;
    // Encoder downsampling advances by hop input rows. A strided
    // decoder instead emits stride output phases per input row.
    const size_t reach = (taps - 1) * dilation;
    check(hop && hop <= reach + 1 && (hop == 1 || (stride == 1 && out != 1))
          && (x.size()/channels) % hop == 0, p);
    size_t count = x.size() / channels / hop;
    auto input = extend(f.history, x, (reach + 1 - hop) * channels);
    Vec y(count * stride * out);
    if (out == 1) {
        if (f.packed.empty()) f.packed = w.values();
        check(stride == 1 && f.packed.size() == channels * kernel, p);
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t row = 0; row < std::ptrdiff_t(count); ++row) {
            const auto t = size_t(row);
            float sum = 0;
            for (size_t k = 0; k < kernel; ++k)
                for (size_t c = 0; c < channels; ++c)
                    sum += input[(t + k * dilation) * channels + c] * f.packed[c * kernel + k];
            y[t] = sum + f.bias[0];
        }
        return y;
    }

    // Both causal convolution and transposed convolution reduce to a
    // projection per output phase. Arrange the coefficients once, with
    // adjacent lanes producing adjacent channels for vectorized FMAs.
    const size_t blocks = stride * out / tile;
    const size_t block_size = taps * channels * tile;
    check(out % tile == 0, p);
    if (f.packed.empty()) {
        Vec src = w.values();
        check(src.size() == blocks * block_size, p);
        f.packed.resize(src.size());
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t block = 0; block < std::ptrdiff_t(blocks); ++block) {
            const auto b = size_t(block);
            size_t phase = b * tile / out;
            size_t first = b * tile % out;
            auto* dst = f.packed.data() + b * block_size;
            for (size_t r = 0; r < taps; ++r) {
                for (size_t c = 0; c < channels; ++c) {
                    for (size_t j = 0; j < tile; ++j) {
                        size_t o = first + j;
                        *dst++ = stride == 1 ? src[(o * channels + c) * kernel + kernel - 1 - r]
                                             : src[(c * out + o) * kernel + r * stride + phase];
                    }
                }
            }
        }
    }

    // Four input times share each load. Padding the last tile only affects
    // the discarded lanes, so chunk size cannot change reduction order.
    input.resize(input.size() + 3 * hop * channels);
    constexpr size_t span = 64;
    const size_t groups = (count + span - 1) / span;
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t job = 0; job < std::ptrdiff_t(groups * blocks); ++job) {
        size_t b = size_t(job) % blocks, begin = size_t(job) / blocks * span;
        for (size_t t = begin; t < std::min(count, begin + span); t += 4) {
            alignas(64) float acc[4][tile] = {};
            auto* coeff = f.packed.data() + b * block_size;
            for (size_t r = 0; r < taps; ++r) {
                auto* row = input.data() + (t * hop + reach - r * dilation) * channels;
                for (size_t c = 0; c < channels; ++c, coeff += tile) {
                    for (size_t j = 0; j < tile; ++j) {
                        acc[0][j] += row[c] * coeff[j];
                        acc[1][j] += row[c + hop * channels] * coeff[j];
                        acc[2][j] += row[c + 2 * hop * channels] * coeff[j];
                        acc[3][j] += row[c + 3 * hop * channels] * coeff[j];
                    }
                }
            }
            for (size_t u = 0; u < 4 && t + u < count; ++u)
                for (size_t j = 0; j < tile; ++j)
                    y[(t + u) * stride * out + b * tile + j] = acc[u][j] + f.bias[b * tile % out + j];
        }
    }
    return y;
}

void Dac::snake(Vec& x, const string& p) const {
    Vec gain = weight(p + ".alpha").values();
    check(!gain.empty() && x.size() % gain.size() == 0, p);
    const size_t count = x.size() / gain.size();
    #pragma omp parallel for schedule(static) if(count > 16)
    for (std::ptrdiff_t row = 0; row < std::ptrdiff_t(count); ++row) {
        const auto t = size_t(row);
        for (size_t i = 0; i < gain.size(); ++i) {
            float& v = x[t * gain.size() + i];
            float s = std::sin(v * gain[i]);
            v += s * s / (gain[i] + 1e-9f);
        }
    }
}

Vec Dac::decode(const std::vector<Codes>& frames) {
    if (frames.empty()) return {};
    Vec x;
    x.reserve(frames.size() * width);
    for (const auto& frame : frames) {
        auto z = latent(frame);
        post(z);
        x.insert(x.end(), z.begin(), z.end());
    }
    for (int i = 0; i < 2; ++i) {
        string p = "quantizer.upsample." + to_string(i);
        x = convolve(x, p + ".0", width, 1, 2);
        check(x.size() == frames.size() * width * (2u << i), p);
        convnext(x, p + ".1");
    }
    x = convolve(x, "decoder.model.0", width);
    size_t channels = 1536;
    int stage = 0;
    for (int stride : {8, 8, 4, 2}) {
        string p = "decoder.model." + to_string(++stage) + ".block.";
        snake(x, p + "0");
        x = convolve(x, p + "1", channels, 1, stride);
        channels /= 2;
        int block = 1;
        for (int dilation : {1, 3, 9}) {
            string q = p + to_string(++block) + ".block.";
            Vec z = x;
            snake(z, q + "0");
            z = convolve(z, q + "1", channels, dilation);
            snake(z, q + "2");
            z = convolve(z, q + "3", channels);
            check(z.size() == x.size(), q);
            for (size_t j = 0; j < x.size(); ++j) x[j] += z[j];
        }
    }
    snake(x, "decoder.model.5");
    auto pcm = convolve(x, "decoder.model.6", channels);
    check(pcm.size() == 2048 * frames.size(), "decoder.model.6");
    for (auto& v : pcm) v = std::tanh(v);
    return pcm;
}

} // namespace fd3
