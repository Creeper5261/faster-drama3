#include "speech.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>

namespace fd3 {
namespace {
constexpr int width = 2048, vocabulary = 4096, shared = 4;
constexpr int eos = 248046, first_voice = 248099;
constexpr int head_dim = 256, queries = 16, kv_heads = 2;

const Tensor& weight(const Model& model, const std::string& name,
                     std::vector<std::size_t> shape) {
    const Tensor& t = model["model_weights/" + name + ".weight"];
    if (t.shape != shape) throw std::runtime_error("Unexpected shape for " + name);
    return t;
}

void normalize(std::span<float> x, const Vec& scale) {
    while (!x.empty()) {
        auto head = x.first(scale.size());
        float sum = std::inner_product(head.begin(), head.end(), head.begin(), 0.f);
        float inv = 1.f / std::sqrt(sum / static_cast<float>(head.size()) + 1e-6f);
        for (std::size_t i = 0; i < head.size(); ++i)
            head[i] *= scale[i] * inv;
        x = x.subspan(scale.size());
    }
}

void add(Vec& x, const Vec& y) {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

double uniform(std::mt19937& rng) {
    const double low = rng();
    return (rng() + low * 0x1p-32) * 0x1p-32;
}

int draw(const Vec& logits, double u, float temperature = 0.7f, double p = 0.7) {
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(),
            [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid speech logits");

    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    auto end = ids.begin() + std::min<std::size_t>(30, ids.size());
    std::partial_sort(ids.begin(), end, ids.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });

    // Top-p uses the full vocabulary mass, excluding the crossing candidate
    // unless it is the highest-ranked token.
    const double peak = logits[ids.front()] / temperature;
    auto mass = [&](float x) { return std::exp(x / temperature - peak); };
    double total = 0;
    for (float x : logits) total += mass(x);
    std::array<double, 30> cdf{};
    cdf[0] = 1;
    int count = 1;
    while (ids.begin() + count < end) {
        double next = cdf[count - 1] + mass(logits[ids[count]]);
        if (next > p * total) break;
        cdf[count++] = next;
    }
    auto pos = std::lower_bound(cdf.begin(), cdf.begin() + count, u * cdf[count - 1]);
    return ids[pos - cdf.begin()];
}
} // namespace

Speech::Speech(const Model& model, std::uint64_t seed)
    : tokens_(&weight(model, "model.language_model.embed_tokens", {252288, width})),
      semantic_(&weight(model, "lm_head", {252288, width})),
      books_(&weight(model, "audio_decoder.codebook_embeddings", {10 * vocabulary, width})),
      rng_(static_cast<std::uint32_t>(seed)) {
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        auto& layer = layers_[i];
        bool common = i < shared;
        std::string base = common ? "audio_decoder_mtp_shared.layers." : "audio_decoder_mtp.layers.";
        base += std::to_string(common ? i : i - shared) + ".";
        auto scale = [&](const char* name, std::size_t n = width) {
            Vec s = weight(model, base + name, {n}).values();
            for (float& v : s) v += 1.f;
            return s;
        };
        layer.head = common ? nullptr : &weight(model,
            "audio_decoder_mtp.heads." + std::to_string(i - shared), {vocabulary, width});
        layer.embedding = &weight(model, base + (common ? "semantic_embedding" : "codebook_embedding"),
                                  {vocabulary, width});
        layer.mix = &weight(model, base + "eh_proj", {width, 2 * width});
        layer.embedding_scale = scale("enorm");
        layer.hidden_scale = scale("hnorm");
        layer.final_scale = scale("final_layernorm");
        base += "transformer_layer.";
        layer.attention_scale = scale("attention_norm");
        layer.query_scale = scale("attention.q_norm", head_dim);
        layer.key_scale = scale("attention.k_norm", head_dim);
        layer.ffn_scale = scale("ffn_norm");
        layer.qkv = &weight(model, base + "attention.wqkv", {9216, width});
        layer.output = &weight(model, base + "attention.wo", {width, 4096});
        layer.gate = &weight(model, base + "feed_forward.w1", {6144, width});
        layer.up = &weight(model, base + "feed_forward.w3", {6144, width});
        layer.down = &weight(model, base + "feed_forward.w2", {width, 6144});
    }
}

Vec Speech::Layer::attend(Vec packed) {
    constexpr int q_size = queries * head_dim, kv_size = kv_heads * head_dim;
    constexpr int stride = 2 * kv_size;
    const std::size_t position = cache.size() / stride;
    std::span<float> data(packed);
    auto q = data.first(q_size);
    auto gate_logits = data.subspan(q_size, q_size);
    auto k = data.subspan(2 * q_size, kv_size);
    normalize(q, query_scale);
    normalize(k, key_scale);

    // Partial RoPE rotates 32 adjacent pairs per head, leaving 192 channels alone.
    for (int pair = 0; pair < 32; ++pair) {
        float angle = static_cast<float>(position) / std::pow(1e7f, static_cast<float>(pair) / 32.f);
        float c = std::cos(angle), s = std::sin(angle);
        for (auto heads : {q, k}) {
            for (std::size_t a = 2 * pair; a < heads.size(); a += head_dim) {
                float x = heads[a], y = heads[a + 1];
                heads[a] = c * x - s * y;
                heads[a + 1] = s * x + c * y;
            }
        }
    }
    cache.insert(cache.end(), packed.end() - stride, packed.end());
    Vec out(q_size), scores(position + 1);
    for (int h = 0; h < queries; ++h) {
        auto query = q.subspan(h * head_dim, head_dim);
        auto group = cache.data() + (h / (queries / kv_heads)) * head_dim;
        for (std::size_t t = 0; t <= position; ++t)
            scores[t] = std::inner_product(query.begin(), query.end(), group + t * stride, 0.f) / 16.f;
        float maximum = *std::max_element(scores.begin(), scores.end());
        float sum = 0;
        for (float& score : scores) {
            score = std::exp(score - maximum);
            sum += score;
        }
        float* dst = out.data() + h * head_dim;
        for (std::size_t t = 0; t <= position; ++t) {
            const float* value = group + t * stride + kv_size;
            float prob = scores[t] / sum;
            for (int d = 0; d < head_dim; ++d) dst[d] += prob * value[d];
        }
    }
    for (int i = 0; i < q_size; ++i) out[i] /= 1.f + std::exp(-gate_logits[i]);
    return output->mul(out);
}

void Speech::tower(Vec hidden, Codes* codes) {
    if (hidden.size() != width) throw std::invalid_argument("Expected 2048 hidden values");
    int book = 0;
    for (auto& layer : layers_) {
        Vec input(width, 0.f);
        if (codes) {
            input = layer.embedding->row((*codes)[book]);
            if (&layer == &layers_.front() && previous_) {
                for (int b = 2; b < 10; ++b)
                    add(input, books_->row(b * vocabulary + (*previous_)[b]));
            }
        }
        normalize(input, layer.embedding_scale);
        normalize(hidden, layer.hidden_scale);
        input.insert(input.end(), hidden.begin(), hidden.end());
        hidden = layer.mix->mul(input);

        Vec norm = hidden;
        normalize(norm, layer.attention_scale);
        add(hidden, layer.attend(layer.qkv->mul(norm)));

        norm = hidden;
        normalize(norm, layer.ffn_scale);
        Vec gate = layer.gate->mul(norm);
        Vec up = layer.up->mul(norm);
        for (std::size_t j = 0; j < gate.size(); ++j)
            gate[j] *= up[j] / (1.f + std::exp(-gate[j]));
        add(hidden, layer.down->mul(gate));
        normalize(hidden, layer.final_scale);

        // The four shared layers and first residual layer all receive C0.
        if (codes && layer.head)
            (*codes)[++book] = draw(layer.head->mul(hidden), uniform(rng_));
    }
}

void Speech::prefill(const Vec& hidden) {
    if (previous_) throw std::logic_error("Cannot prefill after speech generation");
    tower(hidden, nullptr);
}

std::optional<Codes> Speech::sample(const Vec& hidden) {
    Vec logits = semantic_->mul_rows(hidden, first_voice, vocabulary);
    logits.insert(logits.begin(), semantic_->mul_rows(hidden, eos, 1).front());
    int code = draw(logits, uniform(rng_)) - 1;
    // Consume the second draw even when C0 is new, preserving the seeded stream.
    double retry = uniform(rng_);
    if (std::find(recent_.begin(), recent_.end(), code) != recent_.end())
        code = draw(logits, retry, 1.f, 0.95) - 1;
    if (code < 0) return std::nullopt;

    Codes result{code};
    tower(hidden, &result);
    recent_.push_back(code);
    if (recent_.size() > 16) recent_.pop_front();
    previous_ = result;
    return result;
}

Vec Speech::feedback(const Codes& codes) const {
    if (codes[0] < 0 || codes[0] >= vocabulary || codes[1] < 0 || codes[1] >= vocabulary)
        throw std::out_of_range("Invalid speech feedback code");
    Vec result = tokens_->row(first_voice + codes[0]);
    add(result, books_->row(vocabulary + codes[1]));
    for (float& x : result) x *= 1.f / std::numbers::sqrt2_v<float>;
    return result;
}

} // namespace fd3
