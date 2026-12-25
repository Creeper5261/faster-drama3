#include "backbone.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace fd3 {
namespace {

constexpr char root[] = "model_weights/model.language_model.";

float dot(const float* a, const float* b, size_t n) {
    float sum = 0;
    #pragma omp simd reduction(+:sum)
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void accumulate(Vec& x, const Vec& update, float gain = 1) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += gain * update[i];
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

float silu(float x) {
    return x * sigmoid(x);
}

Vec rms(Vec x, const Vec& scale) {
    const size_t d = scale.size();
    for (size_t i = 0; i < x.size(); i += d) {
        float* head = x.data() + i;
        const float inv = 1.f / std::sqrt(dot(head, head, d) / float(d) + 1e-6f);
        for (size_t j = 0; j < d; ++j) head[j] *= inv * scale[j];
    }
    return x;
}

void softmax(Vec& x) {
    const float peak = *std::max_element(x.begin(), x.end());
    float sum = 0;
    for (float& v : x) {
        v = std::exp(v - peak);
        sum += v;
    }
    if (!(sum > 0)) throw std::runtime_error("invalid backbone attention or routing score");
    for (float& v : x) v /= sum;
}

} // namespace

Backbone::Backbone(const Model& model, std::ostream* trace)
    : model_(model), trace_(trace) {
    auto checked = [&](const std::string& name, const std::vector<size_t>& dims) -> const Tensor& {
        const auto& t = model[name];
        if (t.shape != dims) throw std::runtime_error("unexpected tensor shape for " + name);
        return t;
    };
    // Qwen's regular RMSNorm parameters encode an offset from unit gain.
    auto scale = [&](const std::string& name, size_t width) {
        Vec s = checked(name + ".weight", {width}).values();
        for (float& v : s) v += 1;
        return s;
    };
    output_scale_ = scale(std::string(root) + "norm", 2048);
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& l = layers_[i];
        l.prefix = std::string(root) + "layers." + std::to_string(i) + ".";
        l.input_scale = scale(l.prefix + "input_layernorm", 2048);
        l.post_scale = scale(l.prefix + "post_attention_layernorm", 2048);
        const auto mlp = l.prefix + "mlp.";
        checked(mlp + "gate.weight", {256, 2048});
        l.shared_gate = checked(mlp + "shared_expert_gate.weight", {2048}).values();
        for (auto suffix : {"gate_proj.weight", "up_proj.weight"}) {
            checked(mlp + "experts." + suffix, {256, 512, 2048});
            checked(mlp + "shared_expert." + suffix, {512, 2048});
        }
        checked(mlp + "experts.down_proj.weight", {256, 2048, 512});
        checked(mlp + "shared_expert.down_proj.weight", {2048, 512});
        if (i % 4 == 3) {
            const auto p = l.prefix + "self_attn.";
            l.q_scale = scale(p + "q_norm", 256);
            l.k_scale = scale(p + "k_norm", 256);
            checked(p + "q_proj.weight", {8192, 2048});
            checked(p + "k_proj.weight", {512, 2048});
            checked(p + "v_proj.weight", {512, 2048});
            checked(p + "o_proj.weight", {2048, 4096});
        } else {
            const auto p = l.prefix + "linear_attn.";
            checked(p + "in_proj_qkv.weight", {8192, 2048});
            checked(p + "in_proj_z.weight", {4096, 2048});
            checked(p + "in_proj_a.weight", {32, 2048});
            checked(p + "in_proj_b.weight", {32, 2048});
            checked(p + "out_proj.weight", {2048, 4096});
            l.filter = checked(p + "conv1d.weight", {8192, 1, 4}).values();
            l.rate = checked(p + "A_log", {32}).values();
            for (float& v : l.rate) v = std::exp(v);
            l.bias = checked(p + "dt_bias", {32}).values();
            l.delta_scale = checked(p + "norm.weight", {128}).values();
            l.state.resize(4096 * 128);
        }
    }
}

Vec Backbone::recurrent(Layer& l, const Vec& input) {
    const auto p = l.prefix + "linear_attn.";
    l.history[position_ % 4] = model_[p + "in_proj_qkv.weight"].mul(input);
    const Vec z = model_[p + "in_proj_z.weight"].mul(input);
    const Vec a = model_[p + "in_proj_a.weight"].mul(input);
    const Vec b = model_[p + "in_proj_b.weight"].mul(input);

    Vec qkv(8192);
    for (size_t lag = 0; lag < 4 && lag <= position_; ++lag) {
        const Vec& row = l.history[(position_ - lag) % 4];
        for (size_t i = 0; i < row.size(); ++i)
            qkv[i] += row[i] * l.filter[4 * i + 3 - lag];
    }
    for (float& v : qkv) v = silu(v);
    for (size_t i = 0; i < 4096; i += 128) {
        float* head = qkv.data() + i;
        const float length = std::max(std::sqrt(dot(head, head, 128)), 1e-6f);
        for (int j = 0; j < 128; ++j) head[j] /= length;
    }

    Vec y(4096);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < 32; ++h) {
        // Adjacent value heads share Q and K, but never share their delta state.
        const float* query = qkv.data() + (h / 2) * 128;
        const float* key = query + 2048;
        const float t = a[h] + l.bias[h];
        const float dt = std::max(t, 0.f) + std::log1p(std::exp(-std::abs(t)));
        const float decay = std::exp(-l.rate[h] * dt);
        const float beta = sigmoid(b[h]);
        for (int j = h * 128; j < (h + 1) * 128; ++j) {
            float* row = l.state.data() + j * 128;
            const float delta = beta * (qkv[4096 + j] - decay * dot(row, key, 128));
            for (int k = 0; k < 128; ++k) row[k] = decay * row[k] + delta * key[k];
            y[j] = dot(row, query, 128) / std::sqrt(128.f);
        }
    }
    y = rms(std::move(y), l.delta_scale);
    for (size_t j = 0; j < y.size(); ++j) y[j] *= silu(z[j]);
    return model_[p + "out_proj.weight"].mul(y);
}

Vec Backbone::attention(Layer& l, const Vec& input) {
    const auto p = l.prefix + "self_attn.";
    const Vec qg = model_[p + "q_proj.weight"].mul(input);
    Vec q(4096);
    for (int h = 0; h < 16; ++h)
        std::copy_n(qg.data() + 512 * h, 256, q.data() + 256 * h);
    q = rms(std::move(q), l.q_scale);
    Vec k = rms(model_[p + "k_proj.weight"].mul(input), l.k_scale);
    const Vec v = model_[p + "v_proj.weight"].mul(input);

    // NeoX pairing rotates only the first 64 lanes of each 256-lane head.
    for (int i = 0; i < 32; ++i) {
        const float angle = float(position_) / std::pow(1e7f, float(i) / 32.f);
        const float c = std::cos(angle), s = std::sin(angle);
        for (Vec* matrix : {&q, &k}) {
            for (size_t lane = i; lane < matrix->size(); lane += 256) {
                const float x = (*matrix)[lane], y = (*matrix)[lane + 32];
                (*matrix)[lane] = x * c - y * s;
                (*matrix)[lane + 32] = x * s + y * c;
            }
        }
    }
    l.keys.insert(l.keys.end(), k.begin(), k.end());
    l.values.insert(l.values.end(), v.begin(), v.end());

    Vec y(4096);
    Vec scores(position_ + 1);
    for (int h = 0; h < 16; ++h) {
        const size_t kv = (h / 8) * 256;
        for (size_t t = 0; t <= position_; ++t)
            scores[t] = dot(q.data() + h * 256, l.keys.data() + 512 * t + kv, 256) / 16.f;
        softmax(scores);
        float* head = y.data() + h * 256;
        for (size_t t = 0; t <= position_; ++t) {
            const float* value = l.values.data() + 512 * t + kv;
            for (int j = 0; j < 256; ++j) head[j] += scores[t] * value[j];
        }
        for (int j = 0; j < 256; ++j) head[j] *= sigmoid(qg[h * 512 + 256 + j]);
    }
    return model_[p + "o_proj.weight"].mul(y);
}

void Backbone::mixture(size_t index, const Vec& input, Vec& residual) {
    const auto& l = layers_[index];
    const auto p = l.prefix + "mlp.";
    Vec prob = model_[p + "gate.weight"].mul(input);
    softmax(prob);
    std::array<int, 256> order;
    std::iota(order.begin(), order.end(), 0);
    constexpr int active = 8;
    std::partial_sort(order.begin(), order.begin() + active, order.end(), [&](int a, int b) {
        return prob[a] == prob[b] ? a > b : prob[a] > prob[b];
    });
    float total = 0;
    for (int j = 0; j < active; ++j) total += prob[order[j]];
    if (trace_) {
        auto precision = trace_->precision(9);
        *trace_ << "route " << position_ << ' ' << index;
        for (int j = 0; j < active; ++j)
            *trace_ << ' ' << order[j] << ' ' << prob[order[j]] / total;
        *trace_ << '\n';
        trace_->precision(precision);
    }

    auto expert = [&](const Tensor& gate, const Tensor& up, const Tensor& down, int id) {
        Vec hidden = gate.mul(input, id);
        const Vec u = up.mul(input, id);
        for (size_t j = 0; j < hidden.size(); ++j) hidden[j] = silu(hidden[j]) * u[j];
        return down.mul(hidden, id);
    };
    const auto& gate = model_[p + "experts.gate_proj.weight"];
    const auto& up = model_[p + "experts.up_proj.weight"];
    const auto& down = model_[p + "experts.down_proj.weight"];
    std::array<Vec, active> outputs;
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < active; ++j)
        outputs[j] = expert(gate, up, down, order[j]);

    // Preserve routing order even when experts complete out of order.
    for (int j = 0; j < active; ++j)
        accumulate(residual, outputs[j], prob[order[j]] / total);
    const Vec shared = expert(model_[p + "shared_expert.gate_proj.weight"],
                              model_[p + "shared_expert.up_proj.weight"],
                              model_[p + "shared_expert.down_proj.weight"], 0);
    accumulate(residual, shared, sigmoid(dot(l.shared_gate.data(), input.data(), 2048)));
}

Vec Backbone::step(Vec x) {
    if (x.size() != 2048) throw std::invalid_argument("expected 2048 backbone input values");
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& l = layers_[i];
        const Vec input = rms(x, l.input_scale);
        accumulate(x, i % 4 == 3 ? attention(l, input) : recurrent(l, input));
        mixture(i, rms(x, l.post_scale), x);
        for (float v : x) {
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite output from " + l.prefix);
        }
    }
    ++position_;
    return rms(std::move(x), output_scale_);
}

} // namespace fd3
