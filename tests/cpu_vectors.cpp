// Compare the actual CPU paths on different hosts, without redistributing weights.
#include "sampling.hpp"
#include "../tools/quantize.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {
using namespace fd3;
using Bytes = std::vector<unsigned char>;

template<class T>
void save(const std::string& name, const std::vector<T>& data) {
    std::ofstream out(name + ".bin", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    out.close();
}

void check_matrix(std::string name, int type, const auto& weights, const Vec& x) {
    Tensor t{{2, 64, x.size()}, type, reinterpret_cast<const unsigned char*>(weights.data()),
             weights.size() * sizeof(weights.front())};
    auto result = t.mul(x, 1); // 64 x 2048 also takes the parallel path.
    auto slice = t.mul_rows(x, 65, 7);
    if (!std::equal(slice.begin(), slice.end(), result.begin()+1))
        throw std::runtime_error("matrix slice disagrees with expert product");
    save(name + "-row", t.row(71));
    save(name + "-dot", result);
}

void sample(std::string name, Mode mode) {
    std::vector<uint16_t> codes;
    Vec semantic(4097, -80.f), residual(4096);
    for (unsigned seed : {17, 901}) {
        Sampler sampler(seed, {mode});
        for (int i = 1; i <= 12; ++i) semantic[i] = -float(i/2) / 8;
        for (int frame = 0; frame < 24; ++frame) {
            semantic[0] = frame == 23 ? 80.f : -80.f;
            codes.push_back(sampler.semantic(semantic));
            if (!codes.back()) break;
            for (int book = 1; book < 10; ++book) {
                for (int i = 0; i < 4096; ++i)
                    residual[i] = -float((i*43 + book*11 + frame*3) % 601) / 32;
                codes.push_back(sampler.residual(residual));
            }
        }
    }
    save(name, codes);
}
}

int main() {
    std::mt19937 gen(2026);
    auto next = [&]() { return (int(gen() % 4095) - 2047) / 911.f; };
    Vec x(2048), w(128*x.size());
    std::generate(x.begin(), x.end(), next);
    std::generate(w.begin(), w.end(), next);
    Bytes q4(w.size()/256*144), q8(w.size()/32*34);
    convert::quantize_q4_k(w.data(), q4.data(), w.size());
    convert::quantize_q8_0(w.data(), q8.data(), w.size());
    save("q4-pack", q4);
    save("q8-pack", q8);
    check_matrix("q4", 12, q4, x);
    check_matrix("q8", 8, q8, x);
    x.resize(19); // two full vectors and a scalar tail
    w.resize(128*x.size());
    std::vector<uint16_t> half(w.size());
    for (auto& h : half) h = (gen() & 0x8fff) | 0x3000;
    check_matrix("fp16", 1, half, x);
    check_matrix("fp32", 0, w, x);
    sample("standard", Mode::standard);
    sample("ras", Mode::ras);
    sample("argmax", Mode::argmax);
}
