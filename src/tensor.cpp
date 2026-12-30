#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <stdexcept>
#include <omp.h>

namespace fd3 {
namespace {
using Byte = unsigned char;
float half(const Byte* p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _cvtsh_ss(bits);
}
float sum(__m256 a) {
    auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    b = _mm_add_ps(b, _mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b,b,1)));
}
__m256 q8(const Byte* p) {
    auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
}
// Q4_K stores eight affine pairs in twelve bytes, with two groups per byte plane.
template<bool dot>
float q4_block(const Byte* p, const float* x, float* dst) {
    const float d = half(p), m = half(p+2);
    const auto s = p+4;
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 8; ++g) {
        int scale = g < 4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        int bias = g < 4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        auto a = _mm256_set1_ps(d * scale), b = _mm256_set1_ps(m * bias);
        auto bytes = p + 16 + g/2 * 32;
        for (int j = 0; j < 32; j += 8) {
            auto u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes+j));
            if (g&1) u = _mm_srli_epi16(u, 4);
            u = _mm_and_si128(u, _mm_set1_epi8(15));
            auto v = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u)), a, b);
            if constexpr (dot) acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(x+g*32+j), acc);
            else _mm256_storeu_ps(dst+g*32+j, v);
        }
    }
    return sum(acc);
}

float product(int type, const Byte* p, const float* x, size_t n) {
    __m256 a = _mm256_setzero_ps();
    if (type == 12) {
        float total = 0;
        for (size_t i = 0; i < n; i += 256, p += 144)
            total += q4_block<true>(p, x+i, nullptr);
        return total;
    }
    if (type == 8) {
        for (size_t i = 0; i < n; i += 32, p += 34) {
            auto z = _mm256_setzero_ps();
            for (int j = 0; j < 32; j += 8)
                z = _mm256_fmadd_ps(q8(p+2+j), _mm256_loadu_ps(x+i+j), z);
            a = _mm256_fmadd_ps(z, _mm256_set1_ps(half(p)), a);
        }
        return sum(a);
    }
    size_t i = 0;
    for (; i+8 <= n; i += 8) {
        auto w = type == 1 ? _mm256_cvtph_ps(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(p+i*2))) :
            _mm256_loadu_ps(reinterpret_cast<const float*>(p)+i);
        a = _mm256_fmadd_ps(w, _mm256_loadu_ps(x+i), a);
    }
    float total = sum(a);
    // Match the fused vector path even if the compiler vectorizes part of the tail.
    for (; i < n; ++i) {
        float w = type == 1 ? half(p+i*2) : reinterpret_cast<const float*>(p)[i];
        total = std::fma(x[i], w, total);
    }
    return total;
}

size_t rows(const Tensor& t) {
    return std::accumulate(t.shape.begin(), t.shape.end()-1, size_t{1}, std::multiplies<>{});
}
Vec unpack(int type, const Byte* p, size_t n) {
    Vec v(n);
    if (!type) std::memcpy(v.data(), p, n*4);
    if (type == 1) {
        size_t i = 0;
        for (; i+8 <= n; i += 8)
            _mm256_storeu_ps(v.data()+i, _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+i*2))));
        for (; i < n; ++i) v[i] = half(p+i*2);
    }
    if (type == 8) {
        for (size_t i = 0; i < n; i += 32, p += 34)
            for (int j = 0; j < 32; j += 8)
                _mm256_storeu_ps(v.data()+i+j, _mm256_mul_ps(q8(p+2+j), _mm256_set1_ps(half(p))));
    }
    if (type == 12)
        for (size_t i = 0; i < n; i += 256, p += 144)
            q4_block<false>(p, nullptr, v.data()+i);
    return v;
}
}

Vec Tensor::row(size_t index) const {
    auto n = rows(*this);
    if (index >= n) throw std::out_of_range("tensor row");
    return unpack(type, data+index*(bytes/n), shape.back());
}
Vec Tensor::values() const {
    return unpack(type, data, rows(*this)*shape.back());
}
Vec Tensor::mul_rows(const Vec& x, size_t start, size_t count) const {
    size_t n = rows(*this);
    if (x.size() != shape.back() || start > n || count > n-start)
        throw std::invalid_argument("invalid matrix slice");
    Vec out(count);
    auto stride = bytes/n;
    auto run = [&](size_t i) {
        out[i] = product(type, data + stride*(start+i), x.data(), x.size());
    };
    if (count*x.size() < 131072 || omp_in_parallel()) {
        for (size_t i = 0; i < count; ++i) run(i);
    } else {
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(count); ++i) run(size_t(i));
    }
    return out;
}
Vec Tensor::mul(const Vec& x, size_t expert) const {
    if (shape.size() < 2 || expert >= rows(*this)/shape[shape.size()-2])
        throw std::out_of_range("matrix index");
    size_t n = shape[shape.size()-2];
    return mul_rows(x, n*expert, n);
}
}
