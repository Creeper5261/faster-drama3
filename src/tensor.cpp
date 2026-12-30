#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include "tensor_simd.hpp"
#include <numeric>
#include <stdexcept>
#include <omp.h>

namespace fd3 {
namespace {
using namespace simd;
// Q4_K stores eight affine pairs in twelve bytes, with two groups per byte plane.
template<bool dot>
float q4_block(const Byte* p, const float* x, float* dst) {
    const float d = half(p), m = half(p+2);
    const auto s = p+4;
    Lanes acc = splat(0);
    for (int g = 0; g < 8; ++g) {
        int scale = g < 4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        int bias = g < 4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        auto a = splat(d * scale), b = splat(m * bias);
        auto bytes = p + 16 + g/2 * 32;
        for (int j = 0; j < 32; j += 8) {
            auto v = q4(bytes+j, g&1, a, b);
            if constexpr (dot) acc = madd(v, load(x+g*32+j), acc);
            else store(dst+g*32+j, v);
        }
    }
    return sum(acc);
}

float product(int type, const Byte* p, const float* x, size_t n) {
    Lanes a = splat(0);
    if (type == 12) {
        float total = 0;
        for (size_t i = 0; i < n; i += 256, p += 144)
            total += q4_block<true>(p, x+i, nullptr);
        return total;
    }
    if (type == 8) {
        for (size_t i = 0; i < n; i += 32, p += 34) {
            auto z = splat(0);
            for (int j = 0; j < 32; j += 8)
                z = madd(q8(p+2+j), load(x+i+j), z);
            a = madd(z, splat(half(p)), a);
        }
        return sum(a);
    }
    size_t i = 0;
    for (; i+8 <= n; i += 8) {
        auto w = type == 1 ? fp16(p+i*2) : load(reinterpret_cast<const float*>(p)+i);
        a = madd(w, load(x+i), a);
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
            store(v.data()+i, fp16(p+i*2));
        for (; i < n; ++i) v[i] = half(p+i*2);
    }
    if (type == 8) {
        for (size_t i = 0; i < n; i += 32, p += 34)
            for (int j = 0; j < 32; j += 8)
                store(v.data()+i+j, mul(q8(p+2+j), splat(half(p))));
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
