#pragma once
#include <bit>
#include <cstdint>
#include <span>

namespace fd3 {
// Rolling checksums are only locators. Acceptance compares every code, not hashes.
struct Signature {
    uint64_t bits = 14695981039346656037ull;
    void append(uint32_t word) { bits = (bits ^ word) * 1099511628211ull; }
};

inline uint64_t signature(std::span<const float> values) {
    Signature s;
    for (float v : values) s.append(std::bit_cast<uint32_t>(v));
    return s.bits;
}
} // namespace fd3
