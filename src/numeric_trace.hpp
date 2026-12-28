#pragma once

#ifdef FD3_NUMERIC_TRACE
#include <bit>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>

namespace fd3 {
// Diagnostic builds only. Preserve FP32 bits without changing trace precision.
inline void numeric_row(std::ostream& out, const char* kind, size_t position, int layer,
                        std::span<const float> values) {
    std::string row(values.size() * 8, '0');
    size_t i = 0;
    for (float v : values) {
        uint32_t word = std::bit_cast<uint32_t>(v);
        for (int shift = 28; shift >= 0; shift -= 4)
            row[i++] = "0123456789abcdef"[(word >> shift) & 15];
    }
    out << "numeric " << kind << ' ' << position << ' ' << layer << ' ' << row << '\n';
}
} // namespace fd3
#endif
