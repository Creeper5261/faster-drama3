#pragma once

#include <cstddef>

namespace fd3::convert {
// Inputs are finite, dequantized model weights. Outputs may be unaligned.
// Counts are elements, in whole blocks of 256 (144 bytes) or 32 (34 bytes).
void quantize_q4_k(const float* src, unsigned char* dst, std::size_t count);
void quantize_q8_0(const float* src, unsigned char* dst, std::size_t count);
}
