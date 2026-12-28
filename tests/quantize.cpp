#include "../tools/quantize.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

using namespace fd3::convert;
using Byte = unsigned char;

// One synthetic block encoded by ggml quantize_row_q4_K_ref at fd36a77.
// The eight groups have different ranges to exercise the split 6-bit fields.
constexpr std::array<Byte, 144> reference = {
    68, 14, 237, 25, 136, 144, 215, 223, 136, 208, 214, 223, 120, 14, 136, 255,
    193, 106, 243, 140, 38, 191, 89, 226, 123, 21, 174, 56, 209, 106, 244, 157,
    38, 176, 89, 227, 140, 21, 174, 72, 210, 123, 4, 157, 55, 192, 89, 227,
    72, 209, 122, 4, 157, 55, 192, 89, 243, 140, 37, 191, 72, 225, 123, 4,
    174, 55, 192, 106, 243, 156, 38, 191, 89, 226, 123, 21, 174, 71, 209, 106,
    192, 89, 226, 139, 21, 190, 72, 209, 122, 4, 157, 54, 192, 89, 243, 140,
    37, 190, 72, 226, 123, 4, 173, 55, 209, 106, 243, 156, 38, 191, 88, 226,
    55, 193, 106, 243, 140, 38, 191, 89, 226, 123, 21, 174, 56, 209, 106, 244,
    157, 38, 176, 89, 227, 140, 21, 174, 72, 210, 123, 4, 157, 55, 192, 89
};

int main() {
    float x[512] = {};
    for (int i = 0; i < 256; ++i)
        x[i] = ((i*113+11)%193-96)*(i/32+1)/4096.f;

    std::array<Byte, 290> encoded;
    encoded.fill(0xaa);
    quantize_q4_k(x, encoded.data()+1, 512);
    if (encoded.front() != 0xaa || encoded.back() != 0xaa ||
        !std::equal(reference.begin(), reference.end(), encoded.begin()+1) ||
        !std::all_of(encoded.begin()+145, encoded.end()-1, [](Byte b){ return b == 0; })) {
        std::fputs("Q4_K block mismatch\n", stderr);
        return 1;
    }

    // Scale 1, round exact ties away from zero, then encode a zero block.
    float y[64] = {127, -127, 0.5f, -0.5f, 2.5f, -2.5f};
    constexpr std::array<Byte, 68> expected = {0,60,127,129,1,255,3,253};
    encoded.fill(0xaa);
    quantize_q8_0(y, encoded.data()+1, 64);
    if (encoded.front() != 0xaa || encoded[69] != 0xaa ||
        !std::equal(expected.begin(), expected.end(), encoded.begin()+1)) {
        std::fputs("Q8_0 block mismatch\n", stderr);
        return 1;
    }

    for (auto pack : {quantize_q4_k, quantize_q8_0}) {
        try {
            pack(x, encoded.data(), 31);
            std::fputs("Accepted a partial block\n", stderr);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
}
