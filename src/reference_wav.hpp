#pragma once
#include "model.hpp"

namespace fd3 {
// Return unpadded mono FP32 samples at the codec's native rate.
Vec read_reference_wav(const std::filesystem::path&, size_t max_frames);
Vec read_reference_wav(std::span<const unsigned char>, size_t max_frames);
}
