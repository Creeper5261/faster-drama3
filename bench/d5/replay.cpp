// c++ -std=c++20 -O3 -Isrc bench/d5/replay.cpp src/sampling.cpp -o replay
// Local test protocol for cross.py, native-endian 32-bit values.
#include "sampling.hpp"
#include <cstdint>
#include <iostream>
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
template<class T> T read() {
    static_assert(sizeof(T) == 4);
    T value{};
    std::cin.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

fd3::Vec scores(int n) {
    fd3::Vec result(n);
    std::cin.read(reinterpret_cast<char*>(result.data()), n * sizeof(float));
    return result;
}
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    auto seed = read<uint32_t>();
    fd3::Sampling opt;
    opt.temperature = read<float>();
    opt.top_k = read<int>();
    opt.top_p = read<float>();
    auto n = read<int>();
    fd3::Sampler sampler(seed, opt);
    sampler.trace(true);
    for (int frame = 0; frame <= n; ++frame) {
        // Overwrite the 16-token RAS window without rewinding the RNG.
        for (int i = 0; i < 16; ++i) sampler.observe(read<int>());
        int main_id = sampler.semantic(scores(4097));
        std::cout << "main " << frame << ' ' << main_id << '\n';
        if (frame < n)
            for (int i = 0; i < 9; ++i) sampler.residual(scores(4096));
        sampler.flush(std::cout, frame);
    }
    return std::cin.peek() == EOF ? 0 : 1;
}
