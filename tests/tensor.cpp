#include "model.hpp"
#include <cmath>
#include <stdexcept>

int main() {
    // Unit scales, half-unit offsets, each of the eight groups has a distinct code.
    unsigned char data[144] = {0,60,0,56};
    for (int i = 0; i < 4; ++i) {
        data[4+i] = 65+i;
        data[8+i] = 129+i;
        data[12+i] = 17*(i+1);
        for (int j = 0; j < 32; ++j) data[16+i*32+j] = 2*i + 16*(2*i+1);
    }
    fd3::Tensor t{{1,256},12,data,sizeof data};
    auto row = t.row(0);
    float expected = 0;
    for (int j = 0; j < 256; ++j) {
        int g = j/32;
        float v = (1+g%4+(g>=4 ? 16 : 0))*g - .5f*(1+g%4+(g>=4 ? 32 : 0));
        if (row[j] != v) throw std::runtime_error("Q4_K unpack");
        expected += v;
    }
    if (t.mul(fd3::Vec(256,1))[0] != expected) throw std::runtime_error("Q4_K dot");

    // Exercise the OpenMP slice path with a distinct value at every index.
    fd3::Vec weights(514 * 256);
    for (size_t i = 0; i < 514; ++i) weights[i * 256] = float(i + 1);
    fd3::Tensor matrix{{514,256},0,reinterpret_cast<const unsigned char*>(weights.data()),
                       weights.size() * sizeof(float)};
    auto slice = matrix.mul_rows(fd3::Vec(256,1),2,512);
    for (size_t i = 0; i < 512; ++i)
        if (slice.at(i) != float(i + 3)) throw std::runtime_error("parallel row index");
}
