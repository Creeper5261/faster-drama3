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

    // Signed Q8_0 values, different scales and a non-constant activation.
    unsigned char quant[68] = {0,56};
    quant[35] = 60;
    fd3::Vec x(64);
    float dot = 0;
    for (int j = 0; j < 64; ++j) {
        int q = (j*23)%256 - 128;
        quant[2 + j + 2*(j/32)] = static_cast<unsigned char>(q);
        x[j] = (j%7) - 3;
        dot += q * (j < 32 ? .5f : 1.f) * x[j];
    }
    fd3::Tensor q8{{1,64},8,quant,sizeof quant};
    if (q8.mul(x)[0] != dot || q8.values()[0] != -64) throw std::runtime_error("Q8_0");

    // FP16 includes a tail, a subnormal and both signs.
    unsigned char halves[] = {0,60,0,188,0,56,0,64,0,0,0,192,0,52,0,184,1,0};
    fd3::Tensor fp16{{1,9},1,halves,sizeof halves};
    if (fp16.row(0) != fd3::Vec{1,-1,.5f,2,0,-2,.25f,-.5f,0x1p-24f} ||
        fp16.mul({1,2,3,4,5,6,7,8,0})[0] != -5.75f) throw std::runtime_error("FP16");

    // The final reduction must pair lanes 0+4 and 2+6 before adding 1+5 and 3+7.
    fd3::Vec tricky{1e20f,1,-1e20f,2,1,3,2,4};
    fd3::Tensor fp32{{1,8},0,reinterpret_cast<const unsigned char*>(tricky.data()),32};
    if (fp32.mul(fd3::Vec(8,1))[0] != 10) throw std::runtime_error("FP32 reduction");

    // Exercise the OpenMP slice path with a distinct value at every index.
    fd3::Vec weights(514 * 256);
    for (size_t i = 0; i < 514; ++i) weights[i * 256] = float(i + 1);
    fd3::Tensor matrix{{514,256},0,reinterpret_cast<const unsigned char*>(weights.data()),
                       weights.size() * sizeof(float)};
    auto slice = matrix.mul_rows(fd3::Vec(256,1),2,512);
    for (size_t i = 0; i < 512; ++i)
        if (slice.at(i) != float(i + 3)) throw std::runtime_error("parallel row index");
}
