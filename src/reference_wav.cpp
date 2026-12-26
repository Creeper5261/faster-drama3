#include "reference_wav.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace fd3 {
namespace {
using Byte=unsigned char;
constexpr uint32_t rate=44100;

uint32_t u16(const Byte* b) { return b[0] | uint32_t(b[1])<<8; }
uint32_t u32(const Byte* b) { return u16(b) | u16(b+2)<<16; }

float sample(const Byte* b, unsigned bytes, bool floating) {
    if (floating) {
        float v=std::bit_cast<float>(u32(b));
        if (!std::isfinite(v) || std::abs(v)>16)
            throw std::invalid_argument("invalid float WAV sample");
        return v;
    }
    if (bytes==1) return (int(b[0])-128)/128.f;
    uint32_t bits=u16(b);
    if (bytes>=3) bits|=uint32_t(b[2])<<16;
    if (bytes==4) bits|=uint32_t(b[3])<<24;
    return std::bit_cast<int32_t>(bits<<(32-8*bytes))/2147483648.f;
}

// Polyphase Hann-windowed sinc, six zero crossings at 99% of the lower
// Nyquist rate. Use only the nonzero support of each fractional phase.
Vec resample(const Vec& x, uint32_t input_rate, size_t count) {
    const int g=std::gcd(input_rate,rate);
    const int in=input_rate/g, out=rate/g;
    const float cutoff=.99f*std::min(in,out);
    const int radius=int(std::ceil(6*in/cutoff));
    Vec y(count);
    for (int phase=0; phase<out && size_t(phase)<count; ++phase) {
        const int origin=int(int64_t(phase)*in/out)-radius;
        Vec taps(2*radius+1);
        for (int j=0; j<=2*radius; ++j) {
            float t=(float(origin+j)/in-float(phase)/out)*cutoff;
            if (std::abs(t)>=6) continue;
            float a=t*std::numbers::pi_v<float>;
            float w=std::cos(a/12);
            taps[j]=(t==0 ? 1.f : std::sin(a)/a)*(w*w*(cutoff/in));
        }
        int start=origin;
        for (size_t i=phase; i<count; i+=out, start+=in) {
            float sum=0;
            int last=std::min(int(taps.size()),int(x.size())-start);
            for (int j=std::max(0,-start); j<last; ++j) sum+=x[start+j]*taps[j];
            y[i]=sum;
        }
    }
    return y;
}

template<class Read>
Vec parse_wav(uint64_t file_size, Read read, size_t max_frames) {
    Byte buf[40]{};
    read(0,buf,12);
    const uint64_t end=uint64_t(u32(buf+4))+8;
    if (std::memcmp(buf,"RIFF",4) || std::memcmp(buf+8,"WAVE",4) ||
        file_size < end) throw std::invalid_argument("expected RIFF WAVE");
    uint32_t format=0, channels=0, hz=0, bytes=0, stride=0;
    uint64_t offset=0, size=0;
    for (uint64_t pos=12; pos+8<=end;) {
        read(pos,buf,8);
        pos+=8;
        const uint64_t n=u32(buf+4);
        if (n>end-pos) throw std::invalid_argument("truncated WAV chunk");
        if (!std::memcmp(buf,"fmt ",4)) {
            if (format || n<16) throw std::invalid_argument("invalid WAV fmt chunk");
            read(pos,buf,std::min<uint64_t>(n,40));
            format=u16(buf);
            channels=u16(buf+2);
            hz=u32(buf+4);
            stride=u16(buf+12);
            const unsigned bits=u16(buf+14);
            bytes=bits/8;
            if (format==0xfffe) {
                constexpr Byte suffix[]={0,0,16,0,128,0,0,170,0,56,155,113};
                if (n<40 || u16(buf+16)<22 || 18+u16(buf+16)>n || u16(buf+18)>bits ||
                    std::memcmp(buf+28,suffix,12))
                    throw std::invalid_argument("invalid extended WAV format");
                format=u32(buf+24);
            }
            if (channels<1 || channels>8 || hz<8000 || hz>192000 || stride!=channels*bytes ||
                u32(buf+8)!=hz*stride || !bytes || bytes>4 || bits%8 || !(format==1 || (format==3 && bytes==4)))
                throw std::invalid_argument("expected PCM8/16/24/32 or float32 WAV at 8..192 kHz");
        } else if (!std::memcmp(buf,"data",4)) {
            if (offset) throw std::invalid_argument("multiple WAV data chunks");
            offset=pos;
            size=n;
        }
        pos+=n+(n&1);
    }
    if (!stride || !size || size%stride) throw std::invalid_argument("empty or unaligned WAV");
    size_t samples=size/stride;
    const size_t count=(uint64_t(samples)*rate+hz-1)/hz;
    if (count>max_frames*2048) throw std::length_error("reference WAV exceeds frame capacity");
    Vec x(samples);
    std::vector<Byte> block(4096*stride);
    for (size_t start=0; start<samples; start+=4096) {
        size_t len=std::min<size_t>(4096,samples-start);
        read(offset+start*stride,block.data(),len*stride);
        for (size_t j=0; j<len; ++j) {
            float sum=0;
            for (size_t c=0; c<channels; ++c)
                sum+=sample(block.data()+j*stride+c*bytes,bytes,format==3);
            x[start+j]=sum/channels;
        }
    }
    if (hz==rate) return x;
    return resample(x,hz,count);
}
} // namespace

Vec read_reference_wav(const std::filesystem::path& path, size_t max_frames) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if (!file) throw std::runtime_error("cannot open reference WAV");
    const auto file_size=file.tellg();
    auto read=[&](uint64_t pos, Byte* dst, size_t n) {
        file.seekg(std::streamoff(pos));
        if (!file.read(reinterpret_cast<char*>(dst),std::streamsize(n)))
            throw std::runtime_error("truncated reference WAV");
    };
    if (file_size<0) throw std::runtime_error("invalid reference WAV size");
    return parse_wav(uint64_t(file_size),read,max_frames);
}

Vec read_reference_wav(std::span<const unsigned char> wav, size_t max_frames) {
    return parse_wav(wav.size(),[&](uint64_t pos, Byte* dst, size_t n) {
        if (pos>wav.size() || n>wav.size()-pos) throw std::invalid_argument("truncated reference WAV");
        std::memcpy(dst,wav.data()+pos,n);
    },max_frames);
}
} // namespace fd3
