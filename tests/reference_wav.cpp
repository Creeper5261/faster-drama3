#include "new_output.hpp"
#include "reference_wav.hpp"
#include <chrono>
#include <cmath>

namespace {
void put(std::string& s, size_t index, uint32_t value, int bytes=2) {
    for (int i=0; i<bytes; ++i) s.at(index+i)=char(value>>(8*i));
}

std::string pcm(int rate, bool extended) {
    size_t n=extended ? 40 : 16;
    std::string out(12+8+n+8+8,0);
    out.replace(0,4,"RIFF");
    put(out,4,uint32_t(out.size()-8),4);
    out.replace(8,8,"WAVEfmt ");
    put(out,16,uint32_t(n),4);
    put(out,20,extended ? 0xfffe : 1);
    put(out,22,2);
    put(out,24,rate,4);
    put(out,28,rate*4,4);
    put(out,32,4);
    put(out,34,16);
    if (extended) {
        put(out,36,22);
        put(out,38,16);
        put(out,44,1);
        put(out,50,16);
        put(out,52,128);
        put(out,55,170);
        put(out,57,56);
        put(out,58,0x719b);
    }
    out.replace(20+n,4,"data");
    put(out,24+n,8,4);
    put(out,28+n,0x8000);
    put(out,30+n,0x4000);
    put(out,32+n,0x4000);
    put(out,34+n,0x4000);
    return out;
}

fd3::Vec parse(const std::string& bytes, size_t capacity=1) {
    auto id=std::chrono::steady_clock::now().time_since_epoch().count();
    auto p=std::filesystem::temp_directory_path()/("fd3-wav-"+std::to_string(id));
    std::ofstream file;
    fd3::create_output(file,p,std::ios::binary);
    struct Temp {
        std::filesystem::path p;
        ~Temp() { std::error_code ec; std::filesystem::remove(p,ec); }
    } tmp{p};
    file.write(bytes.data(),bytes.size());
    file.close();
    return fd3::read_reference_wav(p,capacity);
}
bool rejects(const std::string& bytes, size_t capacity=1) {
    try { parse(bytes,capacity); }
    catch (const std::invalid_argument&) { return true; }
    catch (const std::length_error&) { return true; }
    return false;
}
}

int main() {
    for (bool extended : {false,true}) {
        auto s=pcm(44100,extended);
        auto b=std::span(reinterpret_cast<const unsigned char*>(s.data()),s.size());
        if (parse(s)!=fd3::Vec{-.25f,.5f} || fd3::read_reference_wav(b,1)!=parse(s)) return 1;
        for (size_t n=0;n<b.size();++n) {
            try { fd3::read_reference_wav(b.first(n),1); return 7; }
            catch (const std::invalid_argument&) {}
        }
        if (!rejects(s,0) || !rejects(s.substr(0,s.size()-1))) return 2;
        put(s,28,5,4);
        if (!rejects(s)) return 3;
    }
    auto s=pcm(44100,true);
    put(s,36,100);
    if (!rejects(s)) return 4;
    put(s,36,22);
    put(s,38,17);
    if (!rejects(s)) return 5;
    auto y=parse(pcm(22050,false));
    if (y.size()!=4 || !std::isfinite(y.back()) || std::abs(y[0]+.25f)>.02f) return 6;
    return 0;
}
