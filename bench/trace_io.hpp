#pragma once
#include "session.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace fd3::bench {
namespace fs=std::filesystem;
struct Input {
    Request request{};
    std::vector<Codes> reference;
    explicit Input(const char* file) {
        std::ifstream in(file);
        int n;
        if (!(in>>request.seed>>request.max_frames>>n) || n<1 || n>8192 ||
            !request.max_frames || request.max_frames>4096)
            throw std::invalid_argument("invalid request");
        request.prompt.resize(n);
        for (int& id:request.prompt)
            if (!(in>>id) || id<0 || id>=252288) throw std::invalid_argument("token");
        if (!(in>>n) || n<0 || size_t(n)>request.max_frames) throw std::invalid_argument("frame count");
        reference.resize(n);
        for (auto& row:reference) for (int& id:row)
            if (!(in>>id) || id<0 || id>=4096) throw std::invalid_argument("code");
        std::string junk;
        if (in>>junk) throw std::invalid_argument("trailing data");
    }
};

inline std::ofstream output(const fs::path& file) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(file,std::ios::binary);
    out<<std::setprecision(14);
    return out;
}
} // namespace fd3::bench
