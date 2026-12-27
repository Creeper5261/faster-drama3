#pragma once
#include "session.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace fd3::bench {
namespace fs=std::filesystem;
struct Input {
    Request request{};
    std::vector<Codes> reference;
    explicit Input(const char* file,bool allow_prefix=false) {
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
        std::string tag;
        if (!(in>>tag)) return;
        if (!allow_prefix || tag!="prefix" || !(in>>request.prefix_rows>>n) || !request.prefix_rows ||
            request.prefix_rows>=request.prompt.size() || n<0 || size_t(n)>request.prefix_rows)
            throw std::invalid_argument("invalid prompt prefix");
        constexpr int header[]{248046,198,248045,846,198};
        if (request.prefix_rows<std::size(header) ||
            !std::equal(std::begin(header),std::end(header),
                        request.prompt.begin()+request.prefix_rows-std::size(header)))
            throw std::invalid_argument("prefix must end at the user header");
        if (n) {
            request.audio.resize(request.prompt.size());
            for (auto& c:request.audio) c.fill(-1);
        }
        for (int j=0;j<n;++j) {
            size_t pos;
            if (!(in>>tag>>pos) || tag!="ref" || pos>=request.prefix_rows || request.audio[pos][0]!=-1)
                throw std::invalid_argument("invalid reference position");
            for (int& id:request.audio[pos])
                if (!(in>>id) || id<0 || id>=4096) throw std::invalid_argument("reference code");
            if (request.prompt[pos]!=248099+request.audio[pos][0])
                throw std::invalid_argument("mismatched reference token");
        }
        if (in>>tag) throw std::invalid_argument("trailing data");
    }
    void write_prefix(std::ostream& out) const {
        if (!request.prefix_rows) return;
        const auto& audio=request.audio;
        auto count=std::count_if(audio.begin(),audio.end(),[](const auto& row){return row[0]>=0;});
        out<<"prefix "<<request.prefix_rows<<' '<<count<<'\n';
        for (size_t i=0;i<audio.size();++i) {
            if (audio[i][0]<0) continue;
            out<<"ref "<<i;
            for (int id:audio[i]) out<<' '<<id;
            out<<'\n';
        }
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
