#include "dac.hpp"
#include "session.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <omp.h>

namespace {
void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
struct Trace {
    fd3::Request req{};
    std::vector<fd3::Codes> frames;
    std::vector<std::string> routes;
    std::string hidden, finish;
    explicit Trace(std::istream& stream) {
        for (std::string line; std::getline(stream,line);) {
            std::istringstream fields(line);
            std::string kind;
            fields >> kind;
            if (kind == "request") {
                int mode;
                auto& s = req.sampling;
                check(bool(fields >> req.seed >> req.max_frames >> mode >> s.temperature
                                  >> s.top_k >> s.top_p >> s.epsilon) && mode >= 0 && mode <= 2,
                      "expected M2.5 sampling metadata");
                s.mode = static_cast<fd3::Mode>(mode);
            }
            if (kind == "prompt")
                for (int id; fields >> id;) req.prompt.push_back(id);
            if (kind == "route") routes.push_back(line);
            if (kind == "hidden") hidden = line;
            if (kind == "frame") {
                size_t index;
                fields >> index;
                check(index == frames.size(), "frame order");
                fd3::Codes codes{};
                for (int& code : codes) {
                    fields >> code;
                    check(fields.good() && code >= 0 && code < 4096, "bad code");
                }
                frames.push_back(codes);
            }
            if (kind == "finish") {
                fields >> finish;
                break;
            }
        }
    }
};
}

int main(int argc, char** argv) try {
    bool full = argc == 5 && std::string(argv[4]) == "--full";
    if (argc != 4 && !full)
        throw std::invalid_argument("usage: replay model.gguf trace.txt 000.pcm [--full]");
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(8, omp_get_num_procs()));
    std::ifstream log(argv[2]);
    Trace ref(log);
    check(ref.frames.size() >= 9 && !ref.hidden.empty(), "need 9 or more frames");
    std::ifstream raw(argv[3], std::ios::binary);
    const size_t n = full ? ref.frames.size() : 9;
    check(n <= 4096, "frame limit");
    std::vector<int16_t> gold(n*2048);
    check(bool(raw.read(reinterpret_cast<char*>(gold.data()), gold.size()*2)), "missing reference PCM");

    const fd3::Model model(argv[1]);
    if (full) {
        check(ref.finish == "eos", "full replay expects natural EOS");
        check(raw.peek() == std::char_traits<char>::eof(), "extra PCM");
    } else ref.req.max_frames = 9;
    size_t calls = 0;
    auto reason = fd3::generate(model, ref.req, [&](auto pcm) {
        ++calls;
        check(pcm.size() == 2048 && std::equal(pcm.begin(),pcm.end(),gold.begin()), "cancel packet");
        return false;
    });
    check(calls == 1 && reason == fd3::Finish::cancelled, "cancellation");
    std::ostringstream trace;
    std::vector<int16_t> result;
    std::vector<size_t> blocks;
    reason = fd3::generate(model, ref.req, [&](auto pcm) {
        result.insert(result.end(),pcm.begin(),pcm.end());
        blocks.push_back(pcm.size());
        return true;
    }, &trace);
    std::istringstream recorded(trace.str());
    Trace got(recorded);
    check(got.routes.size() == 40*(ref.req.prompt.size()+n-(full ? 0 : 1)) &&
          got.routes.size() <= ref.routes.size(), "route count");
    for (size_t i = 0; i < got.routes.size(); ++i)
        check(got.routes[i] == ref.routes[i], "route divergence at position " +
              std::to_string(i/40) + " layer " + std::to_string(i%40));
    check(got.hidden == ref.hidden, "hidden divergence");
    check(got.frames.size() == n, "frame count");
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < 10; ++j)
            check(got.frames[i][j] == ref.frames[i][j],
                  "divergence frame " + std::to_string(i) + " book " + std::to_string(j));
    check(reason == (full ? fd3::Finish::eos : fd3::Finish::limit), "end condition");
    std::vector<size_t> expected{2048};
    for (size_t i = 1; i < n; i += 8) expected.push_back(2048*std::min(n-i,size_t(8)));
    check(blocks == expected, "block schedule");
    check(result == gold, "retry PCM");
    for (size_t split : {1,7,8,9}) {
        fd3::Dac decoder(model);
        size_t offset = 0;
        for (size_t pos = 0; pos < n; pos += split) {
            auto pcm = decoder.decode({got.frames.begin()+pos,
                                       got.frames.begin()+std::min(pos+split,n)});
            for (float x : pcm) check(std::lround(x*32767) == gold.at(offset++), "split PCM");
        }
        check(offset == gold.size(), "DAC length");
        std::cout << "DAC block " << split << " exact\n";
    }
    std::cout << "cancel/retry, routes, hidden, " << n*10 << " codes and PCM matched\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
