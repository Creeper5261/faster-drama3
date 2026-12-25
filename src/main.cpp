#include "session.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <omp.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

// A line contains seed, frame cap and prompt IDs. PCM blocks are length-prefixed
// in samples. A zero or negative header ends the request (EOS or frame cap).
int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) throw std::invalid_argument("usage: fd3 model.gguf [trace]");
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(8, omp_get_num_procs()));
    fd3::Model model(argv[1]);
    std::ofstream trace;
    if (argc == 3) {
        trace.exceptions(std::ios::badbit | std::ios::failbit);
        trace.open(argv[2]);
    }
    auto header = [](int32_t value) {
        std::cout.write(reinterpret_cast<const char*>(&value), sizeof value);
    };
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream in(line);
        fd3::Request req{};
        if (!(in >> req.seed >> req.max_frames)) throw std::invalid_argument("invalid request");
        while (in >> std::ws && !in.eof()) {
            int id;
            if (!(in >> id) || id < 0 || id >= 252288) throw std::invalid_argument("bad token");
            req.prompt.push_back(id);
        }
        auto reason = fd3::generate(model, req, [&](std::span<const int16_t> pcm) {
            header(static_cast<int32_t>(pcm.size()));
            std::cout.write(reinterpret_cast<const char*>(pcm.data()), pcm.size_bytes()).flush();
            return std::cout.good();
        }, argc == 3 ? &trace : nullptr);
        if (reason == fd3::Finish::cancelled) return 1;
        header(reason == fd3::Finish::eos ? 0 : -1);
        std::cout.flush();
        if (argc == 3) trace << "finish " << (reason == fd3::Finish::eos ? "eos" : "length") << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
