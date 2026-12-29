#include "model.hpp"
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    constexpr char usage[] = "usage: fd3-inspect model.gguf [--summary|--tokenizer]";
    if (argc == 2) {
        const std::filesystem::path arg(argv[1]);
        if (arg == "--help" || arg == "-h") {
            std::cout << usage << '\n';
            return 0;
        }
    }
    const auto option = argc == 3 ? std::filesystem::path(argv[2]) : std::filesystem::path();
    if (argc != 2 && !(argc == 3 && (option == "--tokenizer" || option == "--summary")))
        throw std::invalid_argument(usage);
    fd3::Model model(argv[1]);
    if (argc == 2) model.inspect(std::cout);
    else if (option == "--summary") {
        // Report only properties checked by the GGUF loader. Runtime
        // execution also validates the tokenizer and backend-specific types.
        size_t q4 = 0, q8 = 0;
        for (int layer = 0; layer < 40; ++layer) {
            auto prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
            for (auto proj : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                auto type = model[prefix + proj].type;
                q4 += type == 12;
                q8 += type == 8;
            }
        }
        std::cout << "gguf=3 architecture=" << model.architecture() << " family=fish_drama3 spec=1 layers=40"
                  << " experts_per_layer=256 q4_k_expert_tensors=" << q4 << "/120"
                  << " q8_0_expert_tensors=" << q8 << "/120"
                  << " tokenizer_bytes=" << model.tokenizer().size() << '\n';
    }
    else {
#ifdef _WIN32
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        auto bytes = model.tokenizer();
        std::cout.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
