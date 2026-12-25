#include "model.hpp"
#include <iostream>
#include <string_view>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char** argv) try {
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--tokenizer"))
        throw std::invalid_argument("usage: fd3-inspect model.gguf [--tokenizer]");
    fd3::Model model(argv[1]);
    if (argc == 2) model.inspect(std::cout);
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
