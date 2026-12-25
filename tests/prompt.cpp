#include "tokenizer.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: fd3-prompt MODEL < utf8-lines");
    fd3::Model model(argv[1]);
    fd3::Tokenizer t(model);
    for (std::string text; std::getline(std::cin, text);) {
        try {
            auto ids = t.prompt(text.c_str());
            for (int id : ids) std::cout << id << ' ';
        } catch (const std::invalid_argument&) {
            std::cout << "invalid";
        }
        std::cout << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
