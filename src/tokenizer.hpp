#pragma once
#include "model.hpp"

namespace fd3 {
struct Reference {
    std::string transcript;
    std::vector<Codes> codes;
};
struct Prompt {
    std::vector<int> tokens;
    std::vector<Codes> audio; // Aligned to tokens when references exist. Text uses C0=-1.
    size_t prefix=0;
};
class Tokenizer {
public:
    explicit Tokenizer(const Model&);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Prompt encode(const char* text, std::span<const Reference> refs={}) const;
    std::vector<int> reference_header() const;
    static size_t header_rows(std::span<const int>);
    std::vector<int> prompt(const char* text) const { return encode(text).tokens; }
private:
    void* handle_;
};
}
