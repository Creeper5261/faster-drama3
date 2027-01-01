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
    // The first speaker tag is structural. Stop before it, independent of
    // the speaker number, transcription, reference codes and target text.
    static size_t header_rows(std::span<const int> ids) {
        for (size_t i=0;i<ids.size();++i)
            if (ids[i]>=248083 && ids[i]<248099) return i;
        return 0;
    }
    std::vector<int> prompt(const char* text) const { return encode(text).tokens; }
private:
    void* handle_;
};
}
