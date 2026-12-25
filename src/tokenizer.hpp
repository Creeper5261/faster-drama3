#pragma once
#include "model.hpp"

namespace fd3 {
class Tokenizer {
public:
    explicit Tokenizer(const Model&);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    std::vector<int> prompt(const char* text) const;
private:
    void* handle_;
};
}
