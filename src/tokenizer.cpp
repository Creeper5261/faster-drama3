#include "tokenizer.hpp"
#include <stdexcept>

extern "C" {
void* fd3_tok_new(const unsigned char*, size_t);
void fd3_tok_free(void*);
int32_t fd3_tok_encode(const void*, const char*, uint32_t*, size_t);
}

namespace fd3 {
Tokenizer::Tokenizer(const Model& model)
    : handle_(fd3_tok_new(model.tokenizer().data(), model.tokenizer().size())) {
    if (!handle_) throw std::runtime_error("incompatible Drama-3 tokenizer");
}
Tokenizer::~Tokenizer() { fd3_tok_free(handle_); }

std::vector<int> Tokenizer::prompt(const char* text) const {
    if (!text) throw std::invalid_argument("missing text");
    std::vector<uint32_t> ids(8192);
    int n = fd3_tok_encode(handle_, text, ids.data(), ids.size());
    if (n == -2) throw std::length_error("prompt exceeds 8192 rows");
    if (n <= 0) throw std::invalid_argument("invalid UTF-8, empty text, structural token or speaker tag");
    return {ids.begin(), ids.begin() + n};
}
}
