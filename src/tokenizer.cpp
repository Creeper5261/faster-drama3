#include "tokenizer.hpp"
#include <stdexcept>

namespace {
struct Segment { const char* text; size_t frames, offset; };
}
extern "C" {
void* fd3_tok_new(const unsigned char*, size_t);
void fd3_tok_free(void*);
int32_t fd3_tok_encode(const void*, const char*, uint32_t*, size_t, Segment*, size_t, size_t*);
}

namespace fd3 {
Tokenizer::Tokenizer(const Model& model)
    : handle_(fd3_tok_new(model.tokenizer().data(), model.tokenizer().size())) {
    if (!handle_) throw std::runtime_error("incompatible Drama-3 tokenizer");
}
Tokenizer::~Tokenizer() { fd3_tok_free(handle_); }

// The first speaker tag is structural. Stop before it, independent of
// the speaker number, transcription, reference codes and target text.
size_t Tokenizer::header_rows(std::span<const int> ids) {
    for (size_t i=0;i<ids.size();++i)
        if (ids[i]>=248083 && ids[i]<248099) return i;
    return 0;
}

std::vector<int> Tokenizer::reference_header() const {
    // Ask the existing prompt formatter for the reference template. This
    // sentinel has no audio. Neither marker enters the model.
    constexpr auto marker="<|speaker:0|>";
    const Reference ref{marker,{}};
    auto ids=encode(marker,{&ref,1}).tokens;
    ids.resize(header_rows(ids));
    if (ids.empty()) throw std::runtime_error("missing reference header");
    return ids;
}

Prompt Tokenizer::encode(const char* text, std::span<const Reference> refs) const {
    if (!text) throw std::invalid_argument("missing text");
    std::vector<uint32_t> ids(8192);
    std::vector<Segment> segments;
    for (const auto& ref : refs)
        segments.push_back({ref.transcript.c_str(), ref.codes.size(), 0});
    Prompt p;
    int n = fd3_tok_encode(handle_, text, ids.data(), ids.size(), segments.data(), segments.size(), &p.prefix);
    if (n == -2) throw std::length_error("prompt exceeds 8192 rows");
    if (n <= 0) throw std::invalid_argument("invalid UTF-8, empty text, structural token or speaker tag");
    p.tokens.assign(ids.begin(), ids.begin()+n);
    if (!refs.empty()) p.audio.assign(n, Codes{-1});
    for (size_t i=0; i<refs.size(); ++i) {
        size_t pos=segments[i].offset;
        for (const auto& codes : refs[i].codes) {
            p.tokens.at(pos)=248099+codes[0];
            p.audio.at(pos++)=codes;
        }
    }
    return p;
}
}
