#pragma once
#include "model.hpp"

namespace fd3 {
inline int prompt_history(int token) {
    if (token == 248046) return 0;
    return token >= 248099 && token < 248099+4096 ? token-248099+1 : -1;
}

// Prompt position p predicts p+1. The first shared layer also sees the
// tail of p, including at an audio-to-text boundary. No sampling here.
inline Vec prompt_embedding(const Tensor& embedding, const Tensor& books, int layer,
                            const Codes& current, const Codes& next) {
    Vec result = next[0] < 0 ? Vec(2048) : embedding.row(next[layer > 4 ? layer-4 : 0]);
    if (layer == 0 && current[0] >= 0) {
        for (int b=2; b<10; ++b) {
            auto row = books.row(b*4096 + current[b]);
            for (size_t j=0; j<result.size(); ++j) result[j] += row[j];
        }
    }
    return result;
}
}
