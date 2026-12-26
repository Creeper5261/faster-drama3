#pragma once
#include <iosfwd>
#include <span>

// Only linked into the single-request causal experiment, never libfd3.
namespace fd3::lab {
void route(int position, int layer, const float* logits, int* ids, float* prob, std::ostream*);
int feedback(bool semantic, int choice, std::span<const float> logits);
}
