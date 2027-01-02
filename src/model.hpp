#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace fd3 {
// Request an independent execution context over the same immutable weights.
struct ShareWeights {};
using Vec = std::vector<float>;
using Codes = std::array<int, 10>;
struct Tensor {
    std::vector<size_t> shape;
    int type;
    const unsigned char* data;
    size_t bytes;
    Vec row(size_t index) const;
    Vec mul(const Vec& x, size_t expert = 0) const;
    Vec mul_rows(const Vec& x, size_t start, size_t count) const;
    Vec values() const;
};

void require_host_memory(size_t bytes, const char* purpose);

class Model {
public:
    explicit Model(const std::filesystem::path& path, bool preload=false);
    const Tensor& operator[](const std::string& key) const;
    bool has(const std::string& key) const;
    const char* architecture() const;
    // Counts of Q4_K and Q8_0 projections across the 40 routed expert layers.
    std::array<size_t, 2> expert_counts() const;
    void prefault_icl() const;
    void inspect(std::ostream&) const;
    std::span<const unsigned char> tokenizer() const { return tokenizer_; }
private:
    std::shared_ptr<const unsigned char> storage_;
    std::unordered_map<std::string, Tensor> tensors_;
    std::vector<std::string> fields_;
    std::span<const unsigned char> tokenizer_;
};
}
