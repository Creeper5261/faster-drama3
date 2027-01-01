#include "model.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <map>
#include <fstream>
#include <ostream>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/sysinfo.h>
#endif
#endif

namespace fd3 {
namespace {
using Byte = unsigned char;
using View = std::span<const Byte>;
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("Drama-3 GGUF: " + what);
}

constexpr auto open_error = "cannot open model file (check the path and read permissions)";
constexpr auto header_error = "truncated header (expected GGUF v3)";

}

void require_host_memory(size_t length, const char* purpose) {
    size_t available=0;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength=sizeof(status);
    if (GlobalMemoryStatusEx(&status)) available=status.ullAvailPhys;
#elif defined(__linux__)
    std::ifstream mem("/proc/meminfo");
    std::string field;
    while (mem>>field) {
        if (field=="MemAvailable:") { mem>>available; available*=1024; break; }
        std::getline(mem,field);
    }
#endif
    constexpr size_t reserve=size_t(2)<<30;
    require(length && available>reserve && length<=available-reserve,
            std::string(purpose)+" needs available host RAM for "+
            std::to_string(length/(1u<<20))+" MiB and 2 GiB reserve");
}

namespace {
// Read directly into the sole backing allocation. Avoid millions of
// demand faults on remote or virtualized filesystems during generation.
std::shared_ptr<const Byte> preload_file(const std::filesystem::path& path, size_t& length) {
    std::error_code ec;
    length=std::filesystem::file_size(path,ec);
    require(!ec,open_error);
    require(length>=24,header_error);
    require_host_memory(length,"preload");
    std::shared_ptr<Byte[]> data(new Byte[length]);
    constexpr size_t chunk=8u<<20;
    std::ifstream input(path,std::ios::binary);
    for (size_t offset=0; offset<length; offset+=chunk) {
        input.read(reinterpret_cast<char*>(data.get()+offset),std::min(chunk,length-offset));
        require(bool(input),"incomplete model preload");
    }
    return {data,data.get()};
}

std::shared_ptr<const Byte> map_file(const std::filesystem::path& path, size_t& length) {
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(file != INVALID_HANDLE_VALUE, open_error);
    LARGE_INTEGER size{};
    bool sized = GetFileSizeEx(file, &size);
    HANDLE mapping = sized && size.QuadPart >= 24
        ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    CloseHandle(file);
    require(sized, "cannot read model size");
    require(size.QuadPart >= 24, header_error);
    require(mapping, "mapping failed");
    length = size.QuadPart;
    auto p = static_cast<const Byte*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(mapping);
    require(p, "view failed");
    return {p, [](const Byte* addr) { UnmapViewOfFile(addr); }};
#else
    int fd = open(path.c_str(), O_RDONLY);
    require(fd >= 0, open_error);
    struct stat s{};
    void* p = MAP_FAILED;
    bool sized = fstat(fd, &s) == 0;
    if (sized && s.st_size >= 24) {
        length = s.st_size;
        p = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    require(sized, "cannot read model size");
    require(s.st_size >= 24, header_error);
    require(p != MAP_FAILED, "mapping failed");
    return {static_cast<const Byte*>(p), [length](const Byte* addr) {
        munmap(const_cast<Byte*>(addr), length);
    }};
#endif
}

struct Reader {
    View input;
    View take(size_t n) {
        require(n <= input.size(), "truncated field");
        auto bytes = input.first(n);
        input = input.subspan(n);
        return bytes;
    }
    template<class T> T read() {
        T value;
        std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
        return value;
    }
    std::string str() {
        auto n = read<uint64_t>();
        require(n <= 1 << 22, "oversize string");
        return {reinterpret_cast<const char*>(take(n).data()), n};
    }
    size_t width(unsigned t) {
        constexpr int widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        require(t < std::size(widths) && widths[t], "invalid field type");
        return widths[t];
    }
};

size_t tensor_bytes(int type, size_t size, size_t last) {
    switch (type) {
        case 0: return size * 4;
        case 1: return size * 2;
        case 8: require(last % 32 == 0, "Q8_0 row"); return size / 32 * 34;
        case 12: require(last % 256 == 0, "Q4_K row"); return size / 256 * 144;
        default: throw std::runtime_error("unsupported GGUF encoding " + std::to_string(type) +
                                          " (expected FP32, FP16, Q8_0 or Q4_K)");
    }
}
}

Model::Model(const std::filesystem::path& path, bool preload) {
    static_assert(sizeof(size_t) == 8 && std::endian::native == std::endian::little);
    size_t length = 0;
    storage_ = preload ? preload_file(path,length) : map_file(path,length);
    Reader r{{storage_.get(), length}};
    require(r.read<uint32_t>() == 0x46554747, "invalid magic (expected a GGUF v3 model)");
    require(r.read<uint32_t>() == 3, "expected GGUF v3");
    auto n = r.read<uint64_t>(), k = r.read<uint64_t>();
    require(n && n <= 65536 && k <= 4096, "directory bounds");
    std::vector<std::string> names, files;
    std::vector<uint64_t> offsets, dimensions;
    std::vector<uint32_t> ranks;
    bool legacy = false, native = false, version = false;
    View data;
    std::set<std::string> keys;
    bool drama = false;
    for (size_t i = 0; i < k; ++i) {
        auto key = r.str();
        require(keys.insert(key).second, "duplicate metadata");
        bool used = key == "drama3.version" || key == "drama3.tensor_names" ||
            key == "drama3.tokenizer" || key == "general.architecture" || key == "general.alignment" ||
            key == "audiocpp.model_spec.family" || key == "audiocpp.model_spec.version" ||
            key == "audiocpp.tensor_names" || key == "audiocpp.tensor_ranks" ||
            key == "audiocpp.tensor_shapes" || key.starts_with("audiocpp.embedded_files.");
        fields_.push_back((used ? "used " : "uninterpreted ") + key);
        auto t = r.read<uint32_t>();
        if (t == 8) {
            auto value = r.str();
            if (key == "general.architecture") {
                legacy = value == "audiocpp";
                native = value == "drama3";
            }
            if (key == "audiocpp.model_spec.family") drama = value == "fish_drama3";
        } else if (t == 9) {
            auto el = r.read<uint32_t>();
            auto count = r.read<uint64_t>();
            require(count <= (1ull << 30), "metadata array");
            if (el == 8) {
                require(count <= 65536, "string array");
                for (size_t j = 0; j < count; ++j) {
                    auto v = r.str();
                    if (key == "audiocpp.tensor_names" || key == "drama3.tensor_names") names.push_back(v);
                    if (key == "audiocpp.embedded_files.names") files.push_back(v);
                }
            } else if (key == "audiocpp.tensor_ranks") {
                require(el == 5 && count == n, "rank metadata");
                while (count--) ranks.push_back(r.read<uint32_t>());
            } else if (key == "audiocpp.tensor_shapes") {
                require(el == 11 && count <= 4*n, "shape metadata");
                while (count--) dimensions.push_back(r.read<uint64_t>());
            } else if (key == "audiocpp.embedded_files.offsets") {
                require((el == 10 || el == 11) && count <= 65537, "file offsets");
                while (count--) offsets.push_back(r.read<uint64_t>());
            } else {
                auto bytes = r.take(count * r.width(el));
                if (key == "audiocpp.embedded_files.data" && el == 0) data = bytes;
                if (key == "drama3.tokenizer" && el == 0) tokenizer_ = bytes;
            }
        } else if (key == "drama3.version") {
            version = t == 4 && r.read<uint32_t>() == 1;
            require(version, "expected drama3.version=1");
        } else if (key == "audiocpp.model_spec.version") {
            version = t == 4 && r.read<uint32_t>() == 1;
            require(version, "expected audiocpp.model_spec.version=1");
        } else if (key == "general.alignment") {
            require(t == 4 && r.read<uint32_t>() == 32, "alignment");
        } else r.take(r.width(t));
    }
    require(legacy || native, "expected general.architecture=audiocpp or drama3");
    for (const auto& key : keys)
        require(!key.starts_with(legacy ? "drama3." : "audiocpp."), "mixed architecture metadata");
    require(names.size() == n, "expected one logical name per tensor");
    if (native) {
        require(version, "missing drama3.version");
        require(!tokenizer_.empty(), "missing drama3.tokenizer");
    } else {
        require(drama, "expected audiocpp.model_spec.family=fish_drama3");
        require(version, "expected audiocpp.model_spec.version=1");
        require(std::set<std::string>(files.begin(), files.end()).size() == files.size(), "duplicate embedded file");
        require(offsets.size() == files.size()+1 && offsets.front() == 0 && offsets.back() == data.size() &&
                std::is_sorted(offsets.begin(), offsets.end()), "embedded file layout");
        for (size_t i = 0; i < files.size(); ++i)
            if (files[i] == "tokenizer.json")
                tokenizer_ = data.subspan(offsets[i], offsets[i+1]-offsets[i]);
        require(!tokenizer_.empty(), "missing tokenizer.json in audiocpp.embedded_files");
    }
    std::set<std::string> physical;
    std::map<size_t, Tensor*> ranges;
    size_t axis = 0;
    require(native || ranks.size() == n, "missing rank metadata");
    for (size_t i = 0; i < n; ++i) {
        auto name = r.str();
        require(physical.insert(name).second, "duplicate descriptor");
        require(name == names[i] || name == (native ? "_fd3." : "_audiocpp.") + std::to_string(i), "invalid alias");
        auto rank = r.read<uint32_t>();
        require(rank && rank <= 4, "tensor rank");
        Tensor x{};
        x.shape.resize(rank);
        size_t count = 1;
        while (rank) {
            auto dim = r.read<uint64_t>();
            require(dim && dim <= length / count, "invalid dimension");
            x.shape[--rank] = dim;
            count *= dim;
        }
        if (legacy) {
            // GGUF elides leading singleton axes (e.g. the shared expert gate).
            size_t logical = ranks[i];
            require(logical >= x.shape.size() && logical <= 4 && axis+logical <= dimensions.size(),
                    "invalid logical rank");
            for (size_t j = 0; j < logical; ++j) {
                size_t leading = logical - x.shape.size();
                require(dimensions[axis++] == (j < leading ? 1 : x.shape[j-leading]),
                        "logical shape conflict: " + names[i]);
            }
        }
        require(count <= SIZE_MAX / 4, "tensor overflow");
        x.type = r.read<uint32_t>();
        x.bytes = tensor_bytes(x.type, count, x.shape.back());
        auto offset = r.read<uint64_t>();
        require(offset % 32 == 0, "unaligned offset");
        auto [it, inserted] = tensors_.emplace(names[i], x);
        require(inserted && ranges.emplace(offset, &it->second).second, "duplicate tensor");
    }
    require(axis == dimensions.size(), "excess tensor dimensions");
    r.take((32 - (length - r.input.size()) % 32) % 32);
    size_t end = 0;
    for (auto [start, tensor] : ranges) {
        require(start >= end && start <= r.input.size() && tensor->bytes <= r.input.size()-start,
                "overlapping or out-of-bounds tensor");
        tensor->data = r.input.data() + start;
        end = start + tensor->bytes;
    }
    auto check = [&](std::string key, std::vector<size_t> shape) {
        auto& actual = (*this)[key].shape;
        if (actual == shape) return;
        auto dimensions_text = [](const auto& dims) {
            std::string out;
            for (auto d : dims) out += (out.empty() ? "" : "x") + std::to_string(d);
            return out;
        };
        throw std::runtime_error("Drama-3 GGUF: wrong shape: " + key + " (expected " +
                                 dimensions_text(shape) + ", got " + dimensions_text(actual) + ")");
    };
    check("quantizer.semantic_quantizer.quantizers.0.codebook.weight", {4096,8});
    for (int i = 0; i < 40; ++i) {
        auto p = "model.language_model.layers." + std::to_string(i) + ".";
        check(p+"mlp.experts.gate_proj.weight", {256,512,2048});
        check(p+"mlp.experts.up_proj.weight", {256,512,2048});
        check(p+"mlp.experts.down_proj.weight", {256,2048,512});
        check(p+"mlp.gate.weight", {256,2048});
        check(p+"mlp.shared_expert_gate.weight", {2048});
        check(p+"mlp.shared_expert.down_proj.weight", {2048,512});
        if (i%4 == 3) check(p+"self_attn.q_proj.weight", {8192,2048});
        else check(p+"linear_attn.in_proj_qkv.weight", {8192,2048});
    }
    for (int i = 0; i < 9; ++i) {
        auto idx = std::to_string(i);
        check("audio_decoder_mtp.heads."+idx+".weight", {4096,2048});
        check("audio_decoder_mtp.layers."+idx+".transformer_layer.attention.wqkv.weight", {9216,2048});
        if (i < 4)
            check("audio_decoder_mtp_shared.layers."+idx+".transformer_layer.attention.wqkv.weight", {9216,2048});
        check("quantizer.quantizer.quantizers."+idx+".codebook.weight", {1024,8});
    }
    check("lm_head.weight", {252288,2048});
    check("model.language_model.embed_tokens.weight", {252288,2048});
    check("decoder.model.0.conv.weight", {1536,1024,7});
}

const Tensor& Model::operator[](const std::string& key) const {
    auto it = tensors_.find(key);
    if (it == tensors_.end()) it = tensors_.find("model_weights/"+key);
    if (it == tensors_.end()) it = tensors_.find("codec_weights/"+key);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor: "+key);
    return it->second;
}
const char* Model::architecture() const {
    return std::find(fields_.begin(), fields_.end(), "used drama3.version") != fields_.end()
        ? "drama3" : "audiocpp";
}

bool Model::has(const std::string& key) const {
    return tensors_.contains(key) || tensors_.contains("model_weights/"+key) ||
           tensors_.contains("codec_weights/"+key);
}
std::array<size_t, 2> Model::expert_counts() const {
    size_t q4 = 0, q8 = 0;
    for (int layer = 0; layer < 40; ++layer) {
        auto prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        for (auto proj : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            auto type = (*this)[prefix + proj].type;
            q4 += type == 12;
            q8 += type == 8;
        }
    }
    return {q4, q8};
}

void Model::prefault_icl() const {
    // Touch the existing mapping in file order. No second copy, page locks
    // or worker threads. Decoder-only and unused causal masks stay untouched.
    std::vector<const Tensor*> ranges;
    size_t total=0;
    for (const auto& [name,t] : tensors_) {
        if (name.ends_with("causal_mask")) continue;
        if (name.find(".mlp.experts.")==name.npos &&
            !name.starts_with("codec_weights/encoder.") &&
            !name.starts_with("codec_weights/quantizer.downsample.") &&
            !name.starts_with("codec_weights/quantizer.pre_module.") &&
            !name.starts_with("codec_weights/quantizer.quantizer.") &&
            !name.starts_with("codec_weights/quantizer.semantic_quantizer.")) continue;
        ranges.push_back(&t);
        total+=t.bytes;
    }
    // Some pages may already be in our working set. Bound both the
    // requested working set and the memory pressure during the walk.
    size_t physical=0;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength=sizeof(status);
    if (GlobalMemoryStatusEx(&status)) physical=status.ullTotalPhys;
#elif defined(__linux__)
    struct sysinfo status{};
    if (sysinfo(&status)==0) physical=status.totalram*size_t(status.mem_unit);
    // In a namespaced cgroup, sysinfo can still describe the host.
    size_t limit=0;
    if (std::ifstream("/sys/fs/cgroup/memory.max")>>limit)
        physical=std::min(physical,limit);
#endif
    if (!total || total>=physical || physical-total<(size_t(2)<<30))
        throw std::runtime_error("insufficient physical memory for ICL prefault");
    std::sort(ranges.begin(),ranges.end(),[](auto a,auto b){return a->data<b->data;});
    for (auto t : ranges) {
        if (!t->bytes) continue;
        require_host_memory(t->bytes,"ICL prefault");
        const volatile Byte* p=t->data;
        for (size_t i=0;i<t->bytes;i+=4096) (void)p[i];
        (void)p[t->bytes-1];
    }
}

void Model::inspect(std::ostream& out) const {
    std::map<int,size_t> counts;
    std::map<std::string,size_t> budgets;
    for (auto& key : fields_) out << "metadata " << key << '\n';
    for (auto& [key,t] : tensors_) {
        out << key << " type=" << t.type << " offset=" << (t.data-storage_.get());
        for (auto d : t.shape) out << ' ' << d;
        out << '\n';
        ++counts[t.type];
        budgets[key.starts_with("codec_weights/") ? "codec" :
            key.find(".experts.") != std::string::npos ? "experts" :
            key.starts_with("model_weights/audio_") ? "speech" : "backbone"] += t.bytes;
    }
    for (auto [type,n] : counts) out << "type " << type << " count " << n << '\n';
    for (auto [module,bytes] : budgets) out << module << " bytes " << bytes << '\n';
}
}
