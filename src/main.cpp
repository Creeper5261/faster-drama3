#include "fd3.h"
#include "new_output.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>


namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr char usage[] =
    "faster-drama3 -m MODEL.gguf -t TEXT [-t TEXT ...] -o OUTPUT.wav\n"
    "faster-drama3 -m MODEL.gguf --encode-ref INPUT.wav -o OUTPUT.codes\n"
#ifdef FD3_CUDA
    "  Synthesis defaults to --auto in this CUDA build. Use --cuda for manual scheduling.\n"
#endif
    "  --cpu (use the CPU backend for synthesis)\n"
    "  --ref-wav FILE --ref-text TRANSCRIPT  (repeatable, encoded once for all texts)\n"
    "  --ref-codes FILE --ref-text TRANSCRIPT  (repeatable, 10 integers per frame per line)\n"
    "  --preload (read all weights into host RAM before the first request)\n"
#ifdef FD3_CUDA
    "  --auto [--vram-mib N] [--compact-tower] (calibrate a shared CUDA pool)\n"
    "  --cuda [--cpu-layers 40 --slots 0 --vram-mib 0 --compact-tower]\n"
    "         [--adaptive-slots (requires slots) --l2-prefetch] (require 40 CPU layers)\n"
    "         [--cache-prefix --batch-prefill --pipeline --async-dac --short-packets|--paced-packets]\n"
#endif
    "  --seed N --max-frames N --temperature F --top-k N --top-p F\n"
    "  --sampling standard|argmax|ras --epsilon F --trace --pcm\n"
    "Additional texts reuse one model and produce OUTPUT-2.wav, OUTPUT-3.wav, ...\n"
    "Trace and PCM use .trace and .pcm appended to the WAV filename.\n";

template<class T>
T number(const std::string& s) {
    T x{};
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, x);
    if (r.ec != std::errc{} || r.ptr != end || !std::isfinite(x))
        throw std::invalid_argument("invalid number: " + s);
    return x;
}

#ifdef __APPLE__
// Apple libc++ lacks floating-point from_chars on older deployment targets.
template<>
float number<float>(const std::string& s) {
    std::istringstream input(s);
    input.imbue(std::locale::classic());
    float value;
    if (s.starts_with('+') || !(input >> std::noskipws >> value) ||
        !input.eof() || !std::isfinite(value))
        throw std::invalid_argument("invalid number: " + s);
    return value;
}
#endif

fs::path path(const std::string& s) {
    return fs::path(reinterpret_cast<const char8_t*>(s.c_str()));
}

std::vector<int32_t> read_codes(const std::string& file) {
    std::ifstream input(path(file));
    if (!input) throw std::runtime_error("cannot open reference codes");
    std::vector<int32_t> codes;
    for (std::string line; std::getline(input,line);) {
        if (codes.size()>=81920) throw std::length_error("reference exceeds prompt capacity");
        std::istringstream row(line);
        for (int i=0;i<10;++i) {
            int32_t value;
            if (!(row>>value) || value<0 || value>=4096)
                throw std::runtime_error("expected ten integer reference codes in 0..4095 per line");
            codes.push_back(value);
        }
        row>>std::ws;
        if (!row.eof()) throw std::runtime_error("extra columns in reference frame");
    }
    if (!input.eof() || codes.empty()) throw std::runtime_error("empty or unreadable reference");
    return codes;
}

std::vector<int32_t> encode_wav(fd3_model* m, const std::string& file, bool trace) {
    auto start=Clock::now();
    std::vector<int32_t> result(10*FD3_MAX_REFERENCE_FRAMES);
    auto n=fd3_encode_wav(m,file.c_str(),result.data(),FD3_MAX_REFERENCE_FRAMES);
    if (!n) throw std::runtime_error(fd3_error());
    result.resize(10*n);
    if (trace) std::cout<<"ref_frames="<<n<<" encode_s="
                        <<std::chrono::duration<double>(Clock::now()-start).count()<<std::endl;
    return result;
}

struct Output {
    const std::string& file;
    bool pcm_requested;
    std::ofstream wav, raw;
    Output(const std::string& filename, bool pcm) : file(filename), pcm_requested(pcm) {}
    uint32_t samples = 0;
    Clock::time_point start = Clock::now();
    double first = 0;

    double elapsed() const {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }
    void open() {
        fd3::create_output(wav,path(file),std::ios::binary);
        if (pcm_requested) fd3::create_output(raw,path(file+".pcm"),std::ios::binary);
        header();
    }

    void header() {
        // The model loader already requires little-endian hosts.
        auto put = [&](auto n) { wav.write(reinterpret_cast<const char*>(&n), sizeof n); };
        wav.seekp(0);
        wav.write("RIFF",4);
        put(uint32_t(36 + samples*2));
        wav.write("WAVEfmt ",8);
        put(uint32_t(16));
        put(uint16_t(1));
        put(uint16_t(1));
        put(uint32_t(FD3_SAMPLE_RATE));
        put(uint32_t(2*FD3_SAMPLE_RATE));
        put(uint16_t(2));
        put(uint16_t(16));
        wav.write("data",4);
        put(uint32_t(samples*2));
    }

    static int receive(const int16_t* pcm, uint32_t count, void* context) noexcept {
        auto& self = *static_cast<Output*>(context);
        if (!self.samples) {
            self.first = self.elapsed();
            try { self.open(); } catch (...) { return 0; }
        }
        auto bytes = reinterpret_cast<const char*>(pcm);
        self.wav.write(bytes, count*2);
        if (self.raw.is_open()) self.raw.write(bytes, count*2);
        self.samples += count;
        return self.wav.good() && self.raw.good();
    }
    void finish() {
        if (!samples) throw std::runtime_error("no audio written");
        header();
        wav.close();
        if (raw.is_open()) raw.close();
        if (!wav || !raw || !samples) throw std::runtime_error("empty audio or output write failure");
    }
};

int run(const std::vector<std::string>& args) {
    fd3_options options{};
    if (fd3_version() != FD3_ABI_VERSION || fd3_defaults(&options,sizeof options) != FD3_OK)
        throw std::runtime_error("incompatible fd3 library");
    struct ReferenceFile { std::string path; bool wav; };
    std::string model, out, encode_only;
    std::vector<ReferenceFile> ref_files;
    std::vector<std::string> texts, transcripts;
    bool trace = false, pcm = false, cuda = false, plan = false;
    bool cpu_only = false;
    uint32_t cpu=40, slots=0, mib=0, flags=0;
    bool explicit_slots=false, compact=false, preload=false, automatic=false, explicit_cpu=false;
    for (size_t i = 1; i < args.size(); ++i) {
        auto& key = args[i];
        if (key == "--help" || key == "-h") { std::cout << usage; return 0; }
        if (key == "--cache-prefix") { flags |= FD3_CACHE_PREFIX; plan=true; continue; }
        if (key == "--batch-prefill") { flags |= FD3_BATCH_PREFILL; plan=true; continue; }
        if (key == "--adaptive-slots") { flags |= FD3_ADAPTIVE_SLOTS; plan=true; continue; }
        if (key == "--l2-prefetch") { flags |= FD3_L2_PREFETCH; plan=true; continue; }
        if (key == "--pipeline") { flags |= FD3_PIPELINE; plan=true; continue; }
        if (key == "--paced-packets") { flags |= FD3_SHORT_PACKETS|FD3_PACED_PACKETS; plan=true; continue; }
        if (key == "--short-packets") { flags |= FD3_SHORT_PACKETS; plan=true; continue; }
        if (key == "--async-dac") { flags |= FD3_ASYNC_DAC; plan=true; continue; }
        if (key == "--compact-tower") { compact = plan = true; continue; }
        if (key == "--preload") { preload=true; continue; }
        if (key == "--cpu") { cpu_only = true; continue; }
        if (key == "--cuda") { cuda = true; continue; }
        if (key == "--auto") { automatic = true; continue; }
        if (key == "--trace") { trace = true; continue; }
        if (key == "--pcm") { pcm = true; continue; }
        if (++i == args.size()) throw std::invalid_argument("missing value for " + key);
        auto& value = args[i];
        if (key == "-m" || key == "--model") model = value;
        else if (key == "-t" || key == "--text") texts.push_back(value);
        else if (key == "-o" || key == "--output") out = value;
        else if (key == "--ref-codes" || key == "--ref-wav")
            ref_files.push_back({value,key=="--ref-wav"});
        else if (key == "--encode-ref") {
            if (value.empty() || !encode_only.empty()) throw std::invalid_argument("expected one input WAV");
            encode_only=value;
        }
        else if (key == "--ref-text") transcripts.push_back(value);
        else if (key == "--cpu-layers") { cpu=number<uint32_t>(value); explicit_cpu=plan=true; }
        else if (key == "--slots") { slots=number<uint32_t>(value); explicit_slots=plan=true; }
        else if (key == "--vram-mib") { mib=number<uint32_t>(value); plan=true; }
        else if (key == "--seed") options.seed = number<uint32_t>(value);
        else if (key == "--max-frames") options.max_frames = number<uint32_t>(value);
        else if (key == "--temperature") options.temperature = number<float>(value);
        else if (key == "--top-k") options.top_k = number<int>(value);
        else if (key == "--top-p") options.top_p = number<float>(value);
        else if (key == "--epsilon") options.epsilon = number<float>(value);
        else if (key == "--sampling") {
            if (value == "standard") options.sampling = FD3_STANDARD;
            else if (value == "argmax") options.sampling = FD3_ARGMAX;
            else if (value == "ras") options.sampling = FD3_RAS;
            else throw std::invalid_argument("unknown sampler: " + value);
        } else throw std::invalid_argument("unknown option: " + key);
    }
    if (ref_files.size()!=transcripts.size()) throw std::invalid_argument("each reference needs --ref-text");
    if (model.empty() || out.empty() || (texts.empty() == encode_only.empty()))
        throw std::invalid_argument(usage);
    if (!encode_only.empty() && (!ref_files.empty() || plan || cuda || automatic || pcm))
        throw std::invalid_argument("encode-only mode does not synthesize speech");
    if (cpu_only && (cuda || automatic || plan))
        throw std::invalid_argument("--cpu cannot be combined with a CUDA schedule");
#ifdef FD3_CUDA
    if (encode_only.empty() && !cpu_only && !cuda && !explicit_cpu && !explicit_slots && !flags)
        automatic = true;
#endif
    if (automatic && (cuda || explicit_cpu || explicit_slots || flags))
        throw std::invalid_argument("--auto cannot be combined with a manual CUDA schedule");
    if (!automatic && !cuda && plan) throw std::invalid_argument("placement requires --cuda or --auto");
    if (!options.max_frames || options.max_frames>4096)
        throw std::invalid_argument("expected 1..4096 generated frames");
    std::vector<std::string> names;
    auto extension = path(out).extension().u8string().size();
    for (size_t i = 0; i < texts.size(); ++i) {
        auto file = out;
        if (i) file.insert(file.size()-extension, "-" + std::to_string(i+1));
        if (fs::exists(path(file)) || (pcm && fs::exists(path(file+".pcm"))) ||
            (trace && fs::exists(path(file+".trace"))))
            throw std::runtime_error("output already exists: " + file);
        names.push_back(file);
    }
    auto start=Clock::now();
    auto open_model=preload?fd3_open_preloaded:fd3_open;
    std::unique_ptr<fd3_model,decltype(&fd3_close)> handle(open_model(model.c_str()),fd3_close);
    if (!handle) throw std::runtime_error(fd3_error());
    if (trace) std::cout<<"model_open_s="<<std::chrono::duration<double>(Clock::now()-start).count()<<std::endl;
    if (!encode_only.empty()) {
        if (fs::exists(path(out))) throw std::runtime_error("output already exists");
        auto codes=encode_wav(handle.get(),encode_only,trace);
        std::ofstream file;
        fd3::create_output(file,path(out));
        for (size_t i=0; i<codes.size(); ++i) file<<codes[i]<<(i%10==9?'\n':' ');
        file.close();
        if (!file) throw std::runtime_error("cannot write reference codes");
        return 0;
    }
    if (!ref_files.empty()) {
        std::vector<std::vector<int32_t>> data;
        std::vector<fd3_reference> refs;
        for (size_t i=0;i<ref_files.size();++i) {
            const auto& input=ref_files[i];
            const auto& codes=data.emplace_back(input.wav ? encode_wav(handle.get(),input.path,trace)
                                                          : read_codes(input.path));
            refs.push_back({transcripts[i].c_str(),codes.data(),uint32_t(codes.size()/10)});
        }
        if (fd3_set_references(handle.get(),refs.data(),uint32_t(refs.size()))!=FD3_OK)
            throw std::runtime_error(fd3_error());
    }
    if (automatic) {
        fd3_cuda_plan selected{};
        selected.size=sizeof(selected);
        selected.sessions=1;
        selected.tower=compact ? FD3_COMPACT_TOWER : FD3_FP16_TOWER;
        selected.vram_mib=mib;
        for (const auto& text : texts) {
            auto rows=fd3_prompt_rows(handle.get(),text.c_str());
            if (!rows) throw std::runtime_error(fd3_error());
            selected.positions=std::max(selected.positions,rows+options.max_frames);
        }
        if (fd3_cuda_auto(handle.get(),&selected)!=FD3_OK)
            throw std::runtime_error(std::string(fd3_error()) + " (use --cpu for CPU synthesis)");
        std::cout<<"cuda_auto positions="<<selected.positions<<" slots="<<selected.slots
                 <<" flags="<<selected.scheduling<<" tower="<<(compact?"compact":"fp16")
                 <<" estimated_mib="<<selected.estimated_mib<<" free_mib="<<selected.free_mib<<std::endl;
    }
    if (!explicit_slots && cpu<40) slots=24;
    if (cuda && fd3_cuda_ex(handle.get(),cpu,slots,mib,compact,flags)!=FD3_OK)
        throw std::runtime_error(fd3_error());
    for (size_t i = 0; i < texts.size(); ++i) {
        auto sidecar = names[i] + ".trace";
        options.trace_path = trace ? sidecar.c_str() : nullptr;
        Output stream(names[i], pcm);
        auto reason = fd3_speak(handle.get(), texts[i].c_str(), &options, Output::receive, &stream);
        if (reason == FD3_ERROR) throw std::runtime_error(fd3_error());
        if (reason == FD3_CANCELLED) throw std::runtime_error("output write failed");
        stream.finish();
        std::cout << names[i] << " frames=" << stream.samples/2048
                  << " finish=" << (reason == FD3_OK ? "eos" : "length")
                  << " first_s=" << stream.first << " total_s=" << stream.elapsed() << std::endl;
    }
    return 0;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        auto value = fs::path(argv[i]).u8string();
        args.emplace_back(reinterpret_cast<const char*>(value.data()), value.size());
    }
    return run(args);
#else
int main(int argc, char** argv) try {
    return run({argv, argv + argc});
#endif
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
