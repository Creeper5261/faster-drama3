#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#endif

namespace fd3 {

// Single issuer. Each pending slot borrows its aligned destination through
// wait, cancel or destruction. Only the caller decides which layers to pack.
class SsdReader {
public:
    static constexpr int expert_bytes = 3*589824;

private:
#ifdef _WIN32
    struct Handle {
        HANDLE value = nullptr;
        Handle() = default;
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    };
    struct Slot {
        Handle event;
        OVERLAPPED op{};
        HANDLE file = nullptr;
    };
    std::array<Handle,40> files_;

    [[noreturn]] static void fail(const char* operation, DWORD error) {
        throw std::system_error(static_cast<int>(error),std::system_category(),operation);
    }

    static void drain(Slot& slot) noexcept {
        if (!slot.file) return;
        // Cancellation can race completion. Even a successful CancelIoEx
        // does not guarantee that the destination has been released yet.
        CancelIoEx(slot.file,&slot.op);
        DWORD ignored;
        GetOverlappedResult(slot.file,&slot.op,&ignored,TRUE);
        slot.file=nullptr;
    }
#else
    struct Slot { bool pending=false; };
    std::array<std::ifstream,40> files_;
#endif
    std::vector<Slot> slots_;

public:
    SsdReader(const std::filesystem::path& directory, int depth)
        : slots_(depth>0 ? depth : throw std::invalid_argument("invalid SSD queue depth")) {
        if (!std::filesystem::is_directory(directory))
            throw std::invalid_argument("missing SSD expert directory");
        for (int i=0;i<40;++i) {
            auto path=directory/((i<10 ? "layer-0" : "layer-")+std::to_string(i)+".bin");
#ifdef _WIN32
            auto& file=files_[i].value;
            file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                             FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,nullptr);
            if (file==INVALID_HANDLE_VALUE) {
                DWORD error=GetLastError();
                if (error==ERROR_FILE_NOT_FOUND) continue;
                fail("open SSD expert layer",error);
            }
            LARGE_INTEGER size{};
            if (!GetFileSizeEx(file,&size)) fail("size SSD expert layer",GetLastError());
            if (size.QuadPart!=256*expert_bytes)
#else
            if (!std::filesystem::exists(path)) continue;
            files_[i].open(path,std::ios::binary|std::ios::ate);
            if (!files_[i]) throw std::runtime_error("cannot open SSD expert layer");
            if (files_[i].tellg()!=256*expert_bytes)
#endif
                throw std::runtime_error("wrong SSD expert layer size: "+std::to_string(i));
        }
#ifdef _WIN32
        for (auto& s:slots_) {
            s.event.value=CreateEventW(nullptr,TRUE,FALSE,nullptr);
            if (!s.event.value) fail("create SSD read event",GetLastError());
        }
#endif
    }
    SsdReader(const SsdReader&) = delete;
    SsdReader& operator=(const SsdReader&) = delete;
    ~SsdReader() {
#ifdef _WIN32
        for (auto& s:slots_) drain(s);
#endif
    }

    bool has(int layer) const noexcept {
        if (layer<0 || layer>=40) return false;
#ifdef _WIN32
        return files_[layer].value!=INVALID_HANDLE_VALUE;
#else
        return files_[layer].is_open();
#endif
    }

    void submit(int slot, int layer, int id, unsigned char* dst) {
        auto& s=slots_.at(slot);
        if (!has(layer) || id<0 || id>=256 || !dst || std::uintptr_t(dst)%4096)
            throw std::invalid_argument("invalid SSD expert read");
        const int offset=id*expert_bytes;
#ifdef _WIN32
        if (s.file) throw std::logic_error("SSD read slot busy");
        if (!ResetEvent(s.event.value)) fail("reset SSD read event",GetLastError());
        s.op={};
        s.op.hEvent=s.event.value;
        s.op.Offset=offset;
        const auto file=files_[layer].value;
        if (!ReadFile(file,dst,expert_bytes,nullptr,&s.op)) {
            DWORD error=GetLastError();
            if (error!=ERROR_IO_PENDING) fail("submit SSD expert read",error);
        }
        s.file=file;
#else
        if (s.pending) throw std::logic_error("SSD read slot busy");
        auto& file=files_[layer];
        file.clear();
        file.seekg(offset);
        if (!file.read(reinterpret_cast<char*>(dst),expert_bytes))
            throw std::runtime_error("incomplete SSD expert read");
        s.pending=true;
#endif
    }

    // True means wait() can now collect the result, including I/O errors.
    bool ready(int slot) const {
        const auto& s=slots_.at(slot);
#ifdef _WIN32
        if (!s.file) return false;
        DWORD result=WaitForSingleObject(s.event.value,0);
        if (result==WAIT_FAILED) fail("poll SSD read",GetLastError());
        return result==WAIT_OBJECT_0;
#else
        return s.pending;
#endif
    }

    void wait(int slot) {
        auto& s=slots_.at(slot);
#ifdef _WIN32
        if (!s.file) throw std::logic_error("idle SSD read slot");
        DWORD count=0;
        BOOL ok=GetOverlappedResult(s.file,&s.op,&count,TRUE);
        s.file=nullptr;
        if (!ok) fail("complete SSD expert read",GetLastError());
        if (count!=expert_bytes) throw std::runtime_error("short SSD expert read");
#else
        if (!s.pending) throw std::logic_error("idle SSD read slot");
        s.pending=false;
#endif
    }

    void cancel(int slot) {
#ifdef _WIN32
        drain(slots_.at(slot));
#else
        slots_.at(slot).pending=false;
#endif
    }
};

} // namespace fd3
