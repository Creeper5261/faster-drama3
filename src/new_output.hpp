#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

namespace fd3 {
// Reserve the name atomically, even when two processes race to open it.
// C++20 ofstream has no exclusive-create mode. Reopen without truncation
// so a losing writer can never erase an earlier recording or trace.
inline void create_output(std::ofstream& file, const std::filesystem::path& path,
                          std::ios::openmode mode = {}) {
#ifdef _WIN32
    int fd=_wopen(path.c_str(),_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY,_S_IREAD|_S_IWRITE);
    if (fd>=0) _close(fd);
#else
    int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0666);
    if (fd>=0) ::close(fd);
#endif
    if (fd<0) throw std::runtime_error("output already exists or cannot be created");
    file.open(path,mode|std::ios::in|std::ios::out);
    if (!file) throw std::runtime_error("cannot open output for writing");
}
} // namespace fd3
