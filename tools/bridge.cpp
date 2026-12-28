#include "quantize.hpp"

// Never propagate C++ exceptions through Rust frames.
extern "C" bool fd3_pack(bool q4, const float* src, unsigned char* dst, size_t n) noexcept {
    try {
        (q4 ? fd3::convert::quantize_q4_k : fd3::convert::quantize_q8_0)(src, dst, n);
        return true;
    } catch (...) {
        return false;
    }
}

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
extern "C" bool fd3_private_file(HANDLE file) noexcept {
    BY_HANDLE_FILE_INFORMATION info{};
    return GetFileInformationByHandle(file, &info) && info.nNumberOfLinks == 1;
}
// Apply only to the newly created output, never to the user's directory.
extern "C" bool fd3_uncompress(HANDLE file) noexcept {
    USHORT compression = COMPRESSION_FORMAT_NONE;
    DWORD returned = 0;
    return DeviceIoControl(file, FSCTL_SET_COMPRESSION, &compression, sizeof(compression),
                           nullptr, 0, &returned, nullptr) != FALSE;
}
#endif
