# Optional initial cache for CUDA 12.8+ distribution builds on x86-64.
# Use cmake -C cmake/cuda-portable.cmake -S . -B build in a fresh tree.
# Embed native code for each supported generation. Keep PTX only on the
# highest target for forward compatibility with newer drivers and devices.
set(FD3_CUDA ON CACHE BOOL "Enable hybrid CUDA execution")
set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;120"
    CACHE STRING "CUDA targets for portable builds")
