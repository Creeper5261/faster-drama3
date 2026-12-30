set(converter "${CMAKE_BINARY_DIR}/cargo/release/fd3-convert${CMAKE_EXECUTABLE_SUFFIX}")
add_custom_command(OUTPUT "${converter}"
    COMMAND ${rust_cmd} build --locked --release --target-dir "${CMAKE_BINARY_DIR}/cargo"
    DEPENDS Cargo.lock Cargo.toml build.rs convert.rs checkpoint.rs source.rs codec.rs bridge.cpp quantize.cpp quantize.hpp fit_simd.hpp
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VERBATIM)
add_custom_target(fd3-convert ALL DEPENDS "${converter}")
install(PROGRAMS "${converter}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES ggml-LICENSE DESTINATION licenses/fd3-convert)
if(BUILD_TESTING)
    add_library(fd3_quantize STATIC quantize.cpp)
    if(fd3_arm64)
        target_compile_options(fd3_quantize PRIVATE -ffp-contract=off)
    elseif(MSVC)
        target_compile_options(fd3_quantize PRIVATE /arch:AVX2 /fp:precise)
    else()
        target_compile_options(fd3_quantize PRIVATE -mavx2 -mf16c -mfma -ffp-contract=off)
    endif()
    add_executable(fd3_quant_tests ../tests/quantize.cpp)
    target_link_libraries(fd3_quant_tests PRIVATE fd3_quantize)
    add_test(NAME quantization COMMAND fd3_quant_tests)
    add_test(NAME converter COMMAND ${rust_cmd} test --locked --release --target-dir "${CMAKE_BINARY_DIR}/cargo"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
