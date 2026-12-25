find_program(CARGO cargo REQUIRED)
set(rust_cmd "${CARGO}")
if(MINGW)
    # rustup may default to the MSVC toolchain on a MinGW host.
    find_program(RUSTUP rustup)
    if(RUSTUP)
        set(rust_cmd "${RUSTUP}" run stable-gnu cargo)
    endif()
endif()

set(archive "${CMAKE_BINARY_DIR}/cargo/release/${CMAKE_STATIC_LIBRARY_PREFIX}fd3_tokenizer${CMAKE_STATIC_LIBRARY_SUFFIX}")
add_custom_command(OUTPUT "${archive}"
    COMMAND ${rust_cmd} build --locked --release --target-dir "${CMAKE_BINARY_DIR}/cargo"
    DEPENDS Cargo.lock Cargo.toml lib.rs
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VERBATIM)
add_custom_target(tokenizer_build DEPENDS "${archive}")
add_library(fd3_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(fd3_tokenizer PROPERTIES IMPORTED_LOCATION "${archive}")
add_dependencies(fd3_tokenizer tokenizer_build)
if(WIN32)
    target_link_libraries(fd3_tokenizer INTERFACE kernel32 ntdll userenv ws2_32 dbghelp bcrypt advapi32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(fd3_tokenizer INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
endif()
