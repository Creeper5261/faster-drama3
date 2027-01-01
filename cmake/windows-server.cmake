# Private interpreter for the service and local tools. The CLI and C ABI stay independent.
if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT FD3_CUDA)
    message(FATAL_ERROR "FD3_WINDOWS_PYTHON requires an x64 Windows CUDA build")
endif()
# Official CPython release archive. Extract only the runtime and its notices,
# without depending on pip, a global interpreter or a Python development kit.
file(SHA256 "${FD3_WINDOWS_PYTHON}" python_hash)
if(NOT python_hash STREQUAL "52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964")
    message(FATAL_ERROR "Expected the official python-3.14.11-embed-amd64.zip from python.org")
endif()
set(python_root "${CMAKE_CURRENT_BINARY_DIR}/python-3.14.11-embed-amd64")
file(ARCHIVE_EXTRACT INPUT "${FD3_WINDOWS_PYTHON}" DESTINATION "${python_root}"
    PATTERNS "*.dll" "*.pyd" "python314.zip" "LICENSE.txt")
# Resolve these paths relative to python314.dll. The optional audio dependencies
# can be supplied or replaced independently beside the private runtime.
file(WRITE "${python_root}/python314._pth" "python314.zip\n.\n../audio\n")
foreach(tool fd3-server fd3)
    add_executable(${tool} src/windows_server.c)
    target_compile_features(${tool} PRIVATE c_std_11)
    if(MINGW)
        target_link_options(${tool} PRIVATE -municode)
    endif()
endforeach()
target_compile_definitions(fd3 PRIVATE FD3_TOOLS)
install(TARGETS fd3-server fd3 RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(PROGRAMS "${CMAKE_CURRENT_LIST_DIR}/fd3-bench.cmd"
    "${CMAKE_CURRENT_LIST_DIR}/fd3-first-run.cmd" DESTINATION "${CMAKE_INSTALL_BINDIR}")
set(runtime "${CMAKE_INSTALL_BINDIR}/runtime")
install(DIRECTORY "${python_root}/" DESTINATION "${runtime}" FILES_MATCHING
    PATTERN "*.dll" PATTERN "*.pyd" PATTERN "python314.zip" PATTERN "python314._pth" PATTERN "LICENSE.txt")
install(DIRECTORY python/faster_drama3 DESTINATION "${runtime}" FILES_MATCHING
    PATTERN "*.py" PATTERN "desk.html" PATTERN "desk.css" PATTERN "index.html" PATTERN "preview.css" PATTERN "*.js"
    PATTERN "LICENSE-speech.txt" PATTERN "__pycache__" EXCLUDE)
