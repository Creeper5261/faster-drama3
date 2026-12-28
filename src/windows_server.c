#define WIN32_LEAN_AND_MEAN
#ifdef FD3_TOOLS
#define PROGRAM "fd3"
#define ENTRY L"faster_drama3"
#else
#define PROGRAM "fd3-server"
#define ENTRY L"faster_drama3.server"
#endif
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

typedef int (*python_main)(int, wchar_t **);

static int startup_error(const char *what) {
    DWORD code = GetLastError();
    fprintf(stderr, PROGRAM ": %s (Windows error %lu)\n", what, code);
    return 1;
}

int wmain(int argc, wchar_t **argv) {
    static wchar_t path[32768];
    const wchar_t python[] = L"runtime\\python314.dll";
    DWORD n = GetModuleFileNameW(NULL, path, _countof(path));
    if (!n || n >= _countof(path))
        return startup_error("cannot locate launcher");
    wchar_t *name = wcsrchr(path, L'\\');
    if (!name || n + _countof(python) >= _countof(path)) {
        fputs(PROGRAM ": invalid or overlong installation path\n", stderr);
        return 1;
    }
    ++name;
    // _native.load gives an explicit --library priority over this default.
    wcscpy(name, L"fd3_api.dll");
    if (!SetEnvironmentVariableW(L"FD3_LIBRARY", path))
        return startup_error("cannot set local library path");
    wcscpy(name, python);
    HMODULE runtime = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!runtime) return startup_error("cannot load bundled Python");
    FARPROC symbol = GetProcAddress(runtime, "Py_Main");
    if (!symbol) return startup_error("invalid Python runtime");
    python_main run;
    memcpy(&run, &symbol, sizeof run);

    // Keep the server in this process to preserve Ctrl+C and the owner's stdin pipe.
    wchar_t *prefix[] = {argv[0], L"-I", L"-B", L"-u", L"-X", L"utf8", L"-m", ENTRY};
    const int count = (int)_countof(prefix);
    wchar_t **args = calloc(count + argc, sizeof *args);
    if (!args) return 1;
    memcpy(args, prefix, sizeof prefix);
    memcpy(args + count, argv + 1, (argc - 1) * sizeof *args);
    int result = run(count + argc - 1, args);
    free(args);
    return result;
}
