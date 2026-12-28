@echo off
setlocal DisableDelayedExpansion
if exist "%~dp0..\Setup.cmd" if not exist "%~dp0.runtime-ready" (
    setlocal
    set "FD3_NO_PAUSE=1"
    call "%~dp0..\Setup.cmd"
    if errorlevel 1 (
        endlocal
        echo Setup failed. Retry Setup.cmd in the extracted folder.
        if not defined FD3_NO_PAUSE pause
        exit /b 1
    )
    endlocal
)
set "weights=%~1"
if not defined weights set "weights=%FD3_MODEL%"
if not defined weights set "weights=%~dp0drama3.gguf"
if not exist "%weights%" (
    echo Drag a single-file Drama-3 GGUF onto this script, set FD3_MODEL,
    echo or put drama3.gguf next to fd3.exe. To see download options run fd3 model info.
    set "rc=2"
    goto finish
)
echo Running a warmup and six speech requests on the default CUDA device.
echo The 4 GiB plan excludes the desktop and other applications.
set "monitor="
if not defined CUDA_VISIBLE_DEVICES if exist "%SystemRoot%\System32\nvidia-smi.exe" set "monitor=--observe-gpu 0"
"%~dp0fd3.exe" bench -m "%weights%" --positions 512 --compact-tower --vram 4G --brief %monitor%
set "rc=%errorlevel%"
:finish
if not defined FD3_NO_PAUSE pause
exit /b %rc%
