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
set "bin=%~dp0"
set "model=%~1"
set "fetch="
if /i "%~1"=="--fetch" (
    set "fetch=1"
    set "model=%~2"
)
if not defined model set "model=%FD3_MODEL%"
if not defined model set "model=%bin%drama3.gguf"
set "rc=1"
if not defined fetch if not exist "%model%" goto missing
set "out=%TEMP%\fd3-%RANDOM%-%RANDOM%"
mkdir "%out%" || goto finish
echo Diagnostics and sample in "%out%"
if exist "%SystemRoot%\System32\nvidia-smi.exe" "%SystemRoot%\System32\nvidia-smi.exe" --query-gpu=name,driver_version,memory.free,memory.total --format=csv >"%out%\gpu.csv"
if defined fetch (
    "%bin%fd3.exe" model fetch "%model%" || goto finish
)
"%bin%fd3.exe" model check "%model%" || goto finish
echo The last train leaves at seven. We have five minutes.>"%out%\sample.txt"
"%bin%fd3.exe" batch -m "%model%" --compact-tower --vram 4G --positions 512 --seed 17 "%out%\sample.txt" -o "%out%" >"%out%\result.jsonl"
if errorlevel 1 goto finish
if not exist "%out%\000001.wav" goto finish
echo Success. Play "%out%\000001.wav"
set "rc=0"
goto finish
:missing
echo Drag an existing single-file GGUF onto this script.
echo To review the pinned download, run fd3.exe model info
echo After reviewing the terms, run fd3-first-run.cmd --fetch "path\to\drama3.gguf"
set "rc=2"
:finish
if not "%rc%"=="0" echo First run did not complete. See the messages above.
if not defined FD3_NO_PAUSE pause
exit /b %rc%
