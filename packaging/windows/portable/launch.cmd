@echo off
setlocal
chcp 65001 >nul
title faster-drama3 WebUI
cd /d "%~dp0" || exit /b 1
set "PATH=%SystemRoot%\System32;%SystemRoot%"
set "FD3_HOME=%CD%\app\data"
set "FD3_LIBRARY="
set "HF_TOKEN="
set "HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
"%CD%\app\bin\runtime\python.exe" -I -B -X utf8 "%CD%\app\launch.py" --watch-owner %*
if errorlevel 1 (
    echo.
    echo 启动失败。请先将整个压缩包解压到本地可写的文件夹，并确认显卡驱动可用。
    pause
    exit /b 1
)
