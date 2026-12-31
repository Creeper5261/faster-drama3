@echo off
setlocal
chcp 65001 >nul
title faster-drama3 WebUI
cd /d "%~dp0" || exit /b 1
set "PATH=%SystemRoot%\System32;%SystemRoot%"
"%CD%\app\bin\runtime\python.exe" -I -B -X utf8 "%CD%\app\update.py"
set "status=%errorlevel%"
pause
exit /b %status%
