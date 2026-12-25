@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0setup.ps1" %*
if errorlevel 1 (
    if "%~1"=="" pause
    exit /b 1
)
