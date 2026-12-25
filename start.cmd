@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\.installed" (
    call setup.cmd --install
    if errorlevel 1 exit /b 1
)
call "runtime\Start-Applio.cmd"
