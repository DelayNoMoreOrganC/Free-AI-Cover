@echo off
cd /d "%~dp0"
if not exist "Applio\env\python.exe" (
  echo Applio environment is missing. Installation may still be in progress.
  pause
  exit /b 1
)
"Applio\env\python.exe" "start_applio.py"
if errorlevel 1 pause
