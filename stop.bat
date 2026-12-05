@echo off
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found in PATH.
  echo.
  pause
  exit /b 1
)
python launcher.py stop
echo.
pause >nul
