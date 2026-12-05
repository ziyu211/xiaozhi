@echo off
rem --- One-click generation-model switch for Llama KB ---
rem Usage:  switch_model fast   -> Qwen3-0.6B (default, quick answers)
rem         switch_model slow   -> Qwen3-4B   (better answers, slower on CPU)
rem Writes the choice to .gen_model.txt; the next start.bat / launcher.py
rem start reads it. Restart the service afterwards for it to take effect.
cd /d "%~dp0"
set "CHOICE=%~1"
set "FILE="
if /i "%CHOICE%"=="fast" set "FILE=Qwen3-0.6B-Q4_K_M.gguf"
if /i "%CHOICE%"=="slow" set "FILE=Qwen3-4B-Q4_K_M.gguf"
if not defined FILE (
  echo Usage: switch_model fast ^| slow
  echo   fast = Qwen3-0.6B  quick answers
  echo   slow = Qwen3-4B    better, slower
  pause
  exit /b 1
)
if not exist "models\%FILE%" (
  echo [ERROR] models\%FILE% not found.
  pause
  exit /b 1
)
> .gen_model.txt echo %FILE%
echo Switched generation model to %FILE%.
echo Restart the service: start.bat   (or: python launcher.py stop ^&^& python launcher.py start)
pause
