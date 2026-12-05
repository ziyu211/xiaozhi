@echo off
rem Single source of truth for LAN / phone configuration.
rem Both start.bat and restart_lan.bat call this file so a manual restart
rem cannot silently drop 0.0.0.0 binding, HTTPS or Basic auth.
rem Override any value by setting the env var BEFORE calling this file.

rem Generation model: an explicit LLAMA_KB_GEN_FILE wins; else read the
rem persisted choice written by switch_model.bat (.gen_model.txt); else 0.6B.
if not defined LLAMA_KB_GEN_FILE (
  if exist "%~dp0.gen_model.txt" set /p LLAMA_KB_GEN_FILE=<"%~dp0.gen_model.txt"
)
if not defined LLAMA_KB_GEN_FILE set "LLAMA_KB_GEN_FILE=Qwen3-0.6B-Q4_K_M.gguf"
if not defined LLAMA_KB_HOST set "LLAMA_KB_HOST=0.0.0.0"
if not defined LLAMA_KB_AUTH set "LLAMA_KB_AUTH=admin:zhishu@2026"
if not defined LLAMA_KB_HTTPS set "LLAMA_KB_HTTPS=1"
if not defined LLAMA_KB_TOOLS_RUN_PYTHON set "LLAMA_KB_TOOLS_RUN_PYTHON=1"
rem 0.0.0.0 = listen on every NIC, so a Wi-Fi / subnet change needs no restart.
rem If a phone sits on a subnet auto-detection cannot see, add its gateway IP:
rem   set "LLAMA_KB_EXTRA_IPS=192.168.50.1,10.0.0.5"
rem It is added to the certificate SAN once and remembered for later visits.
