@echo off
cd /d "%~dp0"
rem One-shot full restart that KEEPS the LAN / phone configuration.
rem Reason: running "python launcher.py start" bare silently drops
rem LLAMA_KB_HOST=0.0.0.0 / HTTPS / AUTH from start.bat, so phones can no
rem longer connect. Always use this script (or start.bat) instead.
rem --detach keeps the services alive after this window closes, so the same
rem script also works from an automation / CI shell without hanging forever.
rem All Chinese guidance lives in the UTF-8 file "mobile access.txt".

call "%~dp0lan_config.bat"

echo [1/3] Refresh LAN certificate if the subnet changed (CA root is stable)...
python gen_cert.py

echo [2/3] Stop old services...
python launcher.py stop

echo [*] Current phone URLs (re-written on every start)...
python lan_url.py

echo [3/3] Start in LAN mode (detached, no browser)...
echo.
echo   Phone voice call : https://^<LAN-IP^>:7861   ^<- HTTPS is REQUIRED for mic
echo   Plain HTTP       : http://^<LAN-IP^>:7860    browse / install CA root at /cert
echo   Account          : kb / change-this-password  (re-enter after port switch)
echo   Full Chinese checklist: mobile access.txt   ^|   stop with stop.bat
echo.
python launcher.py start --no-browser --detach
