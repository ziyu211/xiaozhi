@echo off
cd /d "%~dp0"
rem --- All LAN / phone config lives in lan_config.bat, so a manual restart ---
rem --- cannot silently drop the 0.0.0.0 binding, HTTPS or Basic auth. ---
call "%~dp0lan_config.bat"
rem Phone voice calls need an HTTPS secure context: gen_cert.py maintains a
rem stable CA root + a server leaf cert. The CA root is installed ONCE from
rem http://<LAN-IP>:7860/cert ; after a Wi-Fi / subnet change only the leaf is
rem re-issued and hot-reloaded, so the phone never re-installs anything.
rem 0.0.0.0 listens on every NIC; a cert SAN must be exact IPs (X.509 has no
rem IP wildcard), so the service writes "current + history" LAN IPs into SAN.
rem LAN mode exposes the KB to the whole Wi-Fi network: keep the password on
rem and allow the Windows Firewall prompt on first run.
rem Phone voice calls must go through https://<LAN-IP>:7861 (secure context
rem grants mic permission). http://<LAN-IP>:7860 is browse / install CA root.
rem Full Chinese checklist is in the UTF-8 file "mobile access.txt".
where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found in PATH. Install Python 3.13 x64 first.
  echo.
  pause
  exit /b 1
)
rem Re-issue the leaf cert on Wi-Fi / IP change (idempotent; CA root stable).
rem launcher.py also re-checks internally, so a bare "launcher.py start"
rem auto-adapts too.
python gen_cert.py
python lan_url.py
python launcher.py start %*
echo.
echo Launcher has exited. Press any key to close this window.
echo Start again with start.bat; stop the servers with stop.bat.
pause >nul
