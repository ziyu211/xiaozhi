"""Engine watchdog: respawn dead llama-server children from the web process.

The three llama-server engines (embedding / generation) can die silently —
OOM, a crash, or a host that cleans up process trees (sandbox Job limits).
Before the watchdog existed, a dead engine meant every answer degraded to the
canned "生成模型未就绪" excerpt FOREVER until a human re-ran the launcher;
chat/KB/search all looked broken while the web page itself was up.

Design notes:
* Lives as a daemon thread inside the web process. The web process itself is
  monitored by nothing here (it is the monitor); its crash is the operator's
  restart, same as before.
* TCP-listening check only: a port that refuses connection means "not
  running" → respawn. A port that ACCEPTS but answers /health slowly is left
  alone (model still loading — respawning it would pile up duplicate servers).
* Cooldown per engine avoids spawn-churn when a spawn fails repeatedly
  (bad model path, occupied port, ...).
* Reuses launcher.spawn() (log rotation, CREATE_BREAKAWAY_FROM_JOB, pid
  files) so the watchdog-restarted engines are indistinguishable from
  launcher-started ones in `python launcher.py status`.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time

from . import config

_LOG = logging.getLogger("kb.watchdog")

_INTERVAL = max(5.0, float(os.environ.get("LLAMA_KB_WATCHDOG_INTERVAL", "30")))
_COOLDOWN = max(30.0, float(os.environ.get("LLAMA_KB_WATCHDOG_COOLDOWN", "90")))
_last_respawn: dict[str, float] = {}
_lock = threading.Lock()
_started = False


def _tcp_ok(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def _respawn(name: str, port: int) -> int | None:
    import launcher  # noqa: PLC0415 - ROOT is on sys.path inside app.py
    for svc in launcher.services():
        if svc["name"] == name:
            pid = launcher.spawn(name, svc["cmd"], svc["env"])
            launcher.save_pid(name, pid)
            _LOG.warning("watchdog: %s (port %d) was down; respawned pid %s",
                         name, port, pid)
            return pid
    return None


def _check(name: str, port: int) -> bool:
    """True when the engine is (now) listening. Never raises."""
    if _tcp_ok(port):
        return True
    with _lock:
        now = time.time()
        if now - _last_respawn.get(name, 0.0) < _COOLDOWN:
            return False
        _last_respawn[name] = now
    try:
        return _respawn(name, port) is not None
    except Exception:  # noqa: BLE001 - a watchdog must never crash the web
        _LOG.exception("watchdog: respawn %s failed", name)
        return False


def _loop() -> None:
    while True:
        time.sleep(_INTERVAL)
        _check("embedding", config.EMB_PORT)
        _check("generation", config.GEN_PORT)


def start() -> threading.Thread | None:
    """Start the watchdog daemon thread (idempotent)."""
    global _started
    if _started:
        return None
    _started = True
    t = threading.Thread(target=_loop, name="kb-watchdog", daemon=True)
    t.start()
    _LOG.info("watchdog started (interval %.0fs, cooldown %.0fs)",
              _INTERVAL, _COOLDOWN)
    return t
