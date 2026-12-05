"""Llama KB one-click launcher (Windows).

The old start.bat contained LF-only line endings plus a ``goto`` label, which
cmd.exe does not parse reliably; it also launched three processes blindly even
when the ports were already taken, so a double click could appear to do
nothing. All orchestration now lives here (pure stdlib), and the .bat files are
tiny CRLF wrappers.

By default ``start`` keeps the console open and owns the child processes, so
there is always visible feedback; ``--detach`` restores fire-and-forget mode.

Usage:
    python launcher.py start [--no-browser] [--detach]
    python launcher.py stop
    python launcher.py status
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "bin" / "llama-server.exe"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
DATA = ROOT / "data"

EMB_PORT = int(os.environ.get("LLAMA_KB_EMB_PORT", "8081"))
GEN_PORT = int(os.environ.get("LLAMA_KB_GEN_PORT", "8080"))
WEB_PORT = int(os.environ.get("LLAMA_KB_WEB_PORT", "7860"))
URL = f"http://127.0.0.1:{WEB_PORT}"

_ALLOWED_PROCS = {"llama-server.exe", "python.exe", "pythonw.exe"}


def say(msg: str = "") -> None:
    print(msg, flush=True)
    # Keep a copy on disk: double-clicked console windows can disappear before
    # the user reads them, and this is the first place to look when debugging.
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with (LOGS / "launcher.log").open("a", encoding="utf-8", errors="replace") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Low level helpers
# ---------------------------------------------------------------------------

def tcp_ok(port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def http_ok(port: int, path: str = "/health", timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def lan_ip() -> str:
    """Best-effort LAN address for the printed phone URL (UDP connect sends nothing)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("223.5.5.5", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def lan_mode() -> bool:
    return os.environ.get("LLAMA_KB_HOST", "127.0.0.1").strip() not in (
        "", "127.0.0.1", "localhost", "::1")


# ---------------------------------------------------------------------------
# Web interpreter selection
# ---------------------------------------------------------------------------
# The vendored sherpa-onnx runtime (vendor/sherpa_onnx) ships a CPython 3.13
# ABI extension (_sherpa_onnx.cp313-win_amd64.pyd). It cannot be imported by an
# older interpreter, so a web started with Python 3.11 would report
# "runtime.ok=false" and the voice call button would refuse to open. The web app
# itself is pure stdlib http.server + numpy + the vendored runtime, so running
# it on a 3.13 interpreter is both required and safe.

_WEB_PY_CACHE: str | None = None


def _can_load_sherpa(exe: str) -> bool:
    """True if ``exe`` can import the vendored cp313 sherpa-onnx extension."""
    code = (
        "import sys,os;"
        "sys.path.insert(0,os.path.join(r'%s','vendor'));"
        "import sherpa_onnx.lib._sherpa_onnx" % str(ROOT)
    )
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run([exe, "-c", code], capture_output=True,
                           timeout=30, creationflags=flags)
        return r.returncode == 0
    except Exception:
        return False


def find_web_python() -> str:
    """Pick an interpreter that can load the vendored cp313 sherpa-onnx runtime.

    Preference order: the launcher's own interpreter (if already compatible),
    then common Python 3.13/3.12 installs, then the WorkBuddy-bundled 3.13.
    Falls back to ``sys.executable`` so a missing 3.13 never hard-blocks startup.
    """
    if _can_load_sherpa(sys.executable):
        return sys.executable
    cands: list[Path] = []
    la = os.environ.get("LOCALAPPDATA", "")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    for ver in ("Python313", "Python312", "Python311"):
        cands.append(Path(la) / "Programs" / "Python" / ver / "python.exe")
        cands.append(Path(pf) / ver / "python.exe")
    cands.append(Path.home() / ".workbuddy" / "binaries" / "python"
                 / "versions" / "3.13.12" / "python.exe")
    for c in cands:
        if c.is_file() and _can_load_sherpa(str(c)):
            return str(c)
    return sys.executable


def web_python() -> str:
    global _WEB_PY_CACHE
    if _WEB_PY_CACHE is None:
        _WEB_PY_CACHE = find_web_python()
    return _WEB_PY_CACHE


def pid_on_port(port: int) -> int | None:
    """Find the PID listening on a TCP port via netstat (no psutil needed)."""
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "TCP"],
            text=True, errors="ignore", timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        if parts[3].upper() != "LISTENING":
            continue
        if parts[1].rsplit(":", 1)[-1] != str(port):
            continue
        try:
            return int(parts[4])
        except ValueError:
            return None
    return None


def proc_name(pid: int) -> str:
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            text=True, errors="ignore", timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        first = out.strip().splitlines()[0] if out.strip() else ""
        return first.split('","')[0].strip('"').lower()
    except Exception:
        return ""


def pid_file(name: str) -> Path:
    return DATA / f"{name}.pid"


def save_pid(name: str, pid: int | None) -> None:
    if pid:
        pid_file(name).write_text(str(pid), encoding="ascii")


def load_pid(name: str) -> int | None:
    try:
        return int(pid_file(name).read_text(encoding="ascii").strip())
    except Exception:
        return None


def clear_pid(name: str) -> None:
    try:
        pid_file(name).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def spawn(name: str, cmd: list[str], env: dict[str, str]) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    if log.exists() and log.stat().st_size > 2 * 1024 * 1024:
        try:
            log.replace(LOGS / f"{name}.old.log")
        except OSError:
            pass
    with log.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        f.write(" ".join(cmd) + "\n")
        f.flush()
        flags = 0
        if os.name == "nt":
            flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                     getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            # Break out of the launcher's job object. Without this, closing
            # the console (or a host that cleans up process trees) kills the
            # servers together with the launcher.
            breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
        else:
            breakaway = 0
        kwargs = dict(
            cwd=str(ROOT), env=env,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
            close_fds=True,
        )
        try:
            proc = subprocess.Popen(cmd, creationflags=flags | breakaway, **kwargs)
        except OSError:
            # Some jobs forbid breakaway; fall back to a plain detached child.
            proc = subprocess.Popen(cmd, creationflags=flags, **kwargs)
    return proc.pid


def log_tail(name: str, lines: int = 25) -> str:
    try:
        text = (LOGS / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])
    except Exception:
        return "(no log)"


# ---------------------------------------------------------------------------
# Service definitions
# ---------------------------------------------------------------------------

def services() -> list[dict]:
    emb_model = MODELS / "embeddinggemma-300M-Q8_0.gguf"
    gen_file = os.environ.get("LLAMA_KB_GEN_FILE", "").strip()
    if not gen_file:
        # Persisted choice from switch_model.bat (fast|slow), matching what
        # lan_config.bat reads. If set (and the file exists) it wins; otherwise
        # fall back to the FAST 0.6B model. The 4B model answers better but on a
        # CPU-bound box its first sound is 20-40 s vs ~6 s for 0.6B.
        _choice = ROOT / ".gen_model.txt"
        if _choice.is_file():
            try:
                _c = _choice.read_text(encoding="utf-8", errors="ignore").strip()
                if _c and (MODELS / _c).is_file():
                    gen_file = _c
            except Exception:
                gen_file = ""
    if not gen_file:
        gen_file = ("Qwen3-0.6B-Q4_K_M.gguf"
                    if (MODELS / "Qwen3-0.6B-Q4_K_M.gguf").exists()
                    else "Qwen3-4B-Q4_K_M.gguf")
    gen_model = MODELS / gen_file

    base_env = os.environ.copy()
    base_env.update({
        "LLAMA_KB_EMB_PORT": str(EMB_PORT),
        "LLAMA_KB_GEN_PORT": str(GEN_PORT),
        "LLAMA_KB_WEB_PORT": str(WEB_PORT),
        "LLAMA_KB_GEN_FILE": gen_file,
        "PYTHONUNBUFFERED": "1",
    })

    svc = [
        {
            "name": "embedding",
            "title": "Embedding 引擎",
            "port": EMB_PORT,
            "model": emb_model,
            "required": True,
            "cmd": [str(BIN), "-m", str(emb_model), "--embeddings",
                    "--host", "127.0.0.1", "--port", str(EMB_PORT),
                    # embeddinggemma-300M was trained with n_ctx_train=2048.
                    # Passing 4096 made llama.cpp clamp n_ctx_slot to 2048 and
                    # log a "possible training context overflow" warning on
                    # every start; 2048 is exactly what it used anyway.
                    "-c", "2048", "-b", "2048", "-ub", "2048", "--no-webui"],
            "env": base_env,
        },
        {
            "name": "generation",
            "title": f"生成引擎 ({gen_file})",
            "port": GEN_PORT,
            "model": gen_model,
            "required": False,
            "cmd": [str(BIN), "-m", str(gen_model),
                    "--host", "127.0.0.1", "--port", str(GEN_PORT),
                    "-c", "4096", "--no-webui"],
            "env": base_env,
        },
        {
            "name": "web",
            "title": "知识库 Web 界面",
            "port": WEB_PORT,
            "model": None,
            "required": True,
            "cmd": [web_python(), str(ROOT / "app.py")],
            "env": base_env,
        },
    ]
    return svc


def voice_state() -> str:
    """Report the local ASR / TTS assets without importing the runtime."""
    vdir = MODELS / "voice"
    runtime = ROOT / "vendor" / "sherpa_onnx"
    if not runtime.is_dir():
        return "运行库缺失（vendor/sherpa_onnx）"
    paths = [vdir / "asr-model.int8.onnx", vdir / "asr-tokens.txt",
             vdir / "tts-model.int8.onnx", vdir / "lexicon.txt",
             vdir / "tts-tokens.txt", vdir / "dict" / "phone.fst"]
    missing = [p.name for p in paths if not p.is_file() or p.stat().st_size < 16]
    if missing:
        return "模型缺失（%s），运行 python fetch_voice_models.py" % ", ".join(missing[:3])
    return "SenseVoice ASR + MeloTTS TTS 已就绪（Web 进程内推理）"


def preflight(svc: list[dict]) -> int:
    if not BIN.is_file():
        say(f"[错误] 缺少引擎：{BIN}")
        say("       请先运行 python fetch_engine.py 下载预编译包。")
        return 2
    try:
        import numpy  # noqa: F401
    except ImportError:
        say(f"[错误] 当前 Python ({sys.executable}) 缺少 numpy。")
        say('       运行 py -3 -m pip install numpy 后重试。')
        return 2
    # Optional document parsers: without them PDF / scans ingest as empty
    # documents with no error, which is very hard to diagnose after the fact.
    for mod, kind in (("pymupdf", "PDF 文字层解析"),
                      ("rapidocr_onnxruntime", "扫描件 OCR")):
        try:
            __import__(mod)
        except ImportError:
            say(f"[提示] 缺少 {mod}，{kind} 将不可用。"
                "运行 py -3 -m pip install -r requirements.txt 补齐。")
    for s in svc:
        model = s["model"]
        if model is None or model.is_file():
            continue
        if s["required"]:
            say(f"[错误] 缺少模型：{model}")
            say("       请先运行 fetch_assets.sh 补齐下载。")
            return 2
        say(f"[提示] 未找到 {model.name}，跳过生成引擎（问答将只返回检索摘录）。")
    say(f"  语音模型：{voice_state()}")
    return 0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_start(no_browser: bool = False, detach: bool = False) -> int:
    say("=" * 56)
    say("  Llama KB 本地知识库 - 全离线启动器")
    say("=" * 56)
    DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    svc = services()
    rc = preflight(svc)
    if rc:
        return rc

    # Keep LAN HTTPS valid after a Wi-Fi / subnet change. This lives in Python
    # (not only in start.bat) so a bare `python launcher.py start` cannot
    # silently drop LAN access or leave a stale-IP certificate behind.
    if os.environ.get("LLAMA_KB_HTTPS", "1").strip().lower() not in (
            "0", "false", "no", "off"):
        try:
            import gen_cert
            r = gen_cert.refresh()
            if r.get("ca_renewed"):
                say("  [证书] 已生成 CA 根；手机需重新访问 /cert 安装一次")
            elif r.get("changed"):
                say("  [证书] 内网 IP 变化，已自动重签服务器证书（CA 未变，手机无需重装）")
        except Exception as exc:
            say("  [证书] 自动刷新跳过（不影响启动）：%s" % exc)

    for s in svc:
        if s["model"] is not None and not s["model"].is_file():
            continue
        port = s["port"]
        if tcp_ok(port):
            pid = pid_on_port(port)
            say(f"  [已在运行] {s['title']}  127.0.0.1:{port}  PID {pid or '未知'}")
            save_pid(s["name"], pid)
            continue
        busy = pid_on_port(port)
        if busy:
            say(f"  [警告] 端口 {port} 被 PID {busy} 占用但没有响应，跳过 {s['title']}。")
            say("         可运行 stop.bat 后重试，或检查该进程。")
            continue
        try:
            pid = spawn(s["name"], s["cmd"], s["env"])
        except Exception as exc:
            say(f"  [失败] {s['title']} 无法启动：{exc}")
            continue
        save_pid(s["name"], pid)
        say(f"  [已启动] {s['title']}  127.0.0.1:{port}  PID {pid}")

    say("")
    say("  等待 Web 界面就绪 ...")
    ready = False
    for _ in range(60):  # up to 30 s
        if http_ok(WEB_PORT, "/health", timeout=1.0):
            ready = True
            break
        time.sleep(0.5)
    if not ready:
        say("[错误] Web 界面 30 秒内未就绪，最近日志：")
        say(log_tail("web"))
        say("       完整日志：logs\\web.log")
        return 1
    say(f"  Web 进程 Python：{web_python()}")

    for s in svc[:2]:
        if s["model"] is not None and s["model"].is_file():
            state = "就绪" if http_ok(s["port"], "/health", timeout=0.8) else "模型加载中"
            say(f"  {s['title']}: {state}")
    say("")
    say(f"  就绪地址：{URL}")
    if lan_mode():
        say(f"  [局域网模式] 手机在同一 Wi-Fi 下访问：http://{lan_ip()}:{WEB_PORT}")
        if os.environ.get("LLAMA_KB_AUTH", "").strip():
            say("  [保护] 已开启 HTTP Basic 认证，手机首次打开需输入账号密码")
        else:
            say("  [警告] 未设置 LLAMA_KB_AUTH，同网段设备均可读写知识库；仅可在可信内网使用")
        say("  [提示] 手机麦克风需要 HTTPS 安全上下文；http 局域网地址下语音输入/通话不可用")
    say(f"  语音模型：{voice_state()}")
    say("  日志目录：logs\\*.log    停止服务：stop.bat    查看状态：python launcher.py status")
    if "4B" in " ".join(s["title"] for s in svc):
        say("  注意：4B 模型在纯 CPU 上首次回答可能等待较久（约 20-40 秒）。")
        say("        追求速度可先 set LLAMA_KB_GEN_FILE=Qwen3-0.6B-Q4_K_M.gguf 再启动。")
    say("")
    if not no_browser:
        try:
            import webbrowser
            webbrowser.open(URL)
            say("  已在默认浏览器中打开页面。")
        except Exception as exc:
            say(f"  浏览器自动打开失败，请手动访问 {URL}（{exc}）")
    if detach:
        say("  后台模式：服务独立运行，可以关闭本窗口。")
        return 0

    say("=" * 56)
    say("  服务运行中。请保持此窗口开启。")
    say("  关闭本窗口、按 Ctrl+C，或运行 stop.bat 即可停止服务。")
    say("=" * 56)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        say("\n  收到停止信号，正在停止服务 ...")
        return cmd_stop()


def cmd_stop() -> int:
    say("=" * 56)
    say("  Llama KB - 停止服务")
    say("=" * 56)
    for s in services():
        pid = load_pid(s["name"]) or pid_on_port(s["port"])
        if not pid:
            say(f"  [未运行] {s['title']}")
            clear_pid(s["name"])
            continue
        name = proc_name(pid)
        if name and name not in _ALLOWED_PROCS:
            say(f"  [跳过] PID {pid} 是 {name}，不是本项目的进程。")
            clear_pid(s["name"])
            continue
        if not name:
            say(f"  [跳过] 找不到 PID {pid}（可能已退出）。")
            clear_pid(s["name"])
            continue
        res = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True, text=True, errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ok = res.returncode == 0
        say(f"  [{'已停止' if ok else '停止失败'}] {s['title']}  PID {pid} ({name})")
        clear_pid(s["name"])
    say("")
    for s in services():
        say(f"  127.0.0.1:{s['port']}  {'仍在监听' if tcp_ok(s['port']) else '已释放'}")
    say("")
    say("  完成。可以关闭本窗口。")
    return 0


def cmd_status() -> int:
    say("=" * 56)
    say("  Llama KB - 服务状态")
    say("=" * 56)
    for s in services():
        pid = pid_on_port(s["port"])
        health = http_ok(s["port"], "/health", timeout=0.8)
        state = "健康" if health else ("端口占用/加载中" if tcp_ok(s["port"]) else "未运行")
        say(f"  {s['title']:<28} 127.0.0.1:{s['port']}  PID {pid or '-':<7} {state}")
    say(f"  {'本地语音模型':<28} 进程内       -       {voice_state()}")
    say(f"\n  页面：{URL}")
    say(f"  日志：{LOGS}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Llama KB launcher")
    ap.add_argument("command", nargs="?", default="start",
                    choices=["start", "stop", "status"])
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the browser after a successful start")
    ap.add_argument("--detach", action="store_true",
                    help="exit immediately and leave the servers running in background")
    args = ap.parse_args()
    if args.command == "start":
        return cmd_start(args.no_browser, args.detach)
    if args.command == "stop":
        return cmd_stop()
    return cmd_status()


if __name__ == "__main__":
    sys.exit(main())
