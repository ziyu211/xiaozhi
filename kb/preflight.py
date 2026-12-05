"""Fail-fast service checks for offline scripts and diagnostics.

Problem this prevents (2026-12-05): a script calls rag.search() directly while
the embedding engine is down. client.embed_texts() silently falls back to
256-d local-hash vectors, which cannot match the 768-d llama-server vectors
already in the DB. The script gets zero hits with mode='local-hash' and reports
"no data" — a false conclusion that cost an entire audit cycle.

The Web UI runs inside the server process so it is normally fine. Standalone
scripts are the risk. Call require_live_embedding() (or the HTTP variants)
BEFORE running any retrieval-based analysis.
"""
from __future__ import annotations

import sys

from . import client, config


def _die(msg: str) -> None:
    print("\n[PREFLIGHT FAILED] " + msg, file=sys.stderr)
    print("  启动服务：python launcher.py start --no-browser", file=sys.stderr)
    print("  查看状态：python launcher.py status", file=sys.stderr)
    print("  注意：在 Agent/沙箱里 --detach 启动的进程可能随 shell 退出被清理，",
          file=sys.stderr)
    print("        请在同一个 shell 内启动服务并运行脚本，或改用 HTTP API 前先确认服务在线。",
          file=sys.stderr)
    raise SystemExit(2)


def require_live_embedding() -> str:
    """Abort unless the real embedding engine answers. Returns its URL."""
    url = config.EMB_URL
    if not client.health(url):
        _die("embedding 引擎 %s 不可达；检索会退化为 local-hash，" % url
             + "无法匹配已入库向量，任何检索结论都会是假数据。")
    return url


def require_http_service(base_url: str | None = None,
                         auth_header: str | None = None) -> str:
    """Abort unless the Web API answers /api/health or /api/status."""
    import urllib.error
    import urllib.request
    base = (base_url or "http://127.0.0.1:7860").rstrip("/")
    req = urllib.request.Request(base + "/api/status")
    if auth_header:
        req.add_header("Authorization", auth_header)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return base
    except urllib.error.HTTPError as exc:
        # 401/403 means the server IS alive and merely demands auth — that is
        # a healthy service. Only connection-level failures mean "down".
        if exc.code in (401, 403):
            return base
        _die("Web 服务 %s 返回 HTTP %d" % (base, exc.code))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        _die("Web 服务 %s 不可达：%s" % (base, exc))
    return base


def require_search_result(result: dict, context: str = "检索结果") -> dict:
    """Reject a degraded search() response before it is used as evidence."""
    if result.get("degraded"):
        _die("%s 来自 local-hash 降级模式：%s" %
             (context, result.get("error", "embedding 引擎未运行")))
    return result
