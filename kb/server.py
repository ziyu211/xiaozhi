"""Local HTTP API and static Web UI.

Binds to 127.0.0.1 by default (data stays on this PC). Set LLAMA_KB_HOST=0.0.0.0
to expose it to the LAN. Auth: in-page login against the managed users table
(seed admin comes from LLAMA_KB_AUTH=user:password on first start); Basic auth
with the legacy credential is still accepted for HTTP/MCP callers.
"""
from __future__ import annotations

import base64
import hmac
import json
import mimetypes
import os
import re
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import actions, client, config, docgen, filetools, gguf_probe, ingest, kbtools, rag, store, users, voice

_JOBS: dict[str, dict] = {}
_JOB_LOCK = threading.Lock()
# Live SSLContext of the HTTPS listener. Re-loading its cert chain makes a
# subnet change transparent: existing connections keep working, new handshakes
# immediately use the certificate containing the new LAN IP.
_TLS_CTX = None
_TLS_LOCK = threading.Lock()


def _gen_cert():
    """Import the project-root cert helper (works from package or script run)."""
    try:
        import gen_cert  # type: ignore
        return gen_cert
    except ImportError:
        import sys
        sys.path.insert(0, str(config.ROOT))
        import gen_cert  # type: ignore
        return gen_cert


def _reload_tls() -> bool:
    if _TLS_CTX is None:
        return False
    with _TLS_LOCK:
        _TLS_CTX.load_cert_chain(str(config.CERT_FILE), str(config.KEY_FILE))
    return True


def _lan_ip_list() -> list[str]:
    """Current LAN addresses, shown in the UI so a subnet change is obvious."""
    try:
        return _gen_cert().local_ips()
    except Exception:
        return []


def _cert_adapt_if_changed(last: set[str]) -> set[str]:
    """One watcher tick: re-issue + hot-reload if the LAN IP set changed."""
    gc = _gen_cert()
    cur = set(gc.local_ips())
    if cur == last or not cur:
        return cur
    r = gc.refresh()
    if r.get("changed"):
        ok = _reload_tls()
        print("[cert] 内网 IP 变为 %s，已自动重签服务器证书"
              "（CA 未变，手机无需重装）；TLS 热重载=%s"
              % (", ".join(sorted(cur)), ok), flush=True)
    return cur


def _cert_watcher(interval: float = 20.0) -> None:
    """Adapt the leaf certificate when this PC joins another Wi-Fi network."""
    last = set(_gen_cert().local_ips())
    while True:
        time.sleep(interval)
        try:
            last = _cert_adapt_if_changed(last)
        except Exception as e:  # noqa: BLE001 - watcher must never kill the server
            print("[cert][警告] 网段变化自动适配失败：%s（可执行 restart_lan.bat）"
                  % e, flush=True)

MAX_UPLOAD_BYTES = config.MAX_FILE_BYTES
UPLOAD_DIR = config.DATA_DIR / "uploads"
# Chat attachments live in their own tree, keyed by owner, and are NEVER
# ingested into a library — they ride with the message and are downloadable
# by the account that uploaded them.
CHAT_UPLOAD_DIR = UPLOAD_DIR / "chat"
ACCEPT_EXT = config.ALL_EXT

API_ENDPOINTS = [
    ("GET", "/api/status", "引擎状态、向量模式、库存统计"),
    ("GET", "/api/auth/me", "当前登录用户（登录页判定用）"),
    ("POST", "/api/auth/login", "用户名密码登录，种 HttpOnly 会话 Cookie"),
    ("POST", "/api/auth/logout", "登出并吊销当前会话"),
    ("POST", "/api/auth/change-password", "修改自身密码（旧密码校验）"),
    ("GET", "/api/users", "用户列表（仅管理员）"),
    ("POST", "/api/users", "添加用户（仅管理员）"),
    ("POST", "/api/users/update", "改密 / 角色 / 启停（仅管理员）"),
    ("POST", "/api/users/delete", "删除用户（仅管理员）"),
    ("GET", "/api/collections", "知识库列表与索引状态"),
    ("POST", "/api/collections", "新建知识库"),
    ("POST", "/api/collections/update", "重命名 / 修改描述"),
    ("POST", "/api/collections/default", "设为默认知识库"),
    ("POST", "/api/collections/reindex", "整库重建索引（异步）"),
    ("DELETE", "/api/collections?id=N", "删除知识库及其文档"),
    ("POST", "/api/ingest", "按路径导入到指定知识库（异步）"),
    ("POST", "/api/upload", "浏览器上传并入库（异步）"),
    ("POST", "/api/chat/attach", "上传聊天附件（随消息保存，不入库）"),
    ("POST", "/api/documents/reindex", "单文档重建索引（异步）"),
    ("GET", "/api/documents?collection_id=N", "文档列表与索引状态"),
    ("DELETE", "/api/documents?id=N", "删除文档及其向量"),
    ("GET", "/api/chunks?doc_id=N", "查看某文档的切分片段"),
    ("GET", "/api/chunks/context?id=N", "引用溯源：片段前后文"),
    ("POST", "/api/search", "分库语义检索（top_k / min_score）"),
    ("POST", "/api/ask", "RAG 问答（带引用片段）"),
    ("POST", "/api/chat", "带会话持久化的问答 / 检索（brief=1 语音通话简短模式）"),
    ("POST", "/api/chat/stream", "流式问答（SSE，语音通话逐 token 输出）"),
    ("GET", "/api/memories", "长期记忆列表（跨会话偏好 / 事实）"),
    ("POST", "/api/memories/delete", "删除一条长期记忆"),
    ("POST", "/api/memories/clear", "清空当前知识库的长期记忆"),
    ("GET", "/api/jobs", "异步任务中心（导入 / 重建）"),
    ("GET", "/api/job?id=N", "单个任务日志与结果"),
    ("POST", "/api/models/scan", "扫描 GGUF 头部元数据"),
    ("GET", "/api/models", "模型档案列表"),
    ("GET", "/api/models?id=N", "模型详情（张量 / 量化 / KV）"),
    ("GET", "/api/conversations", "会话列表"),
    ("GET", "/api/conversations?id=N", "会话消息（含引用）"),
    ("POST", "/api/conversations", "新建会话"),
    ("DELETE", "/api/conversations?id=N", "删除会话"),
    ("POST", "/api/conversations/rename", "重命名会话"),
    ("DELETE", "/api/models?id=N", "删除模型档案"),
    ("POST", "/api/config", "切换混合检索 / 设置所在地城市（运行时即时生效）"),
    ("GET", "/api/lan", "局域网/证书状态：当前与历史内网 IP、SAN 覆盖、CA 指纹"),
    ("POST", "/api/lan/refresh", "换网段后手动重签服务器证书并热重载 HTTPS（CA 不变）"),
    ("GET", "/api/endpoints", "本地服务端点清单"),
    ("GET", "/api/voice/status", "本地 ASR / TTS 模型状态与文件清单"),
    ("POST", "/api/voice/warm", "预加载 ASR / TTS 模型（通话开始时调用）"),
    ("POST", "/api/asr", "本地语音识别：WAV 音频 → 中文文本"),
    ("POST", "/api/tts", "本地语音合成：中文文本 → WAV 音频"),
]


# ---------------------------------------------------------------------------
# Async job centre
# ---------------------------------------------------------------------------

def _job_update(jid: str, **kw) -> None:
    with _JOB_LOCK:
        _JOBS.setdefault(jid, {"done": False, "logs": []}).update(kw)
    # Mirror to the DB so history survives a restart.
    db: dict = {}
    if "done" in kw:
        db["status"] = ("error" if kw.get("error")
                        else ("done" if kw["done"] else "running"))
    for k in ("result", "error", "trace", "finished_at"):
        if k in kw:
            db[k] = kw[k]
    if db:
        store.update_job(jid, **db)


def _job_log(jid: str, msg: str) -> None:
    with _JOB_LOCK:
        j = _JOBS.setdefault(jid, {"done": False, "logs": []})
        j["logs"].append(msg)
        j["logs"] = j["logs"][-80:]
    store.set_job_logs(jid, j["logs"])


_HEALTH_CACHE: dict = {"at": 0.0, "data": None}


def _engine_health() -> dict:
    """Cached engine probe for /health (client.status already has its own TTL)."""
    now = time.monotonic()
    if _HEALTH_CACHE["data"] and now - _HEALTH_CACHE["at"] < 2:
        return _HEALTH_CACHE["data"]
    st = client.status()
    data = {"gen": bool(st.get("gen_ready")),
            "emb": bool(st.get("emb_ready")),
            "model": st.get("gen_model_name", "")}
    _HEALTH_CACHE.update(at=now, data=data)
    return data


def _ingest_roots() -> list[Path]:
    """Allowed roots for /api/ingest: project data + project tree + opt-in dirs."""
    roots = [config.DATA_DIR.resolve(), config.ROOT.resolve()]
    for raw in os.environ.get("LLAMA_KB_INGEST_ROOTS", "").split(os.pathsep):
        if raw.strip():
            try:
                roots.append(Path(raw.strip()).resolve())
            except OSError:
                pass
    return roots


def _outside_ingest_roots(paths) -> list[str]:
    """Reject absolute paths outside the allowed roots (no arbitrary file read)."""
    roots = _ingest_roots()
    bad: list[str] = []
    for p in paths:
        if not isinstance(p, str):
            bad.append(str(p))
            continue
        try:
            rp = Path(p).resolve()
        except OSError:
            bad.append(p)
            continue
        if not any(rp.is_relative_to(r) for r in roots):
            bad.append(p)
    return bad


def _run_task(jid: str, fn) -> None:
    try:
        result = fn(lambda m: _job_log(jid, m))
        # ingest() swallows per-file failures into result["errors"]; surface
        # them as a job error instead of reporting a clean "done".
        errs = result.get("errors") if isinstance(result, dict) else None
        if errs:
            # Task-level rollback for genuine per-file failures: a partially
            # failed batch must not leave successfully written files behind.
            # Transient DB errors (scanner locks) are the exception: ingest
            # already retried with backoff, so keep what was written - a
            # re-run skips unchanged files and never duplicates content.
            _TRANSIENT = ("readonly database", "database is locked")
            transient_only = all(
                any(t in str(x.get("error") or "") for t in _TRANSIENT)
                for x in errs)
            if isinstance(result, dict) and not transient_only:
                for did in result.get("doc_ids") or []:
                    try:
                        store.delete_document(int(did))
                    except Exception:
                        pass
                if result.get("doc_ids"):
                    result["rolled_back"] = len(result["doc_ids"])
                    _job_log(jid, "任务失败，已回滚 %d 个已写入文档"
                             % len(result["doc_ids"]))
            elif transient_only:
                _job_log(jid, "%d 个文件因数据库暂时不可写失败，"
                         "保留已入库文档（重跑批次可补齐）" % len(errs))
            _job_update(jid, done=True, result=result,
                        error="%d 个文件处理失败" % len(errs),
                        finished_at=_stamp())
        else:
            _job_update(jid, done=True, result=result, finished_at=_stamp())
    except Exception as e:
        _job_update(jid, done=True, error=str(e), finished_at=_stamp(),
                    trace=traceback.format_exc()[-1000:])
        _job_log(jid, "失败: %s" % e)


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _start_task(kind: str, label: str, fn,
                collection_id: int | None = None) -> str:
    jid = uuid.uuid4().hex[:12]
    with _JOB_LOCK:
        # Keep the in-memory job table bounded: drop oldest finished entries
        # (full history lives in the DB).
        if len(_JOBS) > 60:
            finished = [k for k, v in _JOBS.items() if v.get("done")]
            for k in finished[:max(0, len(finished) - 40)]:
                _JOBS.pop(k, None)
        _JOBS[jid] = {"id": jid, "kind": kind, "label": label,
                      "collection_id": collection_id, "created_at": _stamp(),
                      "finished_at": None, "done": False, "logs": ["任务已创建"],
                      "result": None, "error": None}
    store.create_job(jid, kind, label, collection_id)
    store.set_job_logs(jid, ["任务已创建"])
    threading.Thread(target=_run_task, args=(jid, fn), daemon=True).start()
    return jid


def _scope(body: dict) -> tuple[int | None, int | None, float | None]:
    """Parse (collection_id, top_k, min_score); 0/empty collection = all libraries."""
    raw = body.get("collection_id")
    cid: int | None
    if raw is None or raw == "":
        cid = None
    else:
        try:
            cid = int(raw)
            cid = None if cid == 0 else cid
        except (ValueError, TypeError):
            cid = None
    try:
        # Clamp so a hostile/typo value cannot dump the entire corpus or make
        # np.argpartition raise on a negative k.
        tk = max(1, min(int(body["top_k"]), 50)) if body.get("top_k") else None
    except (ValueError, TypeError):
        tk = None
    try:
        ms = float(body["min_score"]) if body.get("min_score") not in (None, "") else None
        if ms is not None and (not (0.0 <= ms <= 1.0) or ms != ms):
            ms = None
    except (ValueError, TypeError):
        ms = None
    return cid, tk, ms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_name(filename: str) -> str:
    name = filename.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip(" .")
    if not name or name in (".", ".."):
        raise ValueError("非法文件名")
    return name


def _multipart(body: bytes, ctype: str) -> list[tuple[str, bytes]]:
    """Minimal RFC 7578 parser. Python 3.13 removed the cgi module."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', ctype, re.I)
    if not m:
        raise ValueError("multipart 缺少 boundary")
    boundary = (m.group(1) or m.group(2)).encode("ascii", "replace")
    files: list[tuple[str, bytes]] = []
    for chunk in body.split(b"--" + boundary)[1:]:
        if chunk.startswith(b"--"):
            break
        chunk = chunk.lstrip(b"\r\n")
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        filename = ""
        for line in head.decode("utf-8", "replace").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                fm = re.search(r'filename="([^"]*)"', line)
                filename = fm.group(1) if fm else ""
        if filename:
            files.append((filename, data))
    return files


def _save_uploads(files: list[tuple[str, bytes]]) -> list[str]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for filename, data in files:
        name = _safe_name(filename)
        if not data:
            raise ValueError("%s 是空文件" % name)
        ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
        if ext not in ACCEPT_EXT:
            raise ValueError("不支持的文件类型：%s" % name)
        target = UPLOAD_DIR / name
        n = 1
        while target.exists():
            target = UPLOAD_DIR / ("%s_%d%s" % (name[:-len(ext)] if ext else name,
                                                n, ext))
            n += 1
        target.write_bytes(data)
        saved.append(str(target))
    return saved


def _save_chat_attachments(files: list[tuple[str, bytes]],
                           owner: str) -> list[dict]:
    """Persist files that ride with a chat message (attachment, not ingest).

    Files land in ``data/uploads/chat/<owner>/<uuid><ext>``. The uuid prefix
    keeps names unique and stops the URL from leaking the original filename;
    the original name is only kept in the attachment metadata. No extension
    allowlist here on purpose — an attachment may be any file type (e.g. a
    .zip or a photo) that the library would reject.
    """
    base = CHAT_UPLOAD_DIR / _safe_name(owner)
    base.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    for filename, data in files:
        name = _safe_name(filename)
        if not data:
            raise ValueError("%s 是空文件" % name)
        ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
        key = uuid.uuid4().hex + ext
        (base / key).write_bytes(data)
        mime = mimetypes.guess_type(key)[0] or "application/octet-stream"
        out.append({"name": name, "url": "/uploads/chat/%s/%s"
                    % (_safe_name(owner), key),
                    "size": len(data), "mime": mime})
    return out


def _chat_attachments_owned(attachments: object,
                            owner: str) -> list[dict]:
    """Filter attachment descriptors down to ones this account actually owns.

    The client supplies the url list from a prior /api/chat/attach call;
    re-check the per-owner path prefix so a forged url from another account
    (or an absolute path) cannot be attached to someone else's message.
    """
    prefix = "/uploads/chat/%s/" % _safe_name(owner)
    out: list[dict] = []
    if not isinstance(attachments, list):
        return out
    for a in attachments:
        if not isinstance(a, dict):
            continue
        url = str(a.get("url") or "")
        name = str(a.get("name") or "")
        if not url.startswith(prefix):
            continue
        out.append({"name": _safe_name(name), "url": url,
                    "size": int(a.get("size") or 0),
                    "mime": str(a.get("mime") or "")[:120]})
    return out


# Per-attachment / total cap on the text fed into the generation context:
# a 40 MB contract would otherwise blow the 4B model's 4096-token window on
# its own. Text extraction truncates; the answer still runs.
MAX_ATTACH_TEXT = 12000
MAX_ATTACH_TOTAL = 24000


def _extract_attachment_texts(attachments: list[dict],
                              owner: str) -> list[dict]:
    """Read the local files behind owned attachment urls and extract text.

    Reuses ingest.extract_text (docx/pdf/xlsx/txt/...), so a contract uploaded
    in the chat window reaches the model the same way it would reach the
    library. Extraction failures degrade to empty text — the answer path still
    runs, the prompt block just notes the text could not be read.
    """
    prefix = "/uploads/chat/%s/" % _safe_name(owner)
    base = CHAT_UPLOAD_DIR / _safe_name(owner)
    out: list[dict] = []
    total = 0
    for a in attachments:
        url = str(a.get("url") or "")
        if not url.startswith(prefix):
            continue
        fname = url[len(prefix):]
        if "/" in fname or "\\" in fname or fname in (".", ".."):
            continue
        fp = base / fname
        text = ""
        if fp.is_file():
            try:
                text, _kind = ingest.extract_text(fp)
            except Exception:
                text = ""
        text = (text or "").strip()
        remaining = MAX_ATTACH_TOTAL - total
        text = text[:min(MAX_ATTACH_TEXT, max(remaining, 0))]
        total += len(text)
        out.append({"name": a.get("name") or fname, "text": text})
        if total >= MAX_ATTACH_TOTAL:
            break
    return out


def _attach_note(att_texts: list[dict], note: str) -> str:
    """Replace the weak-KB-match note when the answer rode on attachments.

    「知识库片段与问题相关度弱…本次由通用知识回答」 reads as "I never looked
    at your file" when the user just uploaded one; say what actually happened.
    """
    if not att_texts:
        return note
    if ("相关度弱" in note or "未作为依据" in note or "通用知识" in note
            or "没有检索到" in note or "检索片段" in note):
        names = "、".join((a.get("name") or "?") for a in att_texts)[:80]
        return ("已读取随消息上传的附件 %d 个（%s），回答结合附件内容"
                % (len(att_texts), names))
    return note


def _maybe_doc_attachment(query: str, answer: str, owner: str) -> dict | None:
    """Export a document-style answer as a downloadable .docx attachment.

    Document-drafting answers (lawyer letter, complaint text, contract
    review) are written into the same per-owner attachment tree as user
    uploads, so the existing download endpoint and UI cards just work.
    Failures are silent: the text answer stays usable even if the export
    breaks.
    """
    try:
        made = docgen.maybe_generate(query, answer)
        if not made:
            return None
        return _save_chat_attachments([made], owner)[0]
    except Exception:  # noqa: BLE001
        return None


def _collection_state(mode: str, modes: str | None, n_docs: int) -> dict:
    # A mixed vec_mode library silently hides every document whose vectors
    # were built by the other backend from _hits(). Any foreign mode means the
    # whole collection needs a rebuild, not just "current mode missing".
    stale = bool(n_docs and modes and
                 any(m and m != mode for m in (modes or "").split(",")))
    return {"needs_reindex": stale,
            "status": "需重建" if stale else ("空库" if not n_docs else "正常")}


def _collections_payload(owner: str | None = None,
                         is_admin: bool = True) -> dict:
    mode = client.current_mode()
    items = store.list_collections(owner, is_admin)
    for c in items:
        c.update(_collection_state(mode, c.get("modes"), c["n_docs"]))
    return {"items": items, "default_id": store.default_collection_id(),
            "active_mode": mode}


def _document_state(items: list[dict], mode: str) -> None:
    for d in items:
        stale = bool(d["vec_mode"] and d["vec_mode"] != mode)
        d["needs_reindex"] = stale
        d["status"] = ("需重建" if stale else
                       ("无向量" if not d["n_chunks"] else "正常"))


def _lan_ip() -> str:
    """Best-effort outbound LAN address (UDP connect sends no packets)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("223.5.5.5", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _endpoints(web_base: str = "") -> dict:
    st = client.status()
    v = voice.summary()
    base = web_base or ("http://127.0.0.1:%d" % config.WEB_PORT)
    services = [
        {"name": "知识库 Web / API", "url": base,
         "kind": "本地 HTTP" if not config.LAN_MODE else "局域网 HTTP",
         "status": "online", "detail": "本界面与全部 /api/* 端点"},
        {"name": "生成模型服务", "url": config.GEN_URL,
         "kind": "OpenAI 兼容", "status": "online" if st["gen_ready"] else "offline",
         "detail": "%s · /v1/chat/completions" % st["gen_model_name"]},
        {"name": "向量模型服务", "url": config.EMB_URL,
         "kind": "OpenAI 兼容", "status": "online" if st["emb_ready"] else "offline",
         "detail": "%s · /v1/embeddings · %d 维" % (config.EMB_MODEL.name,
                                                    config.EMB_DIM)},
        {"name": "本地语音识别 ASR",
         "url": base + "/api/asr",
         "kind": "进程内 · sherpa-onnx",
         "status": "online" if v["asr_ready"] else "offline",
         "detail": "SenseVoice int8 · 16 kHz · 中英日韩粤"},
        {"name": "本地语音合成 TTS",
         "url": base + "/api/tts",
         "kind": "进程内 · sherpa-onnx",
         "status": "online" if v["tts_ready"] else "offline",
         "detail": "%s · 中文/英文" % (v.get("tts_name") or voice.TTS_NAME)},
    ]
    note = ("本页列出的是本机 HTTP 端点，不是 MCP 协议服务器；"
            "智枢 / 其他 Agent 可直接以 HTTP 工具方式接入，默认仅监听 127.0.0.1，不出内网。")
    if config.LAN_MODE:
        note = ("当前为局域网模式（%s），地址按访问来源显示；"
                "手机麦克风需要 HTTPS 安全上下文，http 局域网地址下语音输入/通话不可用。" % config.WEB_HOST)
    return {
        "services": services,
        "endpoints": [{"method": m, "path": p, "desc": d}
                      for m, p, d in API_ENDPOINTS],
        "note": note,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "LlamaKB/" + config.APP_VERSION

    def _current_user(self):
        """Resolve the caller identity.

        Order: session cookie -> Bearer token -> Basic (managed users, then
        the legacy LLAMA_KB_AUTH credential). None means unauthenticated.
        """
        if not users.auth_required():
            return {"u": "anonymous", "r": "admin"}
        tok = ""
        try:
            c = SimpleCookie(self.headers.get("Cookie", ""))
            if "kb_session" in c:
                tok = c["kb_session"].value.strip()
        except Exception:
            tok = ""
        auth = self.headers.get("Authorization", "")
        if not tok and auth.startswith("Bearer "):
            tok = auth[7:].strip()
        sess = users.get_session(tok)
        if sess:
            return {"u": sess["username"], "r": sess["role"], "token": tok}
        if auth.startswith("Basic "):
            try:
                raw = base64.b64decode(auth[6:].strip(),
                                       validate=True).decode("utf-8")
            except Exception:
                raw = ""
            if config.WEB_AUTH and hmac.compare_digest(raw, config.WEB_AUTH):
                # Legacy compatibility: the Basic credential from LLAMA_KB_AUTH
                # maps to the seeded account of the same name. If that account
                # was renamed/deleted the credential is rejected — the env
                # secret alone must never resurrect admin rights.
                row = users.get_by_name(raw.split(":", 1)[0])
                if row and row.get("enabled", 1):
                    return {"u": row["username"], "r": row["role"]}
                return None
            name, _, pwd = raw.partition(":")
            try:
                u = users.verify_with_lockout(name, pwd)
            except PermissionError:
                return None  # locked out -> 401, never a 500
            if u:
                # Read the role from users, not from a stale session snapshot.
                return {"u": u["username"], "r": u["role"]}
        return None

    def _auth_gate(self) -> bool:
        self.user = self._current_user()
        if self.user:
            # Workspace file tools read the owner from a ContextVar (thread
            # isolated, ThreadingHTTPServer-safe) so the model can never
            # touch another account's files.
            filetools.set_owner(self.user.get("u", ""))
            return True
        # No WWW-Authenticate header on purpose: the browser must show the
        # in-page login overlay instead of the native Basic-auth dialog.
        body = b'{"error":"authentication required"}'
        self.send_response(401)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        return False

    def _is_admin(self) -> bool:
        return bool(getattr(self, "user", None)
                    and self.user.get("r") == "admin")

    def _search_scope(self, cid: int | None
                      ) -> tuple[int | None, list[int] | None, str | None]:
        """Resolve the retrieval scope for the requesting account.

        Returns ``(cid, collection_ids, error)``. Admins get the request
        unchanged (``collection_ids=None`` = unrestricted). Ordinary users
        may only touch collections that are shared (owner IS NULL) or their
        own: an explicit foreign collection id is rejected, and an
        "all libraries" request is narrowed to the visible id list.
        """
        if self._is_admin():
            return cid, None, None
        visible = store.visible_collection_ids(self.user["u"], False)
        if cid is not None:
            if cid not in visible:
                return cid, None, "无权访问该知识库"
            return cid, None, None
        return None, visible, None

    def _cookie_secure(self) -> str:
        """Append "; Secure" only when this response goes over TLS.

        The server listens on plain HTTP and HTTPS side by side; marking the
        cookie Secure unconditionally would break HTTP LAN access, while
        skipping it on HTTPS would let the session token leak over the
        cleartext port on the same host.
        """
        try:
            import ssl as _ssl
            if isinstance(getattr(self, "connection", None),
                          _ssl.SSLSocket):
                return "; Secure"
        except Exception:
            pass
        return ""

    def log_message(self, fmt, *args):
        if "error" in (fmt % args).lower():
            super().log_message(fmt, *args)

    def _json(self, obj, code: int = 200,
              extra_headers: list[tuple[str, str]] | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or []):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _audio(self, data: bytes, meta: dict) -> None:
        """Stream a synthesised WAV back with a few ASCII metadata headers."""
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Disposition", 'inline; filename="tts.wav"')
        self.send_header("X-Voice-Duration", str(meta.get("duration", 0)))
        self.send_header("X-Voice-Sample-Rate", str(meta.get("sample_rate", 0)))
        self.send_header("X-Voice-Speaker", str(meta.get("speaker", 0)))
        self.send_header("X-Voice-Elapsed", str(meta.get("elapsed", 0)))
        self.send_header("X-Voice-Gain", str(meta.get("gain", 1.0)))
        self.send_header("X-Voice-Cached", "1" if meta.get("cached") else "0")
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, event: dict) -> None:
        """Write one Server-Sent Event line (``data: {...}\\n\\n``), flushed."""
        line = ("data: %s\n\n" % json.dumps(
            event, ensure_ascii=False, default=str)).encode("utf-8")
        try:
            self.wfile.write(line)
            self.wfile.flush()
        except OSError:
            # Client disconnected mid-stream (e.g. barge-in aborts the fetch);
            # the handler returns promptly and the connection is closed.
            pass

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n <= 0:
            return {}
        if n > 2 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(n)
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("body must be a JSON object")
        return obj

    def _index(self) -> None:
        path = config.WEB_DIR / "index.html"
        body = path.read_bytes() if path.exists() else b"<h1>web/index.html missing</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        # The Web UI ships inside this single file; a cached copy on a phone
        # would silently keep old JS (e.g. the blocked-audio playback path).
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _favicon(self) -> None:
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
               '<rect width="32" height="32" rx="8" fill="#2f7a62"/>'
               '<text x="16" y="16.5" text-anchor="middle" dominant-baseline="central"'
               ' font-family="PingFang SC,Microsoft YaHei,sans-serif"'
               ' font-size="17" font-weight="700" fill="#fff">智</text></svg>'
               ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "image/svg+xml")
        self.send_header("Content-Length", str(len(svg)))
        self.end_headers()
        self.wfile.write(svg)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        # Public: /health feeds the launcher probe, /cert is the public TLS
        # artifact a phone must download before it can trust HTTPS, the page
        # shell has no data, and /api/auth/* is the login surface itself.
        public = ("/health", "/cert", "/", "/index.html", "/favicon.svg",
                  "/favicon.ico", "/api/auth/me")
        if u.path not in public and not self._auth_gate():
            return
        try:
            if u.path in ("/favicon.svg", "/favicon.ico"):
                return self._favicon()
            if u.path == "/health":
                eng = _engine_health()
                ok = eng["gen"] and eng["emb"]
                return self._json({"status": "ok" if ok else "degraded",
                                   "service": "llama-kb", "engine": eng})
            if u.path == "/api/auth/me":
                cu = self._current_user()
                if not users.auth_required():
                    return self._json({"auth_enabled": False, "user": None})
                return self._json({"auth_enabled": True,
                                   "user": (cu or {}).get("u"),
                                   "role": (cu or {}).get("r"),
                                   "role_label": users.ROLE_LABELS.get(
                                       (cu or {}).get("r") or "", "")})
            if u.path == "/cert":
                # Serve the CA root: a phone must trust the issuer, and an old
                # self-signed leaf (CA:FALSE) cannot be installed as a CA.
                cert_path = (config.CA_CERT_FILE if config.CA_CERT_FILE.is_file()
                             else config.CERT_FILE)
                if not cert_path.is_file():
                    return self._json({"error": "cert not found"}, 404)
                data = cert_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-x509-ca-cert")
                self.send_header("Content-Disposition",
                                 'attachment; filename="%s"' % cert_path.name)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if u.path in ("/", "/index.html"):
                return self._index()
            if u.path.startswith("/uploads/chat/"):
                # Chat attachment download: owner-scoped, so one account can
                # never fetch another account's files.
                rel = u.path[len("/uploads/chat/"):]
                parts = rel.split("/")
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    return self._json({"error": "not found"}, 404)
                owner, fname = parts[0], parts[1]
                if owner != _safe_name(self.user.get("u", "")):
                    return self._json({"error": "forbidden"}, 403)
                if "/" in fname or "\\" in fname or fname in (".", ".."):
                    return self._json({"error": "bad name"}, 400)
                fp = CHAT_UPLOAD_DIR / owner / fname
                if not fp.is_file():
                    return self._json({"error": "not found"}, 404)
                data = fp.read_bytes()
                mime = mimetypes.guess_type(fname)[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Disposition",
                                 'inline; filename="%s"' % _safe_name(fname))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if u.path.startswith("/api/workspace/download/"):
                # Workspace file download: owner-scoped. The URL path is
                # /api/workspace/download/<owner>/<rel/path> with a ?name=
                # hint for Content-Disposition only.
                rel = u.path[len("/api/workspace/download/"):]
                parts = rel.split("/")
                if len(parts) < 2 or not parts[0] or not parts[1]:
                    return self._json({"error": "not found"}, 404)
                owner, sub = parts[0], "/".join(parts[1:])
                if owner != _safe_name(self.user.get("u", "")):
                    return self._json({"error": "forbidden"}, 403)
                try:
                    fp = filetools._resolve(sub, filetools.workspace_root(owner))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                if not fp.is_file():
                    return self._json({"error": "not found"}, 404)
                data = fp.read_bytes()
                mime = mimetypes.guess_type(fp.name)[0] or "text/plain"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Disposition",
                                 'inline; filename="%s"' % _safe_name(fp.name))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if u.path == "/api/lan":
                try:
                    lan = _gen_cert().status()
                except Exception as e:
                    lan = {"error": str(e)}
                return self._json({
                    "ok": True, "lan": lan,
                    "https_enabled": bool(config.HTTPS_ENABLED),
                    "https_port": config.HTTPS_PORT,
                    "note": ("0.0.0.0 只负责监听所有网卡；TLS 证书 SAN 必须是"
                             "精确 IP。换网段时服务器证书会自动加入当前与历史"
                             " IP 并热重载，CA 根保持不变，手机无需重装证书")})
            if u.path == "/api/status":
                return self._json({"ok": True, "version": config.APP_VERSION,
                                   "engine": client.status(),
                                   "voice": voice.summary(),
                                   "stats": store.stats(),
                                   "mode": client.current_mode(),
                                   "default_collection_id": store.default_collection_id(),
                                   "ports": {"web": config.WEB_PORT,
                                             "gen": config.GEN_PORT,
                                             "emb": config.EMB_PORT},
                                   "limits": {"chunk": config.CHUNK_SIZE,
                                              "overlap": config.CHUNK_OVERLAP,
                                              "top_k": config.TOP_K,
                                              "max_file_mb": config.MAX_FILE_BYTES // 1048576},
                                   "memory": {"enabled": config.MEMORY_ENABLED,
                                              "history_turns": config.HISTORY_TURNS,
                                              "top_k": config.MEMORY_TOP_K,
                                              "entries": store.count_memories()},
                                   "retrieval": {
                                       "hybrid": bool(config.HYBRID_ENABLED),
                                       "fts_available": bool(store.FTS_AVAILABLE),
                                       "fts_weight": config.FTS_WEIGHT,
                                       "vec_weight": config.VEC_WEIGHT,
                                       "fts_candidates": config.FTS_CANDIDATES,
                                       "relevance_gate": config.RELEVANCE_GATE,
                                       "weak_match_cutoff": config.WEAK_MATCH_CUTOFF,
                                       "exact_qa_gate": config.EXACT_QA_GATE},
                                   "location": rag.current_location(),
                                   "network": {"host": config.WEB_HOST,
                                               "lan_mode": config.LAN_MODE,
                                               "auth": bool(config.WEB_AUTH),
                                               "https": bool(config.HTTPS_ENABLED),
                                               "https_port": config.HTTPS_PORT,
                                               "lan_ips": _lan_ip_list()}})
            if u.path == "/api/collections":
                if "id" in q:
                    c = store.get_collection(int(q["id"][0]))
                    if not c:
                        return self._json({"error": "not found"}, 404)
                    docs = store.list_documents(c["id"])
                    _document_state(docs, client.current_mode())
                    c["documents"] = docs
                    return self._json(c)
                return self._json(_collections_payload(
                    self.user["u"], self._is_admin()))
            if u.path == "/api/documents":
                raw = q.get("collection_id", [None])[0]
                cid = int(raw) if raw and raw != "0" else None
                cids = None
                if not self._is_admin():
                    visible = store.visible_collection_ids(self.user["u"], False)
                    if cid is None:
                        cids = visible  # only docs inside visible collections
                    elif cid not in visible:
                        return self._json({"error": "无权访问该知识库"}, 403)
                items = store.list_documents(cid, collection_ids=cids)
                _document_state(items, client.current_mode())
                return self._json({"items": items, "collection_id": cid,
                                   "active_mode": client.current_mode()})
            if u.path == "/api/chunks":
                did = int(q.get("doc_id", ["0"])[0])
                return self._json({"items": store.get_chunks(did)})
            if u.path == "/api/chunks/context":
                cid = int(q.get("id", ["0"])[0])
                radius = min(3, max(0, int(q.get("radius", ["1"])[0])))
                ctx = store.get_chunk_context(cid, radius)
                return self._json(ctx or {"error": "not found"}, 200 if ctx else 404)
            if u.path == "/api/models":
                if "id" in q:
                    m = store.get_model(int(q["id"][0]))
                    return self._json(m or {"error": "not found"}, 200 if m else 404)
                return self._json({"items": store.list_models()})
            if u.path == "/api/conversations":
                if "id" in q:
                    c = store.get_conversation(int(q["id"][0]))
                    if c and c.get("owner") != self.user["u"]:
                        c = None
                    return self._json(c or {"error": "not found"}, 200 if c else 404)
                raw = q.get("collection_id", [None])[0]
                cid = int(raw) if raw and raw != "0" else None
                return self._json({"items": store.list_conversations(
                    collection_id=cid, owner=self.user["u"]),
                    "collection_id": cid})
            if u.path == "/api/jobs":
                items = [store.job_to_api(j) for j in store.list_jobs(30)]
                # The in-memory job dict may be fresher than the last DB write
                # (e.g. a running job whose log was just appended); merge it in.
                with _JOB_LOCK:
                    for jid, j in _JOBS.items():
                        for it in items:
                            if it["id"] == jid:
                                it.update({k: v for k, v in j.items()
                                           if k != "trace"})
                                break
                return self._json({"items": items})
            if u.path == "/api/job":
                jid = q.get("id", [""])[0]
                row = store.get_job(jid)
                if not row:
                    # 200 + done so the UI polling loop terminates and shows
                    # the error instead of spinning forever on done=undefined.
                    return self._json({"error": "unknown job", "done": True,
                                       "status": "error", "logs": []})
                out = store.job_to_api(row)
                with _JOB_LOCK:
                    live = _JOBS.get(jid)
                    if live:
                        out.update({k: v for k, v in live.items() if k != "trace"})
                return self._json(out)
            if u.path == "/api/memories":
                raw = q.get("collection_id", [None])[0]
                cid = int(raw) if raw and raw != "0" else None
                items = store.list_memories(cid, owner=self.user["u"])
                return self._json({"items": items, "count": len(items),
                                   "enabled": config.MEMORY_ENABLED,
                                   "collection_id": cid})
            if u.path == "/api/voice/status":
                return self._json(voice.status())
            if u.path == "/api/endpoints":
                host = self.headers.get("Host") or ("127.0.0.1:%d" % config.WEB_PORT)
                return self._json(_endpoints("http://" + host))
            if u.path == "/api/users":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"items": users.list_users()})
            return self._json({"error": "not found"}, 404)
        except (ValueError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            return self._json({"error": str(e), "trace": traceback.format_exc()[-800:]}, 500)

    def do_DELETE(self) -> None:
        if not self._auth_gate():
            return
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            rid = int(q.get("id", ["0"])[0])
            if u.path == "/api/documents":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"ok": store.delete_document(rid)})
            if u.path == "/api/models":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"ok": store.delete_model(rid)})
            if u.path == "/api/conversations":
                return self._json({"ok": store.delete_conversation(
                    rid, owner=self.user["u"])})
            if u.path == "/api/collections":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                ok = store.delete_collection(rid)
                if not ok:
                    return self._json({"ok": False,
                                       "error": "默认知识库不可删除，或知识库不存在"}, 400)
                return self._json({"ok": True})
            return self._json({"error": "not found"}, 404)
        except (ValueError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001 - keep the JSON contract on DB errors
            return self._json({"error": "删除失败：%s" % e}, 500)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path != "/api/auth/login" and not self._auth_gate():
            return
        try:
            if u.path == "/api/auth/login":
                b = self._body()
                name = str(b.get("username") or "").strip()
                pwd = str(b.get("password") or "")
                try:
                    r = users.login(name, pwd)
                except PermissionError as e:
                    return self._json({"error": str(e)}, 429)
                if not r:
                    return self._json({"error": "用户名或密码错误"}, 401)
                u_row, token = r
                cookie = ("kb_session=%s; HttpOnly; Path=/; SameSite=Lax; "
                          "Max-Age=%d%s"
                          % (token, users.SESSION_TTL_DAYS * 86400,
                             self._cookie_secure()))
                return self._json(
                    {"ok": True, "user": u_row["username"],
                     "role": u_row["role"],
                     "role_label": users.ROLE_LABELS.get(u_row["role"], "")},
                    extra_headers=[("Set-Cookie", cookie)])
            if u.path == "/api/auth/logout":
                try:
                    c = SimpleCookie(self.headers.get("Cookie", ""))
                    tok = c["kb_session"].value if "kb_session" in c else ""
                except Exception:
                    tok = ""
                if tok:
                    users.drop_session(tok)
                cookie = ("kb_session=; HttpOnly; Path=/; SameSite=Lax; "
                          "Max-Age=0" + self._cookie_secure())
                return self._json({"ok": True},
                                  extra_headers=[("Set-Cookie", cookie)])
            if u.path == "/api/auth/change-password":
                if not getattr(self, "user", None):
                    return self._json({"error": "authentication required"}, 401)
                b = self._body()
                name = self.user["u"]
                try:
                    old_ok = users.verify_with_lockout(
                        name, str(b.get("old_password") or ""))
                except PermissionError:
                    return self._json({"error": "失败次数过多，请稍后再试"}, 429)
                if not old_ok:
                    return self._json({"error": "原密码错误"}, 400)
                row = users.get_by_name(name)
                if not row:
                    return self._json({"error": "用户不存在"}, 404)
                try:
                    users.set_password(row["id"], str(b.get("new_password") or ""))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                # stay signed in: old sessions were revoked by set_password
                row = users.get_by_name(name)
                token = users.create_session(name, row["role"])
                cookie = ("kb_session=%s; HttpOnly; Path=/; SameSite=Lax; "
                          "Max-Age=%d%s"
                          % (token, users.SESSION_TTL_DAYS * 86400,
                             self._cookie_secure()))
                return self._json({"ok": True},
                                  extra_headers=[("Set-Cookie", cookie)])
            if u.path == "/api/users":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                b = self._body()
                try:
                    uid = users.create(str(b.get("username") or ""),
                                       str(b.get("password") or ""),
                                       str(b.get("role") or "user"))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"ok": True, "id": uid})
            if u.path == "/api/users/update":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                b = self._body()
                try:
                    uid = int(b.get("id") or 0)
                except (TypeError, ValueError):
                    return self._json({"error": "id 无效"}, 400)
                row = next((x for x in users.list_users()
                            if x["id"] == uid), None)
                if not row:
                    return self._json({"error": "用户不存在"}, 404)
                is_self = row["username"] == self.user["u"]
                demote_self = (is_self and row["role"] == "admin"
                               and b.get("role") and b["role"] != "admin")
                if is_self and (b.get("enabled") is False or demote_self):
                    return self._json(
                        {"error": "不能停用或降级当前登录账号"}, 400)
                try:
                    if isinstance(b.get("password"), str) and b["password"]:
                        users.set_password(uid, b["password"])
                    if b.get("role"):
                        users.set_role(uid, b["role"])
                    if b.get("enabled") is not None:
                        users.set_enabled(uid, bool(b["enabled"]))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"ok": True})
            if u.path == "/api/users/delete":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                b = self._body()
                try:
                    uid = int(b.get("id") or 0)
                except (TypeError, ValueError):
                    return self._json({"error": "id 无效"}, 400)
                try:
                    users.delete(uid, self.user["u"])
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"ok": True})
            if u.path == "/api/upload":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                n = int(self.headers.get("Content-Length", "0") or 0)
                if n <= 0:
                    return self._json({"error": "没有收到文件"}, 400)
                if n > MAX_UPLOAD_BYTES:
                    return self._json({"error": "上传超过 %d MB 限制"
                                       % (MAX_UPLOAD_BYTES // 1048576)}, 400)
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in ctype:
                    return self._json({"error": "需要 multipart/form-data"}, 400)
                raw_cid = q.get("collection_id", [None])[0]
                cid = int(raw_cid) if raw_cid else store.default_collection_id()
                if not store.get_collection(cid):
                    return self._json({"error": "知识库不存在：%s" % cid}, 400)
                files = _multipart(self.rfile.read(n), ctype)
                if not files:
                    return self._json({"error": "没有解析到文件"}, 400)
                saved = _save_uploads(files)
                jid = _start_task(
                    "upload", "上传 %d 个文件" % len(saved),
                    lambda say: ingest.ingest(saved, client.embed_texts, say, cid),
                    collection_id=cid)
                _job_log(jid, "已接收 %d 个文件，目标知识库 #%d" % (len(saved), cid))
                return self._json({"job": jid, "files": saved,
                                   "collection_id": cid})
            if u.path == "/api/chat/attach":
                n = int(self.headers.get("Content-Length", "0") or 0)
                if n <= 0:
                    return self._json({"error": "没有收到文件"}, 400)
                if n > MAX_UPLOAD_BYTES:
                    return self._json({"error": "附件超过 %d MB 限制"
                                       % (MAX_UPLOAD_BYTES // 1048576)}, 400)
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in ctype:
                    return self._json({"error": "需要 multipart/form-data"}, 400)
                files = _multipart(self.rfile.read(n), ctype)
                if not files:
                    return self._json({"error": "没有解析到文件"}, 400)
                try:
                    atts = _save_chat_attachments(files, self.user["u"])
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"attachments": atts})
            if u.path == "/api/asr":
                n = int(self.headers.get("Content-Length", "0") or 0)
                if n <= 0:
                    return self._json({"error": "没有收到音频数据"}, 400)
                if n > voice.MAX_AUDIO_BYTES:
                    return self._json({"error": "音频超过 %d MB 限制"
                                       % (voice.MAX_AUDIO_BYTES // 1048576)}, 400)
                return self._json(voice.transcribe(self.rfile.read(n)))
            if u.path == "/api/tts":
                b = self._body()
                result = voice.synthesize(str(b.get("text", "")),
                                          b.get("speaker", 0),
                                          b.get("speed", 1.0))
                return self._audio(result.pop("wav"), result)
            if u.path == "/api/voice/warm":
                # Pre-load ASR + TTS when a call starts, so the first answer
                # does not pay the ~3 s model load in its critical path.
                return self._json(voice.warm())
            body = self._body()
            if u.path == "/api/lan/refresh":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                gc = _gen_cert()
                extra = []
                if isinstance(body.get("ip"), str):
                    extra.append(body["ip"].strip())
                if isinstance(body.get("ips"), list):
                    extra += [str(x).strip() for x in body["ips"]]
                extra = [x for x in extra if x]
                r = gc.refresh(force=bool(body.get("force")),
                               force_ca=bool(body.get("force_ca")),
                               extra_ips=extra)
                reloaded = _reload_tls() if r.get("changed") else False
                config.HTTPS_ENABLED = (config.HTTPS_WANTED
                                        and config.CERT_FILE.is_file()
                                        and config.KEY_FILE.is_file())
                return self._json({
                    "ok": True, **r, "tls_reloaded": reloaded,
                    "lan": gc.status(),
                    "note": ("CA 根未变，手机已安装的证书仍有效" if not r["ca_renewed"]
                             else "CA 根已更换，手机必须重新访问 /cert 安装并删除旧证书")})
            if u.path == "/api/config":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                if "city" in body:
                    city = str(body.get("city") or "").strip()[:24]
                    rag.set_location_city(city)
                    return self._json({
                        "ok": True, "city": config.WEATHER_CITY,
                        "location": rag.current_location(),
                        "note": ("已设置所在地；仅本次进程有效，重启后回到 "
                                 "LLAMA_KB_CITY 默认值" if city else
                                 "已清空；不带城市名的天气问题将按公网出口 IP "
                                 "自动定位并在答案中标注")})
                val = body.get("hybrid")
                if not isinstance(val, bool):
                    return self._json({"error": "hybrid 需为布尔值"}, 400)
                config.HYBRID_ENABLED = val
                return self._json({
                    "ok": True, "hybrid": val,
                    "fts_available": bool(store.FTS_AVAILABLE),
                    "note": "仅本次进程有效；重启后回到 LLAMA_KB_HYBRID 默认值"})
            cid, top_k, min_score = _scope(body)
            if u.path == "/api/collections":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                # Default stays SHARED (owner=NULL) so existing single-admin
                # workflows see new collections; pass {"owner": "user"} to
                # explicitly make one private to that account.
                owner = str(body.get("owner") or "").strip() or None
                return self._json({"id": store.create_collection(
                    body.get("name", ""), body.get("description", ""),
                    owner=owner)})
            if u.path == "/api/collections/update":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"ok": store.update_collection(
                    int(body.get("id", 0)), body.get("name"),
                    body.get("description"))})
            if u.path == "/api/collections/default":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"ok": store.set_default_collection(
                    int(body.get("id", 0)))})
            if u.path == "/api/collections/reindex":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                target = int(body.get("id", 0))
                if not store.get_collection(target):
                    return self._json({"error": "知识库不存在"}, 400)
                jid = _start_task(
                    "reindex-collection", "重建知识库 #%d" % target,
                    lambda say: ingest.reindex_collection(
                        target, client.embed_texts, say),
                    collection_id=target)
                return self._json({"job": jid, "collection_id": target})
            if u.path == "/api/documents/reindex":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                did = int(body.get("id", 0))
                doc = store.get_document(did)
                if not doc:
                    return self._json({"error": "文档不存在"}, 400)
                jid = _start_task(
                    "reindex-document", "重建文档 %s" % doc["name"],
                    lambda say: ingest.reindex_document(did, client.embed_texts, say),
                    collection_id=doc["collection_id"])
                return self._json({"job": jid, "document_id": did})
            if u.path == "/api/ingest":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                paths = body.get("paths") or []
                if not isinstance(paths, list) or not paths:
                    return self._json({"error": "paths 必须是非空路径数组"}, 400)
                outside = _outside_ingest_roots(paths)
                if outside:
                    return self._json({
                        "error": "路径超出允许范围（仅限项目目录、data/ 或 "
                                 "LLAMA_KB_INGEST_ROOTS 指定的目录）",
                        "paths": outside[:5]}, 400)
                target = cid or store.default_collection_id()
                if not store.get_collection(target):
                    return self._json({"error": "知识库不存在：%s" % target}, 400)
                batch = None
                if body.get("batch_index") is not None:
                    try:
                        batch = (int(body["batch_index"]),
                                 int(body.get("batch_total") or 1))
                    except (ValueError, TypeError):
                        return self._json({"error": "batch_index/batch_total 必须是整数"}, 400)
                    if not (1 <= batch[0] <= batch[1] and batch[1] <= 50):
                        return self._json(
                            {"error": "batch 需满足 1 <= batch_index <= batch_total <= 50"}, 400)
                jid = _start_task(
                    "ingest", "导入 %d 个路径" % len(paths)
                    + ("（第 %d/%d 批）" % batch if batch else ""),
                    lambda say: ingest.ingest(paths, client.embed_texts, say,
                                              target, batch=batch),
                    collection_id=target)
                return self._json({"job": jid, "collection_id": target})
            if u.path == "/api/conversations":
                return self._json({"id": store.create_conversation(
                    body.get("title") or "新对话",
                    cid or store.default_collection_id(),
                    owner=self.user["u"])})
            if u.path == "/api/conversations/rename":
                return self._json({"ok": store.rename_conversation(
                    int(body.get("id", 0)), body.get("title", ""),
                    owner=self.user["u"])})
            if u.path == "/api/chat":
                query = (body.get("query") or "").strip()
                if not query:
                    return self._json({"error": "query 不能为空"}, 400)
                cid, cids, scope_err = self._search_scope(cid)
                if scope_err:
                    return self._json({"error": scope_err}, 403)
                conv_id = body.get("conversation_id")
                try:
                    conv_id = int(conv_id) if conv_id else 0
                except (ValueError, TypeError):
                    conv_id = 0
                conv = store.get_conversation(conv_id) if conv_id else None
                if conv and conv.get("owner") != self.user["u"]:
                    conv = None  # never append to another user's conversation
                if not conv:
                    conv_id = store.create_conversation(
                        query[:24], cid or store.default_collection_id(),
                        owner=self.user["u"])
                # Read history BEFORE persisting the current user turn, so the
                # model sees the conversation as it stood (short-term recall).
                conv = store.get_conversation(conv_id) or {}
                history = rag.compress_history(
                    [{"role": m["role"], "content": m["content"],
                      "attachments": m.get("attachments") or []}
                     for m in (conv.get("messages") or [])])
                attachments = _chat_attachments_owned(
                    body.get("attachments"), self.user["u"])
                att_texts = _extract_attachment_texts(
                    attachments, self.user["u"])
                store.add_message(conv_id, "user", query, [], "", "", attachments)
                # Chat-driven management action (v2.5.34): deterministic
                # intent parse BEFORE the RAG pipeline, so e.g. 「加载 laws
                # 下的法律文档到默认知识库」 starts an ingest job instead of
                # hitting the KB as a question.
                _act = actions.parse(query)
                if _act is not None:
                    res = actions.handle(_act, self._is_admin(), _start_task)
                    answer = res["answer"]
                    store.add_message(conv_id, "assistant", answer,
                                      [], "", "action")
                    res["answer"] = answer
                    res["conversation_id"] = conv_id
                    res["collection_id"] = cid
                    return self._json(res)
                if body.get("mode") == "search":
                    res = rag.search(query, top_k, cid, min_score,
                                     collection_ids=cids)
                    answer = "已检索到 %d 条相关片段（仅检索模式，未调用生成模型）。" % len(res.get("hits", []))
                    note = "仅检索"
                    # Align the payload with the normal /api/chat branch; the
                    # UI reads note / answer_kind for every reply.
                    res["note"] = note
                    res["answer_kind"] = "search"
                else:
                    # Publish admin context for KB management tools inside
                    # the agent loop (kb_load / kb_rebuild need it).
                    kbtools.set_request_ctx(self._is_admin(), _start_task)
                    res = rag.agent_ask(query, top_k, cid, min_score,
                                        brief=bool(body.get("brief")),
                                        history=history,
                                        owner=self.user["u"],
                                        collection_ids=cids,
                                        attachments=att_texts)
                    answer = res.get("answer") or "未生成答案，请查看下方命中片段。"
                    note = _attach_note(att_texts, res.get("note", ""))
                    res["note"] = note
                    # Long-term memory: persist any preference/fact learned now.
                    rag.maybe_extract(query, answer, cid, conv_id,
                                      owner=self.user["u"])
                gd = _maybe_doc_attachment(query, answer, self.user["u"])
                store.add_message(
                    conv_id, "assistant", answer,
                    res.get("hits", []), res.get("mode", ""), note,
                    [gd] if gd else None)
                if gd:
                    res["generated_doc"] = gd
                res["answer"] = answer
                res["conversation_id"] = conv_id
                res["collection_id"] = cid
                return self._json(res)
            if u.path == "/api/chat/stream":
                # Streaming variant of /api/chat for the voice call: the answer
                # is pushed token-by-token over SSE so the first words can be
                # synthesised while the rest is still being generated.
                query = (body.get("query") or "").strip()
                if not query:
                    return self._json({"error": "query 不能为空"}, 400)
                cid, cids, scope_err = self._search_scope(cid)
                if scope_err:
                    return self._json({"error": scope_err}, 403)
                conv_id = body.get("conversation_id")
                try:
                    conv_id = int(conv_id) if conv_id else 0
                except (ValueError, TypeError):
                    conv_id = 0
                conv = store.get_conversation(conv_id) if conv_id else None
                if conv and conv.get("owner") != self.user["u"]:
                    conv = None  # never append to another user's conversation
                if not conv:
                    conv_id = store.create_conversation(
                        query[:24], cid or store.default_collection_id(),
                        owner=self.user["u"])
                conv = store.get_conversation(conv_id) or {}
                history = rag.compress_history(
                    [{"role": m["role"], "content": m["content"],
                      "attachments": m.get("attachments") or []}
                     for m in (conv.get("messages") or [])])
                attachments = _chat_attachments_owned(
                    body.get("attachments"), self.user["u"])
                att_texts = _extract_attachment_texts(
                    attachments, self.user["u"])
                store.add_message(conv_id, "user", query, [], "", "", attachments)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(etype: str, data: dict) -> None:
                    self._sse({"type": etype, **data})

                # Management action over the voice/stream path: answer is a
                # short deterministic sentence, stream it without generation.
                _act = actions.parse(query)
                if _act is not None:
                    try:
                        res = actions.handle(_act, self._is_admin(), _start_task)
                        answer = res["answer"]
                        store.add_message(conv_id, "assistant", answer,
                                          [], "", "action")
                        for i in range(0, len(answer), 24):
                            _emit("delta", {"text": answer[i:i + 24]})
                        _emit("final", {"answer": answer,
                                        "answer_kind": "action",
                                        "note": "action", "hits": [],
                                        "mode": "", "candidates": 0,
                                        "conversation_id": conv_id,
                                        "collection_id": cid})
                    except Exception as e:  # noqa: BLE001
                        _emit("error", {"error": str(e),
                                        "answer": "执行操作时出错。",
                                        "answer_kind": "unavailable",
                                        "hits": [], "mode": "",
                                        "conversation_id": conv_id,
                                        "collection_id": cid})
                    return

                # Headers are already on the wire: an exception here must be
                # reported as an SSE event, NEVER as a second HTTP response.
                try:
                    kbtools.set_request_ctx(self._is_admin(), _start_task)
                    res = rag.agent_ask(query, top_k, cid, min_score,
                                        brief=bool(body.get("brief")),
                                        history=history, on_event=_emit,
                                        owner=self.user["u"],
                                        collection_ids=cids,
                                        attachments=att_texts)
                    answer = res.get("answer") or "未生成答案，请查看下方命中片段。"
                    _note = _attach_note(att_texts, res.get("note", ""))
                    res["note"] = _note
                    gd = _maybe_doc_attachment(query, answer, self.user["u"])
                    store.add_message(conv_id, "assistant", answer,
                                      res.get("hits", []), res.get("mode", ""),
                                      _note, [gd] if gd else None)
                    rag.maybe_extract(query, answer, cid, conv_id,
                                      owner=self.user["u"])
                    self._sse({"type": "final", "answer": answer,
                               "generated_doc": gd,
                               "answer_kind": res.get("answer_kind"),
                               "note": res.get("note", ""),
                               "hits": res.get("hits", []),
                               "mode": res.get("mode", ""),
                               "candidates": res.get("candidates", 0),
                               "conversation_id": conv_id,
                               "collection_id": cid})
                except Exception as e:  # noqa: BLE001
                    self._sse({"type": "error", "error": str(e),
                               "answer": "生成过程中发生错误，本轮未保存答案。",
                               "answer_kind": "unavailable",
                               "hits": [], "mode": "",
                               "conversation_id": conv_id,
                               "collection_id": cid})
                return
            if u.path == "/api/search":
                cid, cids, scope_err = self._search_scope(cid)
                if scope_err:
                    return self._json({"error": scope_err}, 403)
                return self._json(rag.search(body.get("query", ""), top_k,
                                             cid, min_score,
                                             collection_ids=cids))
            if u.path == "/api/ask":
                # Legacy stateless ask; now routed through the tool-calling
                # agent loop too (get_time / calc / date_add / run_python).
                cid, cids, scope_err = self._search_scope(cid)
                if scope_err:
                    return self._json({"error": scope_err}, 403)
                kbtools.set_request_ctx(self._is_admin(), _start_task)
                return self._json(rag.agent_ask(
                    body.get("query", ""), top_k, cid, min_score,
                    owner=self.user["u"], collection_ids=cids))
            if u.path == "/api/memories/delete":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                return self._json({"ok": store.delete_memory(
                    int(body.get("id", 0)))})
            if u.path == "/api/memories/clear":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                removed = store.clear_memories(cid)
                return self._json({"ok": True, "removed": removed})
            if u.path == "/api/models/scan":
                if not self._is_admin():
                    return self._json({"error": "需要管理员权限"}, 403)
                paths = body.get("paths") or []
                if not isinstance(paths, list) or not paths:
                    return self._json({"error": "paths 必须是非空路径数组"}, 400)
                records = gguf_probe.scan(paths)
                ids = [store.save_model(r) for r in records]
                return self._json({
                    "scanned": len(records),
                    "ok": sum(1 for r in records if "error" not in r),
                    "failed": [{"name": r["name"], "error": r["error"]}
                               for r in records if "error" in r],
                    "ids": [i for i in ids if i],
                })
            return self._json({"error": "not found"}, 404)
        except voice.VoiceError as e:
            return self._json({"error": str(e)}, 400)
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except (TypeError, json.JSONDecodeError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            return self._json({"error": str(e), "trace": traceback.format_exc()[-800:]}, 500)


def main() -> None:
    global _TLS_CTX
    default_id = store.init_db()
    users.seed_from_env()
    # Refresh BEFORE deciding whether HTTPS is available: a fresh install has
    # no cert yet, and a subnet change may require a new leaf.
    if config.HTTPS_WANTED:
        try:
            r = _gen_cert().refresh()
            if r.get("ca_renewed"):
                print("[cert] 已生成 CA 根；手机需访问 /cert 安装一次", flush=True)
            elif r.get("changed"):
                print("[cert] 内网 IP 变化，已重签服务器证书（CA 未变，手机无需重装）",
                      flush=True)
        except Exception as e:
            print("[cert][警告] 证书刷新跳过：%s" % e, flush=True)
        config.HTTPS_ENABLED = (config.CERT_FILE.is_file()
                                and config.KEY_FILE.is_file())
    addr = (config.WEB_HOST, config.WEB_PORT)
    srv = ThreadingHTTPServer(addr, Handler)
    srv.daemon_threads = True
    print("Llama KB  ->  http://127.0.0.1:%d  (bind %s)" % (config.WEB_PORT, config.WEB_HOST))
    if config.LAN_MODE:
        print("  [局域网模式] 手机访问：http://%s:%d" % (_lan_ip(), config.WEB_PORT))
        if config.WEB_AUTH:
            print("  [保护] 多用户登录已开启（管理员 %s 由 LLAMA_KB_AUTH 种子创建）"
                  % config.WEB_AUTH.split(":", 1)[0])
        else:
            print("  [警告] 未设置 LLAMA_KB_AUTH 且无用户账号，同网段任何设备都能读写知识库！")
            print("         建议 set LLAMA_KB_AUTH=用户名:密码 后重启，或仅在可信内网使用。")
        print("  [提示] 手机麦克风需要 HTTPS：http 局域网地址下语音输入 / 通话不可用。")
    if config.HTTPS_ENABLED:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(config.CERT_FILE), str(config.KEY_FILE))
        _TLS_CTX = ctx
        hsrv = ThreadingHTTPServer((config.WEB_HOST, config.HTTPS_PORT), Handler)
        hsrv.daemon_threads = True
        hsrv.socket = ctx.wrap_socket(hsrv.socket, server_side=True)
        print("Llama KB  ->  https://127.0.0.1:%d  (bind %s)" % (config.HTTPS_PORT, config.WEB_HOST))
        if config.LAN_MODE:
            print("  [HTTPS] 手机语音通话：https://%s:%d（需先在手机安装并信任证书）"
                  % (_lan_ip(), config.HTTPS_PORT))
        threading.Thread(target=hsrv.serve_forever, daemon=True).start()
        threading.Thread(target=_cert_watcher, daemon=True).start()
        print("  [HTTPS] 已开启网段自适应：换 Wi-Fi 自动重签并热重载，手机无需重装证书",
              flush=True)
    print("DB        ->  %s" % config.DB_PATH)
    bak = store.backup_db()
    if bak:
        print("Backup    ->  %s" % bak)
    print("Default KB->  #%d" % default_id)
    print("engine    ->  %s" % client.status())
    # Respawn dead llama-server engines automatically. A dead generation or
    # embedding engine used to mean every chat/KB answer degraded to the
    # canned "生成模型未就绪" excerpt until a human re-ran the launcher.
    if os.environ.get("LLAMA_KB_WATCHDOG", "1").strip().lower() not in (
            "0", "false", "no", "off"):
        try:
            from . import watchdog
            watchdog.start()
            print("Watchdog  ->  引擎自动拉起已开启（%ds 轮询，embedding/generation"
                  " 掉线自动重启）" % int(watchdog._INTERVAL), flush=True)
        except Exception as e:  # noqa: BLE001
            print("Watchdog  ->  启动失败（不影响服务）：%s" % e, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
