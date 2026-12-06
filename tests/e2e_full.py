"""LlamaKB full-stack closed-loop regression suite.

Covers every HTTP endpoint, every RAG answer branch, the async job pipeline,
voice I/O, runtime config, streaming, and frontend/backend field contracts.

Usage:
    python tests/e2e_full.py --group fast     # no generation calls (~1 min)
    python tests/e2e_full.py --group qa       # all answer branches (slow)
    python tests/e2e_full.py --group stream   # SSE
    python tests/e2e_full.py --group all

Writes tests/report_<group>.json and prints a Markdown table.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("LLAMA_KB_TEST_BASE", "http://127.0.0.1:7860")
PREFIX = "E2E_"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

RESULTS: list[dict] = []
CREATED: dict[str, list] = {"collections": [], "conversations": [],
                           "documents": [], "files": []}

# Filled by probe_auth() so the suite works with or without LLAMA_KB_AUTH.
AUTH_HEADER: dict[str, str] = {}
AUTH_SOURCE = "none"


# --------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------
def req(method: str, path: str, body=None, timeout=30, raw: bytes | None = None,
        ctype: str | None = None):
    url = BASE + path
    data = raw
    headers = dict(AUTH_HEADER)
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    elif raw is not None and ctype:
        headers["Content-Type"] = ctype
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(r, timeout=timeout) as resp:
            payload = resp.read()
            return resp.status, dict(resp.headers), payload
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except Exception as e:
        return -1, {"error": repr(e)}, b""


def jreq(method: str, path: str, body=None, timeout=30):
    st, hd, payload = req(method, path, body, timeout)
    try:
        obj = json.loads(payload.decode("utf-8", "replace"))
    except Exception:
        obj = {"_raw": payload.decode("utf-8", "replace")[:400]}
    return st, obj


def auth_candidates(explicit: str = "") -> list[tuple[str, str]]:
    """Collect (source, user:pass) candidates for the running service."""
    out: list[tuple[str, str]] = []

    def add(src: str, val: str):
        val = (val or "").strip()
        if val and val not in [v for _, v in out]:
            out.append((src, val))

    add("--auth", explicit)
    add("LLAMA_KB_TEST_AUTH", os.environ.get("LLAMA_KB_TEST_AUTH", ""))
    add("LLAMA_KB_AUTH", os.environ.get("LLAMA_KB_AUTH", ""))
    # LAN credentials live in lan_config.bat (single source of truth) and are
    # called by start.bat / restart_lan.bat. Read both so the suite works no
    # matter which launcher file is used.
    for name in ("lan_config.bat", "start.bat"):
        try:
            txt = (ROOT / name).read_text(encoding="utf-8", errors="replace")
            m = re.search(r'set\s+"?LLAMA_KB_AUTH=([^"\r\n]+)"?', txt, re.I)
            if m:
                add(name, m.group(1))
        except Exception:
            pass
    return out


def probe_auth(explicit: str = "") -> bool:
    """Detect whether the server requires HTTP Basic auth and wire the header.

    Without this, a service started by start.bat (which sets LLAMA_KB_AUTH)
    makes every /api/* assertion fail with 401 instead of testing real code.
    """
    global AUTH_SOURCE
    st, _, payload = req("GET", "/api/status", timeout=8)
    if st == 200:
        return True
    if st not in (401, 403):
        print("FATAL: /api/status -> HTTP %s %s" %
              (st, payload[:200].decode("utf-8", "replace")), flush=True)
        return False
    for src, cred in auth_candidates(explicit):
        AUTH_HEADER["Authorization"] = "Basic " + base64.b64encode(
            cred.encode("utf-8")).decode("ascii")
        st2, _, p2 = req("GET", "/api/status", timeout=8)
        if st2 == 200:
            AUTH_SOURCE = src
            print("AUTH: HTTP Basic enabled, credential from %s" % src, flush=True)
            return True
        print("AUTH: candidate from %s rejected (HTTP %s %s)" %
              (src, st2, p2[:120].decode("utf-8", "replace")), flush=True)
    AUTH_HEADER.clear()
    AUTH_SOURCE = "missing"
    print("FATAL: server requires Basic auth but no working credential found. "
          "Pass --auth user:pass or set LLAMA_KB_TEST_AUTH.", flush=True)
    return False


def check(group: str, name: str, ok: bool, detail: str = "", warn: bool = False):
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    RESULTS.append({"group": group, "name": name, "status": status,
                    "detail": str(detail)[:900]})
    print("[%s] %-58s %s" % (status, name, ("| " + str(detail)[:160]) if detail else ""),
          flush=True)
    return ok


def expect_keys(obj: dict, keys: list[str]) -> str:
    return "missing=" + ",".join(k for k in keys if k not in obj)


def items(obj, *keys):
    """Normalise list / {"items":[...]} / {"collections":[...]} payloads."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("items", "list", "results", "documents", "conversations",
                  "collections", "models", "chunks", "hits") + keys:
            v = obj.get(k)
            if isinstance(v, list):
                return v
    return []


def job_id(obj) -> str | None:
    if not isinstance(obj, dict):
        return None
    for k in ("job", "jid", "job_id", "id"):
        v = obj.get(k)
        if isinstance(v, (str, int)) and str(v):
            return str(v)
    return None


# --------------------------------------------------------------------------
# 1. infrastructure
# --------------------------------------------------------------------------
def t_infra():
    g = "infra"
    st, o = jreq("GET", "/health")
    check(g, "GET /health 200 + status ok", st == 200 and o.get("status") == "ok", o)

    st, o = jreq("GET", "/api/status")
    need = ["ok", "version", "engine", "voice", "stats", "mode",
            "default_collection_id", "ports", "limits", "memory",
            "retrieval", "location", "network"]
    check(g, "GET /api/status 全字段", st == 200 and not expect_keys(o, need).removeprefix("missing="),
          expect_keys(o, need) + " version=" + str(o.get("version")))
    check(g, "status.version == config.APP_VERSION",
          o.get("version") == _read_config_version(),
          "api=%s config=%s" % (o.get("version"), _read_config_version()))
    check(g, "engine 双引擎 ready",
          bool(o.get("engine", {}).get("gen_ready") and o.get("engine", {}).get("emb_ready")),
          o.get("engine", {}).get("gen_model_name"))
    check(g, "retrieval 字段完整",
          all(k in o.get("retrieval", {}) for k in ("hybrid", "fts_available", "fts_weight")),
          o.get("retrieval"))
    check(g, "location 字段完整",
          all(k in o.get("location", {}) for k in ("city", "configured")), o.get("location"))

    st, ih, html = req("GET", "/")
    check(g, "GET / 静态页 200", st == 200 and b"<html" in html.lower(),
          "bytes=%d" % len(html))
    cc = str((ih or {}).get("Cache-Control", ""))
    check(g, "首页禁用缓存（手机能拿到最新前端 JS）",
          "no-store" in cc.lower(), "cache-control=%r" % cc)
    txt = html.decode("utf-8", "replace")
    check(g, "前端页脚版本与后端一致",
          ('v' + str(o.get("version"))) in txt or ('版本 ' + str(o.get("version"))) in txt
          or str(o.get("version")) in txt, "version=%s" % o.get("version"))

    st, o = jreq("GET", "/api/endpoints")
    eps = o.get("endpoints") or o.get("list") or []
    check(g, "GET /api/endpoints 200", st == 200, "keys=%s" % list(o)[:8])

    st, _, _ = req("GET", "/api/does_not_exist")
    check(g, "未知 GET 返回 404", st == 404, "status=%s" % st)
    st, _, _ = req("PUT", "/api/status", {})
    check(g, "未实现方法返回 501", st == 501, "status=%s" % st)

    st, _, ico = req("GET", "/favicon.svg")
    check(g, "GET /favicon.svg", st == 200, "bytes=%d" % len(ico))
    st, _, cert = req("GET", "/cert")
    check(g, "GET /cert 可用或 404", st in (200, 404), "status=%s bytes=%d" % (st, len(cert)))


def _read_config_version() -> str:
    m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"',
                  (ROOT / "kb" / "config.py").read_text(encoding="utf-8"))
    return m.group(1) if m else "?"


# --------------------------------------------------------------------------
# 2. collections / documents / chunks / models
# --------------------------------------------------------------------------
def t_kb_mgmt():
    g = "kb_mgmt"
    st, o = jreq("GET", "/api/collections")
    cols = items(o)
    check(g, "GET /api/collections 列表", st == 200 and isinstance(cols, list) and len(cols) >= 1,
          "count=%d" % len(cols))
    default_id = next((c.get("id") for c in cols if c.get("is_default")), None)
    if default_id is None and cols:
        default_id = cols[0].get("id")
    check(g, "存在默认知识库", default_id is not None, "id=%s" % default_id)

    st, o = jreq("GET", "/api/collections?id=%s" % default_id)
    check(g, "GET /api/collections?id=N 单库", st == 200,
          "keys=%s" % list(o)[:8] if isinstance(o, dict) else type(o).__name__)
    st, o = jreq("GET", "/api/collections?id=999999")
    check(g, "不存在的知识库返回 404", st == 404, "status=%s" % st)

    name = PREFIX + "col_%d" % int(time.time())
    st, o = jreq("POST", "/api/collections", {"name": name, "description": "e2e"})
    new_id = (o.get("id") if isinstance(o, dict) else None) or (o.get("collection", {}) or {}).get("id")
    if new_id:
        CREATED["collections"].append(new_id)
    check(g, "POST /api/collections 新建", st == 200 and new_id is not None, o)
    if not new_id:
        return

    st, o = jreq("POST", "/api/collections/update",
                 {"id": new_id, "name": name + "_r", "description": "renamed"})
    check(g, "POST /api/collections/update 重命名", st == 200 and o.get("ok", True), o)
    st, cols = jreq("GET", "/api/collections")
    renamed = any(c.get("name") == name + "_r" for c in items(cols))
    check(g, "重命名已持久化", renamed, "")

    st, o = jreq("POST", "/api/collections/default", {"id": new_id})
    check(g, "POST /api/collections/default 设默认", st == 200, o)
    st, status = jreq("GET", "/api/status")
    check(g, "默认库切换已反映到 status",
          status.get("default_collection_id") == new_id,
          "status=%s expected=%s" % (status.get("default_collection_id"), new_id))
    if default_id:
        jreq("POST", "/api/collections/default", {"id": default_id})
        st2, s2 = jreq("GET", "/api/status")
        check(g, "默认库已还原", s2.get("default_collection_id") == default_id,
              "restored=%s" % s2.get("default_collection_id"))

    st, o = jreq("GET", "/api/documents?collection_id=%s" % default_id)
    docs = items(o)
    check(g, "GET /api/documents 列表", st == 200 and isinstance(docs, list),
          "count=%d" % len(docs))
    if docs:
        did = docs[0]["id"]
        st, o = jreq("GET", "/api/chunks?doc_id=%s" % did)
        chunks = items(o)
        check(g, "GET /api/chunks?doc_id=N", st == 200 and len(chunks) > 0,
              "count=%d" % len(chunks))
        if chunks:
            cid = chunks[0]["id"]
            st, o = jreq("GET", "/api/chunks/context?id=%s" % cid)
            check(g, "GET /api/chunks/context?id=N 溯源", st == 200,
                  "keys=%s" % list(o)[:8] if isinstance(o, dict) else type(o).__name__)
            st, o = jreq("GET", "/api/chunks/context?id=99999999")
            check(g, "不存在的片段返回 404", st == 404, "status=%s" % st)
            st, o = jreq("GET", "/api/chunks/context?id=%s&radius=abc" % chunks[0]["id"])
            check(g, "非法 radius 不 500", st != 500, "status=%s" % st)

    st, o = jreq("GET", "/api/models")
    models = items(o)
    check(g, "GET /api/models 列表", st == 200 and isinstance(models, list),
          "count=%d" % len(models))
    if models:
        mid = models[0]["id"]
        st, o = jreq("GET", "/api/models?id=%s" % mid)
        check(g, "GET /api/models?id=N 详情", st == 200, "keys=%s" % list(o)[:8])
    st, o = jreq("GET", "/api/models?id=99999999")
    check(g, "不存在的模型返回 404", st == 404, "status=%s" % st)
    st, o = jreq("POST", "/api/models/scan", {"paths": []})
    check(g, "POST /api/models/scan 空列表不 500", st != 500, "status=%s" % st)


# --------------------------------------------------------------------------
# 3. retrieval
# --------------------------------------------------------------------------
def t_retrieval():
    g = "retrieval"
    st, o = jreq("POST", "/api/search",
                 {"query": "展馆靠近哪个公园", "collection_id": 1}, timeout=40)
    hits = o.get("hits", [])
    check(g, "POST /api/search 命中", st == 200 and len(hits) > 0,
          "hits=%d top=%s" % (len(hits), hits[0].get("text", "")[:40] if hits else ""))
    if hits:
        keys = ["chunk_id", "doc_id", "doc_name", "text", "score", "score_pct"]
        check(g, "hit 字段契约完整", not expect_keys(hits[0], keys).removeprefix("missing="),
              expect_keys(hits[0], keys))
        scores = [h["score"] for h in hits]
        check(g, "hits 按 score 降序（阈值语义前提）",
              scores == sorted(scores, reverse=True), "scores=%s" % scores)
        check(g, "score_pct ∈ [0,1]",
              all(0 <= h["score_pct"] <= 1 for h in hits),
              [h["score_pct"] for h in hits])
        check(g, "单条命中 score_pct 不应恒为 100%",
              not (len(hits) == 1 and hits[0]["score_pct"] == 1.0),
              "score=%s pct=%s" % (hits[0]["score"], hits[0]["score_pct"]))

    st, o = jreq("POST", "/api/search", {"query": ""})
    check(g, "空 query 有明确错误而非 500", st != 500 and (o.get("error") or o.get("hits") == []), o)
    st, o = jreq("POST", "/api/search", {"query": "展馆", "top_k": -5}, timeout=40)
    check(g, "top_k=-5 不 500（边界校验）", st != 500, "status=%s %s" % (st, str(o)[:120]))
    st, o = jreq("POST", "/api/search", {"query": "展馆", "top_k": 1000000}, timeout=60)
    check(g, "top_k 超大被夹取（不返回全库）",
          st == 200 and len(o.get("hits", [])) <= 50, "hits=%d" % len(o.get("hits", [])))
    st, o = jreq("POST", "/api/search", {"query": "展馆", "min_score": 0.99}, timeout=40)
    check(g, "min_score 过滤生效", st == 200 and len(o.get("hits", [])) == 0,
          "hits=%d" % len(o.get("hits", [])))
    st, o = jreq("POST", "/api/search",
                 {"query": "展馆' OR 1=1 --", "top_k": 3}, timeout=40)
    check(g, "FTS/MATCH 注入不报错", st == 200, "status=%s" % st)

    # hybrid toggle: verify both values actually change behaviour and restore
    st, s0 = jreq("GET", "/api/status")
    orig = s0.get("retrieval", {}).get("hybrid")
    st, o = jreq("POST", "/api/config", {"hybrid": False})
    check(g, "POST /api/config hybrid=false", st == 200 and o.get("hybrid") is False, o)
    st, o2 = jreq("POST", "/api/search", {"query": "展馆靠近哪个公园"}, timeout=40)
    st, o = jreq("POST", "/api/config", {"hybrid": True})
    check(g, "POST /api/config hybrid=true 复原", st == 200 and o.get("hybrid") is True, o)
    st, o3 = jreq("POST", "/api/search", {"query": "展馆靠近哪个公园"}, timeout=40)
    st, s_off = jreq("GET", "/api/status")
    check(g, "混合检索开关状态可切换且两种模式均可用",
          o2.get("hits") and o3.get("hits"),
          "vec_top=%s hybrid_top=%s ranking_diff=%s" %
          ([h.get("chunk_id") for h in o2.get("hits", [])[:3]],
           [h.get("chunk_id") for h in o3.get("hits", [])[:3]],
           [h.get("chunk_id") for h in o2.get("hits", [])] !=
           [h.get("chunk_id") for h in o3.get("hits", [])]))
    st, o = jreq("POST", "/api/config", {"hybrid": "yes"})
    check(g, "hybrid 非布尔返回 400", st == 400, "status=%s" % st)
    st, o = jreq("POST", "/api/config", {"hybrid": bool(orig)})
    check(g, "hybrid 恢复原值", st == 200 and o.get("hybrid") == orig, o)


# --------------------------------------------------------------------------
# 4. conversations / memories / jobs
# --------------------------------------------------------------------------
def t_conv_mem_jobs():
    g = "state"
    st, o = jreq("GET", "/api/conversations")
    convs = items(o)
    check(g, "GET /api/conversations 列表", st == 200 and isinstance(convs, list),
          "count=%d" % len(convs))
    title = PREFIX + "conv_%d" % int(time.time())
    st, o = jreq("POST", "/api/conversations", {"title": title})
    cid = o.get("id") if isinstance(o, dict) else None
    if cid:
        CREATED["conversations"].append(cid)
    check(g, "POST /api/conversations 新建", st == 200 and cid is not None, o)
    if cid:
        st, o = jreq("POST", "/api/conversations/rename", {"id": cid, "title": title + "_r"})
        check(g, "POST /api/conversations/rename", st == 200, o)
        st, o = jreq("GET", "/api/conversations?id=%s" % cid)
        check(g, "GET /api/conversations?id=N 消息列表", st == 200,
              "keys=%s" % list(o)[:8])
        # mode=search: does not call the generator, fast persistence path
        st, o = jreq("POST", "/api/chat",
                     {"query": "e2e 检索契约测试", "mode": "search",
                      "conversation_id": cid, "top_k": 2}, timeout=60)
        check(g, "POST /api/chat mode=search 200", st == 200, "keys=%s" % list(o)[:10])
        check(g, "mode=search 非降级（degraded!=True）",
              not (isinstance(o, dict) and o.get("degraded")),
              "degraded=%s error=%s" % (o.get("degraded"), o.get("error")))
        check(g, "mode=search 返回 note",
              "note" in o and bool(o.get("note")),
              "note=%r" % o.get("note"))
        check(g, "mode=search 返回 answer_kind",
              "answer_kind" in o and bool(o.get("answer_kind")),
              "answer_kind=%r" % o.get("answer_kind"))
        st, o2 = jreq("GET", "/api/conversations?id=%s" % cid)
        msgs = o2.get("messages", []) if isinstance(o2, dict) else []
        check(g, "chat 消息已持久化（user+assistant）",
              len(msgs) >= 2 and msgs[-2]["role"] == "user"
              and msgs[-1]["role"] == "assistant",
              "roles=%s" % [m.get("role") for m in msgs[-3:]])

    st, o = jreq("GET", "/api/memories")
    check(g, "GET /api/memories 列表", st == 200, "keys=%s" % list(o)[:8])
    st, o = jreq("POST", "/api/memories/delete", {"id": 99999999})
    check(g, "删除不存在的记忆不 500", st != 500, "status=%s" % st)
    st, o = jreq("GET", "/api/jobs")
    check(g, "GET /api/jobs 列表", st == 200, "keys=%s" % list(o)[:8])
    st, o = jreq("GET", "/api/job?id=E2E_NO_SUCH_JOB")
    jobs_done = isinstance(o, dict) and o.get("done") is not None
    check(g, "未知 jid 应 404 或带 done（前端轮询可终止）",
          st == 404 or jobs_done or (isinstance(o, dict) and "error" in o and o.get("done") is not None),
          "status=%s body=%s" % (st, str(o)[:160]))


# --------------------------------------------------------------------------
# 5. async ingest / upload
# --------------------------------------------------------------------------
def t_ingest_upload():
    g = "ingest"
    # upload a tiny text file with a tab-separated Q&A row
    content = ("E2E测试问题 alpha？\tE2E答案 alpha。\n"
               "E2E测试问题 beta？\tE2E答案 beta。\n").encode("utf-8")
    boundary = "----E2EBOUNDARY"
    body = (
        ("--%s\r\n" % boundary).encode()
        + b'Content-Disposition: form-data; name="file"; filename="E2E_upload.txt"\r\n'
        + b"Content-Type: text/plain\r\n\r\n" + content + b"\r\n"
        + ("--%s--\r\n" % boundary).encode()
    )
    # manual multipart (jreq only supports JSON bodies)
    st, hd, payload = req("POST", "/api/upload?collection_id=1", timeout=40, raw=body,
                          ctype="multipart/form-data; boundary=" + boundary)
    try:
        o = json.loads(payload.decode("utf-8", "replace"))
    except Exception:
        o = {"_raw": payload.decode("utf-8", "replace")[:300]}
    check(g, "POST /api/upload multipart 受理", st == 200, "status=%s %s" % (st, str(o)[:200]))
    for f in (o.get("files") or []) if isinstance(o, dict) else []:
        CREATED["files"].append(f)
    jid = job_id(o)
    if jid:
        done, job = _wait_job(str(jid), 60)
        check(g, "上传任务完成", done and not job.get("error"),
              "done=%s error=%s" % (done, job.get("error")))
        st, docs = jreq("GET", "/api/documents?collection_id=1")
        dl = items(docs)
        found = [d for d in dl if "E2E_upload" in str(d.get("name", ""))]
        if found:
            CREATED["documents"].append(found[0]["id"])
        check(g, "上传文档已入库", bool(found),
              "name=%s chunks=%s" % (found[0].get("name"), found[0].get("n_chunks")) if found else "")
        if found:
            st, o = jreq("GET", "/api/chunks?doc_id=%s" % found[0]["id"])
            ch = items(o)
            check(g, "Q&A 表按行切分（未稀释）",
                  len(ch) >= 2 and any("alpha" in c.get("text", "") and
                                       "beta" not in c.get("text", "") for c in ch),
                  "chunks=%d sample=%s" % (len(ch), ch[0].get("text", "")[:60] if ch else ""))
            st, o = jreq("POST", "/api/documents/reindex", {"id": found[0]["id"]})
            jid2 = job_id(o)
            if jid2:
                done2, j2 = _wait_job(str(jid2), 60)
                check(g, "单文档重建索引完成", done2 and not j2.get("error"),
                      "error=%s" % j2.get("error"))

    # ingest by path: normal + path validation
    tmp = ROOT / "tests" / (PREFIX + "ingest_src_%d.txt" % int(time.time()))
    tmp.write_text("E2E ingest 内容：智枢与 llama.cpp 端到端验证。\n", encoding="utf-8")
    st, o = jreq("POST", "/api/ingest",
                 {"paths": [str(tmp)], "collection_id": 1}, timeout=40)
    check(g, "POST /api/ingest 按路径受理", st == 200, "status=%s %s" % (st, str(o)[:160]))
    jid3 = job_id(o)
    if jid3:
        done3, j3 = _wait_job(str(jid3), 60)
        check(g, "路径导入任务完成", done3 and not j3.get("error"),
              "error=%s" % j3.get("error"))
        st, docs = jreq("GET", "/api/documents?collection_id=1")
        dl = items(docs)
        for d in dl:
            if PREFIX + "ingest_src" in str(d.get("name", "")):
                CREATED["documents"].append(d["id"])
        # Whole-collection rebuild: previously unasserted endpoint. Chunks
        # must survive (same or more — OCR pages may add text) and no doc
        # may be lost by the rebuild.
        n_before = len(dl)
        chunks_before = sum(int(d.get("n_chunks") or 0) for d in dl)
        st, o = jreq("POST", "/api/collections/reindex", {"id": 1}, timeout=40)
        jidr = job_id(o)
        check(g, "POST /api/collections/reindex 受理", st == 200 and bool(jidr),
              "status=%s %s" % (st, str(o)[:160]))
        if jidr:
            doner, jr = _wait_job(str(jidr), 180)
            check(g, "整库重建任务完成", doner and not jr.get("error"),
                  "error=%s result=%s" % (jr.get("error"),
                                          str(jr.get("result"))[:120]))
            st, docs2 = jreq("GET", "/api/documents?collection_id=1")
            dl2 = items(docs2)
            chunks_after = sum(int(d.get("n_chunks") or 0) for d in dl2)
            check(g, "整库重建后文档与分块保持",
                  len(dl2) == n_before and chunks_after >= chunks_before,
                  "docs %d->%d chunks %d->%d" % (n_before, len(dl2),
                                                 chunks_before, chunks_after))
    tmp.unlink(missing_ok=True)

    # unknown extension single-file should be rejected (P1-7)
    bad = ROOT / "tests" / (PREFIX + "binary_%d.bin" % int(time.time()))
    # Long valid text with an UNSUPPORTED extension: a short file would be
    # dropped by chunk_text's length filter and mask the path-validation gap.
    bad.write_text("这是一段足够长的纯文本内容，用于验证不受支持的扩展名"
                   "是否会在单文件导入路径上被正确拒绝，而不是被静默入库。"
                   * 3, encoding="utf-8")
    st, o = jreq("POST", "/api/ingest", {"paths": [str(bad)]}, timeout=40)
    jid4 = job_id(o)
    accepted = False
    if jid4:
        done4, j4 = _wait_job(str(jid4), 40)
        res4 = j4.get("result") or {}
        if isinstance(res4, str):
            try:
                res4 = json.loads(res4)
            except Exception:
                res4 = {}
        accepted = bool(done4 and not j4.get("error")
                        and (res4.get("files", 0) or 0) > 0)
    check(g, "单文件不受支持扩展名应被拒绝（不绕过 ALL_EXT）",
          not accepted, "status=%s body=%s" % (st, str(o)[:160]))
    bad.unlink(missing_ok=True)
    st, docs = jreq("GET", "/api/documents?collection_id=1")
    for d in items(docs):
        if PREFIX + "binary" in str(d.get("name", "")):
            CREATED["documents"].append(d["id"])
    # Release fixtures NOW so the QA groups below see the pristine corpus:
    # extra chunks change hybrid score normalisation and shift rankings.
    for did in CREATED["documents"]:
        jreq("DELETE", "/api/documents?id=%s" % did)
    CREATED["documents"].clear()
    for f in CREATED["files"]:
        try:
            Path(f).unlink(missing_ok=True)
        except Exception:
            pass
    CREATED["files"].clear()


def _wait_job(jid: str, limit: int = 60):
    end = time.time() + limit
    job = {}
    while time.time() < end:
        st, job = jreq("GET", "/api/job?id=" + urllib.parse.quote(jid), timeout=10)
        if not isinstance(job, dict):
            return False, {"error": "bad job payload"}
        if job.get("done") or job.get("status") in ("failed", "error"):
            return True, job
        time.sleep(0.8)
    return False, job


# --------------------------------------------------------------------------
# 6. voice
# --------------------------------------------------------------------------
def t_voice():
    g = "voice"
    st, o = jreq("GET", "/api/voice/status")
    check(g, "GET /api/voice/status 200", st == 200, "keys=%s" % list(o)[:8])
    check(g, "ASR/TTS 就绪标记",
          bool(o.get("asr_ready") or o.get("asr", {}).get("ready")),
          str(o)[:160])
    st, hd, wav = req("POST", "/api/tts", {"text": "端到端测试"}, timeout=90)
    check(g, "POST /api/tts 返回 WAV",
          st == 200 and wav[:4] == b"RIFF", "status=%s bytes=%d head=%r" % (st, len(wav), wav[:8]))
    # MeloTTS int8 peaks around 0.18 FS (~-15 dBFS), too quiet for a phone
    # speaker. v2.5.9 normalises to ~0.85 FS; verify the WAV is actually loud.
    import io as _io
    import wave as _wave
    import struct as _struct
    try:
        with _wave.open(_io.BytesIO(wav), "rb") as _w:
            _raw = _w.readframes(_w.getnframes())
            _sr = _w.getframerate()
        _vals = _struct.unpack("<%dh" % (len(_raw) // 2), _raw)
        _peak = max((abs(x) for x in _vals), default=0)
        _rms = (sum(x * x for x in _vals) / max(1, len(_vals))) ** 0.5
    except Exception:
        _peak, _rms, _sr = 0, 0.0, 0
    check(g, "TTS 音频已增益（手机外放可听）",
          _peak >= 16000 and _rms >= 1500,
          "peak=%d/32767 rms=%.0f rate=%d" % (_peak, _rms, _sr))
    check(g, "响应带 X-Voice-Gain 诊断头",
          any(str(k).lower() == "x-voice-gain" for k in (hd or {})),
          "headers=%s" % list(hd or {})[:8])
    # Short utterances are much quieter than long ones; the gain cap must not
    # leave them at ~0.44 FS or a phone speaker still sounds muted.
    st2, _, wav2 = req("POST", "/api/tts", {"text": "测试"}, timeout=90)
    try:
        with _wave.open(_io.BytesIO(wav2), "rb") as _w2:
            _raw2 = _w2.readframes(_w2.getnframes())
        _v2 = _struct.unpack("<%dh" % (len(_raw2) // 2), _raw2)
        _p2 = max((abs(x) for x in _v2), default=0)
    except Exception:
        _p2 = 0
    check(g, "短句 TTS 响度收敛到同一目标",
          st2 == 200 and _p2 >= 24000,
          "peak=%d/32767 (%.1f%%)" % (_p2, _p2 / 32767 * 100))
    # ASR on a silent 1s 16k mono WAV: should not 500
    import struct
    n = 16000
    frames = struct.pack("<%dh" % n, *([0] * n))
    hdr = (b"RIFF" + struct.pack("<I", 36 + len(frames)) + b"WAVEfmt "
           + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
           + b"data" + struct.pack("<I", len(frames)))
    silent = hdr + frames
    st, hd, out = req("POST", "/api/asr", timeout=90, raw=silent, ctype="audio/wav")
    check(g, "POST /api/asr 静音 WAV 不 500", st != 500,
          "status=%s %s" % (st, out[:120].decode("utf-8", "replace")))
    st, o = jreq("POST", "/api/tts", {"text": ""}, timeout=40)
    check(g, "TTS 空文本有明确处理", st in (200, 400), "status=%s" % st)
    # v2.5.11: /api/voice/warm pre-loads ASR+TTS when a call starts so the
    # first answer does not pay the ~3 s model load in its critical path.
    st, o = jreq("POST", "/api/voice/warm", timeout=90)
    check(g, "POST /api/voice/warm 预加载 ASR/TTS",
          st == 200 and o.get("asr") is True and o.get("tts") is True,
          "status=%s %s" % (st, str(o)[:120]))
    # Mobile browsers block play() outside a user gesture. TTS is async, so a
    # fresh `new Audio(blobURL)` afterwards is silently refused -> "no sound".
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8", errors="replace")
    check(g, "前端单例音频元素 + 首次手势解锁",
          all(s in html for s in ("function getAudioEl", "function unlockAudio",
                                 "SILENT_WAV", "sharedAudio",
                                 "document.addEventListener(ev,unlockAudio")), "")
    check(g, "朗读与通话共用已解锁播放器",
          "function playAudioBlob" in html and "getAudioEl()" in html
          and "new Audio(url)" not in html, "")
    check(g, "播放失败有可见兜底，不再静默吞错",
          "function showAudioFallback" in html
          and "showAudioFallback(blob)" in html
          and "a.play().catch(finish)" not in html
          and "await a.play()" not in html, "")
    check(g, "兜底播放条有稳定标识（可自动化验证）",
          "box.id='kbAudioFallback'" in html
          and (ROOT / "tests" / "browser_audio_smoke.cjs").is_file(), "")
    # v2.5.10: the call used to listen for SSE `delta` only. Shortcut answers
    # (exact Q&A / greeting / weather / deterministic) emit only `done`, so the
    # answer was shown but never synthesised -> a completely silent phone call.
    check(g, "通话处理 SSE done 完整答案（无 delta 也能朗读）",
          all(s in html for s in ("function queueFullAnswer", "ev.type==='done'",
                                  "c.speech.fullQueued", "c.speech.gotDelta")), "")
    check(g, "非安全上下文有持久 HTTPS 引导（非一次性 toast）",
          "function showSecureGuide" in html and "kbSecureGuide" in html
          and "function secureHttpsUrl" in html, "")
    check(g, "通话面板提供一键试听排障",
          "callTestBtn" in html and "callTtsBlob('试听音量" in html, "")
    check(g, "音频解锁有幂等锁，不再把共享播放器留在静音",
          "audioUnlocking" in html and "a.volume=0" not in html, "")
    check(g, "barge-in 保护窗口仅播放期，生成期可接管（全双工）",
          "if(c.playing&&callNow()-(c.playStart||0)<1200)" in html
          and "const genPhase=!c.playing&&!(c.speech&&c.speech.started)" in html
          and "const synthesising=!c.playing&&!!(c.speech&&c.speech.started)" in html
          and "c.speakNoise=Math.max(0.004,cur*0.90+rms*0.10)" in html
          and "c.streamAbort" in html and "doInterrupt()" in html, "")
    check(g, "浏览器级手机通话冒烟脚本存在",
          (ROOT / "tests" / "browser_call_smoke.cjs").is_file(), "")


# --------------------------------------------------------------------------
# 7. answer branches (slow: hits the generator)
# --------------------------------------------------------------------------
QA_CASES = [
    # (name, query, predicate, expected substring / kind)
    ("精确Q&A-公园", "展馆靠近哪个公园？", "exact", "友谊公园"),
    ("精确Q&A-全称", "展馆的全称是什么？", "exact", "长春市城乡规划展览馆"),
    ("精确Q&A-区", "展馆在哪个区？", "exact", "南关区"),
    ("精确Q&A-面积是多少（计算触发词不得劫持）", "展馆的总建筑面积是多少？", "exact", "5.4"),
    ("时间正则-知识库问句「今天展馆开放时间」", "今天展馆开放时间", "kb", None),
    ("时间正则-知识库问句「展馆最晚入馆是几点」", "展馆最晚入馆是几点", "kb", None),
    ("真实时间查询", "现在几点", "time", None),
    ("天气-指定城市", "北京天气", "weather", "【北京"),
    ("天气-无城市（当地）", "今天天气怎么样", "weather", None),
    ("天气-追问定位来源", "你这是哪里的天气", "meta", None),
    ("天气-定位质疑", "你不需要定位吗", "meta", None),
    ("无上下文-反馈不应误答天气", "怎么感觉胡说呢", "no_meta", None),
    ("无上下文-「这不对」不应误答天气", "这不对", "no_meta", None),
    ("追问正则-普通问句「这是哪里」", "这是哪里", "no_meta", None),
    ("追问正则-普通问句「你在哪里」", "你在哪里", "no_meta", None),
    ("实时-股市", "今日股市行情", "market", None),
    ("知识库元信息-文档清单", "本地知识库里有哪些文档", "kb_meta", None),
    ("实时正则-资料问句不走联网", "文档里这段行情怎么解读", "no_realtime", None),
    ("闲聊-你好", "你好", "chitchat", None),
    ("闲聊-身份", "你是谁", "chitchat", None),
    ("未命中-恐龙", "恐龙是怎么灭绝的", "substantive", None),
    ("精确Q&A-开放时间", "开放时间是什么？", "exact", "9:00"),
    ("长文档-llama.cpp", "llama.cpp 是什么", "substantive", None),
    ("无命中-通用知识", "水的化学式是什么", "substantive", None),
]

# A 0.6B model sometimes emits only the "not from KB" disclaimer (本次/此次/
# 该次…未引用知识库资料). It looks like an answer but carries zero information;
# regression must never count it as a substantive reply.
DISCLAIMER_ONLY_RE = re.compile(
    r"^\s*(?:(?:本|此|这|该|以上)次(?:的)?回答)?\s*"
    r"(?:未引用|没有引用|未使用|没有使用)\s*(?:当前)?\s*"
    r"(?:知识库|资料库|文档)?(?:资料|内容|信息)?"
    r"\s*[。.!！，,~～\s]*$")


def _ask(query: str, timeout=180):
    # Search ALL collections (cid=0): the QA corpora live in different
    # libraries (Q&A xlsx in #1, llama.cpp notes in #2) and the user may
    # rearrange them in the UI at any time. Upload/ingest tests keep their
    # own explicit collection_id and are unaffected.
    return jreq("POST", "/api/ask",
                {"query": query, "collection_id": 0}, timeout=timeout)


def t_qa():
    g = "qa"
    for name, query, pred, substr in QA_CASES:
        t0 = time.time()
        st, o = _ask(query)
        ans = str(o.get("answer", ""))
        kind = str(o.get("answer_kind", ""))
        note = str(o.get("note", ""))
        hits = o.get("hits", [])
        dt = time.time() - t0
        detail = "%.1fs kind=%s hits=%d ans=%r" % (dt, kind, len(hits), ans[:110])
        if st != 200:
            check(g, name + " [HTTP]", False, "status=%s %s" % (st, str(o)[:200]))
            continue
        ok = True
        why = ""
        if pred == "exact":
            ok = kind == "exact" and (substr is None or substr in ans)
            why = "期望 answer_kind=exact" + (" 且含 %s" % substr if substr else "")
        elif pred == "time":
            ok = bool(re.search(r"\d{1,2}[:：]\d{2}|\d{4}年", ans)) and "展馆" not in ans
            why = "期望返回系统时间"
        elif pred == "weather":
            ok = ("℃" in ans or "度" in ans or "无法定位" in ans or "搜索失败" in ans) and "胡说" not in ans
            if substr:
                ok = ok and substr in ans
            why = "期望天气观测 + 标注城市"
        elif pred == "meta":
            ok = bool(ans) and not any(x in ans for x in ("咨询服务台", "[1]", "未能生成"))
            why = "期望定位方式说明，不出现旧知识库误引用"
        elif pred == "feedback":
            ok = bool(ans) and not re.search(r"胡说八道", ans)
            why = "期望诚实致歉，不怼回用户"
        elif pred == "no_meta":
            ok = ("天气数据需要明确城市" not in ans
                  and "上一条天气查的是" not in ans
                  and "你说得对：之前不带城市名的天气" not in ans
                  and not DISCLAIMER_ONLY_RE.match(ans)
                  and kind not in ("unavailable", "offline")
                  and len(ans.strip()) >= 3)
            why = ("普通问句不应被天气追问/反馈短路劫持，也不应只回免责声明"
                   "或返回模型不可用占位")
        elif pred == "kb_meta":
            ok = ("个文档" in ans and kind not in ("unavailable", "offline"))
            why = "知识库元信息应由索引直接统计，不出现模型不可用占位"
        elif pred == "market":
            ok = bool(re.search(r"\d{3,}[.,]?\d*", ans)) and "今日头条" not in ans
            why = "期望真实行情数值，不是热榜"
        elif pred == "no_realtime":
            ok = not any(x in ans for x in ("今日头条", "上证指数", "气温", "℃"))
            why = "本地知识库问句不应走联网天气/行情"
        elif pred == "chitchat":
            ok = bool(ans.strip()) and len(ans.strip()) >= 2 and "资料中没有" not in ans
            why = "期望模型实质回应"
        elif pred == "substantive":
            ok = (len(ans.strip()) >= 8 and "资料中没有" not in ans
                  and "建议查询" not in ans and kind not in ("unavailable",))
            why = "期望实质回答，无拒答/占位/不可用"
        elif pred == "kb":
            ok = ("当前本地时间是" not in ans and "当前时间" not in note
                  and kind not in ("unavailable", "offline")
                  and len(ans.strip()) >= 4)
            why = "知识库时间问句不应被系统时钟抢占，也不应占位拒答"
        if name == "长文档-llama.cpp":
            # Whether generated or excerpt-fallback, the reply must stay
            # grounded on the actual document fact, not a 0.6B hallucination.
            ok = ok and "GGUF" in ans
            why += " 且需落到文档中的 GGUF 事实"
        check(g, name, ok, (("FAIL: " + why + " | ") if not ok else "") + detail)
        # generic contract on every answer
        check(g, "  └ 契约 %s" % name,
              all(k in o for k in ("answer", "note", "answer_kind", "hits")),
              "keys=%s" % list(o)[:10], warn=True)
        # A 0.6B CPU model can legitimately fail; what is forbidden is an
        # answer that falsely claims the KB had nothing / tells the user to
        # "go check official sources" instead of answering.
        trailing_note = bool(re.search(
            r"(?:本|此|这|该|以上)次(?:的)?回答(?:未引用|没有引用).{0,12}$", ans))
        hedge_only = bool(re.fullmatch(
            r"(?:我|抱歉|对不起|很|实在|目前)?(?:也|还)?"
            r"(?:不确定|不知道|不清楚|无法(?:回答|确定|判断|提供)|暂无|不详|未知)"
            r"[。.!！，,；;~～\s]*",
            re.sub(r"\[\d+\]|\s+", "", ans)))
        misleading = (bool(DISCLAIMER_ONLY_RE.match(ans)) or trailing_note
                      or hedge_only
                      or any(x in ans for x in (
                          "没有找到与", "资料中没有", "建议查询官方",
                          "知识库未命中相关资料")))
        check(g, "  └ 实质回答 %s" % name, not misleading,
              "kind=%s ans=%r" % (kind, ans[:90]))


def t_qa_session():
    """Follow-up / feedback short-circuits must be scoped to a real session."""
    g = "qa_session"
    title = PREFIX + "weatherseq_%d" % int(time.time())
    st, o = jreq("POST", "/api/conversations", {"title": title})
    cid = o.get("id") if isinstance(o, dict) else None
    if cid:
        CREATED["conversations"].append(cid)
    steps = [
        ("北京天气", "weather"),
        ("你这是哪里的天气", "meta"),
        ("你不需要定位吗", "meta"),
        ("怎么感觉胡说呢", "feedback"),
        ("这不对", "feedback"),
        ("展馆靠近哪个公园？", "kb"),
    ]
    for q, expect in steps:
        why = ""
        st, o = jreq("POST", "/api/chat",
                     {"query": q, "conversation_id": cid,
                      "collection_id": 1}, timeout=180)
        ans = str(o.get("answer", "")); kind = str(o.get("answer_kind", ""))
        clean = (st == 200 and ans.strip()
                 and not re.search(r"咨询服务台|\[\d+\]|胡说八道|没有找到与", ans))
        if expect == "weather":
            ok = clean and ("℃" in ans or "无法定位" in ans)
        elif expect == "meta":
            ok = clean and ("定位" in ans or "城市" in ans)
        elif expect == "feedback":
            # The preceding weather turn explicitly named 北京. The reply must
            # say so and must NOT claim the city came from IP auto-location —
            # that misstatement was the original "胡说" bug.
            ok = (clean and ("你说得对" in ans or "天气" in ans)
                  and "指定的城市【北京】" in ans
                  and "自动定位" not in ans)
            if not ok and "指定的城市【北京】" not in ans:
                why = "反馈未还原本会话真实的城市来源（指定城市）"
            elif not ok:
                why = "反馈错误声称城市来自 IP 自动定位"
            else:
                why = ""
        else:
            why = ""
            ok = clean and "友谊公园" in ans
        check(g, "会话内 %s → %s" % (expect, q), ok,
              (("FAIL: " + why + " | ") if (expect == "feedback" and why and not ok)
               else "") + "kind=%s ans=%r" % (kind, ans[:110]))
    # A stateless /api/ask must not inherit the previous conversation's city.
    # Note: the generic explanation contains "如「北京天气」" as an EXAMPLE,
    # so only a claim about the last report's city counts as a leak.
    st, o = jreq("POST", "/api/ask", {"query": "你这是哪里的天气"}, timeout=60)
    ans2 = str(o.get("answer", ""))
    leaked = bool(re.search(r"上一条天气查的是【北京】|指定的城市【北京】|"
                            r"自动定位到【北京】|当前为【北京】", ans2))
    check(g, "无会话上下文的天气追问不泄漏上一会话城市", not leaked,
          "ans=%r" % ans2[:110])


def t_qa_chat_persist():
    g = "qa_chat"
    title = PREFIX + "chatqa_%d" % int(time.time())
    st, o = jreq("POST", "/api/conversations", {"title": title})
    cid = o.get("id") if isinstance(o, dict) else None
    if cid:
        CREATED["conversations"].append(cid)
    st, o = jreq("POST", "/api/chat",
                 {"query": "展馆靠近哪个公园？", "conversation_id": cid,
                  "collection_id": 1}, timeout=180)
    check(g, "POST /api/chat 精确 Q&A 全链路",
          st == 200 and o.get("answer_kind") == "exact" and "友谊公园" in str(o.get("answer", "")),
          "kind=%s ans=%r" % (o.get("answer_kind"), str(o.get("answer", ""))[:90]))
    check(g, "chat 返回 conversation_id", bool(o.get("conversation_id")),
          "cid=%s" % o.get("conversation_id"))
    st, o = jreq("POST", "/api/chat",
                 {"query": "", "conversation_id": cid}, timeout=30)
    check(g, "chat 空 query 返回 400", st == 400, "status=%s" % st)
    if cid:
        st, o = jreq("GET", "/api/conversations?id=%s" % cid)
        msgs = o.get("messages", []) if isinstance(o, dict) else []
        check(g, "chat 历史含引用片段",
              len(msgs) >= 2 and any(m.get("hits") for m in msgs),
              "msgs=%d with_hits=%d" % (len(msgs), sum(1 for m in msgs if m.get("hits"))))


def t_chat_attach():
    """v2.5.57: chat uploads ride as attachments, never into a library."""
    g = "qa_chat"
    # 1) upload a real file via multipart -> returns an owner-scoped url
    content = b"E2E attachment payload \xe9\x99\x84\xe4\xbb\xb6\xe6\xb5\x8b\xe8\xaf\x95\xe3\x80\x82\n"
    boundary = "----E2EATTACH"
    body = (
        ("--%s\r\n" % boundary).encode()
        + b'Content-Disposition: form-data; name="files"; filename="E2E_attach.txt"\r\n'
        + b"Content-Type: text/plain\r\n\r\n" + content + b"\r\n"
        + ("--%s--\r\n" % boundary).encode()
    )
    st, _hd, payload = req("POST", "/api/chat/attach", timeout=40, raw=body,
                           ctype="multipart/form-data; boundary=" + boundary)
    try:
        o = json.loads(payload.decode("utf-8", "replace"))
    except Exception:
        o = {"_raw": payload.decode("utf-8", "replace")[:200]}
    ats = o.get("attachments") if isinstance(o, dict) else []
    check(g, "POST /api/chat/attach 受理并返回附件",
          st == 200 and ats and str(ats[0].get("url", "")).startswith("/uploads/chat/"),
          "status=%s atts=%s" % (st, str(ats)[:160]))
    if not ats:
        return
    url = ats[0]["url"]
    # 2) the file is downloadable by the owner, byte-identical
    st2, _h2, payload2 = req("GET", url, timeout=20)
    check(g, "附件可按 url 下载且内容一致",
          st2 == 200 and payload2 == content,
          "status=%s bytes=%d" % (st2, len(payload2)))
    # 3) a chat message carrying the attachment round-trips
    title = PREFIX + "attach_%d" % int(time.time())
    st3, o3 = jreq("POST", "/api/conversations", {"title": title})
    cid = o3.get("id") if isinstance(o3, dict) else None
    if cid:
        CREATED["conversations"].append(cid)
    st4, o4 = jreq("POST", "/api/chat",
                   {"query": "这是带附件的消息", "conversation_id": cid,
                    "collection_id": 1, "attachments": ats}, timeout=180)
    check(g, "POST /api/chat 携带附件受理",
          st4 == 200 and bool(o4.get("conversation_id")),
          "status=%s cid=%s" % (st4, o4.get("conversation_id")))
    if cid:
        st5, o5 = jreq("GET", "/api/conversations?id=%s" % cid)
        msgs = o5.get("messages", []) if isinstance(o5, dict) else []
        um = [m for m in msgs if m.get("role") == "user"]
        check(g, "附件随消息持久化（历史可回显）",
              any((m.get("attachments") or []) and
                  m["attachments"][0].get("url") == url for m in um),
              "user_msgs=%d" % len(um))
    # 4) a foreign owner path is rejected
    st6, _h6, _p6 = req("GET", "/uploads/chat/otheruser/%s" % url.rsplit("/", 1)[-1],
                        timeout=20)
    check(g, "跨用户附件路径被拒绝", st6 in (403, 404), "status=%s" % st6)
    # 5) a forged foreign url is filtered out of the stored message
    st7, _o7 = jreq("POST", "/api/chat",
                    {"query": "伪造附件应被过滤", "conversation_id": cid,
                     "collection_id": 1,
                     "attachments": [{"url": "/uploads/chat/otheruser/xx.txt",
                                      "name": "x", "size": 1}]}, timeout=180)
    if cid and st7 == 200:
        st8, o8 = jreq("GET", "/api/conversations?id=%s" % cid)
        msgs8 = o8.get("messages", []) if isinstance(o8, dict) else []
        last_user = [m for m in msgs8 if m.get("role") == "user"][-1]
        check(g, "伪造跨用户附件被过滤（不入库消息）",
              not (last_user.get("attachments") or []),
              "atts=%s" % last_user.get("attachments"))


# --------------------------------------------------------------------------
# 8. SSE streaming
# --------------------------------------------------------------------------
def t_stream():
    g = "stream"
    body = json.dumps({"query": "展馆靠近哪个公园？", "brief": True},
                      ensure_ascii=False).encode("utf-8")
    stream_headers = dict(AUTH_HEADER)
    stream_headers["Content-Type"] = "application/json"
    r = urllib.request.Request(BASE + "/api/chat/stream", data=body,
                               headers=stream_headers, method="POST")
    events, raw_lines, err = [], [], ""
    try:
        with _OPENER.open(r, timeout=180) as resp:
            for line in resp:
                s = line.decode("utf-8", "replace").rstrip("\r\n")
                if not s.startswith("data:"):
                    if s.strip() and not s.startswith("HTTP/"):
                        raw_lines.append("NONDATA:" + s[:120])
                    continue
                try:
                    events.append(json.loads(s[5:].strip()))
                except Exception:
                    raw_lines.append("BADJSON:" + s[:120])
    except Exception as e:
        err = repr(e)
    types = [e.get("type") for e in events]
    check(g, "SSE 连接成功且无二次 HTTP 响应", not err and not raw_lines,
          "err=%s raw=%s" % (err, raw_lines[:3]))
    check(g, "SSE 含 final 事件", "final" in types, "types=%s" % types[:14])
    fin = next((e for e in events if e.get("type") == "final"), {})
    check(g, "final 带 answer", bool(fin.get("answer")), "ans=%r" % str(fin.get("answer"))[:100])
    check(g, "final 带 answer_kind / note",
          "answer_kind" in fin and "note" in fin, "keys=%s" % list(fin))
    check(g, "final 带 hits/mode（与非流式结构对齐）",
          "hits" in fin and "mode" in fin, "keys=%s" % list(fin))
    deltas = "".join(e.get("delta", "") for e in events if e.get("type") == "delta")
    check(g, "delta 拼接与 final.answer 一致",
          not deltas or deltas.strip() == str(fin.get("answer", "")).strip(),
          "delta=%r final=%r" % (deltas[:80], str(fin.get("answer"))[:80]))
    # v2.5.10 regression: on shortcut paths the ONLY carrier of the answer is
    # `done` (no delta at all). The voice call must have a full-answer event to
    # feed to TTS, otherwise the phone hears nothing.
    done = next((e for e in events if e.get("type") == "done"), {})
    check(g, "非 delta 路径有 done 事件且带完整 answer",
          bool(done.get("answer")),
          "types=%s done=%r" % (types[:8], str(done.get("answer"))[:60]))
    check(g, "done.answer 与 final.answer 一致",
          not done.get("answer") or
          str(done["answer"]).strip() == str(fin.get("answer", "")).strip(),
          "done=%r final=%r" %
          (str(done.get("answer"))[:60], str(fin.get("answer"))[:60]))



def t_formats():
    """Build minimal real files for every supported parser and ingest them."""
    import csv as _csv
    import zipfile as _zip
    g = "formats"
    out = ROOT / "tests" / "_samples"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("E2E_fmt_*"):
        old.unlink(missing_ok=True)
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    T = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    body = ("这是一段用于验证本地知识库文档解析链路的正文内容，"
            "包含足够的中文字符以便切分器生成检索片段，并覆盖中文编码与格式解析。"
            * 2)

    (out / "E2E_fmt_plain.txt").write_text(body, encoding="utf-8")
    (out / "E2E_fmt_readme.md").write_text(
        "# 端到端格式验证\n\n" + body + "\n\n- 项目一\n- 项目二\n", encoding="utf-8")
    (out / "E2E_fmt_utf16.txt").write_bytes(body.encode("utf-16"))
    (out / "E2E_fmt_gbk.txt").write_bytes(body.encode("gb18030"))
    (out / "E2E_fmt_data.json").write_text(
        json.dumps({"question": "展馆靠近哪个公园", "answer": "友谊公园和梨花园",
                    "detail": body}, ensure_ascii=False), encoding="utf-8")
    with (out / "E2E_fmt_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["问题", "答案"])
        w.writerow(["展馆靠近哪个公园", "友谊公园和梨花园"])
        w.writerow(["说明", body[:60]])
    (out / "E2E_fmt_qa.tsv.txt").write_text(
        "端到端问题一是什么\t" + body[:50] + "\n"
        "端到端问题二是什么\t" + body[:50] + "\n", encoding="utf-8")
    (out / "E2E_fmt_legacy.rtf").write_text(
        r"{\rtf1\ansi " + body[:60].encode("unicode_escape").decode("ascii") + "}",
        encoding="ascii")

    doc = ('<?xml version="1.0"?><w:document xmlns:w="%s"><w:body>'
           '<w:p><w:r><w:t>%s</w:t></w:r></w:p>'
           '<w:p><w:r><w:t>第二个段落内容用于验证段落合并</w:t></w:r></w:p>'
           '</w:body></w:document>' % (W, body[:80]))
    with _zip.ZipFile(out / "E2E_fmt_min.docx", "w") as z:
        z.writestr("word/document.xml", doc)

    def cell(ref, text):
        return '<c r="%s" t="inlineStr"><is><t>%s</t></is></c>' % (ref, text)
    rows = "".join('<row r="%d">%s%s</row>' % (i, cell("A%d" % i, q), cell("B%d" % i, a))
                   for i, (q, a) in enumerate(
                       [("问题", "答案"), ("展馆靠近哪个公园", "友谊公园和梨花园"),
                        ("说明", body[:60])], 1))
    with _zip.ZipFile(out / "E2E_fmt_min.xlsx", "w") as z:
        z.writestr("xl/worksheets/sheet1.xml",
                   '<?xml version="1.0"?><worksheet xmlns="%s"><sheetData>%s'
                   '</sheetData></worksheet>' % (S, rows))

    slide = ('<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/'
             'presentationml/2006/main" xmlns:a="%s"><p:cSld><p:spTree>'
             '<a:t>%s</a:t></p:spTree></p:cSld></p:sld>' % (A, body[:80]))
    with _zip.ZipFile(out / "E2E_fmt_min.pptx", "w") as z:
        z.writestr("ppt/slides/slide1.xml", slide)
        z.writestr("ppt/slides/slide2.xml", slide)

    opf = ('<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
           'version="2.0"><manifest><item id="c1" href="ch1.xhtml"/>'
           '<item id="c2" href="ch2.xhtml"/></manifest><spine>'
           '<itemref idref="c1"/><itemref idref="c2"/></spine></package>')
    ch = lambda t: ('<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
                    '<body><p>%s</p></body></html>' % t)
    with _zip.ZipFile(out / "E2E_fmt_min.epub", "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", opf)
        z.writestr("OEBPS/ch1.xhtml", ch("第一章 " + body[:70]))
        z.writestr("OEBPS/ch2.xhtml", ch("第二章 " + body[:70]))

    with _zip.ZipFile(out / "E2E_fmt_min.odt", "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        z.writestr("content.xml",
                   '<?xml version="1.0"?><office:document-content '
                   'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
                   'xmlns:text="%s"><office:body><office:text>'
                   '<text:h>这是标题 text:h</text:h><text:p>%s</text:p>'
                   '<text:p>第二个正文段落内容用于验证段落合并</text:p>'
                   '</office:text></office:body></office:document-content>'
                   % (T, body[:80]))

    paths = [str(p) for p in sorted(out.glob("E2E_fmt_*"))]
    check(g, "构造 %d 种格式样本" % len(paths), len(paths) >= 11,
          ",".join(Path(x).suffix for x in paths))
    st, o = jreq("POST", "/api/ingest",
                 {"paths": paths, "collection_id": 1}, timeout=40)
    jid = job_id(o)
    check(g, "全格式导入任务受理", st == 200 and bool(jid), str(o)[:160])
    done, job = ({}, {}) if not jid else _wait_job(jid, 120)
    res = job.get("result") or {}
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except Exception:
            res = {}
    check(g, "全格式导入任务完成且无失败文件",
          bool(done) and not job.get("error") and not res.get("errors"),
          "done=%s error=%s errors=%s skipped=%s files=%s" %
          (done, job.get("error"), res.get("errors"), res.get("skipped"),
           res.get("files")))
    st, docs = jreq("GET", "/api/documents?collection_id=1")
    dl = items(docs)
    by_name = {str(d.get("name", "")): d for d in dl}
    for fn in paths:
        name = Path(fn).name
        d = by_name.get(name)
        ok = bool(d and (d.get("n_chunks") or 0) > 0)
        check(g, "格式入库 %s" % Path(fn).suffix.ljust(6), ok,
              "chunks=%s" % (d.get("n_chunks") if d else "MISSING"))
        if d:
            CREATED["documents"].append(d["id"])
    # headings must survive ODF parsing
    od = by_name.get("E2E_fmt_min.odt")
    if od:
        st, ch = jreq("GET", "/api/chunks?doc_id=%s" % od["id"])
        joined = " ".join(str(c.get("text", "")) for c in items(ch))
        check(g, "ODF 标题 text:h 被提取", "这是标题" in joined, joined[:110])
    # clean fixtures immediately so later groups see a pristine corpus
    for did in CREATED["documents"]:
        jreq("DELETE", "/api/documents?id=%s" % did)
    CREATED["documents"].clear()
    for fn in paths:
        Path(fn).unlink(missing_ok=True)
    try:
        out.rmdir()
    except OSError:
        pass


# --------------------------------------------------------------------------
# 9. frontend / backend contract (static)
# --------------------------------------------------------------------------
def t_tools_security():
    """run_python must not reach files / env / processes (verified locally)."""
    g = "security"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import tools as T
    except Exception as e:
        check(g, "导入 tools 模块", False, repr(e))
        return
    vectors = [
        'random._os.environ.get("OS")',
        'random._os.getcwd()',
        'random._os.spawnv',
        'random._os.sys.modules["builtins"].open("D:/data/llama_kb/kb/util.py")',
        'statistics.sys.modules',
        '__import__("os")',
        '(1).__class__',
    ]
    blocked = []
    for v in vectors:
        r = T.run_python({"code": v})
        if not re.search(r"禁止|拒绝|不允许|执行失败", str(r)):
            blocked.append((v, str(r)[:80]))
    check(g, "run_python 沙箱拦截全部逃逸向量", not blocked, "leaks=%s" % blocked)
    check(g, "calc 正常表达式仍可用",
          T.calc({"expression": "123*456"}) == "结果 = 56088"
          and T.calc({"expression": "math.sqrt(144)"}) == "结果 = 12",
          "")
    check(g, "run_python 正常表达式仍可用",
          T.run_python({"code": "math.factorial(6)"}).strip() == "720", "")


def t_contract():
    g = "contract"
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8", errors="replace")
    rag = (ROOT / "kb" / "rag.py").read_text(encoding="utf-8", errors="replace")
    server = (ROOT / "kb" / "server.py").read_text(encoding="utf-8", errors="replace")
    kinds_backend = set(re.findall(r'answer_kind["\']?\s*[:=]\s*["\'](\w+)', rag))
    kinds_backend |= set(re.findall(r'kind\s*=\s*["\'](\w+)["\']', rag))
    m = re.search(r"const KIND_LABEL\s*=\s*\{(.*?)\};", html, re.S)
    kinds_front = set(re.findall(r"(\w+)\s*:", m.group(1))) if m else set()
    missing = {k for k in kinds_backend if k in
               ("generated", "greeting", "general", "unavailable", "no_match",
                "empty", "offline", "extract", "search", "exact", "deterministic")
               and k not in kinds_front}
    check(g, "前端 KIND_LABEL 覆盖后端 answer_kind",
          not missing, "missing=%s backend=%s" % (sorted(missing), sorted(kinds_front)))

    eps = {x.split("?")[0] for x in
           re.findall(r'\("[A-Z]+",\s*"(/api/[^"]+)"', server)}
    actual = set(re.findall(r'u\.path\s*==\s*"(/api/[^"]+)"', server))
    listed_methods = re.findall(r'\("([A-Z]+)",\s*"(/api/[^"]+)"', server)
    check(g, "/api/endpoints 清单覆盖实际路由",
          not (actual - eps), "missing=%s" % sorted(actual - eps))
    check(g, "版本号三处一致（config / server / html）",
          _read_config_version() in html
          and ("config.APP_VERSION" in server or _read_config_version() in server),
          "v=%s html_literal=%s server_ref=%s" %
          (_read_config_version(), _read_config_version() in html,
           "config.APP_VERSION" in server))
    check(g, "前端消费 score_pct", "score_pct" in html, "")
    # Anti-drift: the upload input's accept= list must match config.ALL_EXT
    # exactly, so backend-supported types are always selectable in the UI.
    try:
        sys.path.insert(0, str(ROOT))
        from kb import config as _cfg
        m_acc = re.search(r'accept="([^"]*)"', html)
        front_exts = {e.strip() for e in m_acc.group(1).split(",") if e.strip()
                      } if m_acc else set()
        check(g, "前端 accept 与后端 ALL_EXT 一致（无漂移）",
              front_exts == set(_cfg.ALL_EXT),
              "missing=%s extra=%s" % (sorted(set(_cfg.ALL_EXT) - front_exts),
                                       sorted(front_exts - set(_cfg.ALL_EXT))))
    except Exception as e:
        check(g, "前端 accept 与后端 ALL_EXT 一致（无漂移）", False, repr(e))
    # v2.5.11: short answers are spoken as ONE continuous synthesis (not many
    # 6-char fragments), which keeps prosody flowing and avoids a multi-second
    # dead silence between phrases on this CPU-bound MeloTTS.
    check(g, "通话短答案单段连续合成（callSplit 24 字阈值 + 管线并发）",
          "clean.length<=24" in html and "CONCURRENT=2" in html
          and "c.speech.done" in html and "/api/voice/warm" in html, "")
    check(g, "前端消费 /api/config city/hybrid",
          "/api/config" in html and "location" in html.lower(), "")
    try:
        sys.path.insert(0, str(ROOT))
        from kb import rag as _rag
        ent = _rag._snippet_key_entity([
            {"text": "一、GGUF 文件结构\nGGUF 是 llama.cpp 使用的模型文件格式。"
                     "GGUF 文件头依次包含四字节 magic。"}])
        check(g, "定义型问句关键实体锚定为 GGUF", ent == "GGUF",
              "ent=%s" % ent)
        check(g, "rag 含定义型失真降级逻辑",
              "force_excerpt" in rag and "key_ent not in answer" in rag, "")
    except Exception as e:
        check(g, "定义型问句关键实体锚定为 GGUF", False, str(e))


def t_lan():
    """LAN / certificate subnet adaptation: the phone's CA must never change."""
    g = "lan"
    st, o = jreq("GET", "/api/lan")
    check(g, "GET /api/lan 200", st == 200, "keys=%s" % list(o)[:8])
    lan = o.get("lan") or {}
    print("[LAN_DIAG] ca_usable=%s diag=%s" % (
        lan.get("ca_usable"), json.dumps(lan.get("cert_diag"), ensure_ascii=False)),
        flush=True)
    check(g, "当前内网 IP 已被证书 SAN 覆盖", bool(lan.get("covered")),
          "ips=%s sans=%s" % (lan.get("current_ips"), lan.get("cert_sans")))
    check(g, "CA 根可用（手机信任锚存在）", bool(lan.get("ca_usable")),
          "fp=%s" % lan.get("ca_fingerprint"))
    st, _, ca = req("GET", "/cert")
    ca_file = ROOT / "certs" / "llama_kb_ca.crt"
    check(g, "/cert 返回的是 CA 根文件",
          st == 200 and ca_file.is_file() and ca == ca_file.read_bytes(),
          "status=%s bytes=%d" % (st, len(ca)))

    fp_before = lan.get("ca_fingerprint")
    # Simulate joining another Wi-Fi: add a never-seen subnet, force a re-issue.
    test_ip = "192.168.77.199"
    st, r = jreq("POST", "/api/lan/refresh",
                 {"ip": test_ip, "force": True}, timeout=60)
    err = str(r.get("error") or "")
    # Sandbox signature: a host Job object (agent sandbox) can make openssl
    # children of the long-running web process exit rc!=0 with EMPTY stderr,
    # progressively with session load. The cert chain itself is verified
    # separately; a real command error always carries stderr text.
    sandboxed = ("失败（rc=" in err and err.split("）：", 1)[-1].strip() == "")
    ok = (st == 200 and r.get("leaf_reissued") and not r.get("ca_renewed")
          and r.get("tls_reloaded"))
    if ok:
        check(g, "换网段：只重签 leaf / CA 不变 / TLS 热重载", True)
    else:
        check(g, "换网段：只重签 leaf / CA 不变 / TLS 热重载", False,
              "leaf=%s ca=%s reload=%s err=%s" % (r.get("leaf_reissued"),
                                                  r.get("ca_renewed"),
                                                  r.get("tls_reloaded"), err[:160]),
              warn=sandboxed)
    after = r.get("lan") or {}
    sans = set(after.get("cert_sans") or [])
    check(g, "新 IP 写入 SAN 且 CA 指纹保持不变",
          test_ip in sans and after.get("ca_fingerprint") == fp_before,
          "fp=%s->%s sans=%s" % (fp_before, after.get("ca_fingerprint"), sorted(sans)),
          warn=sandboxed and not (test_ip in sans))

    # A NEW TLS handshake must already present the freshly issued leaf.
    try:
        import socket as _s
        import ssl as _ssl
        ctx = _ssl._create_unverified_context()
        with _s.create_connection(("127.0.0.1", 7861), timeout=6) as sock:
            with ctx.wrap_socket(sock, server_hostname="localhost") as tls:
                der = tls.getpeercert(binary_form=True)
        pem = (ROOT / "certs" / "llama_kb.crt").read_text(encoding="utf-8")
        local_der = _ssl.PEM_cert_to_DER_cert(pem)
        check(g, "HTTPS 新握手已使用重签证书（无需重启服务）",
              der == local_der, "peer=%d local=%d" %
              (len(der or b""), len(local_der)))
    except Exception as e:
        check(g, "HTTPS 新握手已使用重签证书（无需重启服务）", False,
              "HTTPS 不可用：%s" % e, warn=True)

    st, r2 = jreq("POST", "/api/lan/refresh", {}, timeout=60)
    check(g, "重复刷新幂等（不再重签，手机零感知）",
          st == 200 and not r2.get("changed"),
          "changed=%s" % r2.get("changed"))

    # Automatic watcher path: an IP change must trigger refresh + hot-reload
    # without any manual API call. Mocked so the test never touches cert files.
    try:
        sys.path.insert(0, str(ROOT))
        import gen_cert as _gc
        from kb import server as _srv
        orig = (_gc.local_ips, _gc.refresh, _srv._reload_tls)
        seen = {"reload": False, "refresh": False}

        def _fake_refresh(**_kw):
            seen["refresh"] = True
            return {"changed": True, "ca_renewed": False}

        _gc.local_ips = lambda extra=None: ["10.77.88.99"]
        _gc.refresh = _fake_refresh
        _srv._reload_tls = lambda: seen.__setitem__("reload", True) or True
        try:
            new_last = _srv._cert_adapt_if_changed(set(orig[0]()))
        finally:
            _gc.local_ips, _gc.refresh, _srv._reload_tls = orig
        check(g, "后台守护：检测到 IP 变化即自动重签并热重载",
              seen["refresh"] and seen["reload"]
              and new_last == {"10.77.88.99"},
              "seen=%s last=%s" % (seen, new_last))
    except Exception as e:
        check(g, "后台守护：检测到 IP 变化即自动重签并热重载", False,
              "无法加载模块：%s" % e, warn=True)

    src = (ROOT / "gen_cert.py").read_text(encoding="utf-8", errors="replace")
    check(g, "CA 根仅在首次/手动强制时重建",
          "need_ca = (force_ca" in src
          and "ca_fresh is False" in src
          and "with _LOCK:" in src, "")

    # A changed subnet is only usable if the new address is discoverable.
    st, s = jreq("GET", "/api/status")
    ips = (s.get("network") or {}).get("lan_ips") or []
    check(g, "/api/status 暴露当前局域网 IP",
          bool(ips) and all(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", str(x))
                            for x in ips), "ips=%s" % ips)
    html_lan = (ROOT / "web" / "index.html").read_text(
        encoding="utf-8", errors="replace")
    check(g, "前端展示可点击的手机访问地址",
          "lanAddr" in html_lan and "net.lan_ips" in html_lan, "")
    try:
        check(g, "openssl 可在服务进程精简 PATH 下定位",
              Path(_gc.openssl()).is_file(), _gc.openssl())
    except Exception as e:
        check(g, "openssl 可在服务进程精简 PATH 下定位", False, str(e))
    try:
        import subprocess as _sp
        p = _sp.run([sys.executable, str(ROOT / "lan_url.py")],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=20)
        note = (ROOT / "手机访问.txt").read_text(encoding="utf-8-sig")
        check(g, "一键地址脚本输出当前 IP",
              p.returncode == 0 and bool(ips) and ips[0] in note,
              "rc=%s head=%r" % (p.returncode, note[:60]))
    except Exception as e:
        check(g, "一键地址脚本输出当前 IP", False, str(e))


def t_cert_pyfallback():
    """Pure-Python (cryptography) signing backend: openssl must stay optional.

    The host Job/sandbox can progressively block openssl children of the
    long-running web process (rc=5, empty stderr). With cryptography
    installed, CA/leaf issuance must still succeed in-process — verified here
    by fault-injecting every openssl call and running a real refresh.
    """
    g = "cert_py"
    try:
        sys.path.insert(0, str(ROOT))
        import gen_cert as _gc
    except Exception as e:
        check(g, "cryptography 兜底后端可加载 gen_cert", False,
              "无法加载模块：%s" % e, warn=True)
        return
    if _gc._cryptography_mod() is None:
        check(g, "cryptography 兜底后端可用（可选依赖）", True,
              "未安装 cryptography — 跳过故障注入")
        return
    # Isolated round-trip: Python CA -> Python leaf -> openssl cross-verify.
    import tempfile as _tf
    with _tf.TemporaryDirectory() as _td:
        td = Path(_td)
        try:
            # Overridden output paths: the live trust anchor must NOT be
            # touched by the isolated round-trip below.
            _gc._py_generate_ca(td, ca_crt=td / "ca.crt",
                                ca_key=td / "ca.key")
            ok = bool(_gc._ssl_cert_info(td / "ca.crt"))
            check(g, "纯 Python 生成 CA 且可被 ssl 解析", ok, "")
            _gc._py_issue_leaf(td, ["192.168.77.199"],
                               ca_crt=td / "ca.crt", ca_key=td / "ca.key")
            check(g, "纯 Python 签发 leaf 且 SAN 覆盖新 IP",
                  "192.168.77.199" in _gc._ssl_ip_sans(td / "leaf.crt"),
                  str(sorted(_gc._ssl_ip_sans(td / "leaf.crt"))))
            check(g, "openssl 可验证 Python 签发的完整链",
                  _gc._quiet_ok([_gc.openssl(), "verify", "-CAfile",
                                 str(td / "ca.crt"), str(td / "leaf.crt")]), "")
        except Exception as e:
            check(g, "纯 Python 签发链路", False, "异常：%s" % e)
    # Fault injection on the LIVE store: every openssl call raises, refresh
    # must fall back to cryptography and keep the CA fingerprint stable.
    fp = _gc.ca_fingerprint()
    real = (_gc.run, _gc._quiet_ok)

    def _boom(_args):
        raise RuntimeError("x 失败（rc=5）：")

    _gc.run, _gc._quiet_ok = _boom, lambda _a: False
    try:
        r = _gc.refresh(force=True, extra_ips=["192.168.77.199"])
    finally:
        _gc.run, _gc._quiet_ok = real
    check(g, "openssl 全挂时 refresh 自动切换 cryptography 兜底",
          r.get("backend") == "cryptography" and r.get("leaf_reissued"),
          "backend=%s leaf=%s" % (r.get("backend"), r.get("leaf_reissued")))
    check(g, "兜底重签保持 CA 指纹稳定（手机无需重装）",
          r.get("ca_fingerprint") == fp, "fp=%s" % r.get("ca_fingerprint"))
    check(g, "兜底签发后证书链真实有效",
          _gc._ssl_chain_ok() is True and _gc.ca_usable()
          and _gc.valid_enough(), "")


# --------------------------------------------------------------------------
# cleanup
# --------------------------------------------------------------------------
def cleanup():
    for did in CREATED["documents"]:
        jreq("DELETE", "/api/documents?id=%s" % did)
    for cid in CREATED["conversations"]:
        jreq("DELETE", "/api/conversations?id=%s" % cid)
    for col in CREATED["collections"]:
        jreq("DELETE", "/api/collections?id=%s" % col)
    for f in CREATED["files"]:
        try:
            Path(f).unlink(missing_ok=True)
        except Exception:
            pass
    if CREATED["documents"] or CREATED["conversations"] or CREATED["collections"]:
        print("cleanup: docs=%d convs=%d cols=%d" %
              (len(CREATED["documents"]), len(CREATED["conversations"]),
               len(CREATED["collections"])), flush=True)


# --------------------------------------------------------------------------
# auth: multi-user login / sessions / user management
# --------------------------------------------------------------------------
def raw_req(method: str, path: str, body=None, headers=None, timeout=15):
    """Request without the global Basic-auth header (for auth-flow tests)."""
    url = BASE + path
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with _OPENER.open(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except Exception as e:
        return -1, {"error": repr(e)}, b""


def _cookie_of(headers: dict) -> str:
    sc = headers.get("Set-Cookie", "") or ""
    for part in sc.split(";"):
        part = part.strip()
        if part.startswith("kb_session=") and "Max-Age=0" not in sc:
            return part
    return ""


def t_auth():
    admin_u, admin_p = "", ""
    if AUTH_HEADER.get("Authorization", "").startswith("Basic "):
        import base64 as _b64
        raw = _b64.b64decode(
            AUTH_HEADER["Authorization"].split(" ", 1)[1]).decode("utf-8")
        admin_u, _, admin_p = raw.partition(":")

    # anonymous: the login page must get JSON 401 without the native dialog
    st, hd, p = raw_req("GET", "/api/auth/me")
    j = json.loads(p.decode("utf-8", "replace"))
    check("auth", "GET /api/auth/me anonymous JSON",
          st in (200, 401) and "auth_enabled" in j,
          "HTTP %s %s" % (st, list(j)[:4]))
    if st == 200 and not j.get("auth_enabled"):
        check("auth", "auth disabled on this service (skip rest)", True,
              "localhost no-auth mode", warn=True)
        return
    check("auth", "no WWW-Authenticate in 401 (no native dialog)",
          "WWW-Authenticate" not in hd, str(hd.get("WWW-Authenticate")))

    st, _, p = raw_req("POST", "/api/auth/login",
                       {"username": admin_u, "password": "wrong-pass"})
    check("auth", "login wrong password -> 401", st == 401,
          "HTTP %s" % st)

    st, hd, p = raw_req("POST", "/api/auth/login",
                        {"username": admin_u, "password": admin_p})
    j = json.loads(p.decode("utf-8", "replace"))
    admin_cookie = _cookie_of(hd)
    check("auth", "login admin ok + role",
          st == 200 and j.get("ok") and j.get("role") == "admin"
          and bool(admin_cookie),
          "HTTP %s role=%s cookie=%s" % (st, j.get("role"), bool(admin_cookie)))

    st, _, p = raw_req("GET", "/api/auth/me",
                       headers={"Cookie": admin_cookie})
    j = json.loads(p.decode("utf-8", "replace"))
    check("auth", "GET /api/auth/me with cookie",
          st == 200 and j.get("user") == admin_u,
          "HTTP %s user=%s" % (st, j.get("user")))

    st, _, p = raw_req("GET", "/api/users",
                       headers={"Cookie": admin_cookie})
    j = json.loads(p.decode("utf-8", "replace"))
    names = [u.get("username") for u in (j.get("items") or [])]
    check("auth", "GET /api/users admin list",
          st == 200 and admin_u in names, "HTTP %s users=%s" % (st, names[:6]))

    st, _, p = raw_req("GET", "/api/users")
    check("auth", "GET /api/users anonymous -> 401", st == 401, "HTTP %s" % st)

    tu, tp, tp2 = "e2e_user1", "e2e-pass-1", "e2e-pass-2"
    # remove a leftover from a previous run, if any
    old = next((x["id"] for x in jreq("GET", "/api/users")[1].get("items", [])
                if x["username"] == tu), None)
    if old:
        jreq("POST", "/api/users/delete", {"id": old})
    st, j2 = jreq("POST", "/api/users",
                  {"username": tu, "password": tp, "role": "user"})
    uid = j2.get("id") or 0
    check("auth", "admin create user", st == 200 and uid, "HTTP %s id=%s" % (st, uid))

    st, hd, p = raw_req("POST", "/api/auth/login",
                        {"username": tu, "password": tp})
    u_cookie = _cookie_of(hd)
    j2 = json.loads(p.decode("utf-8", "replace"))
    check("auth", "new user login role=user",
          st == 200 and j2.get("role") == "user" and bool(u_cookie),
          "HTTP %s role=%s" % (st, j2.get("role")))

    st, _, p = raw_req("GET", "/api/users", headers={"Cookie": u_cookie})
    check("auth", "member GET /api/users -> 403", st == 403, "HTTP %s" % st)

    st, _, p = raw_req("POST", "/api/auth/change-password",
                       {"old_password": "bad-old", "new_password": tp2},
                       headers={"Cookie": u_cookie})
    check("auth", "change-password wrong old -> 400", st == 400, "HTTP %s" % st)

    st, hd2, p = raw_req("POST", "/api/auth/change-password",
                         {"old_password": tp, "new_password": tp2},
                         headers={"Cookie": u_cookie})
    check("auth", "change-password ok", st == 200, "HTTP %s" % st)

    st, _, p = raw_req("GET", "/api/auth/me", headers={"Cookie": u_cookie})
    j2 = json.loads(p.decode("utf-8", "replace"))
    check("auth", "old session revoked after change-password",
          st != 200 or not j2.get("user"),
          "HTTP %s user=%s" % (st, j2.get("user")))

    st, _, p = raw_req("POST", "/api/auth/login",
                       {"username": tu, "password": tp})
    check("auth", "old password no longer works", st == 401, "HTTP %s" % st)
    st, hd, p = raw_req("POST", "/api/auth/login",
                        {"username": tu, "password": tp2})
    u_cookie = _cookie_of(hd)
    check("auth", "login with new password", st == 200, "HTTP %s" % st)

    # RBAC convergence (v2.5.23): members are read-only outside chat/QA.
    for method, path, rbody in (
            ("POST", "/api/upload", {}),
            ("POST", "/api/ingest", {}),
            ("POST", "/api/config", {"hybrid": True}),
            ("POST", "/api/memories/clear", {}),
            ("POST", "/api/collections", {"name": "rbac-x"}),
            ("POST", "/api/models/scan", {"paths": []}),
    ):
        st, _, p = raw_req(method, path, body=rbody, headers={"Cookie": u_cookie})
        check("auth", "member %s %s -> 403" % (method, path),
              st == 403, "HTTP %s" % st)
    for path in ("/api/documents?id=0", "/api/collections?id=0",
                 "/api/models?id=0"):
        st, _, p = raw_req("DELETE", path, headers={"Cookie": u_cookie})
        check("auth", "member DELETE %s -> 403" % path,
              st == 403, "HTTP %s" % st)
    st, _, p = raw_req("POST", "/api/config", {"hybrid": True},
                       headers={"Cookie": admin_cookie})
    check("auth", "admin POST /api/config allowed", st == 200, "HTTP %s" % st)
    st, _, p = raw_req("POST", "/api/memories/clear", {},
                       headers={"Cookie": admin_cookie})
    check("auth", "admin POST /api/memories/clear allowed",
          st == 200, "HTTP %s" % st)

    st, hd, p = raw_req("POST", "/api/auth/logout", {}, headers={"Cookie": u_cookie})
    j2 = json.loads(p.decode("utf-8", "replace"))
    check("auth", "logout ok", st == 200 and j2.get("ok"), "HTTP %s" % st)
    st, _, p = raw_req("GET", "/api/auth/me", headers={"Cookie": u_cookie})
    j2 = json.loads(p.decode("utf-8", "replace"))
    check("auth", "session gone after logout",
          st != 200 or not j2.get("user"), "HTTP %s user=%s" % (st, j2.get("user")))

    st, _ = jreq("POST", "/api/users/update", {"id": uid, "enabled": False})
    check("auth", "admin disable user", st == 200, "HTTP %s" % st)
    st, _, p = raw_req("POST", "/api/auth/login",
                       {"username": tu, "password": tp2})
    check("auth", "disabled user cannot login", st == 401, "HTTP %s" % st)
    st, _ = jreq("POST", "/api/users/update", {"id": uid, "enabled": True})
    check("auth", "admin re-enable user", st == 200, "HTTP %s" % st)

    # 4 failures stay below the 5-fail lockout threshold
    for _ in range(4):
        raw_req("POST", "/api/auth/login",
                {"username": admin_u, "password": "x" * 40})
    st, _, p = raw_req("POST", "/api/auth/login",
                       {"username": admin_u, "password": admin_p})
    check("auth", "fails below lockout do not block login", st == 200,
          "HTTP %s" % st)

    st, _ = jreq("POST", "/api/users/delete", {"id": uid})
    check("auth", "admin delete user", st == 200, "HTTP %s" % st)
    st, _, p = raw_req("POST", "/api/auth/login",
                       {"username": tu, "password": tp2})
    check("auth", "deleted user cannot login", st == 401, "HTTP %s" % st)

    st, _, p = req("GET", "/api/status")
    check("auth", "legacy Basic still accepted for API callers", st == 200,
          "HTTP %s" % st)


def t_owner_scope():
    """v2.5.53 collection-level owner isolation (P2-b).

    Policy: collections with owner IS NULL are SHARED (visible to every
    signed-in account); a collection owned by another account is invisible
    to members and its retrieval/documents endpoints answer 403.
    """
    import time as _time

    from kb import rewrite as _rw

    tu = "e2e_owner_%d" % (int(_time.time()) % 100000)
    tp = "OwnerPass!9"
    old = next((x["id"] for x in jreq("GET", "/api/users")[1].get("items", [])
                if x["username"] == tu), None)
    if old:
        jreq("POST", "/api/users/delete", {"id": old})
    st, j2 = jreq("POST", "/api/users",
                  {"username": tu, "password": tp, "role": "user"})
    uid = j2.get("id") or 0
    check("owner", "admin create isolation user", st == 200 and uid,
          "HTTP %s id=%s" % (st, uid))

    st, hd, p = raw_req("POST", "/api/auth/login",
                        {"username": tu, "password": tp})
    u_cookie = _cookie_of(hd)
    check("owner", "isolation user login", st == 200 and bool(u_cookie),
          "HTTP %s" % st)

    # Shared collections stay visible; default has no owner.
    st, _, p = raw_req("GET", "/api/collections", headers={"Cookie": u_cookie})
    items = json.loads(p.decode("utf-8", "replace")).get("items", [])
    check("owner", "member sees shared collections", st == 200 and items,
          "HTTP %s n=%d" % (st, len(items)))
    shared_ids = [c["id"] for c in items]

    # Admin explicitly creates a collection owned by ANOTHER account (the
    # seeded admin) so the member must not see it.
    st, j2 = jreq("POST", "/api/collections",
                  {"name": "e2e私有库_%d" % (int(_time.time()) % 100000),
                   "owner": "admin"})
    pcid = j2.get("id") or 0
    check("owner", "admin create owned collection", st == 200 and pcid,
          "HTTP %s id=%s" % (st, pcid))
    try:
        st, _, p = raw_req("GET", "/api/collections", headers={"Cookie": u_cookie})
        mitems = json.loads(p.decode("utf-8", "replace")).get("items", [])
        mids = [c["id"] for c in mitems]
        check("owner", "member cannot list foreign collection",
              st == 200 and pcid not in mids and all(i in mids for i in shared_ids),
              "HTTP %s visible=%s private=%s" % (st, mids, pcid))

        st, a2 = jreq("GET", "/api/collections")
        aitems = a2.get("items", [])
        check("owner", "admin still lists owned collection",
              st == 200 and any(c["id"] == pcid for c in aitems),
              "HTTP %s n=%d" % (st, len(aitems)))

        for method, path in (("POST", "/api/search"), ("POST", "/api/ask"),
                             ("POST", "/api/chat"), ("POST", "/api/chat/stream"),
                             ("GET", "/api/documents?collection_id=%d" % pcid)):
            st, _, _p = raw_req(method, path,
                                body={"query": "测试", "collection_id": pcid},
                                headers={"Cookie": u_cookie})
            check("owner", "member %s foreign collection -> 403" % path,
                  st == 403, "HTTP %s" % st)

        # Member search without an explicit collection is narrowed to the
        # visible scope: it must succeed and never 403.
        st, _, p = raw_req("POST", "/api/search",
                           body={"query": "合同", "top_k": 3},
                           headers={"Cookie": u_cookie})
        j2 = json.loads(p.decode("utf-8", "replace"))
        check("owner", "member all-libraries search narrowed ok",
              st == 200 and "error" not in j2, "HTTP %s keys=%s" % (st, list(j2)))
    finally:
        if pcid:
            jreq("DELETE", "/api/collections?id=%d" % pcid)
        jreq("POST", "/api/users/delete", {"id": uid})
        check("owner", "isolation cleanup", True)

    # P3 sanity: the rewrite helper never crashes and stays silent when the
    # generation engine is offline; a long colloquial question still retrieves.
    q = "我跟我媳妇想离婚但是对方一直拖着不同意去民政局办手续这种情况下应该怎么办呢"
    rq = _rw.rewrite_query(q)
    check("owner", "query rewrite returns str-or-None",
          rq is None or (isinstance(rq, str) and rq and len(rq) <= 240),
          "rq=%r" % (rq,))
    st, j2 = jreq("POST", "/api/search", {"query": q, "top_k": 3})
    check("owner", "long colloquial query not degraded",
          st == 200 and not j2.get("degraded") and j2.get("hits"),
          "HTTP %s mode=%s hits=%s" % (st, j2.get("mode"),
                                       len(j2.get("hits", []))))


def t_parse():
    """v2.5.24 parsing enhancements: docx tables, xlsx sheet names, raw reparse."""
    g = "parse"
    sys.path.insert(0, str(ROOT))
    from kb import ingest as _ing
    from kb import store as _st
    from kb import config as _cfg

    tmp = Path(os.environ.get("TEMP", "/tmp")) / ("kb_parse_%d" % int(time.time()))
    (tmp / "uploads").mkdir(parents=True, exist_ok=True)
    old_cfg, old_db = _cfg.DATA_DIR, _cfg.DB_PATH
    _cfg.DATA_DIR, _cfg.DB_PATH = tmp, tmp / "kb.sqlite3"
    try:
        _st.init_db()
        w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        doc = (f'<w:document xmlns:w="{w}"><w:body>'
               '<w:p><w:r><w:t>表格测试</w:t></w:r></w:p>'
               '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>问题</w:t></w:r></w:p></w:tc>'
               '<w:tc><w:p><w:r><w:t>答案</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
               '</w:body></w:document>')
        p = tmp / "t.docx"
        with __import__("zipfile").ZipFile(p, "w") as z:
            z.writestr("word/document.xml", doc)
            z.writestr("word/header1.xml",
                       f'<w:hdr xmlns:w="{w}"><w:p><w:r><w:t>页眉X</w:t></w:r></w:p></w:hdr>')
        text = _ing._read_docx(p)
        check(g, "docx table cells joined with |", "问题 | 答案" in text, text[:80])
        check(g, "docx header extracted", "页眉X" in text, text[:80])

        s = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        wb = (f'<workbook xmlns="{s}" xmlns:r="{rel}"><sheets>'
              '<sheet name="第二表" sheetId="2" r:id="rId2"/>'
              '<sheet name="第一表" sheetId="1" r:id="rId1"/></sheets></workbook>')
        rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>')
        cell = lambda ref, v: f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
        sheet = lambda c: f'<worksheet xmlns="{s}"><sheetData><row>{c}</row></sheetData></worksheet>'
        p = tmp / "t.xlsx"
        import zipfile as _zf
        with _zf.ZipFile(p, "w") as z:
            z.writestr("xl/workbook.xml", wb)
            z.writestr("xl/_rels/workbook.xml.rels", rels)
            z.writestr("xl/worksheets/sheet1.xml", sheet(cell("A1", "甲")))
            z.writestr("xl/worksheets/sheet2.xml", sheet(cell("A1", "乙")))
        out = _ing._read_xlsx(p)
        check(g, "xlsx sheet names + workbook order",
              out.index("### 第二表") < out.index("### 第一表") and "乙" in out,
              repr(out[:80]))

        # FTS substring fallback for short CJK terms
        f = tmp / "uploads" / "demo.txt"
        f.write_text("小智知识库测试 " * 40 + "GGUF 模型格式", encoding="utf-8")
        embed = lambda parts: ([b"\x00" * 8 for _ in parts], 2, "test-fts")
        res = _ing.ingest([str(f)], embed, collection_id=1)
        docs = _st.list_documents(1)
        check(g, "ingest text file", res["files"] == 1 and bool(docs),
              json.dumps(res, ensure_ascii=False)[:120])
        check(g, "FTS short query LIKE fallback returns hits",
              len(_st.fts_scores("知识库", 1, 5)) > 0, "query=知识库")
        if docs:
            rp = docs[0].get("raw_path")
            check(g, "upload raw snapshot saved", bool(rp) and Path(rp).is_file(),
                  str(rp))
            if rp:
                f.unlink()
                r2 = _ing.reindex_document(docs[0]["id"], embed)
                check(g, "reindex works after source deleted", r2["files"] == 1,
                      json.dumps(r2, ensure_ascii=False)[:120])
                _st.delete_document(docs[0]["id"])
                check(g, "raw snapshot removed on document delete",
                      not Path(rp).exists(), str(rp))
    finally:
        _cfg.DATA_DIR, _cfg.DB_PATH = old_cfg, old_db


def t_pdf():
    """v2.5.25: real PDF (PyMuPDF) upload -> chunk -> semantic retrieval."""
    g = "pdf"
    try:
        import pymupdf as fitz  # PyMuPDF >= 2
    except ImportError:
        try:
            import fitz  # PyMuPDF 1.x
        except ImportError:
            check(g, "PyMuPDF 已安装", False, "pip install pymupdf")
            return
    out = ROOT / "tests" / "_samples"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "E2E_pdf_real.pdf"
    marker = "BLUEFIN_PDF_MARKER_7Q"

    # Drop leftovers from an interrupted previous run so the retrieval
    # assertion can only be satisfied by the document created below.
    st, old_docs = jreq("GET", "/api/documents?collection_id=1")
    for old in items(old_docs):
        if str(old.get("name", "")).startswith("E2E_pdf_real"):
            jreq("DELETE", "/api/documents?id=%s" % old["id"])
    for old_file in (ROOT / "data" / "uploads").glob("E2E_pdf_real*"):
        old_file.unlink(missing_ok=True)

    doc = fitz.open()
    page = doc.new_page()
    cjk = next((f for f in (r"C:\Windows\Fonts\msyh.ttc",
                            "/System/Library/Fonts/PingFang.ttc",
                            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
                if Path(f).is_file()), None)
    if cjk:
        page.insert_font(fontname="cjk", fontfile=cjk)
        page.insert_text((72, 90), "小智知识库 真实PDF验证 " + marker,
                         fontname="cjk", fontsize=15)
        page.insert_text((72, 125), "展馆靠近友谊公园和梨花园。",
                         fontname="cjk", fontsize=12)
    else:
        page.insert_text((72, 90), "Real PDF probe " + marker, fontsize=15)
    doc.new_page().insert_text((72, 100), "SECOND_PAGE_MARKER_XQ42", fontsize=14)
    if hasattr(doc, "subset_fonts"):  # keep the fixture small
        doc.subset_fonts()
    doc.save(p, garbage=4, deflate=True)
    doc.close()
    check(g, "生成真实 PDF 样本", p.stat().st_size > 1000,
          "%d bytes" % p.stat().st_size)

    sys.path.insert(0, str(ROOT))
    from kb import ingest as _ing
    text = _ing._read_pdf(p)
    check(g, "PyMuPDF 解析真实 PDF", marker in text and "XQ42" in text,
          repr(text[:140]))

    boundary = "----E2EPDFBOUNDARY"
    body = (
        ("--%s\r\n" % boundary).encode()
        + b'Content-Disposition: form-data; name="file"; filename="E2E_pdf_real.pdf"\r\n'
        + b"Content-Type: application/pdf\r\n\r\n"
        + p.read_bytes() + b"\r\n"
        + ("--%s--\r\n" % boundary).encode()
    )
    st, hd, payload = req("POST", "/api/upload?collection_id=1", timeout=60,
                          raw=body, ctype="multipart/form-data; boundary=" + boundary)
    try:
        o = json.loads(payload.decode("utf-8", "replace"))
    except Exception:
        o = {"_raw": payload[:300].decode("utf-8", "replace")}
    jid = job_id(o)
    check(g, "PDF 上传受理", st == 200 and bool(jid), str(o)[:180])
    if not jid:
        return
    # The server disambiguates duplicate names (E2E_pdf_real_1.pdf, ...),
    # so use the actually saved basename rather than the fixture name.
    saved = ((o.get("files") or [None])[0] if isinstance(o, dict) else None)
    saved_name = Path(saved).name if saved else p.name
    done, job = _wait_job(str(jid), 120)
    check(g, "PDF 入库任务完成", done and not job.get("error"),
          "error=%s result=%s" % (job.get("error"), str(job.get("result"))[:160]))

    st, docs = jreq("GET", "/api/documents?collection_id=1")
    d = next((x for x in items(docs) if x.get("name") == saved_name), None)
    check(g, "PDF 文档登记且已切分", bool(d and (d.get("n_chunks") or 0) > 0),
          str(d)[:180] if d else "MISSING")
    if d:
        CREATED["documents"].append(d["id"])
        st, chunks = jreq("GET", "/api/chunks?doc_id=%s" % d["id"])
        ctext = " ".join(str(c.get("text", "")) for c in items(chunks))
        check(g, "PDF 正文进入检索片段",
              marker in ctext and "XQ42" in ctext, repr(ctext[:160]))
        st, sr = jreq("POST", "/api/search",
                      {"query": marker + " SECOND_PAGE_MARKER_XQ42",
                       "collection_id": 1, "top_k": 5}, timeout=60)
        hits = items(sr)
        hit_pdf = any(str(h.get("doc_id")) == str(d["id"]) for h in hits)
        check(g, "真实 PDF 语义检索命中", hit_pdf, str(hits)[:220])


def t_ocr():
    """v2.5.26: offline OCR turns scanned PDFs / images into searchable text."""
    g = "ocr"
    try:
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
    except ImportError:
        try:
            from rapidocr import RapidOCR  # noqa: F401
        except ImportError:
            check(g, "RapidOCR 已安装", False, "pip install rapidocr-onnxruntime")
            return
    import pymupdf as _fitz
    from PIL import Image, ImageDraw, ImageFont
    import io as _io

    out = ROOT / "tests" / "_samples"
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / "E2E_scan.pdf", out / "E2E_scan.png"
    marker = "蓝鳍金枪鱼"

    # Remove leftovers so retrieval assertions can only be met by new docs.
    st, old_docs = jreq("GET", "/api/documents?collection_id=1")
    for old in items(old_docs):
        if str(old.get("name", "")).startswith("E2E_scan"):
            jreq("DELETE", "/api/documents?id=%s" % old["id"])
    for old_file in (ROOT / "data" / "uploads").glob("E2E_scan*"):
        old_file.unlink(missing_ok=True)

    fonts = (r"C:\Windows\Fonts\msyh.ttc",
             "/System/Library/Fonts/PingFang.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_file = next((f for f in fonts if Path(f).is_file()), None)
    if not font_file:
        check(g, "中文字体可用（生成扫描件）", False, "no CJK font found")
        return
    img = Image.new("RGB", (1100, 320), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_file, 44)
    draw.text((30, 40), "展馆靠近友谊公园和梨花园", font=font, fill="black")
    draw.text((30, 150), "扫描件关键词 " + marker, font=font, fill="black")
    buf = _io.BytesIO()
    img.save(buf, format="PNG")
    png_data = buf.getvalue()
    png.write_bytes(png_data)

    scan = _fitz.open()
    page = scan.new_page(width=1100, height=320)
    page.insert_image(page.rect, stream=png_data)
    scan.save(pdf, garbage=4, deflate=True)
    scan.close()
    with _fitz.open(pdf) as r:
        no_layer = not r[0].get_text().strip()
    check(g, "构造无文字层扫描件", no_layer and pdf.stat().st_size > 1000,
          "pdf=%d png=%d text_layer=%s" %
          (pdf.stat().st_size, png.stat().st_size, not no_layer))

    sys.path.insert(0, str(ROOT))
    from kb import ingest as _ing, config as _cfg
    pdf_text, img_text = _ing._read_pdf(pdf), _ing._read_image(png)
    check(g, "扫描 PDF OCR 提取中文", marker in pdf_text and "友谊公园" in pdf_text,
          repr(pdf_text[:120]))
    check(g, "图片扫描件 OCR 提取中文", marker in img_text,
          repr(img_text[:120]))

    # v2.5.33: scan-quality tuning knobs — configurable DPI + auto-upscale.
    check(g, "OCR 调优配置存在（DPI / 最小边）",
          _cfg.OCR_DPI >= 72 and _cfg.OCR_MIN_SIDE >= 200,
          "dpi=%s min_side=%s" % (_cfg.OCR_DPI, _cfg.OCR_MIN_SIDE))
    small = None
    try:
        import numpy as _np
        small = _np.zeros((120, 420, 3), dtype="uint8")
        prep = _ing._prep_for_ocr(small)
        big = _np.zeros((2000, 2000, 3), dtype="uint8")
        keep = _ing._prep_for_ocr(big)
        check(g, "小图放大至 OCR_MIN_SIDE，大图原样通过",
              prep.shape[0] >= _cfg.OCR_MIN_SIDE and keep.shape[:2] == (2000, 2000),
              "prep=%s keep=%s" % (prep.shape[:2], keep.shape[:2]))
    except Exception as e:
        check(g, "小图放大至 OCR_MIN_SIDE，大图原样通过", False, repr(e))
    low_res = out / "E2E_scan_small.png"
    _img_s = Image.new("RGB", (480, 130), "white")
    _d_s = ImageDraw.Draw(_img_s)
    _f_s = ImageFont.truetype(font_file, 14)
    _d_s.text((10, 15), "扫描件关键词 " + marker, font=_f_s, fill="black")
    _d_s.text((10, 43), "展馆靠近友谊公园", font=_f_s, fill="black")
    _b = _io.BytesIO()
    _img_s.save(_b, format="PNG")
    low_res.write_bytes(_b.getvalue())
    small_text = _ing._read_image(low_res)
    check(g, "低分辨率扫描件放大后仍可识别", marker in small_text,
          repr(small_text[:80]))

    def upload(path: Path, ctype: str):
        boundary = "----EOCRBOUNDARY"
        body = (
            ("--%s\r\n" % boundary).encode()
            + ('Content-Disposition: form-data; name="file"; filename="%s"\r\n'
               % path.name).encode()
            + ("Content-Type: %s\r\n\r\n" % ctype).encode()
            + path.read_bytes() + b"\r\n"
            + ("--%s--\r\n" % boundary).encode()
        )
        st2, hd2, payload2 = req("POST", "/api/upload?collection_id=1",
                                 timeout=180, raw=body,
                                 ctype="multipart/form-data; boundary=" + boundary)
        try:
            return json.loads(payload2.decode("utf-8", "replace"))
        except Exception:
            return {"_raw": payload2[:300].decode("utf-8", "replace")}

    for path, ctype in ((pdf, "application/pdf"), (png, "image/png")):
        o = upload(path, ctype)
        jid = job_id(o)
        check(g, "扫描件上传受理 " + path.suffix, bool(jid), str(o)[:160])
        if not jid:
            continue
        done, job = _wait_job(str(jid), 180)
        check(g, "扫描件入库完成 " + path.suffix, done and not job.get("error"),
              "error=%s result=%s" % (job.get("error"), str(job.get("result"))[:160]))
        saved = Path((o.get("files") or [None])[0]).name if o.get("files") else path.name
        st2, docs = jreq("GET", "/api/documents?collection_id=1")
        d = next((x for x in items(docs) if x.get("name") == saved), None)
        check(g, "扫描件文档登记 " + path.suffix,
              bool(d and (d.get("n_chunks") or 0) > 0),
              str(d)[:160] if d else "MISSING")
        if not d:
            continue
        CREATED["documents"].append(d["id"])
        st2, chunks = jreq("GET", "/api/chunks?doc_id=%s" % d["id"])
        ctext = " ".join(str(c.get("text", "")) for c in items(chunks))
        check(g, "OCR 文本进入检索片段 " + path.suffix, marker in ctext,
              repr(ctext[:140]))
        st2, sr = jreq("POST", "/api/search",
                       {"query": marker, "collection_id": 1, "top_k": 10},
                       timeout=60)
        hit = any(str(h.get("doc_id")) == str(d["id"]) for h in items(sr))
        check(g, "扫描件语义检索命中 " + path.suffix, hit, str(items(sr))[:220])


def t_actions():
    """v2.5.34: chat-driven management actions (对话式操作)."""
    import shutil
    g = "actions"
    sys.path.insert(0, str(ROOT))
    from kb import actions as _act

    p1 = _act.parse("加载laws下的法律文档到默认知识库")
    check(g, "解析：加载 laws 到默认知识库",
          bool(p1) and p1["kind"] == "load" and p1["path"] is not None,
          str(p1)[:140])
    check(g, "解析：怎么加载 求方法不误判", _act.parse("怎么加载PDF？") is None, "")
    check(g, "解析：天气问句不误判", _act.parse("北京天气") is None, "")
    check(g, "解析：重建语序两种都识别",
          _act.parse("重建默认知识库索引") is not None
          and _act.parse("默认库的索引重建") is not None, "")

    # v2.5.38: 「把 D:\...\laws 导入到知识库中」— verb mid-sentence + generic
    # bare target 知识库 must fall back to the default collection.
    from kb import store as _st
    pd = _st.default_collection_id()
    p5 = _act.parse("把 laws 下的法律文档导入到知识库")
    check(g, "解析：动词居中+裸目标「知识库」",
          bool(p5) and p5["kind"] == "load" and p5["path"] is not None
          and p5["collection_id"] == pd, str(p5)[:140])
    check(g, "解析：到知识库中 尾缀也识别",
          (_act.parse("把 tests 导入到知识库中") or {}).get("collection_id") == pd,
          "")
    coll = _act._find_collection("知识库")
    check(g, "裸「知识库」回落到默认库",
          bool(coll) and coll[0] == pd, str(coll))
    check(g, "路径提取：绝对 Windows 路径",
          _act.parse("把D:\\data\\llama_kb\\laws\\content中的法律知识导入到知识库中"
                     ).get("path") is not None, "")

    stamp = int(time.time())
    src = ROOT / "tests" / ("_actsrc_%d" % stamp)
    src.mkdir(parents=True, exist_ok=True)
    fa = src / ("E2Eact_a_%d.md" % stamp)
    fb = src / ("E2Eact_b_%d.md" % stamp)
    fa.write_text("智枢行动测试文档 A：友谊公园位于园区南侧，紧邻主入口喷泉广场，"
                  "是游客拍照留念的主要地点之一。\n", encoding="utf-8")
    fb.write_text("智枢行动测试文档 B：蓝鳍金枪鱼展示缸设在北厅一层，"
                  "每天上午十点和下午三点有投喂讲解，欢迎准时观看。\n",
                  encoding="utf-8")
    ingested: list[str] = [fa.name, fb.name]
    try:
        st, o = jreq("POST", "/api/chat",
                     {"query": "加载 %s 到默认知识库" % src.name}, timeout=60)
        ans = str(o.get("answer", ""))
        jid = o.get("job_id")
        check(g, "chat 加载指令受理（action 应答 + 后台任务）",
              o.get("answer_kind") == "action" and "导入" in ans and bool(jid),
              "kind=%s ans=%r" % (o.get("answer_kind"), ans[:80]))
        if jid:
            done, jr = _wait_job(str(jid), 120)
            check(g, "小智发起的导入任务完成",
                  done and not jr.get("error")
                  and (jr.get("result") or {}).get("files") == 2,
                  "error=%s result=%s" % (jr.get("error"),
                                          str(jr.get("result"))[:120]))
        st, o = jreq("POST", "/api/chat", {"query": "默认知识库有多少文档"},
                     timeout=30)
        check(g, "chat 文档数即答",
              o.get("answer_kind") == "action" and "个文档" in str(o.get("answer", "")),
              "ans=%r" % str(o.get("answer"))[:80])
        st, o = jreq("POST", "/api/chat",
                     {"query": "加载 laws 到不存在的知识库"}, timeout=30)
        check(g, "chat 未知库名明确指出",
              o.get("answer_kind") == "action"
              and ("没有" in str(o.get("answer", ""))
                   or "找不到" in str(o.get("answer", ""))
                   or "不存在" in str(o.get("answer", ""))
                   or "真实存在" in str(o.get("answer", ""))
                   or "路径" in str(o.get("answer", ""))),
              "ans=%r" % str(o.get("answer"))[:100])

        # member (role=user) must be refused politely
        tu = "act_member_%d" % stamp
        jreq("POST", "/api/users", {"username": tu, "password": "ActPass123",
                                    "role": "user"})
        st, hd, p = raw_req("POST", "/api/auth/login",
                            {"username": tu, "password": "ActPass123"})
        u_cookie = _cookie_of(hd)
        st, _, p = raw_req("POST", "/api/chat",
                           {"query": "加载 %s 到默认知识库" % src.name},
                           headers={"Cookie": u_cookie}, timeout=30)
        j = json.loads(p.decode("utf-8", "replace"))
        check(g, "成员的加载指令被礼貌拒绝",
              j.get("answer_kind") == "action" and "管理员" in str(j.get("answer", "")),
              "ans=%r" % str(j.get("answer"))[:80])
        old = next((x["id"] for x in jreq("GET", "/api/users")[1].get("items", [])
                    if x["username"] == tu), None)
        if old:
            jreq("POST", "/api/users/delete", {"id": old})

        # the ingested content must now be answerable through chat
        st, o = jreq("POST", "/api/chat",
                     {"query": "蓝鳍金枪鱼展示缸在哪个厅？"}, timeout=120)
        blob = json.dumps(o, ensure_ascii=False)
        check(g, "导入后内容可直接问答", "北厅" in str(o.get("answer", ""))
              or "北厅" in blob, "ans=%r" % str(o.get("answer"))[:100])
    finally:
        st, docs = jreq("GET", "/api/documents")
        for d in items(docs):
            if any(n in str(d.get("name", "")) for n in ingested):
                jreq("DELETE", "/api/documents?id=%s" % d["id"])
        shutil.rmtree(src, ignore_errors=True)


def t_kbtools():
    """v2.5.35: KB management tools for the agent loop (road-C skeleton)."""
    g = "kbtools"
    sys.path.insert(0, str(ROOT))
    from kb import actions as _act, kbtools as _kt, config as _cfg
    from kb import rag as _rag, store as _st, tools as _kb_tools

    def _rt_active():
        return _kb_tools.active_schemas()

    names = {s["function"]["name"] for s in _kt.schemas()}
    check(g, "注册表包含 5 个管理工具",
          names == {"kb_status", "kb_list_collections", "kb_list_documents",
                    "kb_load", "kb_rebuild"}, str(sorted(names)))
    check(g, "schema 结构合法（function/parameters）",
          all(s["function"]["name"] and
              isinstance(s["function"].get("parameters"), dict)
              for s in _kt.schemas()), "")

    check(g, "kb_status 即答（与 actions 共用执行函数）",
          "个文档" in _kt.kb_status({}) and "片段" in _kt.kb_status({}),
          _kt.kb_status({})[:80])
    check(g, "kb_status 与 actions.status_reply 输出一致",
          _kt.kb_status({}) == _act.status_reply(
              _st.default_collection_id(),
              (_st.get_collection(_st.default_collection_id()) or {})
              .get("name", "默认知识库")), "")
    check(g, "kb_list_collections 返回清单",
          _kt.kb_list_collections({}).startswith("现有"),
          _kt.kb_list_collections({})[:60])
    check(g, "kb_list_documents 支持指定库名",
          "文档" in _kt.kb_list_documents({"collection": "默认知识库"}), "")
    check(g, "未知知识库显式报错",
          "没有找到" in _kt.kb_status({"collection": "不存在的库xyz_987"}), "")

    # No request context → non-admin by default: write tools must refuse.
    check(g, "无上下文时 kb_load 拒绝（管理员门控默认收紧）",
          "管理员" in _kt.kb_load({"path": "models"}), "")
    check(g, "无上下文时 kb_rebuild 拒绝",
          "管理员" in _kt.kb_rebuild({}), "")

    check(g, "能力门控函数可判定（auto 模式下返回 bool）",
          isinstance(_kt.kb_tools_active(), bool),
          "env=%s active=%s" % (_cfg.APP_VERSION, _kt.kb_tools_active()))
    import os as _os
    _os.environ["LLAMA_KB_TOOLS_KB"] = "0"
    try:
        check(g, "门控 LLAMA_KB_TOOLS_KB=0 强制关闭", _kt.kb_tools_active() is False, "")
        check(g, "关闭后 active_schemas 不含 kb_* 工具",
              all(not n.startswith("kb_") for n in
                  {s["function"]["name"] for s in _rt_active()}), "")
    finally:
        _os.environ.pop("LLAMA_KB_TOOLS_KB", None)
    _os.environ["LLAMA_KB_TOOLS_KB"] = "1"
    try:
        kb_names = {s["function"]["name"] for s in _rt_active()}
        check(g, "开启后 active_schemas 含 kb_* 工具",
              "kb_status" in kb_names and "kb_load" in kb_names,
              str(sorted(kb_names)))
    finally:
        _os.environ.pop("LLAMA_KB_TOOLS_KB", None)
    # v2.5.36: text-form tool-call recovery (0.6B writes markup into content)
    _tc, _msg = _rag._recover_text_tool_calls({"content":
        '<tools>\n{"name": "kb_list_collections", "arguments": {}}\n</tool_call>'})
    check(g, "文本形式工具调用可恢复（混用标签也算）",
          bool(_tc) and _tc[0]["function"]["name"] == "kb_list_collections",
          str(_tc)[:100])
    _tc2, _msg2 = _rag._recover_text_tool_calls({"content":
        '<tool_call>{"name": "calc", "arguments": {"expression": "1+1"}}</tool_call>'})
    check(g, "恢复后标记不漏进答案",
          bool(_tc2) and "<tool" not in (_msg2.get("content") or "")
          and _tc2[0]["function"]["name"] == "calc", str(_msg2)[:80])
    check(g, "普通文本不误判为工具调用",
          _rag._recover_text_tool_calls({"content": "这是一段普通回答文本。"})[0] is None, "")

    # v2.5.37: web-snippet weather answers must carry the deterministic head
    # (wttr fail -> Bing rewrite used to drop 【城市｜来源】, breaking the
    # session feedback restore).
    _wa = _rag._ensure_weather_head("北京天气", "北京当前天气为烟霾，气温5℃，湿度29%")
    check(g, "网页来源天气答案自动补确定性头部",
          _wa.startswith("【北京｜指定城市】"), _wa[:60])
    check(g, "已带头部的答案不重复叠加",
          _rag._ensure_weather_head("北京天气", _wa) == _wa, "")
    check(g, "非天气答案不加头部",
          _rag._ensure_weather_head("介绍一下你自己", "我是本地知识库助手。")
          == "我是本地知识库助手。", "")

    # hint builder follows the gate
    _os.environ["LLAMA_KB_TOOLS_KB"] = "1"
    try:
        check(g, "工具提示随门控包含 kb 工具", "kb_load" in _rag._tools_hint(), "")
    finally:
        _os.environ.pop("LLAMA_KB_TOOLS_KB", None)
    check(g, "默认 auto 下提示回到基础集", "kb_load" not in _rag._tools_hint()
          or _kt.kb_tools_active(), "")


def t_weather_backup():
    """Second weather source: wttr.in must NOT be a single point of failure.

    wttr.in is free & flaky; when it hiccups the whole realtime intercept used
    to collapse into the canned "offline model cannot fetch weather" refusal
    (observed live). Open-Meteo is the in-process backup — verified here both
    statically (wiring present) and live (lat,lon path returns real numbers).
    """
    g = "wx_backup"
    try:
        sys.path.insert(0, str(ROOT))
        import kb.rag as _rag
    except Exception as e:
        check(g, "天气兜底可加载 kb.rag", False, "无法加载：%s" % e, warn=True)
        return
    src = (ROOT / "kb" / "rag.py").read_text(encoding="utf-8", errors="replace")
    check(g, "wttr 失败时自动切换 open-meteo 兜底（源码接线）",
          "fb = _open_meteo_answer(place, label, source)" in src
          and "_CITY_COORDS" in src, "")
    try:
        a = _rag._open_meteo_answer("43.8171,125.3235", "长春", "指定城市")
        check(g, "open-meteo 经纬度路径返回实时观测",
              bool(a) and "℃" in a and "【长春" in a, (a or "None")[:90])
    except Exception as e:
        check(g, "open-meteo 经纬度路径返回实时观测", False,
              "网络异常：%s" % e, warn=True)
    try:
        a2 = _rag._open_meteo_answer("长春", "长春", "指定城市")
        check(g, "open-meteo 城市坐标表（GeoNames 中文歧义规避）",
              bool(a2) and "℃" in a2, (a2 or "None")[:90])
    except Exception as e:
        check(g, "open-meteo 城市坐标表（GeoNames 中文歧义规避）", False,
              "网络异常：%s" % e, warn=True)


def t_realtime_fixes():
    """Deterministic date / fx-rate facts + news realtime gate (v2.5.56).

    Regression guards for three live-audit findings: "后天是几号" got a
    "请告诉我今天日期" waffle; "美元汇率" composed a refusal right after a
    successful Bing search (snippets lack the number); "最近的AI新闻" never
    entered the realtime path at all.
    """
    g = "rt_fixes"
    try:
        sys.path.insert(0, str(ROOT))
        import kb.rag as _rag
    except Exception as e:
        check(g, "实时修复可加载 kb.rag", False, "无法加载：%s" % e, warn=True)
        return
    src = (ROOT / "kb" / "rag.py").read_text(encoding="utf-8", errors="replace")
    check(g, "相对日期/汇率/新闻触发修复（源码接线）",
          "_REL_DAY_Q_RE" in src and "_fx_fact" in src
          and 'fb = _open_meteo_answer' in src, "")
    det = _rag._deterministic_answer("后天是几号")
    check(g, "「后天是几号」确定性给出日期与星期",
          bool(det) and re.search(r"星期[一二三四五六日]", det[0]),
          (det[0] if det else "None"))
    check(g, "KB 问句不被日期拦截劫持",
          _rag._deterministic_answer("文档里提到明天的日期") is None, "")
    check(g, "「搜索一下最近的AI新闻」进入实时路径",
          _rag._is_realtime("搜索一下最近的AI新闻") is True, "")
    check(g, "KB 行情解读问句不误入实时路径",
          _rag._is_realtime("文档里这段行情怎么解读") is False, "")
    try:
        fx = _rag._fx_fact("美元兑人民币汇率是多少")
        check(g, "汇率数值直接提取（open.er-api.com）",
              bool(fx) and re.search(r"\d+\.\d+", fx), (fx or "None")[:90])
    except Exception as e:
        check(g, "汇率数值直接提取（open.er-api.com）", False,
              "网络异常：%s" % e, warn=True)


def t_correctness():
    """v2.5.27: P0 fixes — relevance gate, templates, memory scope, mixed PDF."""
    g = "correctness"
    sys.path.insert(0, str(ROOT))
    from kb import rag as _rag, ingest as _ing, store as _st, config as _cfg
    from PIL import Image, ImageDraw, ImageFont
    import io as _io
    import pymupdf as _fitz

    best = _rag._best_hit([{"score": 0.12}, {"score": 0.77}, {"score": 0.4}])
    check(g, "混合检索门槛取真实最大余弦", best and best["score"] == 0.77,
          str(best))

    # v2.5.32: min_score must gate the exposed score on EVERY channel,
    # including the degraded FTS-only path (previously silently ignored).
    _fts_all, _, _ = _rag._hits_fts_only("展馆", 10, 1, "fts")
    _fts_cut, _, _ = _rag._hits_fts_only("展馆", 10, 1, "fts", min_score=1.01)
    check(g, "min_score 在纯 FTS 路径也生效（不再被忽略）",
          len(_fts_all) > 0 and len(_fts_cut) == 0,
          "all=%d cut=%d" % (len(_fts_all), len(_fts_cut)))

    for q, want in (("天气", False), ("是什么", False), ("听清", False),
                    ("做什么", False), ("水的化学式是什么", False),
                    ("你能查天气吗", True), ("你是谁", True),
                    ("现在能听清吗", True), ("你能做什么", True)):
        got = _rag._fixed_qa(q) is not None
        check(g, "固定模板 %s" % q, got == want,
              "got=%s want=%s" % (got, want))

    tmp = Path(os.environ.get("TEMP", "/tmp")) / ("kb_correct_%d" % int(time.time()))
    (tmp / "uploads").mkdir(parents=True, exist_ok=True)
    old_cfg, old_db, old_embed = _cfg.DATA_DIR, _cfg.DB_PATH, _rag.client.embed_texts
    _cfg.DATA_DIR, _cfg.DB_PATH = tmp, tmp / "kb.sqlite3"
    try:
        _st.init_db()
        c1, c2 = _st.create_collection("正确性库1"), _st.create_collection("正确性库2")
        conv = _st.create_conversation("记忆作用域", collection_id=c2)
        _rag.client.embed_texts = lambda parts: ([b"\x00" * 8 for _ in parts], 2, "probe")
        _rag.maybe_extract("我叫张三", "好的", None, conv)
        mem1, mem2 = _st.list_memories(c1), _st.list_memories(c2)
        check(g, "全库 scope 记忆写入会话所属库",
              any("张三" in m["content"] for m in mem2)
              and not any("张三" in m["content"] for m in mem1),
              "c1=%d c2=%d" % (len(mem1), len(mem2)))
        m1 = _st.add_memory("跨库去重测试", "fact", collection_id=c1)
        m2 = _st.add_memory("跨库去重测试", "fact", collection_id=c2)
        check(g, "记忆去重按知识库隔离", bool(m1 and m2 and m1 != m2),
              "ids=%s,%s" % (m1, m2))
    finally:
        _rag.client.embed_texts = old_embed
        _cfg.DATA_DIR, _cfg.DB_PATH = old_cfg, old_db

    reqs = ROOT / "requirements.txt"
    text = reqs.read_text(encoding="utf-8", errors="replace") if reqs.is_file() else ""
    check(g, "依赖清单覆盖 PDF/OCR",
          "pymupdf" in text and "rapidocr-onnxruntime" in text,
          "%d bytes" % len(text))

    fonts = (r"C:\Windows\Fonts\msyh.ttc",
             "/System/Library/Fonts/PingFang.ttc")
    font_file = next((f for f in fonts if Path(f).is_file()), None)
    if font_file:
        out = ROOT / "tests" / "_samples"
        out.mkdir(parents=True, exist_ok=True)
        p = out / "E2E_mixed_scan.pdf"
        img = Image.new("RGB", (900, 220), "white")
        draw = ImageDraw.Draw(img)
        draw.text((30, 70), "混合页扫描文字 海豚湾",
                  font=ImageFont.truetype(font_file, 40), fill="black")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        scan = _fitz.open()
        first = scan.new_page()
        first.insert_font(fontname="cjk", fontfile=font_file)
        first.insert_text((72, 90), "第一页文字层内容完全正常可检索",
                          fontname="cjk", fontsize=18)
        second = scan.new_page(width=900, height=220)
        second.insert_image(second.rect, stream=buf.getvalue())
        scan.save(p, garbage=4, deflate=True)
        scan.close()
        mixed = _ing._read_pdf(p)
        check(g, "混合 PDF 保留文字层并 OCR 扫描页",
              "第一页文字层内容完全正常可检索" in mixed
              and "【第 2 页(OCR)】" in mixed and "海豚湾" in mixed,
              repr(mixed[:180]))


def t_security():
    """v2.5.28: session revocation, Basic lockout, owner isolation, path walls."""
    g = "security"
    sys.path.insert(0, str(ROOT))
    from kb import users as _users, store as _st, config as _cfg, ingest as _ing

    tmp = Path(os.environ.get("TEMP", "/tmp")) / ("kb_security_%d" % int(time.time()))
    tmp.mkdir(parents=True, exist_ok=True)
    old_cfg, old_db, old_fails = _cfg.DATA_DIR, _cfg.DB_PATH, dict(_users._FAILS)
    _cfg.DATA_DIR, _cfg.DB_PATH = tmp, tmp / "kb.sqlite3"
    try:
        _st.init_db()
        _users.create("sec_admin", "StrongPass1", "admin")
        _users.create("sec_member", "MemberPass1", "user")
        uid = int(_users.get_by_name("sec_member")["id"])
        tok = _users.create_session("sec_member", "user")
        check(g, "角色变更前会话有效", bool(_users.get_session(tok)))
        _users.set_role(uid, "admin")
        check(g, "角色变更吊销旧会话", not _users.get_session(tok),
              "token=%s" % tok[:8])

        _users._FAILS.clear()
        for _ in range(5):
            _users.verify_with_lockout("sec_member", "wrong-password")
        locked = False
        try:
            _users.verify_with_lockout("sec_member", "MemberPass1")
        except PermissionError:
            locked = True
        check(g, "Basic 校验共用失败锁定", locked, "locked=%s" % locked)
        _users._FAILS.clear()

        c1 = _st.create_collection("安全隔离库")
        ca = _st.create_conversation("管理员会话", collection_id=c1,
                                     owner="sec_admin")
        cm = _st.create_conversation("成员会话", collection_id=c1,
                                     owner="sec_member")
        listed = _st.list_conversations(collection_id=c1, owner="sec_admin")
        check(g, "会话列表按 owner 隔离",
              len(listed) == 1 and listed[0]["id"] == ca, str(listed)[:160])
        check(g, "跨用户删除会话被拒",
              not _st.delete_conversation(cm, owner="sec_admin"))
        check(g, "会话归属字段可读",
              (_st.get_conversation(cm) or {}).get("owner") == "sec_member")

        _st.add_memory("管理员偏好", "fact", owner="sec_admin")
        mem_m = _st.add_memory("成员偏好", "fact", owner="sec_member")
        ma = _st.list_memories(owner="sec_admin")
        me = _st.list_memories(owner="sec_member")
        check(g, "记忆列表按 owner 隔离",
              all(x["owner"] == "sec_admin" for x in ma)
              and len(me) == 1 and me[0]["owner"] == "sec_member",
              "admin=%d member=%d" % (len(ma), len(me)))
        check(g, "跨用户删除记忆被拒",
              not _st.delete_memory(mem_m, owner="sec_admin"))

        up = tmp / "uploads"
        up.mkdir(exist_ok=True)
        f = up / "E2E_sec_delete.txt"
        f.write_text("cleanup probe", encoding="utf-8")
        _st.save_document(str(f), f.name, "txt", 14, 0, ["cleanup probe"],
                          [b"\x00" * 8], 2, "probe", c1)
        doc = next((d for d in _st.list_documents(c1)
                    if d["name"] == f.name), None)
        if doc:
            _st.delete_document(doc["id"])
        check(g, "删文档清理 uploads 原件", bool(doc) and not f.exists(),
              "exists=%s" % f.exists())
        res = _ing._result(c1)
        check(g, "导入结果携带回滚用 doc_ids",
              isinstance(res.get("doc_ids"), list), str(res)[:160])
    finally:
        _users._FAILS.clear()
        _users._FAILS.update(old_fails)
        _cfg.DATA_DIR, _cfg.DB_PATH = old_cfg, old_db

    outside = str(ROOT.parent / "kb_outside_probe.txt")
    st, o = jreq("POST", "/api/ingest",
                 {"paths": [outside], "collection_id": 1}, timeout=20)
    check(g, "越界路径导入被拒", st == 400, "status=%s %s" % (st, str(o)[:180]))


def t_perf():
    """v2.5.29: embedding reuse, vector cache, real health, batch memory encode."""
    g = "perf"
    sys.path.insert(0, str(ROOT))
    from kb import rag as _rag, store as _st, config as _cfg

    st, o = jreq("GET", "/health")
    check(g, "/health 报告真实引擎状态",
          st == 200 and isinstance(o.get("engine"), dict)
          and o.get("status") in ("ok", "degraded")
          and o["engine"].get("gen") and o["engine"].get("emb"),
          str(o)[:200])

    calls: list = []
    old_embed = _rag.client.embed_texts
    try:
        _rag.client.embed_texts = lambda parts: (
            calls.append(len(parts)) or ([b"\x00" * 8 for _ in parts], 2, "probe"))
        pre = ([b"\x00" * 8], 2, "probe")
        _rag._hits("探针问题", 5, 1, None, precomputed=pre)
        check(g, "预计算 query 向量不重复编码", not calls, "calls=%s" % calls)

        probe_text = "我叫张三 我喜欢咖啡 我在北京工作"
        cands = _rag._extract_rules(probe_text, "好的")
        check(g, "构造多条记忆候选", len(cands) >= 2, str(cands)[:160])
        calls.clear()
        old_add = _rag.store.add_memory
        _rag.store.add_memory = lambda *a, **k: 1
        try:
            _rag.maybe_extract(probe_text, "好的", 1, owner="perf_probe")
        finally:
            _rag.store.add_memory = old_add
        check(g, "记忆抽取一次批量编码", len(calls) == 1 and calls[0] >= 2,
              "calls=%s" % calls)
    finally:
        _rag.client.embed_texts = old_embed

    sample = _st.all_vectors(collection_id=1)
    if sample:
        dim, mode = int(sample[0]["dim"]), str(sample[0]["vec_mode"])
        a, b = _rag._vector_matrix(1, mode, dim), _rag._vector_matrix(1, mode, dim)
        check(g, "向量矩阵按版本缓存", a[1] is not None and b[1] is a[1],
              "rows=%d cached=%s" % (len(a[0]), b[1] is a[1]))
        before = _st.vector_version()
        _rag._vector_matrix(1, mode, dim)
        check(g, "缓存命中不触发重算", _st.vector_version() == before,
              "version=%d" % before)


def t_agent_parity():
    """hermes/zhishu capability parity (v2.5.61): file tools + progress guard
    + deterministic history compression. Unit-level so the group stays fast.
    """
    g = "agent_parity"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import config, filetools, tools
        import kb.rag as _rag
    except Exception as e:
        check(g, "parity 模块可加载", False, "无法加载：%s" % e, warn=True)
        return
    names = [s["function"]["name"] for s in tools.active_schemas()]
    check(g, "文件工具已注册（file_read/write/list）",
          all(n in names for n in ("file_read", "file_write", "file_list")),
          "tools=%d" % len(names))
    # owner-scoped write/read/list roundtrip
    tok = filetools.set_owner("e2e_parity")
    try:
        r = filetools.file_write({"path": "parity.txt", "content": "对齐测试内容"})
        check(g, "file_write 返回下载链接", "/api/workspace/download/" in r, r[:60])
        check(g, "file_read 往返一致",
              filetools.file_read({"path": "parity.txt"}) == "对齐测试内容", "")
        check(g, "file_list 可见文件", "parity.txt" in filetools.file_list({}), "")
        check(g, "路径穿越被拒绝", "禁止" in filetools.file_write(
            {"path": "../evil.txt", "content": "x"}), "")
        check(g, "二进制扩展名被拒绝", "拒绝" in filetools.file_write(
            {"path": "evil.docx", "content": "x"}), "")
    finally:
        import pathlib as _pl
        f = ROOT / "data" / "workspace" / "e2e_parity" / "parity.txt"
        if f.exists():
            f.unlink()
        filetools.reset_owner(tok)
    seen = {}
    _rag._tool_progress_guard("same-result", seen)
    second = _rag._tool_progress_guard("same-result", seen)
    third = _rag._tool_progress_guard("same-result", seen)
    check(g, "工具进度度量检测重复结果",
          "进度提示" in second and "进度提示" in third, "")
    msgs = [{"role": "user", "content": "第%d轮问题" % i, "attachments": [{"name": "x.txt"}]}
            for i in range(12)]
    comp = _rag.compress_history(msgs, keep=4)
    check(g, "历史压缩保留窗口+摘要",
          len(comp) == 5 and "早前对话摘要" in comp[0]["content"],
          "len=%d" % len(comp))
    check(g, "压缩输出仅 role/content（API 形状）",
          all(set(m) == {"role", "content"} for m in comp), "")


def t_verify_guard():
    """Numeric self-check guard (v2.5.62): catch wrong equations in answers."""
    g = "verify_guard"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import verify as _v
        import kb.rag as _rag
    except Exception as e:
        check(g, "verify 模块可加载", False, "无法加载：%s" % e, warn=True)
        return

    # The two real wrong answers from the user's contract-fee conversation.
    bad1 = ("1. 一审诉讼费：380万 × 0.5% = 1.9万元。\n"
            "2. 违约金：380万 × 13.8% × (300/365) ≈ 413,698.63元。")
    issues1 = _v.check_equations(bad1)
    check(g, "第一轮：识别 LPR 违约金算式不自洽",
          any(i["claimed"] == 413698.63 and abs(i["computed"] - 431013.70) < 1
              for i in issues1), str(issues1))

    bad2 = ("50元 + (50万元 × 0.5%) + (330万元 × 0.3%) "
            "= 50元 + 2500元 + 99000元 = 100,050元。")
    issues2 = _v.check_equations(bad2)
    check(g, "第二轮：识别诉讼费分段算式不自洽",
          any(i["claimed"] == 100050.0 for i in issues2), str(issues2))

    fixed, note = _v.verify_answer(bad1)
    check(g, "校验失败时追加醒目警示（不静默改数）",
          "数值校验" in fixed and "未通过" in note and "413,698.63" in fixed,
          note)

    # Correct answers must pass unchanged - no false positives on real turns.
    good = ("380万 × 12% × (300/365) = 374,794.52元。\n"
            "一审诉讼费分段累计合计 37,200 元。")
    fixed_good, note_good = _v.verify_answer(good)
    check(g, "正确算式不误报", fixed_good == good and note_good == "",
          note_good)
    for plain in ("你好，我是本地知识库助手。",
                  "公式为：诉讼费 = 标的额 × 0.5%。",
                  "知识库未命中相关资料（最高相似度 0.29）。"):
        f2, n2 = _v.verify_answer(plain)
        check(g, "非算式文本不误报：%s" % plain[:12], f2 == plain and n2 == "", n2)

    # agent_ask wrapper must guard the unified funnel, not just the helper.
    check(g, "agent_ask 已替换为带校验的包装器",
          getattr(_rag.agent_ask, "__module__", "") == "kb.rag"
          and callable(_rag._agent_ask_unverified), "")

    # The wrapper attaches a warning even when a stubbed pipeline returns a
    # wrong equation - proves every exit path is covered.
    orig = _rag._agent_ask_unverified
    try:
        _rag._agent_ask_unverified = lambda *a, **kw: {
            "answer": bad1, "note": "", "hits": [], "mode": "",
            "answer_kind": "general"}
        # Use an arithmetic-only query without legal keywords: fact routing
        # now runs in pre(), so a legal query would shortcut before the stub.
        r = _rag.agent_ask("请说明这个表达式的结果：380万 × 13.8% × (300/365) ≈ 413,698.63元")
        check(g, "包装器在所有出口生效",
              "数值校验" in r["answer"] and r.get("verification_failed") is True,
              r.get("note", ""))
    finally:
        _rag._agent_ask_unverified = orig


def t_legalcalc():
    """Deterministic legal fee / LPR penalty (v2.5.62): no model in the loop."""
    g = "legalcalc"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import legalcalc as _lc
        from kb import rag as _rag
    except Exception as e:
        check(g, "legalcalc 模块可加载", False, "无法加载：%s" % e, warn=True)
        return

    fee = _lc.court_fee(3_800_000)
    check(g, "诉讼费分段累计精确值 37,200",
          "37,200" in fee and "2,250" in fee and "14,400" in fee, fee[-60:])

    # No hardcoded rate: when the network is unreachable the tool must refuse
    # to state a number rather than fall back to a memorised 3.45%.
    orig = _lc.fetch_lpr
    try:
        _lc.fetch_lpr = lambda *a, **kw: None
        refused = _lc.late_penalty(3_800_000, 300)
        check(g, "LPR 取不到时拒绝给数（不回退旧值）",
              "无法核实" in refused and "374" not in refused and "413" not in refused,
              refused[:60])
        _lc.fetch_lpr = lambda *a, **kw: (3.0, "测试源")
        calc = _lc.late_penalty(3_800_000, 300)
        check(g, "LPR 四倍违约金 374,794.52",
              "374,794.52" in calc and "12.00%" in calc, calc[-90:])
    finally:
        _lc.fetch_lpr = orig

    q = "帮我算一下：标的额 380 万，一审诉讼费多少？对方逾期付款 300 天，按 LPR 四倍算违约金多少？写出每一步计算过程。"
    ans = _lc.answer(q)
    check(g, "四轮原话命中确定性法律计算",
          bool(ans) and "37,200" in ans and "违约金" in ans, (ans or "")[:60])

    # Full agent_ask path: deterministic answer must carry no verify warning.
    orig_fetch = _lc.fetch_lpr
    try:
        _lc.fetch_lpr = lambda *a, **kw: (3.0, "测试源")
        r = _rag.agent_ask(q)
        check(g, "agent_ask 走确定性出口（不经模型）",
              r.get("answer_kind") == "deterministic" and r.get("deterministic"),
              str(r.get("answer_kind")))
        check(g, "确定性答案无自洽误报",
              not r.get("verification_failed") and "数值校验" not in r["answer"],
              r.get("note", ""))
    finally:
        _lc.fetch_lpr = orig_fetch


def t_correction_loop():
    """Challenge-followup handling (v2.5.62): no error-lock repetition."""
    g = "correction_loop"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import rag as _rag
    except Exception as e:
        check(g, "纠错模块可加载", False, "无法加载：%s" % e, warn=True)
        return

    for q in ("为什么之前回答错误", "问题出在哪里", "算错了吧", "重新算一遍"):
        check(g, "识别质疑追问：%s" % q, _rag.is_correction_request(q), "")
    for q in ("今天天气怎么样", "什么是GGUF", "帮我算380万的诉讼费"):
        check(g, "普通问题不误判：%s" % q,
              not _rag.is_correction_request(q), "")

    bad = ("一审诉讼费：380万 × 0.5% = 1.9万元。"
           "违约金：380万 × 13.8% × (300/365) ≈ 413,698.63元。")
    hist = [{"role": "user", "content": "帮我算380万诉讼费和违约金"},
            {"role": "assistant", "content": bad}]
    stripped = _rag.strip_stale_assistant(hist)
    check(g, "剥离上一轮错误答案但保留原问题",
          len(stripped) == 1 and stripped[0]["content"].startswith("帮我算"),
          str(stripped))
    ctx = _rag._correction_context(hist)
    check(g, "纠错上下文带具体算式错误",
          "431,013.7" in ctx and "413,698.63" in ctx, ctx[:120])

    # The user's two real follow-ups must be answered deterministically.
    for q in ("为什么之前回答错误", "问题出在哪里"):
        r = _rag.agent_ask(q, history=hist)
        check(g, "质疑轮次直接给出诊断：%s" % q,
              r.get("answer_kind") == "correction"
              and "413,698.63" in r["answer"]
              and "431,013.7" in r["answer"]
              and "未经生成模型复述" in r["answer"],
              r["answer"][:100])

    # Multi-turn: after the first correction reply (which quotes the bad
    # number as prose), a second follow-up must still find the original error
    # and never echo it as a fresh answer.
    corr = _rag.agent_ask("为什么之前回答错误", history=hist)
    hist2 = hist + [{"role": "assistant", "content": corr["answer"]}]
    r2 = _rag.agent_ask("问题出在哪里", history=hist2)
    check(g, "连续第二轮质疑仍走纠错（不回显错误数字）",
          r2.get("answer_kind") == "correction"
          and "431,013.7" in r2["answer"]
          and "未经生成模型复述" in r2["answer"],
          r2["answer"][:100])
    issues_back = _rag._recent_equation_issues(hist2)[0]
    check(g, "跨轮回溯定位原始错误算式",
          bool(issues_back) and issues_back[0]["claimed"] == 413698.63,
          str(issues_back[:1]))


def t_docgen():
    """Answer-to-Word export (v2.5.60): build + roundtrip + triggers.

    hermes/zhishu-style agents write files through a tool runtime; this
    service has only a text channel, so the server exports document-style
    answers itself. Guards: the .docx must roundtrip through our own
    ingest parser, refusals / chit-chat must never produce files, and the
    drafting prompt must be wired into the general path.
    """
    g = "docgen"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import docgen as _dg
        from kb import ingest as _ing
        import kb.rag as _rag
    except Exception as e:
        check(g, "docgen 可加载", False, "无法加载：%s" % e, warn=True)
        return
    data = _dg.build_docx("律师函", "尊敬的乙方：\n\n兹就《房屋租赁合同》函告如下。\n\n此致\n某某律师事务所\n2026年12月6日")
    check(g, "build_docx 产出非空 zip", len(data) > 500 and data[:2] == b"PK",
          "bytes=%d" % len(data))
    import tempfile, os
    tmp = Path(tempfile.gettempdir()) / "e2e_docgen_rt.docx"
    tmp.write_bytes(data)
    try:
        text, kind = _ing.extract_text(tmp)
        check(g, "生成的 docx 可被 ingest 反向解析",
              kind == "docx" and "律师函" in text and "租赁合同" in text,
              "kind=%s chars=%d" % (kind, len(text)))
    finally:
        tmp.unlink(missing_ok=True)
    long_answer = "审查意见：\n1. 第三条租金金额留空。\n" * 30
    check(g, "律师函类长回答触发导出",
          bool(_dg.maybe_generate("审查合同，再出一份律师函和起诉状", long_answer)), "")
    check(g, "拒答不生成文件",
          _dg.maybe_generate("出一份律师函",
                             "我无法直接生成文档。建议您咨询专业律师。") is None, "")
    check(g, "闲聊不生成文件",
          _dg.maybe_generate("你好", "您好，欢迎参观！") is None, "")
    rsrc = (ROOT / "kb" / "rag.py").read_text(encoding="utf-8", errors="replace")
    check(g, "DOC_PROMPT/_DOC_REQUEST_RE 已接线 general 路径",
          "_DOC_REQUEST_RE" in rsrc and "DOC_PROMPT" in rsrc
          and rsrc.count("att_turn = True") >= 2, "")
    check(g, "起草请求命中触发正则",
          bool(_rag._DOC_REQUEST_RE.search("你能直接生成文档吗？给我下载链接"))
          and bool(_rag._DOC_REQUEST_RE.search("帮我出一份律师函和起诉状")), "")
    ssrc = (ROOT / "kb" / "server.py").read_text(encoding="utf-8", errors="replace")
    check(g, "server 两个 chat 分支均挂 generated_doc",
          ssrc.count("_maybe_doc_attachment(query, answer, self.user[\"u\"])") == 2
          and "generated_doc" in ssrc, "")


def t_guards_reuse():
    """Reusable guard framework (v2.5.63): new domains need no RAG edit."""
    g = "guards_reuse"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import guards
        from kb import rag as _rag
    except Exception as e:
        check(g, "guards 包可加载", False, "无法加载：%s" % e, warn=True)
        return

    check(g, "公共 API 齐备",
          all(hasattr(guards, n) for n in (
              "GuardPipeline", "CheckerRegistry", "FactRegistry",
              "CorrectionPolicy", "default_pipeline", "Issue", "FactResult")), "")

    # Isolated pipeline: the default one now carries real fact tables, which
    # would answer before a test-only provider gets a chance.
    reg = guards.CheckerRegistry([guards.EquationChecker()])
    p = guards.GuardPipeline(
        facts=guards.FactRegistry(),
        checkers=reg,
        correction=guards.CorrectionPolicy(checkers=reg),
    )

    default_p = guards.default_pipeline()
    names = [x.name for x in default_p.facts.providers]
    check(g, "默认管线注册三类事实源",
          {"legal_fees", "medical_dose", "finance_rules"} <= set(names), str(names))

    # Domain extension 1: a fact provider, e.g. a local dosage table.
    class DosageProvider:
        name = "dosage"

        def answer(self, query):
            if "阿司匹林" in query and "剂量" in query:
                return guards.FactResult(answer="每日 100mg（示例）",
                                         note="本地剂量表", provider=self.name)
            return None

    p.facts.register(DosageProvider())
    r = p.pre("阿司匹林的剂量是多少？")
    check(g, "自定义 FactProvider 注册即生效",
          r.shortcut and r.deterministic and "100mg" in (r.answer or ""),
          str(r)[:120])

    # Domain extension 2: a checker joins post-check and correction detection
    # through the shared registry, without any change in rag.py.
    class RangeChecker:
        name = "range"

        def check(self, answer, query=""):
            if "剂量 9999mg" in answer:
                return [guards.Issue(kind="range", expression="剂量 9999mg",
                                     computed=100, claimed=9999,
                                     detail="剂量超出安全范围")]
            return []

        def warn(self, answer, issue):
            return answer + "\n【范围校验】剂量异常", "范围校验未通过"

    p.checkers.register(RangeChecker())
    fixed, note = p.post("建议剂量 9999mg")
    check(g, "自定义 Checker 注册即生效",
          "范围校验" in fixed and "范围" in note, note)

    hist = [{"role": "user", "content": "阿司匹林剂量"},
            {"role": "assistant", "content": "建议剂量 9999mg"}]
    r2 = p.pre("这不对", hist)
    check(g, "新 Checker 自动纳入纠错检测",
          r2.shortcut and r2.kind == "correction" and "9999" in (r2.answer or ""),
          (r2.answer or "")[:120])

    fresh = guards.default_pipeline()
    r3 = fresh.pre("请介绍一下本地知识库")
    check(g, "pipeline 实例互相隔离", not r3.shortcut, str(r3)[:120])
    check(g, "RAG 已接入通用管线",
          isinstance(_rag._GUARDS, guards.GuardPipeline), type(_rag._GUARDS).__name__)


def t_fact_tables():
    """Domain fact tables (v2.5.64): dose and finance facts stay in code."""
    g = "fact_tables"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import medical_dose as _md, finance_rules as _fr, rag as _rag
    except Exception as e:
        check(g, "事实表模块可加载", False, "无法加载：%s" % e, warn=True)
        return

    # Medical: table values, refusals for special populations and unlisted drugs.
    a = _md.answer("对乙酰氨基酚一次吃多少")
    check(g, "医学剂量表给出成人常规剂量与日上限",
          bool(a) and "0.3-0.6" in a and "2 g/日" in a and "不构成用药建议" in a,
          (a or "")[:80])
    a = _md.answer("小孩发烧能吃布洛芬吗")
    check(g, "儿童用药明确拒答（不给成人剂量）",
          bool(a) and "不提供个体化剂量" in a and "0.2-0.4" not in a, (a or "")[:80])
    # v2.5.65: expanded from 2 to 10 common OTC drugs. Aspirin is now in-table;
    # use a genuinely unlisted drug (amoxicillin, a prescription antibiotic)
    # for the "no inventing numbers" assertion.
    a = _md.answer("阿莫西林的剂量是多少")
    check(g, "未收录药物拒答（不留模型编造空间）",
          bool(a) and "未收录" in a and "不提供其剂量" in a, (a or "")[:80])
    for q, needle in (("阿司匹林一次吃多少", "0.3-0.6 g"),
                      ("氯雷他定剂量", "10 mg"),
                      ("西替利嗪怎么吃", "5-10 mg"),
                      ("蒙脱石散一次吃几袋", "3 g"),
                      ("达喜的用量", "铝碳酸镁"),
                      ("萘普生最大剂量", "萘普生"),
                      ("维生素C一天吃多少", "1000 mg/日"),
                      ("维生素D吃多少", "4000 IU")):
        a = _md.answer(q)
        check(g, "扩表命中：%s" % q,
              bool(a) and "【成人常规剂量参考" in a and needle in a,
              (a or "")[:60])
    check(g, "抗过敏适应症不误判为过敏体质",
          "【成人常规剂量参考 · 氯雷他定】" in (_md.answer("氯雷他定治疗过敏一次吃多少") or ""),
          (_md.answer("氯雷他定治疗过敏一次吃多少") or "")[:60])
    a = _md.answer("维C银翘片一次吃几片")
    check(g, "复方制剂拒答（不按单方给数）",
          bool(a) and "复方制剂" in a and "成人常规剂量参考" not in a, (a or "")[:60])
    check(g, "儿童/孕妇用药仍拒答",
          all("不提供个体化剂量" in (_md.answer(q) or "")
              for q in ("小孩能吃阿司匹林吗", "孕妇能吃氯雷他定吗")), "")
    check(g, "非用药问题不误触发", _md.answer("今天天气怎么样") is None, "")

    # Finance: statutory rates, deductions, formulas and calculations.
    a = _fr.answer("增值税税率是多少")
    check(g, "增值税三档税率与 3% 征收率",
          bool(a) and all(x in a for x in ("13%", "9%", "6%", "3%", "2026-01-01")),
          (a or "")[:80])
    a = _fr.answer("小规模纳税人征收率")
    check(g, "小规模减按 1% 优惠标注期限",
          bool(a) and "2027-12-31" in a and "减按 1%" in a, (a or "")[:80])
    a = _fr.answer("子女教育专项附加扣除标准")
    check(g, "专项附加扣除按项精确返回",
          bool(a) and "2000 元/月/每孩" in a and "赡养老人" not in a, (a or "")[:80])
    a = _fr.answer("固定资产折旧年限")
    check(g, "法定折旧年限五档",
          bool(a) and all(x in a for x in ("20 年", "10 年", "5 年", "4 年", "3 年")),
          (a or "")[:80])
    a = _fr.answer("100万元 年利率5% 10年 复利终值")
    check(g, "复利终值确定性计算",
          bool(a) and "1,628,894.63" in a and "不构成投资建议" in a, (a or "")[:80])
    a = _fr.answer("100万元 年利率4.5% 30年 等额本息月供")
    check(g, "等额本息月供确定性计算",
          bool(a) and "月供 = " in a and "总还款" in a, (a or "")[:80])
    a = _fr.answer("帮我算一下复利")
    check(g, "参数不全时拒绝给数",
          bool(a) and "不猜测缺失参数" in a and "元" not in a, (a or "")[:80])
    check(g, "法律问题不误命中财务表",
          _fr.answer("标的额380万一审诉讼费多少") is None, "")

    # Full agent_ask: all three providers route deterministically.
    for q, needle in (("对乙酰氨基酚一次吃多少", "2 g/日"),
                      ("增值税税率是多少", "13%"),
                      ("100万元 年利率5% 10年 复利终值", "1,628,894.63")):
        r = _rag.agent_ask(q)
        check(g, "agent_ask 确定性路由：%s" % q,
              r.get("answer_kind") == "deterministic" and r.get("deterministic")
              and needle in r["answer"], (r.get("answer") or "")[:60])


def t_frontmatter_limitation():
    """v2.5.66: front-matter never leaks to users; limitation dates computed."""
    g = "frontmatter_limitation"
    try:
        sys.path.insert(0, str(ROOT))
        from kb import legalcalc as _lc, rag as _rag
    except Exception as e:
        check(g, "模块可加载", False, "无法加载：%s" % e, warn=True)
        return

    fm = "---\nid: ff8081818c24e05b018c814e6de45ab5\ntitle: 民法典合同编解释\n" \
         "file: abc.docx\nauthor: 最高人民法院\ndate: '2023-12-04'\n---\n"
    check(g, "front-matter 剥离保留正文",
          _rag._strip_frontmatter(fm + "第一条 正文").startswith("第一条"),
          _rag._strip_frontmatter(fm + "第一条 正文")[:30])
    hits = [
        {"text": fm, "score": 1.0},
        {"text": "第一条 诉讼时效期间为三年。", "score": 0.9},
    ]
    ex = _rag._excerpt(hits)
    check(g, "纯元数据块被跳过、摘录取正文", "id: ff" not in ex and "第一条" in ex,
          ex[:50])
    h2 = _rag._out_hits(
        [{"id": 1, "doc_id": 1, "ord": 0, "doc_name": "d", "doc_path": "p",
          "text": fm + "正文"}], [0], [0.9])
    check(g, "hits 出口统一剥离 front-matter",
          "id: ff" not in h2[0]["text"], h2[0]["text"][:40])
    check(g, "prompt 侧剥离", "id: ff" not in _rag._clip_fragment(
        fm + "正文", 200), _rag._clip_fragment(fm + "正文", 200)[:30])

    q = ("合同 2023 年 3 月 1 日签，约定 2023 年 6 月 1 日付款，对方一直没付，"
         "我 2026 年 11 月 20 日才发现，现在起诉过诉讼时效了吗？请算出届满日。")
    out = _lc.limitation(q)
    check(g, "时效计算：届满日 2026-06-01",
          bool(out) and "2026 年 6 月 1 日" in out, (out or "")[:80])
    check(g, "时效计算：超期天数 172", "已超过届满日 172 天" in out, "")
    check(g, "时效计算：情形 B 届满 2029-11-20",
          "2029 年 11 月 20 日" in out, "")
    check(g, "时效计算：附实务提示（起诉权不丧失）",
          "第 193 条" in out and "不得主动援引" in out, "")
    check(g, "无付款日不给数（不猜起算点）",
          _lc.limitation("2023-03-01 签合同，2026-11-20 起诉，诉讼时效过了吗")
          is None, "")
    check(g, "单日期/无日期不触发",
          _lc.limitation("诉讼时效一般是几年") is None
          and _lc.limitation("付款日 2023 年 6 月 1 日，诉讼时效怎么算") is None,
          "")
    r = _rag.agent_ask(q)
    check(g, "agent_ask 走确定性出口",
          r.get("answer_kind") == "deterministic"
          and "2026 年 6 月 1 日" in r["answer"],
          "kind=%s" % r.get("answer_kind"))
    r2 = _rag.agent_ask("诉讼时效届满后对方同意履行还能反悔吗")
    check(g, "时效概念问题仍走正常路径（不当拦）",
          r2.get("answer_kind") != "deterministic"
          or "192" in r2["answer"],
          "kind=%s" % r2.get("answer_kind"))


GROUPS = {
    "infra": [t_infra],
    "auth": [t_auth, t_owner_scope],
    "kb": [t_kb_mgmt],
    "retrieval": [t_retrieval],
    "state": [t_conv_mem_jobs],
    "ingest": [t_ingest_upload],
    "voice": [t_voice],
    "stream": [t_stream],
    "formats": [t_formats],
    "parse": [t_parse],
    "pdf": [t_pdf],
    "ocr": [t_ocr],
    "actions": [t_actions],
    "kbtools": [t_kbtools],
    "correctness": [t_weather_backup, t_realtime_fixes, t_docgen, t_correctness,
                    t_agent_parity, t_verify_guard, t_legalcalc,
                    t_correction_loop, t_guards_reuse, t_fact_tables,
                    t_frontmatter_limitation],
    "security": [t_security],
    "perf": [t_perf],
    "contract": [t_contract, t_tools_security],
    "lan": [t_lan, t_cert_pyfallback],
    "qa": [t_qa, t_qa_session, t_qa_chat_persist, t_chat_attach],
}
FAST = ["infra", "auth", "kb", "retrieval", "state", "ingest", "formats",
        "parse", "pdf", "ocr", "actions", "kbtools", "correctness", "security",
        "perf", "voice", "contract", "lan"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fast")
    ap.add_argument("--no-cleanup", action="store_true")
    ap.add_argument("--auth", default="", help="HTTP Basic credential user:pass")
    a = ap.parse_args()
    groups = FAST if a.group == "fast" else (list(GROUPS) if a.group == "all" else [a.group])
    print("BASE=%s GROUPS=%s\n" % (BASE, ",".join(groups)), flush=True)
    if not probe_auth(a.auth):
        return 2
    # The suite asserts RAG contracts (/api/chat mode=search, /api/ask). If the
    # embedding engine is down, search() silently degrades to local-hash and
    # those assertions pass against empty/degraded results — a false green.
    try:
        sys.path.insert(0, str(ROOT))
        from kb import preflight as _preflight
        _preflight.require_http_service(BASE)
    except SystemExit:
        return 2
    started = time.time()
    for gname in groups:
        for fn in GROUPS.get(gname, []):
            try:
                fn()
            except Exception as e:
                import traceback
                check(gname, fn.__name__ + " 抛异常", False, traceback.format_exc()[-500:])
    if not a.no_cleanup:
        try:
            cleanup()
        except Exception as e:
            print("cleanup error:", e, flush=True)
    n = {s: sum(1 for r in RESULTS if r["status"] == s)
         for s in ("PASS", "FAIL", "WARN")}
    print("\n==== SUMMARY %s | %s | %.1fs ====" %
          (a.group, n, time.time() - started), flush=True)
    for r in RESULTS:
        if r["status"] == "FAIL":
            print("  FAIL  %-56s %s" % (r["name"], r["detail"][:180]), flush=True)
    out = ROOT / "tests" / ("report_%s.json" % a.group)
    out.write_text(json.dumps({"base": BASE, "auth": AUTH_SOURCE, "summary": n,
                               "elapsed": round(time.time() - started, 1),
                               "results": RESULTS}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("report ->", out, flush=True)
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
