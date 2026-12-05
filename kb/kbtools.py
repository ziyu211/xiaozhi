"""Knowledge-base management tools for the agent loop (v2.5.35).

Road-C skeleton: the deterministic regex fast path (actions.py) and the
model-driven agent loop share the SAME executor cores (actions.status_reply /
begin_load / begin_rebuild). The registry below exposes the management
operations as OpenAI-style function tools, so a larger generation model (4B+)
can decide on its own when to load documents, rebuild an index or report KB
status — the capability hermes-agent gets from native function calling.

Capability gating (LLAMA_KB_TOOLS_KB, default "auto"):
  auto → the toolset is only advertised when the serving generation model is
  NOT the tiny 0.6B fallback, because a 0.6B hallucinates kb_load/kb_rebuild
  calls for almost any question. "1" forces the tools on (for testing),
  "0" disables them entirely.

Admin gating travels through a ContextVar set per request by the server
(:func:`set_request_ctx`): load/rebuild are refused politely for non-admins
and go through the same background job queue (_start_task) as the REST API
and the chat actions, so no new execution path is introduced.
"""
from __future__ import annotations

import contextvars
import os

from . import actions, config, ingest, store

# Per-request context: is the caller an admin, and how do we start jobs?
# Set by server.py right before the agent loop runs; read by the executors.
_CTX: contextvars.ContextVar = contextvars.ContextVar("kb_request_ctx")


def set_request_ctx(is_admin: bool, start_job) -> object:
    """Publish (is_admin, start_job) for the current request thread."""
    return _CTX.set({"is_admin": bool(is_admin), "start_job": start_job})


def reset_request_ctx(token) -> None:
    _CTX.reset(token)


def _ctx() -> dict:
    try:
        c = _CTX.get()
    except LookupError:
        c = None
    return c if isinstance(c, dict) else {"is_admin": False, "start_job": None}


def _admin_check() -> str | None:
    """Refusal string for non-admins, or None when the caller may proceed."""
    if not _ctx()["is_admin"]:
        return "导入 / 重建索引属于管理员操作，当前账号无权限。" \
               "请用管理员账号登录后再试。"
    return None


def _job_check():
    """start_job callable for this request, or None outside a request."""
    return _ctx()["start_job"]


def _unknown_collection(name: str) -> str:
    return ("没有找到名为「%s」的知识库。可先调用 kb_list_collections "
            "查看现有知识库，或提醒用户先在知识库页面创建同名库。" % name)


def _coll_or_default(name: str | None):
    """Resolve a spoken collection name via the SHARED actions resolver."""
    return actions._find_collection(name)


# ---------------------------------------------------------------------------
# Tool executors — return plain-text results the model relays or summarises.
# ---------------------------------------------------------------------------

def kb_status(args: dict) -> str:
    coll = _coll_or_default((args.get("collection") or "").strip() or None)
    if coll is None:
        return _unknown_collection((args.get("collection") or "").strip())
    cid, label = coll
    return actions.status_reply(cid, label)


def kb_list_collections(args: dict) -> str:
    cols = store.list_collections()
    if not cols:
        return "当前没有任何知识库。"
    did = store.default_collection_id()
    lines = []
    for c in cols:
        n_docs = len(store.list_documents(c["id"]))
        mark = "（默认）" if c["id"] == did else ""
        lines.append("- %s%s：%d 个文档" % (c["name"], mark, n_docs))
    return "现有 %d 个知识库：\n%s" % (len(cols), "\n".join(lines))


def kb_list_documents(args: dict) -> str:
    name = (args.get("collection") or "").strip() or None
    coll = _coll_or_default(name)
    if coll is None:
        return _unknown_collection((args.get("collection") or "").strip())
    cid, label = coll
    docs = store.list_documents(cid)
    if not docs:
        return "%s 暂无文档。" % label
    try:
        limit = max(1, min(int(args.get("limit") or 20), 50))
    except (TypeError, ValueError):
        limit = 20
    shown = min(limit, len(docs))
    lines = ["%s 共 %d 个文档（显示前 %d 个）：" % (label, len(docs), shown)]
    for d in docs[:limit]:
        lines.append("- %s：%s 个片段%s" % (
            d.get("name"), d.get("n_chunks"),
            "（待重建）" if d.get("needs_reindex") else ""))
    return "\n".join(lines)


def kb_load(args: dict) -> str:
    denied = _admin_check()
    if denied:
        return denied
    start_job = _job_check()
    if start_job is None:
        return "当前环境无法启动后台任务（缺少任务队列上下文）。"
    raw = (args.get("path") or "").strip()
    if not raw:
        return ("缺少 path 参数：请给出本机或项目目录下真实存在的目录/文件"
                "路径，例如 laws 或 D:/data/laws。")
    p = actions._resolve_path(raw) or actions._extract_path(raw)
    if p is None:
        return ("路径「%s」不存在。请确认后给出项目目录下或本机上的目录/"
                "文件名。" % raw)
    n = actions._files_under(p)
    if n == 0:
        return ("「%s」里没有找到支持的文档类型。当前支持 %d 种格式"
                "（txt/md/pdf/docx/xlsx/pptx/epub/图片扫描件等）。"
                % (p.name, len(ingest.ALL_EXT)))
    name = (args.get("collection") or "").strip() or None
    coll = _coll_or_default(name)
    if coll is None:
        return _unknown_collection((args.get("collection") or "").strip())
    cid, label = coll
    reply, _jid = actions.begin_load(p, n, cid, label, start_job)
    return reply


def kb_rebuild(args: dict) -> str:
    denied = _admin_check()
    if denied:
        return denied
    start_job = _job_check()
    if start_job is None:
        return "当前环境无法启动后台任务（缺少任务队列上下文）。"
    name = (args.get("collection") or "").strip() or None
    coll = _coll_or_default(name)
    if coll is None:
        return _unknown_collection((args.get("collection") or "").strip())
    cid, label = coll
    if not store.list_documents(cid):
        return "%s 还没有文档，不需要重建。可以先让用户加载文档。" % label
    reply, _jid = actions.begin_rebuild(cid, label, start_job)
    return reply


# ---------------------------------------------------------------------------
# Registry: OpenAI function schemas + executor wiring.
# ---------------------------------------------------------------------------

COLL_PARAM = {"type": "string",
              "description": "知识库名称，如 默认知识库 / laws；缺省为默认知识库"}

REGISTRY: dict[str, dict] = {
    "kb_status": {
        "run": kb_status,
        "schema": {"type": "function", "function": {
            "name": "kb_status",
            "description": "查询某个知识库的状态：有多少文档、多少可检索片段。"
                           "当用户问「默认知识库有多少文档 / 某库的状态」时调用。",
            "parameters": {"type": "object", "properties": {
                "collection": COLL_PARAM},
                "required": []}}}},
    "kb_list_collections": {
        "run": kb_list_collections,
        "schema": {"type": "function", "function": {
            "name": "kb_list_collections",
            "description": "列出所有知识库及其文档数。当用户想知道有哪些"
                           "知识库时调用。",
            "parameters": {"type": "object", "properties": {},
                           "required": []}}}},
    "kb_list_documents": {
        "run": kb_list_documents,
        "schema": {"type": "function", "function": {
            "name": "kb_list_documents",
            "description": "列出某个知识库里的文档清单（名称 + 片段数）。",
            "parameters": {"type": "object", "properties": {
                "collection": COLL_PARAM,
                "limit": {"type": "integer",
                          "description": "最多列出多少个文档，默认 20"}},
                "required": []}}}},
    "kb_load": {
        "run": kb_load,
        "schema": {"type": "function", "function": {
            "name": "kb_load",
            "description": "把本机（或项目目录下）真实存在的目录/文件导入"
                           "知识库，后台异步执行。仅当用户明确要求加载/导入"
                           "文档时调用；路径必须真实存在，不要编造。",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string",
                         "description": "要导入的目录或文件路径，如 laws 或 "
                                        "D:/data/laws"},
                "collection": COLL_PARAM},
                "required": ["path"]}}}},
    "kb_rebuild": {
        "run": kb_rebuild,
        "schema": {"type": "function", "function": {
            "name": "kb_rebuild",
            "description": "重建某个知识库的检索索引（后台异步执行）。仅当"
                           "用户明确要求重建/更新索引时调用。",
            "parameters": {"type": "object", "properties": {
                "collection": COLL_PARAM},
                "required": []}}}},
}


def schemas() -> list[dict]:
    return [v["schema"] for v in REGISTRY.values()]


def kb_tools_active() -> bool:
    """Whether the KB toolset is advertised to the current generation model.

    auto mode: off while the tiny 0.6B fallback is serving (it hallucinates
    management calls); on for 4B+ models where function calling is reliable.
    """
    mode = os.environ.get("LLAMA_KB_TOOLS_KB", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    try:
        from . import client
        name = client._live_model() or config.GEN_MODEL.name
    except Exception:  # noqa: BLE001 - gate must never break a request
        name = config.GEN_MODEL.name
    return "0.6B" not in name
