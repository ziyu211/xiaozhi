"""Chat-driven management actions (对话式操作).

The 0.6B model cannot reliably classify intents, so action commands are
recognised with deterministic regex rules instead. When an admin types
something like 「加载 laws 下的法律文档到默认知识库」 in the chat box, the
server executes it through the SAME admin-gated code paths as the REST API
(scan_paths → _start_task) and answers with a deterministic progress reply.

Actions (v2.5.34):
  load      加载/导入/入库/收录 <路径> [到 <知识库>]   → async ingest job
  rebuild   重建 [<知识库>] 索引                        → async reindex job
  status    默认/指定知识库 有多少文档 / 状态           → instant answer
Non-admin users get a polite refusal; non-action queries return None and
fall through to the normal RAG pipeline untouched.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import client, config, ingest, store

LOAD_VERB_RE = re.compile(
    r"^(?:请|帮忙|帮我|麻烦)?\s*(?:把|将)?\s*(.+?)?\s*"
    r"(?:加载|导入|入库|收录|灌入|索引一下?)\s*(.*)$", re.S)
TARGET_TAIL_RE = re.compile(
    r"(?:到|进|至|入|去)\s*"
    r"(默认知识库|默认库|当前知识库|当前库|[\w\-]*?知识库|[\w\u4e00-\u9fff\-]+库)"
    r"\s*[之中里]?[好吧呢。.!！?？]*$", re.S)
BARE_TARGET_RE = re.compile(
    r"^(默认知识库|默认库|当前知识库|当前库|[\w\-]*?知识库|[\w\u4e00-\u9fff\-]+库)$")
REBUILD_PRE_RE = re.compile(
    r"^(?:请|帮忙|帮我)?\s*(?:重新)?(?:重建|重构|刷一遍|更新)\s*(?:一?下)?\s*"
    r"(?:把|将)?\s*([\w\u4e00-\u9fff\-]+?\s?库)?\s*的?\s*索引?\s*"
    r"[好吧呢。.!！?？]*$", re.I)
REBUILD_POST_RE = re.compile(
    r"^(?:请|帮忙|帮我)?\s*(?:把|将)?\s*([\w\u4e00-\u9fff\-]+?\s?库)?\s*的?\s*"
    r"索引?\s*(?:重新)?(?:重建|重构|刷一遍|更新(?:一下)?)\s*(?:一?下)?"
    r"[好吧呢。.!！?？]*$", re.I)
COUNT_RE = re.compile(
    r"^(?:请|帮忙)?\s*(?:查一下|看看|说一下|告诉我)?\s*"
    r"(默认知识库|默认库|当前知识库|当前库|[\w\-]*?知识库|[\w\u4e00-\u9fff\-]+库)?"
    r"\s*里?\s*(?:一共|总共)?有?多少个?文档|"
    r"(?:请|帮忙)?\s*(?:查一下|看看|说一下|告诉我)?\s*"
    r"(默认知识库|默认库|当前知识库|当前库|[\w\-]*?知识库|[\w\u4e00-\u9fff\-]+库)?"
    r"\s*里?\s*有多少文档\s*(?:吗|么|呢)?[?？]?$")
STATUS_RE = re.compile(
    r"^(?:请|帮忙)?\s*(?:查一下|看看|说一下|告诉我)?\s*"
    r"(默认知识库|默认库|当前知识库|当前库|[\w\-]*?知识库|[\w\u4e00-\u9fff\-]+库)"
    r"\s*的?\s*(?:状态|情况|概况)\s*[?？]?$")

# 「怎么加载PDF」「能否导入」是求方法，不是下指令。
HOW_PREFIX_RE = re.compile(
    r"^(?:怎么|怎样|如何|为什么|为啥|什么是|啥是|能否|可不可以|能不能|"
    r"需不需要|要不要|应不应该)")

_ACTION = {"answer_kind": "action", "hits": [], "note": "action"}


def _reply(answer: str, **extra) -> dict:
    out = {"answer": answer, **_ACTION}
    out.update(extra)
    return out


def _find_collection(name: str | None) -> tuple[int | None, str] | None:
    """Resolve a spoken collection name → (cid, label); None if unknown."""
    if not name or name in ("默认知识库", "默认库"):
        cid = store.default_collection_id()
        row = store.get_collection(cid)
        return cid, (row["name"] if row else "默认知识库")
    if name in ("当前知识库", "当前库"):
        cid = store.default_collection_id()
        row = store.get_collection(cid)
        return cid, (row["name"] if row else "当前知识库")
    if name == "知识库":
        # 「导入到知识库（中）」— generic reference. Prefer a collection
        # literally named 知识库 if one exists, else fall back to default.
        for c in store.list_collections():
            if c["name"] == "知识库":
                return c["id"], c["name"]
        cid = store.default_collection_id()
        row = store.get_collection(cid)
        return cid, (row["name"] if row else "默认知识库")
    cands = {name, name[:-1] if name.endswith("库") else name}
    for c in store.list_collections():
        if c["name"] in cands or c["name"] + "库" in cands:
            return c["id"], c["name"]
    return None


def _resolve_path(token: str) -> Path | None:
    """Turn a path fragment into an existing file/dir (ROOT-relative ok)."""
    t = token.strip().strip("\"'「」『』，。 ")
    if not t:
        return None
    t = t.replace("\\", "/").rstrip("/")
    cands = [Path(t)] if Path(t).is_absolute() else [
        config.ROOT / t, config.ROOT / "tests" / t,
        config.DATA_DIR / "uploads" / t, config.DATA_DIR / t, Path.cwd() / t]
    for c in cands:
        try:
            if c.exists():
                return c.resolve()
        except OSError:
            continue
    return None


def _extract_path(fragment: str) -> Path | None:
    """Find an existing path token inside a free-text fragment.

    Splits at Chinese glue words (…下的/目录/文档) and probes each remaining
    latin/path token against the filesystem, first hit wins.
    """
    frag = (fragment or "").strip()
    if not frag:
        return None
    parts = re.split(r"之?下[面的]?|目录|文件夹|文档|文件|资料|里|中|的", frag)
    parts = [frag] + [p for p in parts if p.strip()]
    seen: set[str] = set()
    for p in parts:
        for tok in re.findall(r"[A-Za-z0-9_\-.\\/:～~]+", p):
            tok = tok.strip(".")
            if len(tok) < 2 or tok in seen:
                continue
            seen.add(tok)
            hit = _resolve_path(tok)
            if hit is not None:
                return hit
    return None


def _files_under(p: Path) -> int:
    try:
        if p.is_file():
            return 1
        return sum(1 for f in p.rglob("*")
                   if f.is_file() and f.suffix.lower() in ingest.ALL_EXT)
    except OSError:
        return 0


def _split_target(body: str) -> tuple[str, str | None]:
    """Split 'laws下的法律文档到默认知识库' → ('laws下的法律文档', '默认知识库')."""
    matches = list(TARGET_TAIL_RE.finditer(body))
    if matches:
        m = matches[-1]
        return body[:m.start()].strip(), m.group(1)
    return body.strip(), None


def parse(query: str) -> dict | None:
    """Return {'kind': ...} for an action command, else None."""
    q = re.sub(r"\s+", " ", (query or "").strip())
    if not q or len(q) > 120:
        return None

    m = LOAD_VERB_RE.match(q)
    if m and not HOW_PREFIX_RE.match(q):
        frag, rest = (m.group(1) or ""), (m.group(2) or "")
        # 「加载 laws 到默认库」→ fragment in rest after the verb;
        # 「把 laws 导入默认库」→ fragment in frag before the verb.
        body = rest.strip() or frag.strip()
        frag2, target = _split_target(body)
        if not frag2 and frag.strip():
            # 「把 D:\...\laws 导入到知识库中」— the verb sits mid-sentence:
            # _split_target consumed the prepositioned tail and left the
            # source fragment in the pre-verb group; rescue it.
            frag2 = frag.strip()
        if target is None and frag.strip() and rest.strip():
            # verb in the middle: '把 laws 导入默认库' leftover handling
            frag2, tail = rest.strip(), None
        # Bare target without preposition: '导入 默认库' / 'laws 默认库'
        if target is None and frag2:
            mb = BARE_TARGET_RE.match(frag2)
            if mb and (m.group(1) or "").strip():
                frag2, target = (m.group(1) or "").strip(), mb.group(1)
            elif mb and not (m.group(1) or "").strip() and frag != frag2:
                frag2, target = "", mb.group(1)
        coll = _find_collection(target) if target else None
        if target and coll is None:
            return {"kind": "unknown_collection", "name": target}
        return {"kind": "load", "fragment": frag2,
                "path": _extract_path(frag2),
                "collection_id": coll[0] if coll else None,
                "collection_label": coll[1] if coll else None}

    for rx in (REBUILD_PRE_RE, REBUILD_POST_RE):
        m = rx.match(q)
        if m:
            target = m.group(1)
            coll = _find_collection(target) if target else None
            if target and coll is None:
                return {"kind": "unknown_collection", "name": target}
            return {"kind": "rebuild", "collection_id": coll[0] if coll else None,
                    "collection_label": coll[1] if coll else None}

    m = COUNT_RE.match(q) or STATUS_RE.match(q)
    if m:
        target = m.group(1) or m.group(2)
        coll = _find_collection(target) if target else None
        if target and coll is None:
            return {"kind": "unknown_collection", "name": target}
        return {"kind": "status", "collection_id": coll[0] if coll else None,
                "collection_label": coll[1] if coll else None}
    return None


def handle(parsed: dict, is_admin: bool, start_job) -> dict:
    """Execute a parsed action; returns an /api/chat-shaped response dict."""
    kind = parsed["kind"]
    if kind in ("load", "rebuild") and not is_admin:
        return _reply("导入 / 重建属于管理员操作。请用管理员账号登录后再试，"
                      "或者把文档发给管理员处理。")

    if kind == "unknown_collection":
        return _reply("没有找到名为「%s」的知识库。可以说「默认知识库的状态」"
                      "看现有知识库，或先在知识库页面创建同名库。"
                      % parsed.get("name", ""))

    if kind == "load":
        p: Path | None = parsed.get("path")
        label = parsed.get("collection_label") or "默认知识库"
        if p is None:
            return _reply("我没有在你说的内容里找到真实存在的路径。请给出项目"
                          "目录下或本机上的目录/文件名，例如：加载 laws 下的"
                          "文档到默认知识库。")
        n = _files_under(p)
        if n == 0:
            return _reply(f"「{p.name}」里没有找到支持的文档类型。当前支持 "
                          f"{len(ingest.ALL_EXT)} 种格式（txt/md/pdf/docx/"
                          f"xlsx/pptx/epub/图片扫描件等）。")
        cid = parsed.get("collection_id") or store.default_collection_id()
        reply, jid = begin_load(p, n, cid, label, start_job)
        return _reply(reply, job_id=jid, collection_id=cid)

    if kind == "rebuild":
        cid = parsed.get("collection_id") or store.default_collection_id()
        label = parsed.get("collection_label") or "默认知识库"
        if len(store.list_documents(cid)) == 0:
            return _reply(f"{label}还没有文档，不需要重建。可以先说"
                          f"「加载 某个目录 到{label}」。")
        reply, jid = begin_rebuild(cid, label, start_job)
        return _reply(reply, job_id=jid, collection_id=cid)

    # status / count
    cid = parsed.get("collection_id") or store.default_collection_id()
    label = parsed.get("collection_label") or "默认知识库"
    return _reply(status_reply(cid, label), collection_id=cid)


# ---------------------------------------------------------------------------
# Shared executor cores (v2.5.35): the regex fast path (handle above) and the
# model-driven agent loop (kbtools.py) run the SAME functions below, so the
# two tracks can never drift apart. Reply wording here is asserted by the
# e2e actions group — change with care.
# ---------------------------------------------------------------------------

def status_reply(cid: int, label: str) -> str:
    """One-line status answer for a collection (docs / chunks / stale)."""
    docs = store.list_documents(cid)
    n_chunks = sum(int(d.get("n_chunks") or 0) for d in docs)
    stale = sum(1 for d in docs if d.get("needs_reindex"))
    extra = f"，其中 {stale} 个待重建" if stale else ""
    return f"{label}目前有 {len(docs)} 个文档、{n_chunks} 个可检索片段{extra}。"


def begin_load(p: Path, n: int, cid: int, label: str, start_job) -> tuple[str, str]:
    """Start an ingest background job; returns (reply, job_id)."""
    paths = [str(p)]

    def _run(say) -> dict:
        return ingest.ingest(paths, client.embed_texts, say, cid)

    jid = start_job("ingest-paths", f"导入 {p.name} → {label}", _run,
                    collection_id=cid)
    reply = (f"好的，已开始把「{p.name}」下的 {n} 个文档导入{label}"
             f"（任务 ID {jid}）。导入在后台进行，不影响你现在提问；"
             f"可以在任务中心看进度，完成后就能直接问这些文档的内容了。")
    return reply, jid


def begin_rebuild(cid: int, label: str, start_job) -> tuple[str, str]:
    """Start a reindex background job; returns (reply, job_id)."""
    n_docs = len(store.list_documents(cid))

    def _run(say) -> dict:
        return ingest.reindex_collection(cid, client.embed_texts, say)

    jid = start_job("reindex-collection", f"重建 {label} 索引", _run,
                    collection_id=cid)
    reply = (f"好的，已开始重建{label}的索引（共 {n_docs} 个文档，"
             f"任务 ID {jid}）。重建在后台进行，完成后检索会使用"
             f"最新内容。")
    return reply, jid
