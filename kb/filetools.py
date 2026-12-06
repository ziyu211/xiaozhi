"""Workspace file tools for the local agent loop (per-owner sandboxed).

Brings LlamaKB in line with hermes-agent / zhishu `file_read` / `file_write` /
`file_list`: the model gets real file I/O inside a per-owner workspace, with
downloadable URLs, without ever seeing a host path or another user's files.

Security model (mirrors zhishu core/tools/builtins/sandbox.py):
  * root = config.DATA_DIR / "workspace" / <safe_owner>
  * owner comes from a ContextVar published by server.py per request
  * every path is resolved with resolve() and must stay under the owner root
  * binary extensions are refused for file_write (use docgen / upload instead)
  * read size is capped; write size is capped; output is truncated
  * the model only sees virtual names ("notes.txt") and /download/... URLs
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from . import config

READ_MAX = 24000       # chars, one file
WRITE_MAX = 24000      # chars, one write
LIST_MAX = 200         # entries
MAX_OUTPUT = 4000

# Same policy as zhishu: text-mode write must never corrupt a binary container.
BINARY_EXT = {
    ".xlsx", ".xlsm", ".xls", ".docx", ".doc", ".pptx", ".ppt", ".pdf",
    ".zip", ".gz", ".tar", ".tgz", ".7z", ".rar", ".odt", ".ods", ".odp",
    ".epub", ".bin", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
    ".ico", ".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".mp4",
    ".mov", ".webm", ".avi", ".mkv", ".pyc",
}

_OWNER_CTX = None  # lazily created ContextVar (see set_owner/reset_owner)
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _ctx_var():
    global _OWNER_CTX
    if _OWNER_CTX is None:
        import contextvars
        _OWNER_CTX = contextvars.ContextVar("kb_workspace_owner", default="")
    return _OWNER_CTX


def set_owner(owner: str):
    return _ctx_var().set(_safe_owner(owner))


def reset_owner(token) -> None:
    _ctx_var().reset(token)


def _safe_owner(owner: str) -> str:
    o = _SAFE.sub("_", (owner or "").strip())
    if not o or o.startswith("."):
        o = "_" + o.lstrip(".") if o else "anonymous"
    return o[:80]


def workspace_root(owner: str | None = None) -> Path:
    """Per-owner workspace root, created on demand."""
    who = _safe_owner(owner if owner is not None else _ctx_var().get())
    root = (config.DATA_DIR / "workspace" / who).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve(rel: str, root: Path) -> Path:
    """Resolve a model-supplied relative path, refusing traversal / absolute."""
    rel = (rel or "").strip().replace("\\", "/")
    if not rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        raise ValueError("路径必须是工作区内的相对路径")
    if ".." in rel.split("/"):
        raise ValueError("禁止路径穿越（..）")
    # Keep the virtual root hidden: reject any attempt to spell the real path.
    if "workspace" in rel.split("/") or "data/" in rel:
        raise ValueError("只使用工作区内的相对文件名")
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError("路径越出工作区")
    return target


def _url(rel: str, root: Path) -> str:
    """Download URL for a workspace file, served by the owner-checked handler."""
    from urllib.parse import quote
    return "/api/workspace/download/%s/%s?name=%s" % (
        _safe_owner(_ctx_var().get()),
        quote(rel.replace("\\", "/"), safe="/"),
        quote(Path(rel).name),
    )


def file_write(args: dict) -> str:
    """Write a UTF-8 text file inside the per-owner workspace."""
    rel = str(args.get("path") or "").strip()
    text = str(args.get("content") or "")
    if not rel:
        return "缺少 path 参数"
    ext = Path(rel).suffix.lower()
    if ext in BINARY_EXT:
        return ("拒绝写入二进制格式 %s：请用「上传附件」或文档生成工具创建"
                "（文本写入会损坏这类文件）。" % ext)
    if len(text) > WRITE_MAX:
        return "内容过长（>%d 字符），请分段写入。" % WRITE_MAX
    root = workspace_root()
    try:
        target = _resolve(rel, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except (ValueError, OSError) as e:
        return "写入失败：%s" % e
    return ("已保存文件 %s（%d 字符）。下载链接：%s"
            % (rel, len(text), _url(rel, root)))


def file_read(args: dict) -> str:
    """Read a UTF-8 text file from the per-owner workspace."""
    rel = str(args.get("path") or "").strip()
    if not rel:
        return "缺少 path 参数"
    root = workspace_root()
    try:
        target = _resolve(rel, root)
    except ValueError as e:
        return "读取失败：%s" % e
    if not target.is_file():
        return "文件不存在：%s" % rel
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return "读取失败：%s" % e
    if len(text) > READ_MAX:
        text = text[:READ_MAX] + "\n...（已截断，文件共 %d 字符）" % len(text)
    return text[:MAX_OUTPUT] if len(text) > MAX_OUTPUT else text


def file_list(args: dict) -> str:
    """List files in the per-owner workspace (relative names only)."""
    root = workspace_root()
    sub = str(args.get("path") or "").strip()
    try:
        base = _resolve(sub, root) if sub else root
    except ValueError as e:
        return "列目录失败：%s" % e
    if not base.is_dir():
        return "目录不存在：%s" % (sub or ".")
    rows = []
    for p in sorted(base.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            rows.append("%s  (%d B)" % (rel, p.stat().st_size))
            if len(rows) >= LIST_MAX:
                rows.append("...（已列出前 %d 项）" % LIST_MAX)
                break
    return "\n".join(rows) if rows else "工作区为空。"


SCHEMAS = [
    {"type": "function", "function": {
        "name": "file_write",
        "description": "在当前用户专属工作区保存一个 UTF-8 文本文件（相对路径，"
                       "如 '会议纪要.txt' 或 'notes/摘要.md'）。返回可点击的下载链接。"
                       "禁止写入 docx/xlsx/pdf/图片等二进制格式。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "工作区内的相对文件名"},
            "content": {"type": "string", "description": "要保存的文本内容"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "file_read",
        "description": "读取当前用户专属工作区中的文本文件。path 为相对文件名。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "工作区内的相对文件名"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "file_list",
        "description": "列出当前用户专属工作区中的所有文件（相对文件名）。"
                       "可选 path 子目录。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "可选子目录，留空为根目录"}},
            "required": []}}},
]

REGISTRY = {
    "file_write": file_write,
    "file_read": file_read,
    "file_list": file_list,
}
