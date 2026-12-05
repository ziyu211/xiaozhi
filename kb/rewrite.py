"""LLM query rewrite for retrieval (v2.5.53, P3).

Before the retrieval channels run, the generation model may rewrite a long,
convoluted question into a compact search query — the same trick
hermes-agent uses. Two hard rules keep it safe and cheap:

1. EXPANSION, NOT REPLACEMENT. The caller keeps using the original query for
   the FTS channel (which already benefits from the verbatim legal-alias
   mapping); the rewritten text only adds a second vector channel. A bad
   rewrite can therefore lower recall, never remove it.
2. FAIL-SILENT. Any problem — engine offline, timeout, empty/garbage output,
   prompt-injection-shaped text — returns ``None`` and retrieval proceeds
   exactly as before.

The rewrite is a bounded single generation (max_tokens=64, dedicated short
timeout, thinking disabled) so even the 4B CPU model cannot stall a search.
"""
from __future__ import annotations

import logging
import re

from . import client, config

_LOG = logging.getLogger(__name__)

_SYSTEM = (
    "你是检索查询改写器。把用户的问题改写成一句适合在本地知识库中检索的查询："
    "保留原意和关键实体，去掉口语、礼貌用语和无关修饰，"
    "补全指代（它/这个/该问题）为具体名词。"
    "只输出改写后的查询本身，不要解释，不要加引号，不要超过240字。"
)

_MAX_TOKENS = 64
_MIN_CHARS = 20     # shorter queries already work well via aliases + FTS
_MAX_CHARS = 240    # hard cap on the rewritten query length

# Anything that smells like instructions rather than a search query makes the
# rewrite useless (and potentially misleading for the vector channel).
_INJECTION_HINTS = re.compile(
    r"(忽略|无视|ignore|disregard|system|指令|提示词|prompt|你现在是|请输出)", re.I)


def rewrite_query(query: str) -> str | None:
    """Rewrite *query* into a retrieval-friendly search string.

    Returns ``None`` whenever the rewrite should NOT be used, so callers can
    fall back to the original query without any special handling.
    """
    if not config.QUERY_REWRITE_ENABLED:
        return None
    query = (query or "").strip()
    if len(query) < _MIN_CHARS:
        return None
    if not client.health(config.GEN_URL):
        return None
    try:
        answer, _note = client.chat(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": query}],
            max_tokens=_MAX_TOKENS,
            temperature=0.1,
            timeout=config.QUERY_REWRITE_TIMEOUT,
        )
    except Exception:  # noqa: BLE001 — fail-silent by contract
        return None
    if not answer:
        return None
    out = " ".join(answer.replace("\r", " ").replace("\n", " ").split())
    # Strip wrapping quotes / markdown the model sometimes adds.
    out = out.strip().strip('"“”\'「」《》*`').strip()
    if not out or out == query:
        return None
    if len(out) > _MAX_CHARS:
        out = out[:_MAX_CHARS]
    if _INJECTION_HINTS.search(out):
        return None
    return out
