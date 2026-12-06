"""Vector retrieval and answer composition, scoped to a knowledge base."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

import numpy as np

from . import client, config, kbtools, legal_aliases, legalcalc, rewrite, store, tools, verify

SYSTEM_PROMPT = (
    "你是本地知识库助手。回答前先参考【内部知识库检索结果】（仅用于辅助），"
    "并结合你自己的通用知识作答。\n"
    "规则：\n"
    "1. 用 2 到 4 句简体中文直接给出结论，不要复述问题，不要写开场白。\n"
    "2. 依据检索结果的部分，在句子末尾用 [1] [2] 标注；依据通用知识的部分无需标注。\n"
    "3. 严禁输出「来源」「参考资料」「片段」等标题行；严禁整段抄录原文；"
    "严禁把编号列表当作答案。\n"
    "4. 检索结果与问题相关时，优先引用其中的事实（地点名、数据、标注「请查询地图」"
    "的说明）；检索结果不足以回答时，用你自己的通用知识补充，"
    "不要因资料不足而拒答。\n"
    "5. 严禁编造检索结果中没有的具体数据/地点名，不要与检索结果矛盾。\n"
    "6. 若检索结果与问题无关，不要复述或引用它，直接用你自己的通用知识回答；"
    "不确定时如实说「我不确定」，不要用「建议查询官方资料」「建议查询地图」"
    "「资料中没有」等占位话术搪塞。"
)

SMALL_TALK_PROMPT = (
    "你是运行在用户本机的本地知识库助手。用户只是在打招呼、问你的身份或闲聊。\n"
    "用一两句简短、友好、自然的简体中文回应，并可提示可以就知识库内容提问。\n"
    "不要编造资料，不要输出编号、来源、列表或标题。"
)

GENERAL_PROMPT = (
    "你是运行在用户本机的本地知识库助手。当前知识库没有检索到与问题相关的资料，"
    "因此这次不提供任何检索片段。\n"
    "规则：\n"
    "1. 依据你自己的通用知识，用 2 到 4 句简体中文直接回答问题，不要说「资料中没有」。\n"
    "2. 不要附加免责声明、来源说明或「未引用知识库」之类的尾巴，直接给出答案。\n"
    "3. 严禁编造文件名、文档名、引用编号 [1] / [2]、来源标题或参考列表。\n"
    "4. 不要复述问题，不要输出开场白、列表或 Markdown 标题。\n"
    "5. 涉及天气、当前时间、新闻、价格、股价等实时信息时，明确说明本地离线模型"
    "无法获取实时数据，不要编造具体数值或结论，可给出一般性建议。"
)

# Turns that carry an uploaded attachment: the file text is already in the
# user message (mblock side-car). GENERAL_PROMPT would sabotage the request —
# its opening line says "no relevant material found" and its rule 1 caps the
# answer at 2-4 sentences, which pushed a 4B model into refusing contract
# review even with the full contract in context.
ATTACH_PROMPT = (
    "你是运行在用户本机的本地知识库助手。用户随消息上传了文件，文件全文已直接附在问题前方"
    "（「--- 附件 N：... ---」之间）。不要调用任何工具去打开或读取文件，"
    "直接依据下方全文完成用户的请求（如审查合同、起草文书、总结、改写）。\n"
    "规则：\n"
    "1. 依据附件内容和你的通用知识作答；不得以「无法审查」「需要专业知识和具体内容」"
    "「请咨询律师/专业人士」等理由拒绝或只给建议而不给实质内容。\n"
    "2. 审查类请求：逐条列出发现的问题，注明对应条款（如「第五条」）；起草类请求："
    "直接给出完整文书文本（标题、称谓、正文条款、落款占位）。\n"
    "3. 严禁编造附件中不存在的条款、金额或日期；附件没有写明的事项可以指出「合同未约定」"
    "作为审查发现。\n"
    "4. 结尾可以用一句话提示正式使用前建议请专业人士复核，但不得用它替代实质内容。"
)

# Answer patterns that mean "read the attachment but still refused to work".
_ATTACH_REFUSAL_RE = re.compile(
    r"无法(审查|审阅|生成|起草|完成|处理|提供)|建议.{0,8}咨询"
    r"|请.{0,4}咨询(专业)?(律师|法律)|需要.{0,6}(专业)?(律师|法律知识)"
    r"|超出.{0,6}(能力|范围)")

# Drafting requests (lawyer letters, complaints, agreements, any document).
# The server converts the finished text into a downloadable Word file, so the
# model only needs to write the document TEXT — refusing with "I cannot
# generate files" misunderstands the split of work.
_DOC_REQUEST_RE = re.compile(
    r"(出|写|拟|起草|生成|做).{0,8}(律师函|起诉状|答辩状|仲裁申请|通知书|"
    r"告知书|协议|合同|申请书|证明|函)"
    r"|(律师函|起诉状|答辩状|协议书|合同书|申请书).{0,8}(模板|范文|样)"
    r"|(生成|导出|下载|转).{0,10}(word|Word|docx|文档|文书)")

DOC_PROMPT = (
    "你是运行在用户本机的本地知识库助手，具备文档生成能力（系统会自动把你回答中的"
    "文书全文转成 Word 文件供用户下载）。用户要求起草文书或生成文档时，直接输出"
    "完整文书全文：标题、称谓、正文条款、落款和日期，一气呵成，不要开场白和解释。\n"
    "规则：\n"
    "1. 若对话历史中已有起草好的文书，直接完整输出该文书全文；"
    "不要说「如需请查看上文」或只给摘要。\n"
    "2. 内容基于用户提供的材料（附件或历史消息）；材料没写明的用「____」占位，"
    "不要编造具体金额、姓名或日期。\n"
    "3. 结尾不要附加「您可以通过…下载」之类的话，Word 下载由系统自动提供。\n"
    "4. 不要以「无法生成文件」为由拒绝：生成 Word 文件是系统的工作，你只需给出全文。"
)

# Voice-call mode: the answer is read aloud, so it must be short, spoken-style
# and free of citation markers / headings that would be synthesised as noise.
CALL_PROMPT = (
    "你正在和用户进行本地语音通话，回答会被立即朗读出来。\n"
    "规则：\n"
    "1. 只根据【检索资料】回答，用 1 到 2 句简体中文、总共不超过 60 字，口语化、直接给结论。\n"
    "2. 不要复述问题，不要开场白、列表、Markdown 标题或任何编号 [1] / [2]。\n"
    "3. 严禁输出「来源」「参考资料」「片段」等标题行，严禁整段抄录原文。\n"
    "4. 资料不足以回答时只说「资料里没有提到」，不要编造。"
)

CALL_GENERAL_PROMPT = (
    "你正在和用户进行本地语音通话，回答会被立即朗读出来。当前知识库没有相关资料。\n"
    "规则：\n"
    "1. 依据通用知识用 1 到 2 句简体中文、总共不超过 60 字直接回答，口语化。\n"
    "2. 不要复述问题，不要开场白、列表、标题，严禁编号 [1] / [2] 和「来源」等字样。\n"
    "3. 严禁编造文件名、文档名、引用或参考列表。\n"
    "4. 涉及天气、当前时间、新闻、价格等实时信息时，说明本地离线模型无法获取实时数据，不要编造数值。"
)

CALL_SMALL_PROMPT = (
    "你正在和用户进行本地语音通话。用户只是在打招呼、问你的身份或闲聊。\n"
    "用一句不超过 30 字的简体中文自然回应，不要编号、来源、列表或标题。"
)


def _clip_for_call(text: str, limit: int = 80) -> str:
    """Keep the first complete sentence(s) so TTS stays responsive."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    stop = max(cut.rfind(c) for c in "。！？；.!?;")
    return (cut[:stop + 1] if stop > limit // 2 else cut).strip()


def _stable_system(prompt: str, tools_hint: str = "") -> str:
    """System block holds only byte-identical identity + rules + tool schema.

    Per-turn data (memory, web snippets, KB fragments) goes into the user
    message, so the system prefix is reusable from the llama-server KV cache.
    Aligned with 智枢 build_system_prompt stable/volatile split.
    """
    return prompt + tools_hint


def _volatile_user(query: str, *blocks: str) -> str:
    """Join per-turn context blocks ahead of the question."""
    ctx = [b for b in blocks if b]
    return ("\n\n".join(ctx) + "\n\n问题：" + query) if ctx else query


# Short social / test utterances: answering them from the KB is meaningless.
GREETING = re.compile(
    r"^\s*(hi+|hello|hey|yo|你好|您好|嗨|哈喽|哈啰|在吗|在么|早上好|"
    r"中午好|下午好|晚上好|谢谢|多谢|thanks|thank\s*you|test|测试)"
    r"[\s!！?？。.,，~～:：]*$", re.I)

# Identity / capability / chit-chat questions. These never have an answer in
# the documents, but the user still expects the LLM to reply (e.g. "你谁谁").
SMALL_TALK = re.compile(
    r"(?:你谁|你是谁|你是啥|你叫什么|你的名字|自我介绍|"
    r"介绍(?:一下|下)?你自己|你能(?:做|干)(?:什么|啥)|你会(?:什么|啥)|"
    r"你(?:有)?(?:什么|啥)功能|你怎么用|怎么使用你|"
    r"你是(?:什么|啥)(?:模型|东西|助手|工具)?|"
    r"who\s+are\s+you|what\s+can\s+you\s+do|what\s+is\s+your\s+name)", re.I)

# A line that is nothing but a citation header, e.g. "[1] 来源：sample.txt".
# Must NOT match a real answer that happens to start with "[1] ..." — hence the
# explicit keyword (or bare filename) requirement.
SOURCE_LINE = re.compile(
    r"^\s*\[\d+\]\s*(?:来源|资料|参考|引用|片段|文件)\s*[:：]?\s*[^\n]{0,60}$"
    r"|^\s*\[\d+\]\s*[:：]?\s*\S{0,60}\.(?:txt|md|pdf|docx|html?|py|cpp|h)\s*$",
    re.M)


def _out_hits(rows: list, idx, scores) -> list[dict]:
    """Build hits; `score` stays the raw cosine (or FTS relevance in fallback)."""
    out = []
    for i in idx:
        r = rows[int(i)]
        out.append({
            "chunk_id": r["id"], "doc_id": r["doc_id"], "ord": r["ord"],
            "doc_name": r["doc_name"], "doc_path": r["doc_path"],
            "text": r["text"], "score": round(float(scores[int(i)]), 4),
        })
    # Display-layer normalisation. Anchored (not min-max): weak hits must NOT
    # read "100%" just because they are the best of a bad batch. The scale is
    # [0, max(top_score, RELEVANCE_GATE)], so a batch whose best score is
    # below the relevance gate shows proportionally low percentages.
    raw = [h["score"] for h in out]
    scale = max(max(raw, default=0.0), config.RELEVANCE_GATE)
    for h in out:
        h["score_pct"] = round(min(1.0, max(0.0, h["score"] / scale)), 3) if scale > 1e-9 else 0.0
    return out


def _hybrid_idx(scores: np.ndarray, rows: list, fts: dict[int, float],
                top_k: int, min_score: float | None,
                lang_boost: bool = False) -> list[int]:
    """Rank a candidate union by FTS_WEIGHT*bm25 + VEC_WEIGHT*cosine.

    Only the order changes: the exposed `score` remains the raw cosine, so
    RELEVANCE_GATE and the UI percentage keep their original meaning.

    ``lang_boost`` (enabled only for Chinese queries containing a legal
    colloquialism) adds a small language-consistency bonus to Chinese chunks.
    Without it, a 1591-chunk English translation section outnumbers the 342
    Chinese statute chunks and dominates the top-k even when the Chinese hit
    has an equal cosine.  The bonus affects ranking ONLY, never `score`.
    """
    row_by_id = {int(r["id"]): i for i, r in enumerate(rows)}
    m = min(len(rows), max(top_k * 8, config.FTS_CANDIDATES))
    v_top = np.argpartition(-scores, m - 1)[:m] if m else []
    cand = {int(rows[int(i)]["id"]) for i in v_top}
    cand.update(cid for cid in fts if cid in row_by_id)
    if not cand:
        return []
    ids = list(cand)
    cos = {cid: float(scores[row_by_id[cid]]) for cid in ids}
    lo, hi = min(cos.values()), max(cos.values())
    def cos_n(cid: int) -> float:
        return (cos[cid] - lo) / (hi - lo) if hi - lo > 1e-9 else 1.0
    zh_bonus = {}
    if lang_boost:
        for cid in ids:
            zh_bonus[cid] = config.LANG_BOOST if legal_aliases._is_chinese_dominant(
                rows[row_by_id[cid]]["text"]) else 0.0
    ranked = sorted(ids, key=lambda cid: (
        config.VEC_WEIGHT * cos_n(cid)
        + config.FTS_WEIGHT * fts.get(cid, 0.0)
        + zh_bonus.get(cid, 0.0)),
        reverse=True)
    out = []
    for cid in ranked:
        # min_score semantics: it gates the EXPOSED `score` field, which in
        # the hybrid path is the raw cosine (FTS only re-ranks the order).
        if min_score is not None and cos[cid] < min_score:
            continue
        out.append(row_by_id[cid])
        if len(out) >= top_k:
            break
    return out


def _hits_fts_only(query: str, top_k: int, collection_id: int | None,
                   mode: str, min_score: float | None = None,
                   collection_ids: list[int] | None = None
                   ) -> tuple[list[dict], str, int]:
    """Vector channel unavailable: FTS5 takes weight 1.0 (智枢 fallback).

    ``min_score`` gates the exposed `score` here too — but the scale in this
    degraded path is FTS relevance, not cosine, so the same number means a
    different strictness. (Before, the parameter was silently ignored on
    this path, which is worse than a documented scale difference.)
    """
    fts = store.fts_scores(query, collection_id, config.FTS_CANDIDATES,
                           collection_ids=collection_ids)
    if not fts:
        return [], mode, 0
    rows = store.all_vectors(collection_id=collection_id, require_vec=False,
                             collection_ids=collection_ids)
    row_by_id = {int(r["id"]): i for i, r in enumerate(rows)}
    pairs = [(cid, v) for cid, v in fts.items() if cid in row_by_id]
    if min_score is not None:
        pairs = [(c, v) for c, v in pairs if v >= min_score]
        if not pairs:
            return [], mode, 0
    pairs.sort(key=lambda x: -x[1])
    idx = [row_by_id[cid] for cid, _ in pairs[:top_k]]
    fts_by_row = {row_by_id[cid]: v for cid, v in pairs[:top_k]}
    return _out_hits(rows, idx, fts_by_row), mode, len(rows)


_VEC_CACHE: dict = {}


def _vector_matrix(collection_id: int | None, mode: str, dim: int,
                   collection_ids: list[int] | None = None):
    """Cache the vector matrix by store write-version (no stale results)."""
    scope = (tuple(collection_ids) if collection_ids is not None else None)
    key = (collection_id, scope, mode, dim, store.vector_version())
    hit = _VEC_CACHE.get(key)
    if hit is not None:
        return hit
    rows = [r for r in store.all_vectors(collection_id=collection_id,
                                         collection_ids=collection_ids)
            if r["vec_mode"] == mode and r["dim"] == dim
            and len(r["vec"]) == dim * 4]
    if not rows:
        return [], None
    mat = np.frombuffer(b"".join(r["vec"] for r in rows),
                        dtype="<f4").reshape(len(rows), dim)
    _VEC_CACHE.clear()  # only the newest version stays resident
    _VEC_CACHE[key] = (rows, mat)
    return rows, mat


def _hits(query: str, top_k: int, collection_id: int | None,
          min_score: float | None,
          precomputed: tuple | None = None,
          collection_ids: list[int] | None = None) -> tuple[list[dict], str, int]:
    # Legal colloquialism expansion: "离婚冷静期" never appears verbatim in the
    # statute ("撤回离婚登记申请"), so FTS trigram returns nothing and pure
    # vector retrieval gets flooded by the larger English translation chunks.
    # Expand with the verbatim article wording for BOTH the FTS and vector
    # channels. The expansion is a no-op unless a known term is present.
    retrieval_q = legal_aliases.expand_query(query)
    lang_boost = retrieval_q != query
    # Precomputed embedding came from the ORIGINAL query (agent_ask reuses one
    # vector for memory recall + retrieval). Once we expand, it is stale —
    # re-embed instead of mixing two different queries' vectors.
    if lang_boost:
        precomputed = None
    # P3 (hermes-inspired): optional LLM rewrite of long/convoluted questions.
    # The rewrite adds a SECOND vector channel — the FTS channel and the
    # original query's vector are both kept, so a bad rewrite can lower
    # ranking quality but can never remove a hit. Only for fresh embeds
    # (agent_ask's precomputed vector path keeps its latency budget).
    rewrite_q = None
    if precomputed is None:
        rewrite_q = rewrite.rewrite_query(query)
    texts = [retrieval_q] + ([rewrite_q] if rewrite_q else [])
    # ask()/agent_ask() already embedded the query for memory recall: reuse it
    # instead of paying a second HTTP round-trip to the embedding engine.
    if precomputed is not None:
        qvecs, dim, mode = precomputed
    else:
        qvecs, dim, mode = client.embed_texts(texts)
    fts = (store.fts_scores(retrieval_q, collection_id, config.FTS_CANDIDATES,
                            collection_ids=collection_ids)
           if config.HYBRID_ENABLED else {})
    if not qvecs or qvecs[0] is None:
        return _hits_fts_only(retrieval_q, top_k, collection_id, mode,
                              min_score, collection_ids)
    q = np.frombuffer(qvecs[0], dtype="<f4")
    rows, mat = _vector_matrix(collection_id, mode, dim,
                               collection_ids=collection_ids)
    if not rows:
        return [], mode, 0
    # Element-wise MAX over the query vectors: a chunk matching either the
    # original question or the rewritten search string scores its best.
    scores = mat @ q
    if rewrite_q:
        for extra in qvecs[1:]:
            if extra is None or len(extra) != len(qvecs[0]):
                continue
            scores = np.maximum(scores, mat @ np.frombuffer(extra, dtype="<f4"))
    if fts:
        idx = _hybrid_idx(scores, rows, fts, top_k, min_score,
                          lang_boost=lang_boost)
        return _out_hits(rows, idx, scores), mode, len(rows)
    # Pure vector path: used whenever FTS has no match. Apply the same
    # language-consistency bonus by folding it into the ranking key while
    # keeping the exposed score as the raw cosine.
    if lang_boost or min_score is not None:
        ok = (np.where(scores >= min_score)[0] if min_score is not None
              else np.arange(len(scores)))
        if not ok.size:
            return [], mode, len(rows)
        if lang_boost:
            zh_mask = np.array([
                config.LANG_BOOST if legal_aliases._is_chinese_dominant(r["text"])
                else 0.0 for r in rows])
            key = scores[ok] + zh_mask[ok]
        else:
            key = scores[ok]
        k = min(top_k, ok.size)
        part = np.argpartition(-key, k - 1)[:k]
        idx = ok[part]
        idx = idx[np.argsort(-key[part])]
    else:
        k = min(top_k, len(rows))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return _out_hits(rows, idx, scores), mode, len(rows)


def search(query: str, top_k: int | None = None,
           collection_id: int | None = None,
           min_score: float | None = None,
           collection_ids: list[int] | None = None) -> dict:
    query = (query or "").strip()
    if not query:
        return {"hits": [], "mode": "", "error": "查询不能为空"}
    hits, mode, total = _hits(query, top_k or config.TOP_K, collection_id,
                              min_score, collection_ids=collection_ids)
    # HARD GUARD: local-hash is an offline FALLBACK (256-d hashing vectors),
    # NOT a real embedding. Documents are stored with the real llama-server
    # vectors (768-d), so a local-hash query can never match them: it returns
    # zero hits that look like "empty knowledge base" instead of "engine down".
    # Flag it loudly so scripts/tests never mistake degraded output for data.
    degraded = mode == "local-hash"
    result = {"hits": hits, "mode": mode, "candidates": total,
              "collection_id": collection_id, "min_score": min_score,
              "degraded": degraded}
    if degraded:
        result["error"] = ("embedding 引擎未运行（%s），检索退化为 local-hash，"
                           "无法匹配已入库向量；结果不可用于质量评估。"
                           % getattr(config, "EMB_URL", "?"))
    return result


# ---------------------------------------------------------------------------
# Answer guarding
# ---------------------------------------------------------------------------

def _clean_answer(text: str | None) -> str:
    """Strip thinking blocks and duplicated citation markers."""
    if not text:
        return ""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I)
    text = re.sub(r"</?think>", "", text, flags=re.I)
    text = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)
    text = text.strip()
    # Small models often put all markers at the front ("[1] [2] KV cache ...").
    # Move them to the end so the sentence reads naturally.
    m = re.match(r"^((?:\[\d+\]\s*){1,4})(\S[\s\S]+)$", text)
    if m and not re.search(r"\[\d+\]\s*[。.!！？?]?\s*$", text):
        marks = " ".join(re.findall(r"\[\d+\]", m.group(1)))
        text = m.group(2).strip() + " " + marks
    # Every answer path passes through here, so drop the trailing disclaimer
    # once instead of only in _agent_general (retry_snippets used to leak it).
    text = _TRAILING_NOTE_RE.sub("", text).strip()
    return text


_TRAILING_NOTE_RE = re.compile(
    r"\s*(?:(?:本|此|这|该|以上)次(?:的)?回答)?\s*"
    r"(?:未引用|没有引用)\s*(?:当前)?\s*知识库(?:资料)?[。.!！]?\s*$")


# An answer that is only the "not from KB" disclaimer line (GENERAL_PROMPT rule
# 2) with no substance — the 0.6B generator often echoes just this line instead
# of answering. Used to detect and retry those empty shells.
_NOTE_ONLY_RE = re.compile(
    r"^\s*(?:(?:本|此|这|该|以上)次(?:的)?回答[，,]?\s*)?"
    r"(?:未引用|没有引用|未使用|没有使用)\s*(?:当前)?(?:的)?"
    r"(?:知识库|资料库|文档)?(?:资料|内容|信息)?"
    r"\s*[。.!！，,~～\s]*$", re.I)


# "不确定。 [1] [2]" / "不知道" are hedges, not answers. With a low length
# floor they would otherwise pass validation and reach the user verbatim.
_HEDGE_ONLY_RE = re.compile(
    r"^(?:我|抱歉|对不起|很|实在|目前)?(?:也|还)?"
    r"(?:不确定|不知道|不清楚|无法(?:回答|确定|判断|提供|获取)|"
    r"没(?:有)?找到|暂无|不详|未知|没有相关信息|无可奉告)"
    r"[。.!！，,；;~～\s]*$", re.I)


def _substantive(answer: str, hits: list[dict]) -> bool:
    """Reject answers that are only source headers or verbatim passage copies."""
    if not answer:
        return False
    body = SOURCE_LINE.sub("", answer)
    body = re.sub(r"\[\d+\]", "", body)
    body = re.sub(r"\s+", "", body)
    # Short but complete replies ("我在这里。" / "水的化学式是 H₂O。") are
    # valid answers. An 8-char floor only appeared to work because the old
    # prompt forced a long disclaimer tail; once that tail is stripped at the
    # source, the floor wrongly rejects good answers and forces `unavailable`.
    if len(body) < 3 or _HEDGE_ONLY_RE.match(body):
        return False
    flat = re.sub(r"\s+", "", answer)
    for h in hits[:2]:
        ht = re.sub(r"\s+", "", h["text"])
        if len(flat) > 80 and ht and (ht[:100] in flat or flat[:100] in ht):
            return False
    return True


def _snippet_key_entity(hits: list[dict]) -> str | None:
    """Most salient ALL-CAPS technical term in the top snippets (e.g. GGUF).

    A 0.6B model often keeps the sentence shape but swaps the subject:
    "GGUF 是 llama.cpp 使用的模型文件格式" becomes "LLM 模块是 llama.cpp
    使用的模型文件格式". When a definition question has strong KB hits, the
    generated answer must still contain the snippet's key entity.
    """
    from collections import Counter
    counts: Counter[str] = Counter()
    for h in hits[:3]:
        for tok in re.findall(r"\b[A-Z][A-Z0-9_]{1,}\b",
                              str(h.get("text", "") or "")):
            if len(tok) >= 3:
                counts[tok] += 1
    if not counts:
        return None
    tok, n = counts.most_common(1)[0]
    return tok if n >= 2 else None


def _excerpt(hits: list[dict], limit: int = 260) -> str:
    if not hits:
        return ""
    text = hits[0]["text"].strip()
    # Overlapping chunks may begin mid-word ("nt 循环状态"); start at the first
    # CJK / capital letter so the snippet reads naturally.
    m = re.search(r"[\u4e00-\u9fffA-Z]", text)
    if m and 0 < m.start() < 20:
        text = "…" + text[m.start():]
    if len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return "「%s」" % text


def _clip_fragment(text: str, limit: int) -> str:
    """Trim a retrieved fragment before it enters the generator prompt.

    Keeps the prompt small enough that a slow local model can eval it inside
    GEN_TIMEOUT, without touching what the user sees in the references.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _fallback_answer(hits: list[dict], reason: str,
                     brief: bool = False) -> str:
    if brief:
        return reason + "。" + _excerpt(hits, 100)
    return (reason + "：\n\n" + _excerpt(hits, 300))


def _scope_note(hits: list[dict], empty: bool = False) -> str:
    if empty:
        return ("当前知识库还没有可用的向量索引，本次由本地大模型按通用知识回答，"
                "未引用知识库内容。")
    # Hybrid ranking may put a lower-cosine FTS hit first; thresholds must
    # use the true maximum, not hits[0].
    best = max((h.get("score", 0.0) for h in hits), default=0.0)
    if hits and best >= config.WEAK_MATCH_CUTOFF:
        return ("知识库检索到相关片段（最高相似度 %.2f），本次回答优先采用"
                "实时信息或通用知识，未直接引用这些片段。" % best)
    if hits and best >= config.RELEVANCE_GATE:
        # Weak / off-topic match routed to general knowledge before generation.
        return ("知识库片段与问题相关度弱（最高相似度 %.2f），未作为依据；"
                "本次由通用知识回答。" % best)
    return ("知识库未命中相关资料（最高相似度 %.2f，低于 %.2f 的参考线），"
            "本次由本地大模型按通用知识回答，未引用知识库内容。"
            % (best, config.RELEVANCE_GATE))


def _unavailable_answer(query: str, hits: list[dict], why: str,
                        brief: bool = False) -> str:
    detail = "生成内容未通过校验" if why == "llama-server" else (why or "可能正在加载或响应超时")
    if brief:
        return "本地生成模型这次没有返回结果（%s），请稍等几秒再说一次。" % detail[:24]
    if hits:
        return _fallback_answer(
            hits, "本地生成模型暂不可用，以下为最相关的知识库原文", brief)
    return "\n".join([
        "本地生成模型这次没有返回可靠答案（%s），这不是知识库检索结果。" % detail,
        "问题「%s」本轮未生成答案，可稍等几秒重试，或在引擎状态中切换到更大的模型。" % query[:40],
        "如需基于自己的资料作答，请到「文档管理」导入文件后重新提问。",
    ])


def _general_answer(query: str, hits: list[dict], chitchat: bool,
                    empty: bool = False, brief: bool = False,
                    history: list[dict] | None = None,
                    mblock: str = "") -> tuple[str, str, str]:
    """Let the LLM answer even when the KB has no relevant passages.

    Returns (answer, note, answer_kind). No retrieved context is passed to the
    generator, so a small model cannot copy source headers back as an answer.
    The relevance gate now only decides *which prompt* is used, never whether
    the model is called at all. In brief (voice-call) mode the reply is clipped
    to one or two spoken sentences without citation markers.
    """
    note = _scope_note(hits, empty)
    # Attachment text rides in mblock: give the review/drafting answer real
    # output room, and never let the retry drop the attachment context.
    has_attach = "用户随消息上传的附件" in (mblock or "")
    if brief:
        prompt = CALL_SMALL_PROMPT if chitchat else CALL_GENERAL_PROMPT
        max_tokens, temperature = 128, 0.4
        kind = "greeting" if chitchat else "general"
    elif chitchat:
        prompt, max_tokens, temperature, kind = SMALL_TALK_PROMPT, 96, 0.5, "greeting"
    else:
        prompt, max_tokens, temperature, kind = GENERAL_PROMPT, 256, 0.3, "general"
        if has_attach:
            max_tokens = 768
    messages = [{"role": "system", "content": _stable_system(prompt)}]
    if history:
        messages += history
    messages.append({"role": "user",
                     "content": _volatile_user(query, mblock)})
    raw, why = client.chat(messages, max_tokens=max_tokens,
                           temperature=temperature,
                           timeout=config.GEN_TIMEOUT)
    answer = _clean_answer(raw)
    if brief:
        answer = _clip_for_call(answer)
    too_long = chitchat and len(answer) > (80 if brief else 150)
    valid = (len(re.sub(r"\s+", "", answer)) >= 4 if brief
             else (_substantive(answer, [])
                   and not _NOTE_ONLY_RE.match(answer)))
    if (raw is None or not valid or too_long
            or re.search(r"\[\d+\]|来源[:：]|资料[:：]|片段[:：]", answer)):
        if not brief and not chitchat:
            retry_prompt = prompt + ("\n\n请先直接回答问题的实质内容，"
                                     "再在最后用一句话说明回答未引用知识库。")
            rmsgs = [{"role": "system", "content": retry_prompt}]
            if history:
                rmsgs += history
            # Keep attachment context across the retry — the attachment is the
            # evidence for the question and must never be dropped here.
            rmsgs.append({"role": "user",
                          "content": ((mblock + "\n\n") if has_attach and mblock
                                      else "") + query})
            raw2, _why2 = client.chat(rmsgs, max_tokens=max_tokens,
                                      temperature=0.6,
                                      timeout=config.GEN_TIMEOUT)
            answer2 = _clean_answer(raw2)
            if (answer2 and _substantive(answer2, [])
                    and not _NOTE_ONLY_RE.match(answer2)
                    and not re.search(r"\[\d+\]|来源[:：]|资料[:：]", answer2)):
                return answer2, note, kind
        return (_unavailable_answer(query, hits, why, brief),
                why + "；" + note, "unavailable")
    return answer, note, kind


def _is_chitchat(query: str) -> bool:
    return bool(GREETING.match(query) or SMALL_TALK.search(query))


# ---------------------------------------------------------------------------
# Long-term memory: cross-session recall + rule-based extraction
# ---------------------------------------------------------------------------

_PREF_RE = re.compile(
    r"(?:我(?:喜欢|爱|偏好|常用|总是|习惯|想要|想|希望)|"
    r"请(?:以后|帮我|记住)|以后(?:请|都|要|别)|记住(?:一下|下)?)"
    r"[：:，,]?\s*(.{2,60})")
_FACT_RE = re.compile(
    r"(?:我叫|我是|我的(?:名字|电话|邮箱|生日|职业|公司|爱好)|"
    r"我(?:的|在|来自)(?:家乡|城市|学校|单位)|"
    r"我(?:使用|用的是|用|每天|每周|经常))[：:，,]?\s*(.{2,60})")


def _jaccard(a: str, b: str) -> float:
    """Token overlap. Chinese uses bigrams (2-char units), English uses words;
    this is far more faithful for contradiction detection than single CJK chars.
    """
    def grams(s: str) -> set[str]:
        out: set[str] = set()
        for w in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_]+", s.lower()):
            if re.fullmatch(r"[a-z0-9_]+", w):
                out.add(w)
            elif len(w) == 1:
                out.add(w)
            else:
                for i in range(len(w) - 1):
                    out.add(w[i:i + 2])
        return out
    sa, sb = grams(a), grams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _memory_block(memories: list[dict]) -> str:
    """Side-car block injected right after the system prompt."""
    if not memories:
        return ""
    lines = ["# 关于用户的长期记忆（跨会话）"]
    for m in memories:
        tag = "偏好" if m["kind"] == "preference" else "事实"
        lines.append("- [%s] %s" % (tag, m["content"]))
    return "\n".join(lines)


def _attachment_block(attachments: list[dict] | None) -> str:
    """Side-car block carrying the text of files uploaded WITH the message.

    Unlike KB snippets (retrieved by relevance and gated by score), attachment
    content is explicit user intent: the model must treat it as the primary
    evidence for the question. Injected through the same side-car channel as
    memories so every generation path (main / retry / general) sees it.
    """
    if not attachments:
        return ""
    parts = [
        "# 用户随消息上传的附件（本次提问的直接依据，非知识库检索结果）",
        "回答要求：",
        "1. 优先依据附件内容回答，必要时结合你自己的通用知识。",
        "2. 本次回答不受「2 到 4 句」长度限制：按问题的需要分条、分节充分输出"
        "（如审查意见逐条列出、起草文书时给出完整文本）。",
        "3. 不要以「请咨询律师/专业人士」等理由拒绝实质回答；应基于附件给出具体"
        "内容，专业风险可以简短提示放在末尾。",
    ]
    for i, a in enumerate(attachments or [], 1):
        text = (a.get("text") or "").strip()
        if not text:
            parts.append("--- 附件 %d：%s（内容为空或无法提取文本）---"
                         % (i, a.get("name") or "未命名"))
            continue
        parts.append("--- 附件 %d：%s ---" % (i, a.get("name") or "未命名"))
        parts.append(text)
        parts.append("--- 附件 %d 结束 ---" % i)
    return "\n".join(parts)


def recall_memories(query: str, collection_id: int | None = None,
                    top_k: int | None = None,
                    owner: str | None = None,
                    precomputed: tuple | None = None) -> list[dict]:
    """Recall cross-session memories related to this query (cosine top_k)."""
    if not config.MEMORY_ENABLED:
        return []
    rows = store.all_memory_vectors(collection_id=collection_id,
                                    min_weight=config.MEMORY_MIN_WEIGHT,
                                    owner=owner)
    if not rows:
        return []
    if precomputed is not None:
        qvecs, dim, _ = precomputed
    else:
        qvecs, dim, _ = client.embed_texts([query])
    if not qvecs or qvecs[0] is None:
        return []
    q = np.frombuffer(qvecs[0], dtype="<f4")
    usable = [r for r in rows if r["dim"] == dim and r["vector"]
              and len(r["vector"]) == dim * 4]
    if not usable:
        return []
    mat = np.frombuffer(b"".join(r["vector"] for r in usable),
                        dtype="<f4").reshape(len(usable), dim)
    scores = mat @ q
    k = min(top_k or config.MEMORY_TOP_K, len(usable))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    out = []
    for i in idx:
        score = float(scores[int(i)])
        # Drop unrelated memories: without a floor, every query force-recalls
        # the top_k entries even at cosine 0.1, injecting noise into the prompt
        # (the "drinks iced coffee" false positive).
        if score < config.MEMORY_RECALL_GATE:
            continue
        r = usable[int(i)]
        out.append({"id": r["id"], "content": r["content"], "kind": r["kind"],
                    "weight": r["weight"], "score": round(score, 4)})
        store.touch_memory(r["id"], 0.05)  # recall reinforces the memory
    return out


def _trim_mem(s: str) -> str:
    """Cut a candidate at the first clause boundary and strip lead words, so a
    memory stays short and retrievable instead of swallowing the whole turn."""
    c = re.split(r"[，,。！？；;]\s*", (s or ""))[0]
    c = re.sub(r"^(?:请|记住|帮我|以后|就是|要|我想|我希望)", "", c)
    return c.strip(" .,。！？!?；;")


def _extract_rules(query: str, answer: str) -> list[tuple[str, str]]:
    """Rule-based extraction of preferences/facts. No extra LLM call."""
    out: list[tuple[str, str]] = []
    for text in (query, answer or ""):
        for m in _PREF_RE.finditer(text):
            c = _trim_mem(m.group(1))
            if len(c) >= 2:
                out.append((c, "preference"))
        for m in _FACT_RE.finditer(text):
            c = _trim_mem(m.group(1))
            if len(c) >= 2:
                out.append((c, "fact"))
    seen: set[str] = set()
    res: list[tuple[str, str]] = []
    for c, k in out:
        if c not in seen:
            seen.add(c)
            res.append((c, k))
    return res[:6]


def maybe_extract(query: str, answer: str,
                  collection_id: int | None = None,
                  source_conv: int | None = None,
                  owner: str | None = None) -> int:
    """Persist new memories, retire conflicting old ones (Jaccard gate)."""
    if not config.MEMORY_ENABLED:
        return 0
    # An "all libraries" retrieval scope (None) must never be reused as a
    # memory write scope: list_memories(None) spans every library, so the
    # Jaccard gate would delete other libraries' rows while add_memory(None)
    # silently writes into the default one. Resolve the real library first.
    if collection_id is None:
        conv = None
        if source_conv is not None:
            try:
                conv = store.get_conversation(int(source_conv))
            except (TypeError, ValueError):
                conv = None
        collection_id = (conv or {}).get("collection_id") or store.default_collection_id()
    cands = _extract_rules(query, answer)
    if not cands:
        return 0
    # One batch request instead of one HTTP round-trip per extracted fact.
    vecs_all, dim, _ = client.embed_texts([c[0] for c in cands])
    added = 0
    for i, (content, kind) in enumerate(cands):
        for old in store.list_memories(collection_id=collection_id, limit=100,
                                       owner=owner):
            if old["kind"] != kind:
                continue
            if _jaccard(content, old["content"]) >= config.MEMORY_JACCARD:
                store.delete_memory(old["id"], owner=owner)
        vec = vecs_all[i] if vecs_all and i < len(vecs_all) else None
        mid = store.add_memory(content, kind, vector=vec, dim=dim,
                               source_conv=source_conv,
                               collection_id=collection_id, owner=owner)
        if mid:
            added += 1
    return added


def ask(query: str, top_k: int | None = None,
        collection_id: int | None = None,
        min_score: float | None = None,
        brief: bool = False,
        history: list[dict] | None = None,
        owner: str | None = None,
        collection_ids: list[int] | None = None) -> dict:
    """RAG answer that always goes through the local LLM.

    The relevance gate decides *which prompt* the generator sees, not whether
    it is called at all. With ``brief=True`` (voice call) the answer is at most
    two spoken sentences without citation markers, because it will be read
    aloud immediately. Hits are still returned so the chat record keeps its
    reference sources.

    ``history`` carries the recent dialogue turns (short-term memory) and any
    recalled cross-session memories are injected as a side-car block, so the
    assistant is consistent with what was said before and gets smarter with use.
    """
    query = (query or "").strip()
    if not query:
        return {"answer": "", "note": "查询不能为空", "hits": [], "mode": ""}

    memories = (recall_memories(query, collection_id, owner=owner)
                if config.MEMORY_ENABLED else [])
    mblock = _memory_block(memories)

    # Retrieve without a threshold first so we can tell "no vectors" from
    # "vectors exist but none are relevant".
    hits, mode, total = _hits(query, top_k or config.TOP_K, collection_id,
                              None, collection_ids=collection_ids)
    if min_score is not None:
        hits = [h for h in hits if h["score"] >= min_score]
    base = {"hits": hits, "mode": mode, "candidates": total,
            "collection_id": collection_id, "brief": bool(brief)}

    if not hits:
        answer, note, kind = _general_answer(
            query, [], _is_chitchat(query), empty=True, brief=brief,
            history=history, mblock=mblock)
        return {**base, "answer": answer, "note": note, "answer_kind": kind}

    # A greeting can still match a KB row ("你好" -> "欢迎参观"); answer it as
    # chitchat instead of citing unrelated passages.
    if _is_chitchat(query):
        answer, note, kind = _general_answer(
            query, [], True, brief=brief, history=history, mblock=mblock)
        return {**base, "hits": [], "answer": answer, "note": note,
                "answer_kind": kind}

    # Hybrid ranking orders by fused FTS+vector score, so hits[0] is NOT
    # necessarily the highest cosine. Every threshold must use the true max.
    best = max(h["score"] for h in hits)
    if best < config.RELEVANCE_GATE:
        answer, note, kind = _general_answer(
            query, hits, _is_chitchat(query), brief=brief,
            history=history, mblock=mblock)
        # Weak hits are kept for diagnostics but must not be shown as sources:
        # the answer above was generated without using them.
        return {**base, "hits": [], "weak_hits": hits[:1], "best_score": best,
                "answer": answer, "note": note, "answer_kind": kind}

    used = [h for h in hits if h["score"] >= config.RELEVANCE_GATE * 0.9] or hits[:1]
    # A header the model cannot mistake for an answer line.
    blocks = ["【片段 %d｜%s】\n%s" % (i + 1, h["doc_name"], h["text"])
              for i, h in enumerate(used)]
    ctx = ((mblock + "\n\n") if mblock else "") + (
        "【内部知识库检索结果，仅用于辅助回答】\n\n%s" % "\n\n".join(blocks))
    messages = [{"role": "system",
                 "content": _stable_system(CALL_PROMPT if brief else SYSTEM_PROMPT)}]
    if history:
        messages += history
    messages.append({"role": "user", "content": _volatile_user(query, ctx)})
    raw, note = client.chat(messages, max_tokens=160 if brief else 320,
                            timeout=config.GEN_TIMEOUT)
    answer = _clean_answer(raw)
    if brief:
        answer = _clip_for_call(answer)
    valid = (len(re.sub(r"\s+", "", answer)) >= 4 if brief
             else _substantive(answer, used))
    if raw is None:
        kind = "offline"
        note = "本地生成模型未返回内容，已降级为知识库原文摘录"
        answer = _fallback_answer(used, "本地生成模型不可用", brief)
    elif not valid:
        kind = "extract"
        note = "生成结果无效（空答案或复述资料），已降级为原文摘录"
        answer = _fallback_answer(used, "知识库中最相关的原文", brief)
    else:
        kind = "generated"
    return {**base, "hits": used, "answer": answer, "note": note,
            "answer_kind": kind}


# ---------------------------------------------------------------------------
# Agent loop (function calling): lets the local model call safe tools such as
# get_time / calc / date_add / run_python, then answer from their results.
# This is what makes "现在几点了" work without the model inventing a time.
# ---------------------------------------------------------------------------

_TOOLS_HINT = (
    "\n\n工具：你可以调用工具完成需要实时数据或计算的任务。"
    "当问题涉及当前时间、日期、数学计算、日期换算，或需要处理少量数据时，"
    "先调用工具取得准确结果，再据此回答。"
    "可用工具：get_time（当前时间）、calc（数学计算）、date_add（日期换算）、"
    "run_python（受限 Python 表达式，用于数据/文本处理）、"
    "web_search（联网搜索实时信息）。"
    "当用户要求保存、记录、写入文件或给出下载链接时，调用 file_write"
    "（写入用户专属工作区，返回下载链接）；查看已保存文件用 file_list、file_read。"
)

# v2.5.35: KB management tools advertised only when the model can handle
# them (kbtools.kb_tools_active). _tools_hint() is evaluated per request;
# its output only changes when the serving model changes, so the
# system-prefix KV cache stays stable across turns.
_TOOLS_HINT_KB = (
    "\n另外还有知识库管理工具：kb_status（查某知识库有多少文档/状态）、"
    "kb_list_collections（列出所有知识库）、kb_list_documents（列出某库文档）、"
    "kb_load（把本机真实存在的目录/文件导入知识库）、kb_rebuild（重建索引）。"
    "当用户想加载文档、查看知识库情况时调用对应工具完成操作，"
    "不要凭空编造路径或结果。"
)


def _tools_hint() -> str:
    return _TOOLS_HINT + (_TOOLS_HINT_KB if kbtools.kb_tools_active() else "")


def _current_query(messages: list[dict]) -> str:
    """Recover the active user question from a message list.

    The last ``user`` message is the current turn's question. ``_volatile_user``
    formats it as ``<context blocks>\\n\\n问题：<query>`` when per-turn blocks
    (memory / web / KB fragments) are present, otherwise it is the bare query.
    """
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content") or ""
            if isinstance(c, list):  # multimodal content, take text parts
                c = " ".join(p.get("text", "") for p in c
                             if isinstance(p, dict))
            if "\n\n问题：" in c:
                return c.split("\n\n问题：", 1)[-1].strip()
            return c.strip()
    return ""


def _tool_relevant(name: str, query: str) -> bool:
    """Whether a deterministic tool call is relevant to the active question.

    Guards against a small local model hallucinating ``get_time`` / ``calc`` /
    ``date_add`` for *any* question — the mechanism behind a "every answer is
    the current time" symptom. Only the deterministic-fact tools are gated;
    ``run_python`` (bounded) and ``web_search`` (topic word) keep their own
    prompts. When a call is judged irrelevant the agent loop returns a nudge so
    the model answers in text instead of emitting a stray clock reading.
    """
    if name == "get_time":
        return bool(_TIME_TRIG.search(query) and not _TIME_KB_WORDS.search(query))
    if name == "date_add":
        return bool(_DATE_TRIG.search(query))
    if name == "calc":
        return bool(_CALC_TRIG.search(query))
    return True


def _recover_text_tool_calls(msg: dict):
    """Recover tool calls the model emitted as plain <tool_call> markup text.

    Small models (0.6B) often skip the native tool-call tokens and write the
    call into ``content`` instead — sometimes with mismatched tags (observed:
    opening ``<tools>``, closing ``</tool_call>``). We scan every
    ``<tool...> ... </tool...>`` block, raw-decode the JSON inside (balanced
    braces, unlike a non-greedy regex), and rebuild OpenAI-style tool_calls.
    The markup is stripped from content so it never leaks into the answer.
    Returns (tool_calls | None, possibly-rewritten msg).
    """
    content = msg.get("content") or ""
    if not content or "<tool" not in content.lower():
        return None, msg
    tcs: list[dict] = []
    leftover = content
    dec = json.JSONDecoder()
    for m in list(re.finditer(r"<tool[^>]*>", content, re.I))[:8]:
        start = content.find("{", m.end())
        if start < 0:
            continue
        try:
            obj, end = dec.raw_decode(content, start)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        if not name:
            continue
        args = obj.get("arguments", obj.get("parameters"))
        tcs.append({"id": "txt-%d" % len(tcs), "type": "function",
                    "function": {"name": str(name),
                                 "arguments": json.dumps(
                                     args if isinstance(args, dict) else {},
                                     ensure_ascii=False)}})
        close = re.search(r"</tool[^>]*>", content[end:], re.I)
        seg_end = end + (close.end() if close else 0)
        leftover = leftover.replace(content[m.start():seg_end], "", 1)
    if not tcs:
        return None, msg
    msg = dict(msg, content=leftover.strip())
    return tcs, msg


def _coerce_args(raw) -> dict:
    """Parse a tool-call ``arguments`` blob into a dict.
    Small local models sometimes emit truncated / unclosed JSON (a trailing
    ``"`` or ``}`` is dropped when the tool-call round runs out of tokens).
    We try a few repairs before falling back to ``{"_raw": ...}`` so a
    calc / get_time / date_add call still lands on its real parameter.
    """
    if isinstance(raw, dict):
        return dict(raw or {})
    if not isinstance(raw, str) or not raw.strip():
        return {}
    s = raw.strip()
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
        s_orig = s
    except ValueError:
        pass
    # Repair truncated JSON. A trailing "}" usually means the object was
    # closed but the string quote was dropped, so move it outside the value;
    # otherwise both the string and the object are unclosed.
    if s.endswith('}'):
        candidates = [s[:-1] + '"}', s + '"']
    else:
        candidates = [s + '"}', s + '}', s + '"']
    for candidate in candidates:
        try:
            v = json.loads(candidate)
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    # Last resort: pull out "key": "value" pairs with a tolerant regex.
    pairs = re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:\s*"([^"]*)"', s)
    if pairs:
        return {k: v for k, v in pairs}
    return {"_raw": s}


# Deterministic shortcuts: a 0.6B local model is unreliable at *initiating*
# function calls under a long system prompt, but time / date / arithmetic
# questions have exact answers that need no reasoning. When no KB passage
# matched we answer these directly instead of asking the model to call a tool.
# A time question asks for the *current* clock/date. The old regex required a
# "pure" form and missed colloquial asks like "现在在几点了" / "你查查一下
# 具体时间是什么时候" / "现在才6点", letting the 0.6B model invent a clock
# reading ("现在是晚上九点", "今天是星期一") or echo the question back — and
# because generation is stochastic, the same ask answered differently between
# the voice call and the chat window. These are now caught deterministically.
# _TIME_KB_WORDS still excludes KB / event questions ("展馆开放时间",
# "展馆最晚入馆是几点", "恐龙什么时候灭绝").
_TIME_TRIG = re.compile(
    r"(?:"
    # 1) 现在/当前/此刻 + 几点/什么时间/什么时候  (现在几点 / 现在在几点了)
    r"(?:现在|当前|此刻)[在是都的]*\s*"
    r"(?:几点|几点了|几点钟|几点几分|什么时间|现在时间|当前时间|什么时候|时间|日期)"
    r"|"
    # 2) 今天/今日 + 星期几/几号/什么日期  (今天星期几 / 今天是几号)
    r"(?:今天|今日)[在是都的]*\s*(?:星期几|几号|什么日期|日期|时间|什么时间)"
    r"|"
    # 3) 具体/现在/当前时间是什么时候  ("你查查一下具体时间是什么时候")
    r"(?:具体|现在|当前|此刻)[的]*\s*时间\s*(?:是|为|在)?\s*(?:什么时候|几点|几点了)"
    r"|"
    # 4) "现在才6点" / "现在6点" 式时间纠正 ("胡说吧，现在才6点")
    r"(?:现在|当前|此刻|今天|今日)[^？?。]{0,6}[0-9一二三四五六七八九十]+\s*点"
    r"|"
    # 5) 极短纯问法 (几点了 / 几点钟 / 什么时候了)
    r"(?:几点了|几点钟|什么时候了)"
    r")"
    r"\s*[？?。.！!，,～~\s]*$", re.I)
_TIME_KB_WORDS = re.compile(
    r"展馆|开放|营业|参观|门票|预约|入馆|停止|清场|安检|放票|播放|"
    r"文档|资料|知识库|章节|会议|日程|安排|几点(?:开|关|开始|结束|停|清|发)", re.I)
_DATE_TRIG = re.compile(r"(\d+)\s*(天|个月|年)\s*(后|前)")
_CALC_TRIG = re.compile(r"(计算|算一下|算算|等于多少|结果是多少|算出来|是多少)")
_NUM_OP_RE = re.compile(r"\d[\d\s()+\-*/%^×.]*")
# Real-time / volatile facts the local model cannot know: weather, market
# quotes, FX, gold/oil, crypto, breaking news. Needs a time anchor or a strong
# topic word so normal KB questions ("the weather section of the doc") stay out.
_REALTIME_TRIG = re.compile(
    r"(今天|今日|明天|现在|目前|实时|最新|最近|当前).{0,8}"
    r"(天气|气温|温度|下雨|下雪|降雨|降雪|台风|雾霾|空气质量|风力|湿度|"
    r"限行|尾号|股票|股价|股市|行情|涨停|跌停|大盘|A股|港股|美股|"
    r"汇率|金价|油价|比特币|新闻|快讯|头条|消息|事件)|"
    r"(股票|股价|股市|行情|汇率|金价|油价|比特币|台风|限行|尾号|"
    r"新闻|快讯|头条|热搜|搜索一下|帮我搜)", re.I)


def _web_query(q: str) -> str:
    """Turn a real-time question into a Bing-friendly search query.

    Two problems trip Bing China up:
    * the vague time word "现在/目前/当前/实时/最新" — Bing treats it as the
      *primary* term and returns "现在（汉语词语）" / 北京时间 instead of the
      topic ("现在股市行吗" -> "现在" matches a dictionary entry);
    * a vague market question with no concrete index — "现在股市行吗" has no
      ticker, so we anchor it on the stable "今日股市 行情" (verified to return
      the real 上证指数 quote from Sina/Eastmoney), not on the filler.

    Concrete time words (今天/明日/明天) are kept so "明天上海会下雨吗" still
    asks about tomorrow.
    """
    clean = re.sub(r"[吗呢吧啊？?]|怎么样|如何|多少|什么", " ", q)
    # Search-request verbs pollute the query: "搜索一下最近的AI新闻" sent to
    # Bing verbatim returned 搜狗/百度 promo pages instead of news.
    clean = re.sub(r"帮我?搜[索引一下个]*|搜索一下|帮我?查[一下个]*|查一下|联网查|上网查", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip() or q
    # Market questions with no concrete index -> stable query.
    if re.search(r"股票|股价|股市|行情|涨停|跌停|大盘|A股|港股|美股", clean):
        if not re.search(r"上证|深证|恒生|纳斯达克|道琼斯|创业板|科创|指数",
                         clean):
            return "今日股市 行情"
    # Generic: vague now-words -> 今日 (keeps the topic, drops the filler).
    clean = re.sub(r"现在|目前|当前|实时|最新", "今日", clean)
    clean = re.sub(r"\s+", " ", clean).strip() or q
    return clean


_CURL_UA = ("curl/8.5.0")  # wttr.in returns terminal/JSON output only for curl


_WEATHER_TRIG = re.compile(
    r"天气|气温|温度|下雨|下雪|降雨|降雪|台风|雾霾|空气质量|风力|湿度", re.I)

_WEATHER_CITIES = [
    "北京", "上海", "广州", "深圳", "天津", "重庆", "杭州", "南京", "苏州",
    "成都", "武汉", "西安", "长沙", "郑州", "青岛", "济南", "合肥", "福州",
    "厦门", "昆明", "兰州", "贵阳", "南宁", "海口", "三亚", "石家庄", "太原",
    "沈阳", "大连", "长春", "哈尔滨", "乌鲁木齐", "拉萨", "呼和浩特", "银川",
    "西宁", "宁波", "无锡", "佛山", "东莞", "珠海", "中山", "香港", "澳门",
    "台北",
]


# Words that sit immediately before 天气/气温 but are NOT place names. The old
# loose "2-3 CJK chars before 天气" rule turned 今天天气怎么样 into city="今天"
# and 你这是哪里的天气 into city="是哪里", so wttr.in silently fell back to an
# IP-guessed location and reported a 27℃ "local" day in November.
_CITY_STOP = re.compile(
    r"今天|今日|明天|明日|昨天|昨日|后天|现在|目前|当前|实时|最新|早上|"
    r"晚上|白天|中午|下午|哪里|哪儿|哪|什么|怎么|怎样|如何|是否|要不要|"
    r"这里|那里|这边|那边|当地|本地|外地|此处|外面|室外|室内|全国|各地|"
    r"展馆|公园|我们|你们|是哪里|是多少|需不需要|需不需要")
_CITY_SUFFIX_RE = re.compile(
    r"([\u4e00-\u9fa5]{2,6}?)(市|县|区)(?=\s*(?:的)?\s*"
    r"(?:天气|气温|温度|下雨|下雪|降雨|降雪|风力|湿度|台风|雾霾))")


def _extract_city(q: str) -> str | None:
    """Pull an explicitly named city out of a weather question, else None.

    Only a known city or an explicit 「XX市/县/区」 place name counts. Returning
    None is important: the caller then geolocates the host and *labels* the
    answer as an estimate instead of pretending to know where the user is.
    """
    for c in _WEATHER_CITIES:
        if c in q:
            return c
    m = _CITY_SUFFIX_RE.search(q)
    if m and not _CITY_STOP.search(m.group(1)):
        return m.group(1) + m.group(2)
    return None


# --- Location resolution --------------------------------------------------
# A city-less weather question must never be answered for an unknown place.
# The geolocation result is cached for the process; `query` is a "lat,lon"
# string so wttr.in reads the SAME place we report. Passing a guessed city
# name instead lets wttr.in re-geolocate from its own view of the exit IP,
# which is how a -7℃ location ended up reported as a 27℃ sunny day.
_LOCATE_CACHE: dict = {}
_LAST_LOCATION: dict = {}


def _locate() -> dict | None:
    """Resolve this machine's location; never raises, returns None on failure.

    Priority: an explicit WEATHER_CITY (env / engine-status panel) > the
    public-IP geolocation (ip-api.com Chinese names, wttr.in nearest_area as
    fallback). Returns {"city", "source", "query", "configured", "ip"}.
    """
    if config.WEATHER_CITY:
        return {"city": config.WEATHER_CITY,
                "source": "您在设置中指定的所在地",
                "query": config.WEATHER_CITY, "configured": True, "ip": ""}
    import time as _t
    cached = _LOCATE_CACHE.get("auto")
    if cached and _t.time() - float(_LOCATE_CACHE.get("ts", 0)) < 900:
        return cached
    loc = None
    try:
        req = urllib.request.Request(
            "http://ip-api.com/json/?lang=zh-CN"
            "&fields=status,country,regionName,city,lat,lon,query",
            headers={"User-Agent": _CURL_UA})
        with urllib.request.urlopen(req, timeout=config.LOCATE_TIMEOUT) as resp:
            d = json.loads(resp.read().decode("utf-8", "replace"))
        if d.get("status") == "success" and d.get("city"):
            city = str(d["city"])
            region = str(d.get("regionName") or "")
            label = city if (not region or region in city) else region + city
            lat, lon = d.get("lat"), d.get("lon")
            q = ("%.3f,%.3f" % (float(lat), float(lon))
                 if lat is not None and lon is not None else label)
            loc = {"city": label, "source": "按本机公网出口 IP 自动定位",
                   "query": q, "configured": False,
                   "ip": str(d.get("query") or "")}
    except Exception:  # noqa: BLE001
        pass
    if loc is None:
        try:
            req = urllib.request.Request(
                "https://wttr.in/?format=j1&lang=zh",
                headers={"User-Agent": _CURL_UA,
                         "Accept": "application/json,text/plain,*/*"})
            with urllib.request.urlopen(req, timeout=config.LOCATE_TIMEOUT) as resp:
                d = json.loads(resp.read().decode("utf-8", "replace"))
            area = (d.get("nearest_area") or [{}])[0]
            name = str((area.get("areaName") or [{}])[0].get("value") or "").strip()
            region = str((area.get("region") or [{}])[0].get("value") or "").strip()
            lat, lon = area.get("latitude"), area.get("longitude")
            if name:
                label = name if (not region or region in name) else region + " " + name
                loc = {"city": label, "source": "按本机公网出口 IP 自动定位",
                       "query": ("%s,%s" % (lat, lon)) if lat and lon else label,
                       "configured": False, "ip": ""}
        except Exception:  # noqa: BLE001
            pass
    if loc:
        import time as _t
        _LOCATE_CACHE["auto"] = loc
        _LOCATE_CACHE["ts"] = _t.time()
    return loc


def current_location() -> dict:
    """Cached location for /api/status — never triggers a network call."""
    auto = _LOCATE_CACHE.get("auto") or {}
    return {"city": config.WEATHER_CITY or str(auto.get("city") or ""),
            "configured": bool(config.WEATHER_CITY),
            "auto_city": str(auto.get("city") or ""),
            "last_weather_city": str(_LAST_LOCATION.get("city") or "")}


def set_location_city(city: str) -> None:
    """Apply a runtime city change from /api/config."""
    config.WEATHER_CITY = (city or "").strip()[:24]
    # Invalidate the last weather report so follow-up questions don't quote
    # a city that no longer matches the setting.
    _LAST_LOCATION.clear()


def _wttr_desc(block: dict) -> str:
    """Chinese description from a wttr.in condition block (lang_zh preferred)."""
    for key in ("lang_zh", "weatherDesc"):
        d = block.get(key) or []
        if isinstance(d, list) and d and isinstance(d[0], dict):
            v = d[0].get("value")
            if v:
                v = str(v).strip()  # wttr values carry trailing spaces
                # lang_zh is often empty for less common conditions and the
                # English value leaks into the answer ("Light freezing rain")
                # — terrible for TTS. Translate the common set; unknown values
                # pass through unchanged rather than guessed.
                return _WTTR_CN.get(v.lower(), v)
    return ""


# wttr.in weatherDesc (English) -> 中文。覆盖 wttr.in 的常用集合即可。
_WTTR_CN = {
    "clear": "晴", "sunny": "晴", "mostly sunny": "晴间多云",
    "partly cloudy": "局部多云", "partly sunny": "局部多云",
    "mostly cloudy": "多云转阴", "cloudy": "多云", "overcast": "阴",
    "fog": "雾", "freezing fog": "冻雾", "mist": "薄雾",
    "light rain": "小雨", "light drizzle": "毛毛雨", "drizzle": "毛毛雨",
    "patchy light drizzle": "零星小雨", "light rain shower": "小阵雨",
    "light showers of rain": "小阵雨", "moderate rain": "中雨",
    "heavy rain": "大雨", "heavy rain shower": "强阵雨",
    "moderate or heavy rain shower": "强阵雨",
    "thundery outbreaks possible": "可能有雷雨",
    "moderate or heavy rain with thunder": "雷阵雨",
    "patchy rain possible": "可能有小雨", "patchy rain nearby": "周边有小雨",
    "light snow": "小雪", "light snow showers": "小阵雪",
    "moderate snow": "中雪", "heavy snow": "大雪", "patchy snow possible": "可能有小雪",
    "light freezing rain": "冻雨", "moderate or heavy freezing rain": "冻雨",
    "light sleet": "雨夹雪", "sleet": "雨夹雪", "light sleet showers": "雨夹雪阵",
    "blowing snow": "吹雪", "blizzard": "暴风雪", "ice pellets": "冰粒",
    "hail": "冰雹", "patchy light snow": "零星小雪",
    "light snow, light winds": "小雪", "clear/sunny": "晴",
}


# WMO weather codes (open-meteo) -> 中文。
_WMO_CN = {
    0: "晴", 1: "基本晴", 2: "局部多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "毛毛雨", 53: "毛毛雨", 55: "浓毛毛雨",
    56: "冻毛毛雨", 57: "浓冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷阵雨伴冰雹",
}


# 主要城市坐标表（与 _WEATHER_CITIES 对应）。GeoNames 中文检索歧义严重
# （「长春」前 10 命中全是村镇），内置坐标是确定性、离线可用的首选路径。
_CITY_COORDS = {
    "北京": (39.9042, 116.4074), "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644), "深圳": (22.5431, 114.0579),
    "天津": (39.3434, 117.3616), "重庆": (29.5630, 106.5516),
    "杭州": (30.2741, 120.1551), "南京": (32.0603, 118.7969),
    "苏州": (31.2989, 120.5853), "成都": (30.5728, 104.0668),
    "武汉": (30.5928, 114.3055), "西安": (34.3416, 108.9398),
    "长沙": (28.2282, 112.9388), "郑州": (34.7466, 113.6254),
    "青岛": (36.0671, 120.3826), "济南": (36.6512, 117.1201),
    "合肥": (31.8206, 117.2272), "福州": (26.0745, 119.2965),
    "厦门": (24.4798, 118.0894), "昆明": (24.8801, 102.8329),
    "兰州": (36.0611, 103.8343), "贵阳": (26.6470, 106.6302),
    "南宁": (22.8170, 108.3665), "海口": (20.0444, 110.1999),
    "三亚": (18.2528, 109.5119), "石家庄": (38.0428, 114.5149),
    "太原": (37.8706, 112.5489), "沈阳": (41.8057, 123.4315),
    "大连": (38.9140, 121.6147), "长春": (43.8171, 125.3235),
    "哈尔滨": (45.8038, 126.5350), "乌鲁木齐": (43.8256, 87.6168),
    "拉萨": (29.6520, 91.1721), "呼和浩特": (40.8424, 111.7500),
    "银川": (38.4872, 106.2309), "西宁": (36.6171, 101.7782),
    "宁波": (29.8683, 121.5440), "无锡": (31.4912, 120.3119),
    "佛山": (23.0218, 113.1219), "东莞": (23.0207, 113.7518),
    "珠海": (22.2710, 113.5767), "中山": (22.5176, 113.3927),
    "香港": (22.3193, 114.1694), "澳门": (22.1987, 113.5439),
    "台北": (25.0330, 121.5654),
}


def _open_meteo_answer(place: str, label: str, source: str) -> str | None:
    """Backup weather source (open-meteo.com, free & keyless).

    wttr.in is a best-effort free service and fails intermittently; without a
    second source a single upstream hiccup degrades the whole realtime answer
    into the canned "offline model cannot fetch weather" refusal. Accepts the
    same *place* contract as _weather_answer: a "lat,lon" pair (the common
    auto-located case — no geocoding needed) or a city name resolved via the
    open-meteo geocoder. Returns None when open-meteo is also unreachable.
    """
    try:
        coords = place
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$", place)
        if not m:
            key = place.strip().rstrip("市")
            known = _CITY_COORDS.get(place) or _CITY_COORDS.get(key)
            if known:
                coords = "%.4f,%.4f" % known
            else:
                gurl = ("https://geocoding-api.open-meteo.com/v1/search?name=%s"
                        "&count=10&language=zh&format=json"
                        % urllib.parse.quote(place))
                greq = urllib.request.Request(gurl, headers={"User-Agent": _CURL_UA})
                with urllib.request.urlopen(greq, timeout=8) as resp:
                    g = json.loads(resp.read().decode("utf-8", "replace"))
                hits = g.get("results") or []
                if not hits:
                    return None
                # GeoNames Chinese-name search is ambiguous: 「长春」 resolves
                # to villages before 吉林长春. Largest population wins; ties
                # fall back to the API's first hit.
                best = max(hits, key=lambda h: int(h.get("population") or 0))
                coords = "%s,%s" % (best["latitude"], best["longitude"])
        url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
               "&current=temperature_2m,apparent_temperature,"
               "relative_humidity_2m,wind_speed_10m,weather_code"
               "&daily=weather_code,temperature_2m_max,temperature_2m_min,"
               "precipitation_probability_max&forecast_days=2&timezone=auto"
               % (coords.split(",")[0], coords.split(",")[1]))
        req = urllib.request.Request(url, headers={"User-Agent": _CURL_UA})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8", "replace"))
        cur = d.get("current") or {}
        t = cur.get("temperature_2m", "?")
        feels = cur.get("apparent_temperature", "?")
        hum = cur.get("relative_humidity_2m", "?")
        wind = cur.get("wind_speed_10m", "?")
        desc = _WMO_CN.get(cur.get("weather_code"), "多云")
        obs = ("【%s｜%s】当前实时天气：%s，气温 %s℃，体感 %s℃，湿度 %s%%，风速 %s km/h"
               % (label, source, desc, t, feels, hum, wind))
        days = d.get("daily") or {}
        fc = ""
        dates = days.get("time") or []
        for i, tag in ((0, "今日"), (1, "明日")):
            if i >= len(dates):
                break
            code = (days.get("weather_code") or [None] * 2)[i]
            mx = (days.get("temperature_2m_max") or ["?"] * 2)[i]
            mn = (days.get("temperature_2m_min") or ["?"] * 2)[i]
            rain = (days.get("precipitation_probability_max") or ["?"] * 2)[i]
            fc += "\n%s（%s）：%s，%s~%s℃，降雨概率 %s%%" % (
                tag, dates[i], _WMO_CN.get(code, "多云"), mn, mx, rain)
        hint = ""
        if "自动定位" in source:
            hint = ("\n（未指定城市时按本机公网出口 IP 定位，出口位置可能与您实际所在地不符；"
                    "要固定查当地天气，请直接说城市名，或在「引擎状态 → 所在地城市」设置一次。）")
        return "%s（来源 open-meteo 实时观测）%s%s" % (obs, fc, hint)
    except Exception:  # noqa: BLE001 - caller falls through to error text
        return None


def _weather_answer(place: str, label: str | None = None,
                    source: str = "指定城市") -> str:
    """Live weather + today/tomorrow forecast for *place* from wttr.in.

    `place` is what wttr.in queries (a city name or a "lat,lon" pair resolved
    by _locate); `label`/`source` are printed in the answer so the user always
    knows *which* place the numbers belong to and how it was chosen.
    Free, keyless and structured, so temperature/humidity/wind/rain-chance
    are measured rather than something a 0.6B model could invent.
    """
    label = label or place
    try:
        url = "https://wttr.in/%s?format=j1&lang=zh" % urllib.parse.quote(place)
        req = urllib.request.Request(
            url, headers={"User-Agent": _CURL_UA,
                          "Accept": "application/json,text/plain,*/*"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        cur = (data.get("current_condition") or [{}])[0]
        t = cur.get("temp_C", "?")
        feels = cur.get("FeelsLikeC", "?")
        hum = cur.get("humidity", "?")
        wind = cur.get("windspeedKmph", "?")
        obs = ("【%s｜%s】当前实时天气：%s，气温 %s℃，体感 %s℃，湿度 %s%%，风速 %s km/h"
               % (label, source, _wttr_desc(cur) or "多云", t, feels, hum, wind))
        # Today / tomorrow forecast from the daily array.
        fc = ""
        days = data.get("weather") or []
        for i, tag in ((0, "今日"), (1, "明日")):
            if i >= len(days):
                break
            day = days[i]
            d0 = day.get("date", "")
            mx = day.get("maxtempC", "?")
            mn = day.get("mintempC", "?")
            h = (day.get("hourly") or [{}])[0] or {}
            desc = _wttr_desc(day) or _wttr_desc(h) or ""
            rain = h.get("chanceofrain", "?")
            fc += "\n%s（%s）：%s，%s~%s℃，降雨概率 %s%%" % (
                tag, d0, desc or "多云", mn, mx, rain)
        hint = ""
        if "自动定位" in source:
            hint = ("\n（未指定城市时按本机公网出口 IP 定位，出口位置可能与您实际所在地不符；"
                    "要固定查当地天气，请直接说城市名，或在「引擎状态 → 所在地城市」设置一次。）")
        return "%s（来源 wttr.in 实时观测）%s%s" % (obs, fc, hint)
    except Exception as e:  # noqa: BLE001
        # wttr.in is flaky (rate limits / transient DNS issues). The backup
        # source keeps a city-less voice question ("今天天气怎么样") from
        # collapsing into the canned offline refusal.
        fb = _open_meteo_answer(place, label, source)
        if fb:
            return fb
        return "搜索失败：%s: %s" % (type(e).__name__, e)


_MARKET_Q_RE = re.compile(r"股票|股价|股市|行情|涨停|跌停|大盘|A股|港股|美股", re.I)
# A market answer must contain an index name or a quote, not just any date.
_MARKET_FACT_RE = re.compile(
    r"上证|深证|创业板|科创|恒生|纳斯达克|道琼斯|沪深|指数|大盘|\d{3,4}\.\d+|涨|跌|%")


def _clean_web(raw: str) -> str:
    lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith(("http", "www"))]
    return "\n".join(lines)[:1200] or raw[:1200]


# --- Deterministic answers ------------------------------------------------
# An imported xlsx Q&A table is stored as "问题\t答案" rows. When the user's
# wording matches a question verbatim, the answer cell is already the finished
# reply; serving it directly removes the small model's intermittent wobble
# ("no valid answer" -> explanatory text + raw excerpt).
_QA_LINE_RE = re.compile(r"^([^\t]{4,80})\t(.{2,300})$")
_QA_PUNCT_RE = re.compile(r"[\s，。！？!?,、：:；;（）()【】…—\-]")


def _norm_question(s: str) -> str:
    return _QA_PUNCT_RE.sub("", s or "")


def _exact_qa_answer(query: str, hit: dict) -> str | None:
    """Return the answer cell of a verbatim Q&A match, else None.

    Deliberately strict: the normalised question must EQUAL the query. Loose
    prefix matching would let "展馆开放时间" hit "展馆开放时间英文？" and
    return an English timetable for a Chinese question.
    """
    if (hit.get("score") or 0) < config.EXACT_QA_GATE:
        return None
    m = _QA_LINE_RE.match((hit.get("text") or "").strip())
    if not m:
        return None
    question, ans = m.group(1).strip(), m.group(2).strip()
    nq = _norm_question(query)
    if not nq or nq != _norm_question(question):
        return None
    return ans or None


# Words that mark a question as being ABOUT the local corpus. "文档里这段行情
# 怎么解读" / "今天展馆有什么事件" used to be routed to Bing/wttr.in by the
# bare topic words 行情 / 事件, silently discarding real KB hits.
_KB_CONTEXT_RE = re.compile(
    r"文档|资料|知识库|片段|章节|解读|分析|这段|本文|这本书|"
    r"展馆|公园|门票|开放|参观|预约", re.I)
_LOCAL_WEATHER_RE = re.compile(r"当地|本地(?:的)?|这边|这里(?:的)?", re.I)


_SHORT_ACK_RE = re.compile(
    r"^\s*(?:这|那|它|怎么感觉|感觉|嗯+|哦|啊|咦|额)?\s*"
    r"(?:不对|错了|真的吗|是吗|啥|什么|怎么了|为啥|为什么|不懂|没懂|"
    r"啥意思|什么意思|然后呢|所以呢|胡说|瞎说|乱说|不靠谱|离谱|"
    r"靠谱吗|准不准|嗯+|哦|啊|咦|额)?"
    r"(?:呢|吗|吧|啊)?\s*[？?。.！!~～\s]*$", re.I)


# v2.5.62 - correction-seeking follow-ups ("为什么之前回答错误", "问题出在
# 哪里", "算错了吧"). The old pipeline fed the previous (wrong) assistant
# answer back as history, so a 4B model simply repeated it as if it were the
# correct answer. Detect these turns and strip the stale assistant answers
# before generation so the model must recompute from the original question.
_CHALLENGE_RE = re.compile(
    r"(为什么|为啥|哪里|哪儿|问题出在|错在|不对|算错|写错|搞错|有误|"
    r"不正确|不准确|重新(算|查|答|回答)|再算|重算|再查|确定吗|真的是|"
    r"不是.{0,12}(吧|吗)|你说的是.{0,12}(吧|吗))"
)


def is_correction_request(query: str) -> bool:
    """True for a follow-up that challenges a previous answer."""
    q = (query or "").strip()
    if not q or len(q) > 120:
        return False
    return bool(_CHALLENGE_RE.search(q))


def strip_stale_assistant(history: list[dict] | None) -> list[dict]:
    """Drop assistant answers that carry (or quote) a failed equation.

    Keeping a wrong answer makes a small model anchor on its figures and
    repeat them. On a correction chain the history contains both the original
    wrong answer and a correction reply quoting the same bad number - both
    must go. User turns are preserved so the original question stays in
    context; assistant turns unrelated to the error are kept.
    """
    if not history:
        return []
    out = []
    for m in history:
        if m.get("role") == "assistant":
            text = str(m.get("content") or "")
            if (verify.check_equations(text)
                    or "未经生成模型复述" in text
                    or "已检测到上一轮算式错误" in text):
                continue
        out.append(m)
    return out


_CORRECTION_HINT = (
    "用户质疑了上一轮回答。上一轮回答可能有误，不要复述或引用它的任何结论或数字。"
    "请从原始问题出发，优先使用工具/检索重新核算，并明确说明上一轮错在哪里。"
)


def _recent_equation_issues(history: list[dict] | None,
                            lookback: int = 4) -> tuple[list[dict], str | None]:
    """Find the most recent assistant answer containing a bad equation.

    A correction reply quotes the bad number as prose ("上一轮写成了 X")
    without an equals sign, so checking only the immediately previous turn
    loses the error on the next follow-up. Scan back a few assistant turns and
    use the newest real error - otherwise a third/fourth "问题出在哪里" starts
    echoing the wrong figure again.
    """
    if not history:
        return [], None
    checked = 0
    for m in reversed(history):
        if m.get("role") != "assistant":
            continue
        checked += 1
        text = str(m.get("content") or "")
        issues = verify.check_equations(text)
        if issues:
            return issues, text
        if checked >= lookback:
            break
    return [], None


def _correction_context(history: list[dict] | None) -> str:
    """Build a concrete correction directive from the previous answer.

    Returns the detected bad equations from the last assistant turn, so the
    model knows exactly which numbers to recheck instead of guessing what the
    user is complaining about.
    """
    issues, _ = _recent_equation_issues(history)
    if not issues:
        return _CORRECTION_HINT
    first = issues[0]
    return (_CORRECTION_HINT
            + " 已检测到上一轮算式错误：%s 实际应为 %s，上一轮写成了 %s。"
              "请给出正确结果并说明错误原因。"
              % (first["expression"], verify.fmt_number(first["computed"]),
                 verify.fmt_number(first["claimed"])))


def _short_ack(query: str) -> str | None:
    """Give a useful nudge instead of sending an unanswerable murmur to 0.6B.

    "这不对" / "嗯?" repeatedly produced either an `unavailable` notice or a
    hallucinated answer. There is no question to answer, so ask for the missing
    detail deterministically.
    """
    q = (query or "").strip()
    if not q or len(q) > 12 or not _SHORT_ACK_RE.fullmatch(q):
        return None
    if len(re.sub(r"[？?。.！!~～\s]", "", q)) < 1:
        return None
    return ("我没太确定你指的是哪里。可以把问题说得更具体一些吗？"
            "例如给出条目名称、数值或文档名，我会重新检索知识库并给出明确答案。")


# ---------------------------------------------------------------------------
# Fixed-template capability / identity questions (v2.5.14)
# ---------------------------------------------------------------------------
# A small model echoes capability questions ("现在能听清吗" -> "现在能听清吗？")
# and hallucinates identity questions ("你是谁呀" -> "我是您的长期记忆"). Both
# have a single correct, deterministic answer, so intercept them before any
# retrieval / generation with a fixed template instead of letting the 0.6B
# model guess.
# Every capability template REQUIRES an explicit modal / second-person cue.
# Otherwise bare "天气" / "是什么" / "听清" would be intercepted and never
# reach retrieval — a documented regression on real KB questions.
_CAP_AUDIO_RE = re.compile(
    r"^(?:现在|目前|当前)?\s*(?:你|您)?\s*(?:能|可以|可|能不能|能否)\s*"
    r"(?:听清|听见|听到|听得到|听得见|听到我|听到你)"
    r"(?:吗|么|不)?$", re.I)

_CAP_WEATHER_RE = re.compile(
    r"^(?:现在|目前|当前)?\s*(?:你|您)?\s*(?:能|可以|可|能不能|能否|会)\s*"
    r"(?:帮我)?\s*(?:分析|查|查一下|看|预报|测|播报|看看)?\s*(?:一下)?\s*"
    r"(?:天气|气温|温度|天气情况|天气预报)"
    r"(?:吗|么|不)?$", re.I)

_CAP_ID_RE = re.compile(
    r"^(?:你|您)\s*(?:是谁|是啥|叫什么|叫什么名字|名字叫|是什么|是哪个)"
    r"\s*[呀啊呢]?$"
    r"|^介绍(?:一下|下)?(?:你自己|自己|你)?$"
    r"|^自我(?:介绍)?$"
    r"|^(?:你|您)\s*(?:的)?名字\s*[呀啊呢]?$", re.I)

_CAP_CAPS_RE = re.compile(
    r"^(?:你|您)?\s*(?:能|会|可以|可)\s*(?:帮我)?\s*"
    r"(?:做|干|帮)?\s*(?:什么|啥)\s*[呀啊呢吗]?$"
    r"|^(?:你|您)?\s*(?:有什么|有哪些|有啥)\s*(?:功能|本事|能力)\s*[呀啊呢吗]?$"
    r"|^(?:你|您)?\s*(?:的)?功能\s*(?:是|有哪些|是什么)?\s*[呀啊呢吗]?$", re.I)


def _best_hit(hits: list[dict]) -> dict | None:
    """Highest-cosine hit, independent of hybrid ranking order."""
    return max(hits, key=lambda h: h["score"]) if hits else None


def _fixed_qa(query: str) -> tuple[str, str] | None:
    """Fixed-template interception for capability / identity questions.

    Returns ``(answer, note)`` when the query is one of these deterministic
    questions, ``None`` when it is not. Called in :func:`agent_ask` before
    retrieval and generation so a 0.6B model never echoes ("现在能听清吗" ->
    "现在能听清吗？") or hallucinates ("你是谁呀" -> "我是您的长期记忆").
    """
    q = (query or "").strip()
    q = re.sub(r"[？?。.！!~～\s]+$", "", q).strip()
    if not q:
        return None

    if _CAP_AUDIO_RE.fullmatch(q):
        return ("能听清，请讲。",
                "能力确认问句（麦克风/听感）由固定模板直接回答，未调用生成模型")
    if _CAP_WEATHER_RE.fullmatch(q):
        return ("可以。直接说城市名（如「北京天气」），或说「今天天气怎么样」"
                "按本机定位查询。",
                "能力确认问句（天气分析）由固定模板直接回答，未调用生成模型")
    if _CAP_ID_RE.fullmatch(q):
        return ("我是本地知识库助手，可以回答知识库问题、查询时间日期、计算、查天气等。",
                "身份问句由固定模板直接回答，未调用生成模型")
    if _CAP_CAPS_RE.fullmatch(q):
        return ("我能帮你：① 查询知识库内容；② 获取当前时间/日期；③ 计算数学表达式；"
                "④ 查询实时天气/行情；⑤ 处理简单数据。需要哪一项？",
                "能力问句由固定模板直接回答，未调用生成模型")
    return None


_KB_META_RE = re.compile(
    r"(?:知识库|资料库).{0,12}"
    r"(?:有哪些|有什么|列表|清单|多少|几个|都有|包含|列出来|文档|文件)|"
    r"(?:有哪些|列出|列举|显示|导入了).{0,8}(?:文档|文件)", re.I)


def _kb_meta_answer(query: str, collection_id: int | None) -> str | None:
    """Answer "what's in the knowledge base" from the index, not the 0.6B model.

    These questions used to fall through to general generation and often came
    back as an `unavailable` notice claiming the KB had nothing relevant —
    both wrong and unhelpful. The index itself is the authoritative source.
    """
    if not _KB_META_RE.search(query or ""):
        return None
    try:
        docs = store.list_documents(collection_id)
        total = sum(int(d.get("n_chunks") or 0) for d in docs)
        scope = ("知识库 #%d" % collection_id if collection_id else "全部知识库")
        if not docs:
            return "当前%s还没有导入任何文档。" % scope
        lines = ["当前%s共 %d 个文档、%d 个检索片段：" % (scope, len(docs), total)]
        for i, d in enumerate(docs[:20], 1):
            lines.append("%d. %s（%s 片段）" %
                         (i, d.get("name"), d.get("n_chunks") or 0))
        if len(docs) > 20:
            lines.append("……另有 %d 个文档未列出。" % (len(docs) - 20))
        return "\n".join(lines)
    except Exception:  # noqa: BLE001
        return None


def _is_realtime(q: str) -> bool:
    """Time-anchored volatile topic, or a city / "当地" weather question."""
    weather = bool(_WEATHER_TRIG.search(q) and
                   (_extract_city(q) or _LOCAL_WEATHER_RE.search(q)))
    if weather:
        return True
    if _KB_CONTEXT_RE.search(q):
        # Still allow an explicit request for live data, but never infer it
        # from a generic word like 行情 / 消息 / 事件 in a corpus question.
        return bool(re.search(r"联网|上网查|实时查|网上", q))
    return bool(_REALTIME_TRIG.search(q))


def _web_fact(q: str) -> str | None:
    """Authoritative structured live data that must be delivered verbatim.

    wttr.in already returns a complete, readable Chinese answer (current
    observation + today/tomorrow forecast). Asking a 0.6B model to paraphrase
    it only invites invented temperatures and dates ("北京今天天气晴朗，
    0~11℃"), so hand the observation straight back to the user. When no city
    is named, _locate() resolves this machine's position and the answer says
    where the numbers come from instead of silently serving a random place.
    """
    if not _WEATHER_TRIG.search(q):
        return None
    city = _extract_city(q)
    if city:
        loc = {"city": city, "source": "指定城市", "query": city,
               "configured": False, "ip": ""}
    else:
        loc = _locate()
    if not loc:
        return ("无法定位：本机暂时连不上定位服务，我不会给出一个不知所属地的天气。"
                "请直接说城市名（如「北京天气」），或在「引擎状态 → 所在地城市」设置一次。")
    wx = _weather_answer(loc["query"], loc["city"], loc["source"])
    if wx.startswith(("搜索失败", "缺少", "未找到", "失败")):
        return None
    global _LAST_WEATHER_TS
    import time as _t
    _LAST_LOCATION.clear()
    _LAST_LOCATION.update(loc)
    _LAST_WEATHER_TS = _t.time()
    return wx


_LOCATION_META_RE = re.compile(
    r"哪里|哪儿|哪个城市|哪个地方|什么地方|哪的|在哪|这是哪|定位")
# Must name the weather/location topic explicitly. Single chars 这 / 你 made
# "这是哪里", "你在哪里", "这个文件在哪里" all look like weather follow-ups.
_LOCATION_META_SUBJ = re.compile(r"天气|气温|温度|定位")
_LOCATION_META_WEAK = re.compile(r"刚才|上一条|上一句|这条|你(?:刚才|上面)")
_META_EXCLUDE_RE = re.compile(
    r"展馆|公园|门票|开放|停车|文档|资料|知识库|股票|股市|金价|"
    r"文件|图片|照片|链接|按钮|菜单|设置|怎么去|路线|地址在哪|哪儿有|地图", re.I)


_LAST_WEATHER_TS: float = 0.0
_WEATHER_TTL = 600.0  # seconds a weather report stays "recent"


def _weather_context(history: list[dict] | None) -> bool:
    """True when THIS conversation just produced a weather answer.

    Module-level "last location" alone leaks across users/conversations; the
    conversation history is authoritative, with a short TTL fallback for the
    stateless /api/ask endpoint.
    """
    for m in (history or [])[-8:]:
        if m.get("role") == "assistant" and re.search(
                r"实时天气|气温|℃|天气数据需要明确城市|上一条天气查的是|天气答复",
                str(m.get("content", ""))):
            return True
    return False


def _weather_recent() -> bool:
    import time as _t
    return bool(_LAST_LOCATION and _t.time() - _LAST_WEATHER_TS < _WEATHER_TTL)


# Weather answers always start with a deterministic 【城市｜来源】 head.
_WEATHER_HEAD_RE = re.compile(r"【([^｜】]+)｜([^】]+)】")


def _last_weather_turn(history: list[dict] | None) -> dict:
    """Recover (city, source) from THIS conversation's latest weather answer.

    Scoping only the *trigger* to the conversation was not enough: the reply
    content still read the module-level `_LAST_LOCATION`, so a session that
    asked for 北京 could be told it was IP-located, or worse, inherit another
    user's city. The answer head is authoritative and session-local.
    """
    for m in reversed((history or [])[-8:]):
        if m.get("role") != "assistant":
            continue
        txt = str(m.get("content", ""))
        hit = _WEATHER_HEAD_RE.search(txt)
        if hit and re.search(r"实时天气|气温|天气|℃", txt):
            return {"city": hit.group(1).strip(),
                    "source": hit.group(2).strip()}
    return {}


def _location_followup(q: str, weather_ctx: bool = False,
                       loc: dict | None = None) -> str | None:
    """Answer meta-questions about where the weather data came from.

    "你这是哪里的天气" / "你不需要定位吗" are not new weather requests. The old
    pipeline re-ran retrieval and quoted 展馆「有无蓝牙定位」 with a bogus [1],
    or replied with an `unavailable` notice. Short-circuit with an honest,
    deterministic explanation of how the location was chosen.
    """
    if not _LOCATION_META_RE.search(q) or len(q) > 26:
        return None
    if _META_EXCLUDE_RE.search(q):
        return None
    strong = bool(_LOCATION_META_SUBJ.search(q))
    weak = bool(_LOCATION_META_WEAK.search(q))
    # An explicit weather/定位 question may be answered standalone; vague
    # "刚才那条在哪" style references need a real weather turn in context.
    if not strong and not (weak and weather_ctx):
        return None
    # The last weather report is only meaningful inside the conversation that
    # produced it; a module-level value would leak another user's city here.
    last = dict(loc or {}) if weather_ctx else {}
    city = config.WEATHER_CITY or last.get("city") or ""
    source = str(last.get("source") or "")
    if config.WEATHER_CITY:
        head = ("已把所在地固定为【%s】" % config.WEATHER_CITY)
        why = "问天气不带城市名时按这个设置查询，不再猜位置。"
    elif city and "指定城市" in source:
        head = ("上一条天气查的是【%s】" % city)
        why = "这个城市是你在问题里直接指定的，天气数据按该城市查询。"
    elif city:
        head = ("上一条天气查的是【%s】" % city)
        why = ("这个位置是按本机公网出口 IP 自动定位得到的，只代表这台机器的网络出口，"
               "不一定是你此刻的实际所在地。")
    else:
        head = "天气数据需要明确城市"
        why = ("未指定城市、也没有设置所在地时，我会按公网出口 IP 自动定位并在答案里标注，"
               "但出口位置可能与实际所在地相差很远。")
    return (head + "。" + why +
            "\n不带城市名的天气问题以前会给出一个不知所属地的温度，现在答案里会写明城市与定位方式。"
            "想查当地天气，直接说城市名（如「北京天气」），或在「引擎状态 → 所在地城市」设置一次即可。")


_FEEDBACK_RE = re.compile(r"胡说|瞎说|乱说|不对|错了|不靠谱|瞎编|离谱|扯淡|"
                          r"靠谱吗|真的吗|准不准")


def _weather_feedback(q: str, weather_ctx: bool = False,
                      loc: dict | None = None) -> str | None:
    """Acknowledge a complaint about a weather reply without inventing facts.

    A 0.6B model answers "怎么感觉胡说呢" with "胡说八道，可能需要更多的信息…",
    which reads as arguing with the user. The old deterministic reply always
    claimed the previous answer was IP-located and quoted the global last city,
    even when that city was explicitly named by the user — i.e. it repeated the
    very "胡说" the user complained about. Describe the actual location source
    recovered from this conversation instead.
    """
    if len(q) > 20 or not _FEEDBACK_RE.search(q):
        return None
    if re.search(r"展馆|文档|计算|股票|股市|知识库|门票|开放|题目|答案|代码|文件", q):
        return None
    strong = bool(re.search(r"胡说|瞎说|乱说|瞎编|离谱|不靠谱|准不准|靠谱吗", q))
    weather_word = bool(re.search(r"天气|气温|温度|定位", q))
    # Bare "这不对" / "真的吗" must not trigger an apology unless this very
    # conversation just served a weather report.
    if not (weather_ctx or weather_word or (strong and weather_ctx)):
        return None
    last = dict(loc or {}) if weather_ctx else {}
    city = str(last.get("city") or "")
    source = str(last.get("source") or "")
    if city and "指定城市" in source:
        return ("你说得对，我说明一下：刚才那条天气是按你指定的城市【%s】查的，"
                "数据来自 wttr.in 实时观测，并不是本机所在位置。"
                "如果数值看着不对，可能是观测时点或同名城市造成的；"
                "告诉我城市名和想核对的项，我重新查一次。"
                "如果你指的是别的回答，请补充具体哪句，我会重新检索知识库。" % city)
    if city:
        return ("你说得对：不带城市名的天气是按本机公网出口 IP 自动定位到【%s】的，"
                "它只代表这台机器的网络出口，可能与你此刻的实际所在地相差很远，"
                "所以那个温度不该被当成当地天气。要查准确天气，请直接说城市名，"
                "或在「引擎状态 → 所在地城市」设置一次。" % city)
    if not weather_ctx and not weather_word:
        return None
    return ("天气数据需要明确城市。未指定城市时我会按公网出口 IP 自动定位，"
            "并在答案开头标注城市与定位方式；出口位置可能与实际所在地相差很远。"
            "请说城市名，或在「引擎状态 → 所在地城市」设置一次。")


def _brief_web(text: str, limit: int = 260) -> str:
    """Compress raw search output into a short, quotable fact block."""
    lines = [ln.strip() for ln in (text or "").split("\n") if ln.strip()]
    keyed = [ln for ln in lines
             if re.search(r"\d{3,}[.,]?\d*\s*(\(|（|%|点)|℃|\d+%", ln)]
    rest = [ln for ln in lines if ln not in keyed]
    picked = ((keyed[:1] + rest[:1]) if keyed else lines[:2])
    return "\n".join(picked)[:limit]


def _grounded_in(answer: str, web_note: str) -> bool:
    """Reject answers that invent concrete dates/values absent from the source.

    A small model happily writes "当前时间是2023年11月15日" while reading a
    2026 market snippet. Explicit years and N℃ values are cheap to verify and
    catch the most damaging hallucinations without policing free prose.
    """
    if not web_note:
        return True
    for y in re.findall(r"(?:19|20)\d{2}", answer or ""):
        if y not in web_note:
            return False
    flat = re.sub(r"\s+", "", web_note)
    for t in re.findall(r"-?\d+\s*℃", answer or ""):
        if re.sub(r"\s+", "", t) not in flat:
            return False
    # A source carrying a concrete quote (index level / price) must actually
    # be reflected in the reply. "当前股市行情良好，可参考上证指数走势" drops
    # the one fact that matters, so treat it as ungrounded and quote instead.
    quotes = re.findall(r"\d{3,}[.,]\d{2}", flat)
    if quotes and not any(qt in re.sub(r"\s+", "", answer or "")
                          for qt in quotes):
        return False
    return True


def _web_answer(q: str) -> str:
    """Search Bing and return a compact answer (title: snippet, no links)."""
    fact = _web_fact(q)
    if fact:
        return fact
    # Strip interrogative particles so Bing keys on the topic, not the filler
    # ("明天上海会下雨吗" -> "明天 上海 下雨").
    clean = _web_query(q)
    r = tools.execute("web_search", {"query": clean, "limit": 3})
    if r.startswith(("搜索失败", "缺少", "未找到")):
        return r
    text = _clean_web(r)
    # Bing occasionally serves generic "今日头条/今日热榜" links for a market
    # query. Retry with an index-anchored query so a real quote gets through.
    if _MARKET_Q_RE.search(q) and not _MARKET_FACT_RE.search(text):
        r2 = tools.execute("web_search", {"query": "上证指数 实时行情", "limit": 3})
        if not r2.startswith(("搜索失败", "缺少", "未找到")):
            t2 = _clean_web(r2)
            if _MARKET_FACT_RE.search(t2):
                return t2
    return text


_MARKET_QUOTE_RE = re.compile(
    r"(上证指数|深证成指|创业板指|科创50|恒生指数|纳斯达克|道琼斯)"
    r"[^\d\n]{0,16}(\d{3,}[.,]\d{2})\s*[（(]\s*([+\-]?\d+(?:\.\d+)?)\s*%\s*[)）]")


def _market_quote(text: str) -> str | None:
    """Turn a Bing market title into one clean, factual sentence."""
    m = _MARKET_QUOTE_RE.search(text or "")
    if not m:
        return None
    name, level, pct = m.group(1), m.group(2), m.group(3)
    verb = "跌" if pct.strip().startswith("-") else "涨"
    return "%s %s 点，%s %s%%（联网行情快照）" % (name, level, verb,
                                              pct.lstrip("+-"))


def _market_fact(q: str) -> str | None:
    """Market quotes are deterministic numbers — deliver them, don't rewrite.

    A 4B CPU model spent ~45s paraphrasing a single index level; a 0.6B model
    either dropped the number or dumped the raw Bing title + snippet. The
    value is already in the fetched text, so extract and return it directly.
    """
    if not _MARKET_Q_RE.search(q):
        return None
    return _market_quote(_web_answer(q))


_FX_Q_RE = re.compile(r"汇率|兑换|换汇|能换多少|值多少钱", re.I)
_FX_TABLE = [  # (问句词, 源币种, 目标币种, 中文名)
    ("美元", "USD", "CNY", "美元", "人民币"),
    ("美金", "USD", "CNY", "美元", "人民币"),
    ("欧元", "EUR", "CNY", "欧元", "人民币"),
    ("日元", "JPY", "CNY", "日元", "人民币"),
    ("港币", "HKD", "CNY", "港币", "人民币"),
    ("英镑", "GBP", "CNY", "英镑", "人民币"),
    ("人民币", "CNY", "USD", "人民币", "美元"),
]


def _fx_fact(q: str) -> str | None:
    """Exchange-rate snapshot from a keyless API (open.er-api.com).

    Same rationale as _market_fact: a rate is a single deterministic number.
    Bing snippets for 汇率 pages carry meta text but rarely the live value,
    so the model composed "无法提供具体数值，请查询银行网站" — a refusal
    right after a successful search. Deliver the number verbatim instead.
    Returns None on network failure (caller falls through to web_search).
    """
    if not _FX_Q_RE.search(q):
        return None
    hit = None
    for word, src, dst, sname, dname in _FX_TABLE:
        if word in q:
            hit = (src, dst, sname, dname)
            break
    if hit is None:
        hit = ("USD", "CNY", "美元", "人民币")  # bare 汇率 question: default pair
    src, dst, sname, dname = hit
    try:
        url = "https://open.er-api.com/v6/latest/%s" % src
        req = urllib.request.Request(url, headers={"User-Agent": _CURL_UA})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8", "replace"))
        rate = (d.get("rates") or {}).get(dst)
        if not rate:
            return None
        upd = str(d.get("time_last_update_utc") or "").strip()
        head = "%s 兑 %s 汇率：1 %s ≈ %.4f %s" % (
            sname, dname, sname, float(rate), dname)
        tail = "（来源 open.er-api.com 实时汇率" + (
            "，更新于 %s）" % upd.split("(")[0].strip() if upd else "）")
        return head + tail
    except Exception:  # noqa: BLE001 - fall through to web_search
        return None


def _web_grounded(answer: str) -> bool:
    """True when the model's answer carries at least one concrete fact.

    This is deliberately a *coarse* guard, not a reliable plagiarism check:
    a small model may invent "20℃ today" and land on a number that happens
    to appear in the real snippets, which no token check can distinguish from
    a faithful summary. We only downgrade answers that contain no concrete
    fact at all ("weather is nice"), leaving fact-bearing answers to the
    model — the honest line given a 0.6B generator.
    """
    # Note: a bare "股" is deliberately NOT a fact signal — "当前股市情况未提供
    # 实时数据" contains 股 but carries no concrete value, so it must be
    # degraded, not kept. Facts are numbers / % / 涨跌 / 指数点 / 货币 / 天气.
    return bool(re.search(
        r"\d|℃|雨|雪|晴|多云|阴|雾|霾|台风|涨停|跌停|涨|跌|%|指数|点|元|美元|比特币",
        answer or ""))


def _extract_calc_expr(q: str) -> str | None:
    """Pull the longest digit/operator span that looks like a real expression."""
    best = None
    for m in _NUM_OP_RE.finditer(q):
        cand = m.group(0).strip()
        if not re.search(r"[+\-*/%^×]", cand):
            continue
        if best is None or len(cand) > len(best):
            best = cand
    if best is None:
        return None
    cand = best.replace("×", "*").replace("^", "**")
    # Need at least two operands around an operator (avoid matching bare "3").
    if not re.search(r"\d\s*(?:\*\*|[+\-*/%])\s*\d", cand):
        return None
    return cand


# Relative-day questions the digit-gated _DATE_TRIG can never see ("后天是几号"
# has no digits). Without this, a 4B model replies "我需要知道今天的日期才能
# 计算" — asking the user for a clock the system already owns.
_REL_DAY_OFFSETS = {"今天": 0, "今日": 0, "明天": 1, "明日": 1, "后天": 2,
                    "大后天": 3, "昨天": -1, "昨日": -1, "前天": -2, "大前天": -3}
_REL_DAY_Q_RE = re.compile(
    r"(大后天|大前天|后天|前天|明天|明日|今天|今日|昨天|昨日)"
    r"[在是都的]{0,2}\s*(?:几号|几日|星期几|礼拜几|周几|什么日子|日期|星期|几月几号)")
_WEEK_CN = "一二三四五六日"


def _deterministic_answer(query: str) -> tuple[str, str] | None:
    """Return ``(answer, kind)`` for a clear time/date/arithmetic query.

    Deterministic only: exact values computed locally, no web call, no model
    round. ``None`` means "not a deterministic task" and the caller falls back
    to the model (or, for real-time topics, to a web search injected for the
    model to compose from — see :func:`_agent_general`). Only explicit intent
    is honoured, so normal KB questions containing digits are never cut short.
    """
    q = (query or "").strip()
    if not q:
        return None
    # 1) Current time / date / weekday.
    if _TIME_TRIG.search(q) and not _TIME_KB_WORDS.search(q):
        return tools.execute("get_time", {}), "general"
    # 1b) Relative dates: 后天是几号 / 明天星期几. Deterministic like the clock
    # above; the KB-word guard keeps "文档里提到明天的日期" from being hijacked.
    m = _REL_DAY_Q_RE.search(q)
    if m and not _TIME_KB_WORDS.search(q):
        import datetime as _dt
        d = _dt.date.today() + _dt.timedelta(
            days=_REL_DAY_OFFSETS.get(m.group(1), 0))
        return ("%s是 %s（星期%s）" % (m.group(1), d.isoformat(),
                                       _WEEK_CN[d.weekday()])), "general"
    # 2) Date arithmetic: "N days / months / years from now".
    m = _DATE_TRIG.search(q)
    if m and re.search(r"(后|前).{0,10}(是|几号|日期|什么时候|哪一天)", q):
        n, unit, direction = int(m.group(1)), m.group(2), m.group(3)
        delta = -n if direction == "前" else n
        if unit == "个月":
            r = tools.execute("date_add", {"months": delta})
        elif unit == "年":
            r = tools.execute("date_add", {"years": delta})
        else:
            r = tools.execute("date_add", {"days": delta})
        if not r.startswith(("错误", "失败", "缺少", "计算")):
            return "%s%s是 %s" % (n, unit + direction, r), "general"
        return None
    # 3) Pure arithmetic with an explicit intent verb.
    if _CALC_TRIG.search(q):
        expr = _extract_calc_expr(q)
        if expr:
            r = tools.calc({"expression": expr})
            if r.startswith("结果 ="):
                return r, "general"
    return None


def compress_history(messages: list[dict], keep: int | None = None) -> list[dict]:
    """Deterministic history compaction (no model call, zero CPU cost).

    Hermes does this with a dozen compressor modules; for a local 4B model a
    short extractive summary of the evicted turns is enough to keep early
    decisions visible without paying for a summarisation pass. Turns inside
    the window are returned byte-identical, so existing behaviour is intact.
    """
    n = keep if keep is not None else config.HISTORY_TURNS * 2
    clean = [{"role": m.get("role", "user"), "content": m.get("content", "")}
             for m in messages]
    if n <= 0 or len(messages) <= n:
        return clean
    evicted, recent = messages[:-n], messages[-n:]
    if not evicted:
        return clean
    lines = []
    for m in evicted:
        role = "用户" if m.get("role") == "user" else "助手"
        text = re.sub(r"\s+", " ", str(m.get("content") or "")).strip()
        if not text:
            continue
        # Keep the opening and any file names / numbers: those are the facts
        # a follow-up question usually refers back to.
        atts = [a.get("name") for a in (m.get("attachments") or [])
                if isinstance(a, dict) and a.get("name")]
        tail = ("［附件：%s］" % "、".join(atts[:4])) if atts else ""
        lines.append("- %s：%s%s" % (role, text[:90], tail))
    # Output must be OpenAI-message-shaped only: extra keys (attachments)
    # would be rejected by the llama-server chat-completions parser.
    clean_recent = [{"role": m.get("role", "user"),
                     "content": m.get("content", "")} for m in recent]
    if not lines:
        return clean_recent
    summary = {"role": "user",
               "content": "【早前对话摘要（已压缩，细节不再保留）】\n"
                          + "\n".join(lines[-12:])}
    return [summary] + clean_recent


def _tool_progress_guard(result: str, seen: dict) -> str:
    """Hermes-style falsifiable progress metric for the tool loop.

    Returns a notice to inject into the tool message when the model keeps
    calling tools with identical results (a stall), otherwise "". ``seen``
    is per-generation state: {hash: count, "last": hash}.
    """
    import hashlib
    key = hashlib.sha1((result or "").encode("utf-8", "replace")).hexdigest()
    seen[key] = seen.get(key, 0) + 1
    last = seen.get("last")
    seen["last"] = key
    if seen[key] >= 3:
        return ("\n\n[进度提示] 该工具已连续返回相同结果 %d 次，"
                "没有产生新信息。请停止重复调用，直接依据已有结果回答问题。"
                % seen[key])
    if key == last:
        return ("\n\n[进度提示] 上次工具调用结果与此完全相同，"
                "本次未产生新信息；请避免重复调用。")
    return ""


def _agent_generate(messages: list[dict], max_tokens: int,
                    temperature: float,
                    timeout: float | None = None) -> tuple[str | None, str]:
    """Generate with a bounded function-calling loop.

    Each round the model may return ``tool_calls``; every tool is executed and
    its result fed back as a ``tool`` message until the model answers in text.
    The loop is capped by config.TOOLS_MAX_ITERS so a runaway model cannot burn
    CPU forever.
    """
    if not config.TOOLS_ENABLED:
        return client.chat(messages, max_tokens=max_tokens,
                           temperature=temperature,
                           timeout=timeout or config.GEN_TIMEOUT)
    msgs = list(messages)
    schemas = tools.active_schemas()
    note = "llama-server"
    seen: dict = {}
    for _ in range(config.TOOLS_MAX_ITERS):
        msg, note = client.chat_message(
            msgs, max_tokens=max_tokens, temperature=temperature,
            timeout=timeout or config.GEN_TIMEOUT, tools=schemas)
        if msg is None:
            return None, note
        tcs = msg.get("tool_calls")
        if not tcs and msg.get("content"):
            tcs, msg = _recover_text_tool_calls(msg)
        if not tcs:
            return (msg.get("content") or ""), note
        msgs.append(msg)
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw = fn.get("arguments") or "{}"
            args = _coerce_args(raw)
            if not _tool_relevant(name, _current_query(msgs)):
                # Small models sometimes call get_time/calc for any question;
                # do not let a stray clock reading become the answer.
                result = ("该问题不涉及时间/日期/计算，此工具无需调用；"
                          "请直接依据你的知识回答用户问题。")
            else:
                result = tools.execute(name, args)
            result += _tool_progress_guard(result, seen)
            msgs.append({"role": "tool",
                         "tool_call_id": tc.get("id", ""),
                         "content": result})
    return "", "工具调用达到最大轮次（%d），已停止" % config.TOOLS_MAX_ITERS


def _agent_generate_stream(messages: list[dict], max_tokens: int,
                           temperature: float,
                           timeout: float | None = None):
    """Stream the generator's answer text (yields ``str`` deltas).

    Same tool-calling loop as :func:`_agent_generate` but each model round is
    read token-by-token from llama-server, so the first words of the answer can
    reach the caller while the rest is still being generated. Tool rounds emit
    no user-facing text (their output is injected back as tool messages). Falls
    back to nothing on a transport error; the caller decides the recovery.
    """
    if not config.TOOLS_ENABLED:
        try:
            for delta, msg in client.chat_message_stream(
                    messages, max_tokens=max_tokens, temperature=temperature,
                    timeout=timeout or config.GEN_TIMEOUT):
                if delta:
                    yield delta
        except RuntimeError:
            return
        return
    msgs = list(messages)
    schemas = tools.active_schemas()
    seen: dict = {}
    for _ in range(config.TOOLS_MAX_ITERS):
        msg = None
        pending: list[str] = []
        try:
            for delta, m in client.chat_message_stream(
                    msgs, max_tokens=max_tokens, temperature=temperature,
                    timeout=timeout or config.GEN_TIMEOUT, tools=schemas):
                # Buffer the whole round: a tool-call round may carry harmless
                # chatter that must NOT be concatenated into the final answer.
                if delta:
                    pending.append(delta)
                if m is not None:
                    msg = m
        except RuntimeError:
            return  # transport failed -> caller degrades, never saves a fragment
        if msg is None:
            return
        tcs = msg.get("tool_calls")
        if not tcs and msg.get("content"):
            tcs, msg = _recover_text_tool_calls(msg)
        if not tcs:
            for d in pending:
                yield d
            return
        # Tool round: drop the buffered chatter and continue the loop.
        msgs.append(msg)
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw = fn.get("arguments") or "{}"
            args = _coerce_args(raw)
            if not _tool_relevant(name, _current_query(msgs)):
                result = ("该问题不涉及时间/日期/计算，此工具无需调用；"
                          "请直接依据你的知识回答用户问题。")
            else:
                result = tools.execute(name, args)
            result += _tool_progress_guard(result, seen)
            msgs.append({"role": "tool",
                         "tool_call_id": tc.get("id", ""),
                         "content": result})


def _agent_general_impl(query: str, hits: list[dict], chitchat: bool,
                        empty: bool = False, brief: bool = False,
                        history: list[dict] | None = None,
                        mblock: str = "") -> tuple[str, str, str]:
    """General answer with tools enabled (no KB context)."""
    note = _scope_note(hits, empty)
    det = _deterministic_answer(query)
    if det is not None:
        return det[0], note, det[1]
    # v2.5.62: same deterministic legal route as the KB-hit path above.
    legal = legalcalc.answer(query)
    if legal is not None:
        return legal, ("诉讼费按法定分段表、违约金按央行现行 LPR 由服务端直接"
                       "计算，未经生成模型改写"), "deterministic"
    # Authoritative structured observations (wttr.in) are already a finished
    # answer. Never let the generator rewrite them — that is where invented
    # temperatures/dates came from under the 0.6B model.
    if _is_realtime(query):
        fact = _web_fact(query)
        if fact:
            if fact.startswith("无法定位"):
                return (fact,
                        "定位服务不可用，未给出任何天气数值（避免编造与错配地点）",
                        "general")
            return (fact,
                    "实时观测数据由权威数据源直接给出，未经本地生成模型改写（避免编造）",
                    "general")
        mfact = _market_fact(query)
        if mfact:
            return (mfact,
                    "行情数值由联网结果直接提取，未经生成模型改写（避免编造）",
                    "general")
        ffact = _fx_fact(query)
        if ffact:
            return (ffact,
                    "汇率数值由联网结果直接提取，未经生成模型改写（避免编造）",
                    "general")
    # Real-time / volatile topics: search the web first, then let the model
    # compose the answer from the snippets. If its answer is unusable OR
    # contradicts the fetched facts, degrade to a short verbatim quote.
    web_note = ""
    if _is_realtime(query):
        web_note = _web_answer(query)
        if web_note.startswith(("搜索失败", "缺少", "未找到", "失败", "无法定位")):
            web_note = ""
    if brief:
        att_turn = False
        prompt = CALL_SMALL_PROMPT if chitchat else CALL_GENERAL_PROMPT + _tools_hint()
        max_tokens, temperature = 128, 0.4
        kind = "greeting" if chitchat else "general"
    elif chitchat:
        att_turn = False
        prompt, max_tokens, temperature, kind = SMALL_TALK_PROMPT, 96, 0.5, "greeting"
    elif "# 用户随消息上传的附件" in (mblock or ""):
        # Attachment turn: swap in the work-doing directive, raise the token
        # budget, and DO NOT hint tools — the file text is already inline, and
        # a tool loop makes the model try to "open" the attachment by name
        # (observed: tool failure -> "文件路径不存在" instead of reading the
        # provided text).
        prompt, max_tokens, temperature, kind = (ATTACH_PROMPT, 768, 0.3,
                                                 "general")
        att_turn = True
    elif _DOC_REQUEST_RE.search(query):
        # Drafting request (lawyer letter / complaint / any document): the
        # server exports the answer as a downloadable Word file, so the model
        # must produce the full text, long-form, no tool calls.
        prompt, max_tokens, temperature, kind = (DOC_PROMPT, 768, 0.3,
                                                 "general")
        att_turn = True
    else:
        prompt, max_tokens, temperature, kind = (GENERAL_PROMPT + _tools_hint(),
                                                 256, 0.3, "general")
        att_turn = False
    web_block = ("【实时联网结果，必须严格依据以下内容作答；"
                 "禁止出现其中没有的具体日期、气温或数值】\n" + web_note
                 if web_note else "")
    messages = [{"role": "system", "content": _stable_system(prompt)}]
    if history:
        messages += history
    messages.append({"role": "user",
                     "content": _volatile_user(query, mblock, web_block)})
    if att_turn:
        # Plain single-shot generation: the attachment text is already in the
        # user message and the model must work from it, not from tool calls.
        # The long budget also needs a proportionally longer HTTP timeout:
        # under load the engine delivers ~5 tok/s, so 768 tokens exceed the
        # stock GEN_TIMEOUT and every attempt gets cancelled mid-generation.
        raw, why = client.chat(messages, max_tokens=max_tokens,
                               temperature=temperature,
                               timeout=max(config.GEN_TIMEOUT, 360))
    else:
        raw, why = _agent_generate(messages, max_tokens, temperature)
    answer = _clean_answer(raw)
    if brief:
        answer = _clip_for_call(answer)
    too_long = chitchat and len(answer) > (80 if brief else 150)
    valid = (len(re.sub(r"\s+", "", answer)) >= 4 if brief
             else (_substantive(answer, [])
                   and not _NOTE_ONLY_RE.match(answer)))
    grounded = _grounded_in(answer, web_note)
    if (raw is None or not valid or not grounded or too_long
            or re.search(r"\[\d+\]|来源[:：]|资料[:：]|片段[:：]", answer)):
        if web_note:
            # The model could not produce a usable, fact-consistent answer —
            # quote the real source compactly instead of dumping three full
            # Bing entries or letting it invent a forecast.
            return _ensure_weather_head(query, _brief_web(web_note)), note, "general"
        # Generic (no-hit) question where the model only echoed the "not from
        # KB" disclaimer line: retry once, warmer, with an explicit "answer the
        # substance first" instruction so the user still gets a real reply.
        if not brief and not chitchat:
            retry_prompt = prompt + ("\n\n请先直接回答问题的实质内容，"
                                     "再在最后用一句话说明回答未引用知识库。")
            rmsgs = [{"role": "system", "content": retry_prompt}]
            if history:
                rmsgs += history
            rmsgs.append({"role": "user", "content": query})
            raw2, _why2 = _agent_generate(rmsgs, max_tokens, 0.6)
            answer2 = _clean_answer(raw2)
            if (answer2 and _substantive(answer2, [])
                    and not _NOTE_ONLY_RE.match(answer2)
                    and not re.search(r"\[\d+\]|来源[:：]|资料[:：]", answer2)):
                return answer2, note, kind
        return (_unavailable_answer(query, hits, why, brief),
                why + "；" + note, "unavailable")
    if web_note and not _web_grounded(answer):
        # The model produced an empty, fact-free sentence ("weather is nice")
        # — hand back the real search results so the user still gets truth.
        return _ensure_weather_head(query, web_note), note, "general"
    return (_ensure_weather_head(query, answer) if web_note else answer), note, kind


def _ensure_weather_head(query: str, answer: str) -> str:
    """Attach the deterministic 【city|source】 head to a weather answer that
    came from web snippets instead of the verbatim wttr.in observation.

    When wttr.in fails, the reply is composed by the generator from Bing
    snippets — without the head, session-scoped feedback ("这不对") and
    location follow-ups can no longer restore WHERE the numbers came from,
    which was the original 「胡说」 bug in a different disguise. Only fires
    on realtime weather answers that actually contain measured values.
    """
    if not answer or _WEATHER_HEAD_RE.search(answer):
        return answer
    if not (_WEATHER_TRIG.search(query)
            and re.search(r"℃|气温|天气|湿度|降雨", answer)):
        return answer
    city = _extract_city(query)
    if city:
        src = "指定城市"
    else:
        loc = _locate()
        if not loc:
            return answer
        city, src = loc["city"], loc["source"]
    global _LAST_WEATHER_TS
    import time as _t
    _LAST_LOCATION.clear()
    _LAST_LOCATION.update({"city": city, "source": src, "query": city,
                           "configured": False, "ip": ""})
    _LAST_WEATHER_TS = _t.time()
    return "【%s｜%s】%s" % (city, src, answer)


def _agent_general(query: str, hits: list[dict], chitchat: bool,
                   *args, **kwargs) -> tuple[str, str, str]:
    """Strip fabricated [n] citations from general-knowledge replies.

    A 0.6B model happily writes "请咨询展馆的接待处。 [1]" on a path where no
    KB passage was ever shown to it. The marker looks like a real citation but
    points at nothing. _agent_general never builds a KB context, so every
    [n] in its output is spurious and can be removed unconditionally.
    """
    answer, note, kind = _agent_general_impl(query, hits, chitchat,
                                             *args, **kwargs)
    answer = re.sub(r"\s*\[\d+\]", "", answer or "").strip()
    # GENERAL_PROMPT asks the model to disclose that no KB was used; with a
    # substantive reply the trailing disclaimer is just noise ("恐龙…6600万年前。
    # 本次回答未引用当前知识库。"). Keep the answer, drop the tail.
    trimmed = _TRAILING_NOTE_RE.sub("", answer).strip()
    if trimmed:
        answer = trimmed
    # Attachment / drafting turn but the model still refused ("请咨询专业律师…"):
    # one stronger-directive retry before giving up, so an uploaded contract or
    # a drafting request does not come back as a refusal.
    _mb = str(kwargs.get("mblock") or "")
    _att_turn = "# 用户随消息上传的附件" in _mb
    if ((_att_turn or _DOC_REQUEST_RE.search(query))
            and _ATTACH_REFUSAL_RE.search(answer or "")):
        try:
            base_prompt = ATTACH_PROMPT if _att_turn else DOC_PROMPT
            rmsgs = [{"role": "system",
                      "content": _stable_system(base_prompt)
                                 + "\n\n重要：你完全有能力完成该任务。"
                                   "现在就开始输出审查意见或文书全文，"
                                   "不要任何开场白和拒绝。"}]
            if kwargs.get("history"):
                rmsgs += list(kwargs["history"])[-6:]
            rmsgs.append({"role": "user",
                          "content": _volatile_user(query, _mb)})
            rmsg, _wr = client.chat_message(rmsgs, max_tokens=768,
                                            temperature=0.5,
                                            timeout=max(config.GEN_TIMEOUT, 360))
            a2 = _clean_answer((rmsg or {}).get("content"))
            a2 = re.sub(r"\s*\[\d+\]", "", a2 or "").strip()
            if (a2 and len(a2) >= 60 and not _ATTACH_REFUSAL_RE.search(a2)
                    and not _NOTE_ONLY_RE.match(a2)):
                return (a2, "已读取随消息上传的附件并按要求直接完成"
                            "（首次拒答已重试纠正）", "general")
        except Exception:  # noqa: BLE001
            pass
    # The 0.6B model intermittently returns nothing useful twice in a row.
    # A KB miss must still produce a substantive answer, so retry through the
    # pure general path (no KB baggage, fresh sampling) before giving up.
    if (kind in ("unavailable", "offline") or _NOTE_ONLY_RE.match(answer or "")
            or "没有找到与" in (answer or "")) and not kwargs.get("brief"):
        for _ in range(2):
            a2, n2, k2 = _agent_general_impl(
                query, [], False, brief=False,
                history=kwargs.get("history"), mblock=kwargs.get("mblock", ""))
            a2 = re.sub(r"\s*\[\d+\]", "", a2 or "").strip()
            if (k2 not in ("unavailable", "offline") and a2
                    and not _NOTE_ONLY_RE.match(a2)
                    and "没有找到与" not in a2):
                return a2, n2, k2
        # Final chance: the long RAG/tool system prompt is what usually stalls
        # a 0.6B CPU model. A minimal two-message prompt often succeeds where
        # the full loop failed, and is much better than an error notice.
        try:
            minimal = [
                {"role": "system", "content":
                 "你是本地知识库助手。用简体中文直接、简洁地回答问题；"
                 "不确定就如实说明，不要编造具体数值或事实。"},
                {"role": "user", "content": query[:300]},
            ]
            msg, _why3 = client.chat_message(
                minimal, max_tokens=180, temperature=0.7,
                timeout=min(30, config.GEN_TIMEOUT))
            a3 = _clean_answer((msg or {}).get("content"))
            a3 = re.sub(r"\s*\[\d+\]", "", a3 or "").strip()
            if (a3 and len(a3.strip()) >= 8 and not _NOTE_ONLY_RE.match(a3)
                    and "没有找到与" not in a3):
                return a3, "通用知识直接回答（简化提示词重试）", "general"
        except Exception:  # noqa: BLE001
            pass
    # Never let a bare "未引用知识库资料" shell reach the user after all
    # retries: it reads like an answer but carries no information.
    if _NOTE_ONLY_RE.match(answer or ""):
        return ("这个问题我暂时没能生成可靠回答。请补充一点线索（条目名称、数值或文档名），"
                "或换个说法再问，我会重新检索知识库并给出明确答案。",
                "生成结果仅为免责声明，已改为明确的追问提示", "general")
    return answer, note, kind


def _agent_ask_unverified(query: str, top_k: int | None = None,
              collection_id: int | None = None,
              min_score: float | None = None,
              brief: bool = False,
              history: list[dict] | None = None,
              on_event=None,
              owner: str | None = None,
              collection_ids: list[int] | None = None,
              attachments: list[dict] | None = None) -> dict:
    """RAG answer through the tool-calling agent loop.

    Same relevance gating and answer guarding as :func:`ask`, but the generator
    may call safe tools (get_time / calc / date_add / run_python) before
    answering, which lets the local model handle real-time / calculation
    questions instead of refusing them.

    ``attachments`` carries text extracted from files uploaded with the
    message (v2.5.57); it rides the memory side-car channel so every
    generation path sees it, and the weak-KB-match gating must NOT reject
    the question just because the library has nothing relevant — the
    attachment itself is the evidence.

    ``on_event`` optionally receives ``(etype, data)`` callbacks for streaming:
    ``meta`` (retrieval result, emitted before generation), ``delta`` (each raw
    answer token) and ``done`` (final cleaned answer + kind + note). When set,
    the generation phase streams token-by-token instead of blocking.
    """

    def emit(etype: str, **data) -> None:
        if on_event is not None:
            on_event(etype, data)

    query = (query or "").strip()
    if not query:
        return {"answer": "", "note": "查询不能为空", "hits": [], "mode": ""}

    # "你这是哪里的天气" / "你不需要定位吗" are follow-ups about WHERE the last
    # weather report came from, not new weather requests. Answer them before
    # retrieval: the old pipeline matched 展馆「有无蓝牙定位」 at 0.573, fed it
    # to the generator and quoted "请咨询服务台。 [1]" back to the user.
    wctx = _weather_context(history)
    wloc = _last_weather_turn(history)
    meta_ans = _location_followup(query, wctx, wloc)
    meta_note = "追问的是天气数据的来源位置，已直接说明定位方式（未联网、未引用知识库）"
    if not meta_ans:
        meta_ans = _weather_feedback(query, wctx, wloc)
        meta_note = "已就天气定位问题直接说明（未联网、未引用知识库）"
    if meta_ans:
        if brief:
            meta_ans = _clip_for_call(meta_ans)
        emit('meta', hits=[], mode="", candidates=0, brief=brief,
             answer_kind="general")
        emit('done', answer=meta_ans, note=meta_note,
             answer_kind="general", hits=[])
        return {"hits": [], "mode": "", "candidates": 0,
                "collection_id": collection_id, "brief": bool(brief),
                "answer": meta_ans, "note": meta_note,
                "answer_kind": "general"}


    meta_doc = _kb_meta_answer(query, collection_id)
    if meta_doc:
        mnote = "知识库元信息由本地索引直接统计，未经生成模型改写"
        emit('meta', hits=[], mode="", candidates=0, brief=brief,
             answer_kind="general")
        emit('done', answer=meta_doc, note=mnote,
             answer_kind="general", hits=[])
        return {"hits": [], "mode": "", "candidates": 0,
                "collection_id": collection_id, "brief": bool(brief),
                "answer": meta_doc, "note": mnote, "answer_kind": "general"}

    # Bare "这不对" / "嗯?" style utterances carry no answerable question.
    short = _short_ack(query)
    if short:
        snote = "短反馈/无明确信息需求，直接给出引导性回应（未调用生成模型）"
        emit('meta', hits=[], mode='', candidates=0, brief=brief,
             answer_kind='general')
        emit('done', answer=short, note=snote,
             answer_kind='general', hits=[])
        return {"hits": [], "mode": "", "candidates": 0,
                "collection_id": collection_id, "brief": bool(brief),
                "answer": short, "note": snote, "answer_kind": "general"}

    # Capability / identity questions have one deterministic answer; intercept
    # them so a 0.6B model never echoes ("现在能听清吗" -> "现在能听清吗？") or
    # hallucinates ("你是谁呀" -> "我是您的长期记忆").
    fixed = _fixed_qa(query)
    if fixed:
        fnote = fixed[1]
        emit('meta', hits=[], mode="", candidates=0, brief=brief,
             answer_kind="general")
        emit('done', answer=fixed[0], note=fnote, answer_kind="general", hits=[])
        return {"hits": [], "mode": "", "candidates": 0,
                "collection_id": collection_id, "brief": bool(brief),
                "answer": fixed[0], "note": fnote, "answer_kind": "general"}

    pre = client.embed_texts([query])  # one embedding for recall + retrieval
    memories = (recall_memories(query, collection_id, owner=owner,
                                precomputed=pre)
                if config.MEMORY_ENABLED else [])
    mblock = _memory_block(memories)
    att_block = _attachment_block(attachments)
    if att_block:
        mblock = ((mblock + "\n\n" + att_block) if mblock else att_block)

    hits, mode, total = _hits(query, top_k or config.TOP_K, collection_id, None,
                              precomputed=pre, collection_ids=collection_ids)
    if min_score is not None:
        hits = [h for h in hits if h["score"] >= min_score]
    base = {"hits": hits, "mode": mode, "candidates": total,
            "collection_id": collection_id, "brief": bool(brief)}

    if not hits:
        answer, note, kind = _agent_general(
            query, [], _is_chitchat(query), empty=True, brief=brief,
            history=history, mblock=mblock)
        emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
             answer_kind=kind)
        emit('done', answer=answer, note=note, answer_kind=kind, hits=[])
        return {**base, "answer": answer, "note": note, "answer_kind": kind}

    # A greeting can still match a KB row ("你好" -> "欢迎参观"); answer it as
    # chitchat instead of citing unrelated passages.
    if _is_chitchat(query):
        answer, note, kind = _agent_general(
            query, [], True, brief=brief, history=history, mblock=mblock)
        emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
             answer_kind=kind)
        emit('done', answer=answer, note=note, answer_kind=kind, hits=[])
        return {**base, "hits": [], "answer": answer, "note": note,
                "answer_kind": kind}

    # Hybrid ranking may put a low-cosine FTS-boosted row first. Gate on the
    # REAL maximum cosine (ask() already does this), otherwise a correct hit
    # ranked second is discarded as "weak" and its citation is lost.
    best_hit = _best_hit(hits)
    best = best_hit["score"]
    if best < config.RELEVANCE_GATE:
        answer, note, kind = _agent_general(
            query, hits, _is_chitchat(query), brief=brief,
            history=history, mblock=mblock)
        emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
             weak_hits=[best_hit], best_score=best, answer_kind=kind)
        emit('done', answer=answer, note=note, answer_kind=kind, hits=[])
        return {**base, "hits": [], "weak_hits": hits[:1], "best_score": best,
                "answer": answer, "note": note, "answer_kind": kind}

    used = [h for h in hits if h["score"] >= config.RELEVANCE_GATE * 0.9] or hits[:1]
    # A verbatim Q&A row is the finished answer and must win over any time /
    # realtime shortcut. Scan ALL hits: hybrid ranking may have placed the
    # exact row second, behind a lower-cosine FTS-boosted candidate.
    exact_hit = next((h for h in hits if _exact_qa_answer(query, h)), None)
    if exact_hit:
        exact = _exact_qa_answer(query, exact_hit)
        ans = (exact if exact.endswith(("。", "！", "？", ".", "!", "?"))
               else exact + "。")
        one = [exact_hit]
        enote = "命中知识库精确问答条目，直接引用答案（未经生成模型改写）"
        if on_event is not None:
            emit('meta', hits=one, mode=mode, candidates=total, brief=brief,
                 answer_kind="exact")
            emit('done', answer=ans, note=enote, answer_kind="exact", hits=one)
        return {**base, "hits": one, "answer": ans, "note": enote,
                "answer_kind": "exact"}
    # Exact local computations (clock / date / arithmetic) come next. The
    # trigger is deliberately strict so "今天展馆开放时间" still reaches the KB.
    det = _deterministic_answer(query)
    if det is not None:
        note = "精确/实时任务直接给出（时间、日期、计算），未引用知识库"
        if on_event is not None:
            emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
                 answer_kind=det[1], deterministic=True)
            emit('done', answer=det[0], note=note, answer_kind=det[1], hits=[])
        return {**base, "hits": [], "answer": det[0], "note": note,
                "answer_kind": det[1], "deterministic": True}
    # v2.5.62: legal fees and LPR penalties are deterministic facts, not
    # judgements. Route them to code before the model can invent a bracket or
    # a stale rate. Must sit ahead of the realtime branch, otherwise Bing
    # snippets win and the model composes an unreliable number again.
    legal = legalcalc.answer(query)
    if legal is not None:
        lnote = ("诉讼费按法定分段表、违约金按央行现行 LPR 由服务端直接计算，"
                 "未经生成模型改写")
        emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
             answer_kind="deterministic", deterministic=True)
        emit('done', answer=legal, note=lnote,
             answer_kind="deterministic", hits=[])
        return {**base, "hits": [], "answer": legal, "note": lnote,
                "answer_kind": "deterministic", "deterministic": True}
    # Real-time / volatile tasks (weather, market quotes, FX, gold, news) win
    # over a matching *stale* passage: a "now" answer from an old document is
    # wrong. Route them through the general path, which searches the web first.
    if _is_realtime(query):
        answer, note, kind = _agent_general(
            query, hits, _is_chitchat(query), brief=brief,
            history=history, mblock=mblock)
        if on_event is not None:
            emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
                 answer_kind=kind)
            emit('done', answer=answer, note=note, answer_kind=kind, hits=[])
        # The reply came from a live source, not from those passages — showing
        # five unrelated KB rows as "参考来源" would mislead the user.
        return {**base, "hits": [], "answer": answer, "note": note,
                "answer_kind": kind}
    # Weak / off-topic matches must NOT be fed to the generator. Measured:
    # real hits >= 0.67, false hits <= 0.48. Feeding an irrelevant 展馆 Q&A
    # row makes even a 4B model quote "2010年1月" before correcting itself.
    if best < config.WEAK_MATCH_CUTOFF:
        answer, note, kind = _agent_general(
            query, hits, _is_chitchat(query), brief=brief,
            history=history, mblock=mblock)
        # A 0.6B generator intermittently fails twice in a row and hands back
        # an "unavailable" notice. Retry through the pure no-hit general path
        # (empty hits, no KB baggage) so an off-topic question still gets a
        # substantive answer instead of an error message.
        for _ in range(2):
            if kind not in ("unavailable", "offline"):
                break
            answer, note, kind = _agent_general(
                query, [], _is_chitchat(query), brief=brief,
                history=history, mblock=mblock)
        if on_event is not None:
            emit('meta', hits=[], mode=mode, candidates=total, brief=brief,
                 answer_kind=kind)
            emit('done', answer=answer, note=note, answer_kind=kind, hits=[])
        return {**base, "hits": [], "answer": answer, "note": note,
                "answer_kind": kind}
    # Keep the generator prompt inside a sane size: a slow 4B CPU model evals
    # ~44 tok/s, so thousands of context tokens alone can exceed GEN_TIMEOUT.
    # The full passages stay in `used` (references / fallback excerpt); only
    # what the model reads is trimmed.
    prompt_hits = used[:config.RAG_MAX_FRAGMENTS]
    blocks = ["【片段 %d｜%s】\n%s" % (i + 1, h["doc_name"],
               _clip_fragment(h["text"], config.RAG_FRAGMENT_CHARS))
              for i, h in enumerate(prompt_hits)]
    ctx = ((mblock + "\n\n") if mblock else "") + (
        "【内部知识库检索结果，仅用于辅助回答】\n\n%s" % "\n\n".join(blocks))
    messages = [{"role": "system",
                 "content": _stable_system(CALL_PROMPT if brief else SYSTEM_PROMPT,
                                           _tools_hint())}]
    if history:
        messages += history
    messages.append({"role": "user", "content": _volatile_user(query, ctx)})
    # Attachment questions (review a contract, draft a letter) need far more
    # output room than the default 200-token chit-chat budget.
    tok_budget = 768 if (att_block and not brief) else (160 if brief else 200)
    # ... and a proportionally longer engine timeout: at ~5 tok/s under load,
    # 768 tokens exceed the stock GEN_TIMEOUT and get cancelled mid-generation.
    gen_timeout = max(config.GEN_TIMEOUT, 360) if att_block else None
    if on_event is not None:
        emit('meta', hits=used, mode=mode, candidates=total, brief=brief)
        parts: list[str] = []
        for delta in _agent_generate_stream(messages, tok_budget, 0.3,
                                            timeout=gen_timeout):
            parts.append(delta)
            emit('delta', delta=delta)
        raw = "".join(parts) if parts else None
        note = "llama-server"
    else:
        raw, note = _agent_generate(messages, tok_budget, 0.3,
                                    timeout=gen_timeout)
    answer = _clean_answer(raw)
    if brief:
        answer = _clip_for_call(answer)
    valid = (len(re.sub(r"\s+", "", answer)) >= 4 if brief
             else _substantive(answer, used))
    # Definition questions with strong KB hits must stay anchored on the
    # snippet's key entity. 0.6B tends to keep the sentence but swap the
    # subject ("GGUF 是..." -> "LLM 模块是..."), which reads fluent yet is
    # factually wrong. Force the verbatim excerpt in that case.
    force_excerpt = False
    if (valid and not brief and used
            and re.search(r"是什么|什么是|啥是|指的是|定义|含义", query or "")):
        key_ent = _snippet_key_entity(used)
        if key_ent and key_ent not in answer:
            force_excerpt = True
    # --- Degrade-path helpers ---------------------------------------------
    # 0.6B is intermittently unable to compose an answer from the snippets on
    # the first pass, and an off-topic match ("恐龙" matching a 展馆 Q&A row)
    # makes it worse. Strategy: retry once against the snippets, then, if the
    # match is weak (low score -> likely off-topic), fall back to a pure
    # general-knowledge reply; a strong match keeps the real excerpt. Voice
    # (brief) mode stays terse and keeps the excerpt.
    # `best` is already set above (>= 0.50 here: weaker matches were routed
    # to general knowledge before any snippet reached the generator). The
    # `best < config.WEAK_MATCH_CUTOFF` tests below stay as a defensive guard if that cut is moved.
    def retry_snippets() -> str | None:
        if brief:
            return None
        rmsgs = [{"role": "system",
                  "content": _stable_system(CALL_PROMPT if brief else SYSTEM_PROMPT,
                                            _tools_hint())}]
        if history:
            rmsgs += history
        rmsgs.append({"role": "user",
                      "content": ((mblock + "\n\n") if mblock else "")
                                 + ("【内部知识库检索结果，仅用于辅助回答】\n\n%s\n\n"
                                    "问题：%s\n\n请优先根据上述检索片段直接给出结论，"
                                    "不要复述片段，不要输出「建议查询」「资料中没有」等占位。"
                                    % ("\n\n".join(blocks), query))})
        rraw, _rn = _agent_generate(rmsgs, 768 if att_block else 200, 0.5,
                                    timeout=gen_timeout)
        ra = _clean_answer(rraw)
        if (ra and _substantive(ra, used)
                and not re.search(r"资料中没有|资料里没有|没有相关内容|资料中未提及|"
                                  r"建议查询|\[\d+\]|来源[:：]|资料[:：]|片段[:：]", ra)):
            return ra
        return None

    def try_general() -> str | None:
        if brief:
            return None
        ga, _gn, gk = _agent_general(
            query, [], _is_chitchat(query), brief=False,
            history=history, mblock=mblock)
        # A generation failure (the no-hit path hands back an "unavailable"
        # notice) is NOT a general-knowledge answer — do not present it as one.
        if gk in ("unavailable", "offline"):
            return None
        if (ga and _substantive(ga, [])
                and not _NOTE_ONLY_RE.match(ga)
                and not re.search(r"\[\d+\]|来源[:：]|资料[:：]|片段[:：]", ga)):
            return ga
        return None

    def excerpt(reason: str, label: str) -> None:
        nonlocal answer, note, kind
        kind = "extract"
        note = reason
        answer = _fallback_answer(used, label, brief)

    if raw is None:
        kind = "offline"
        answer = _fallback_answer(used, "本地生成模型不可用", brief)
    elif not valid or force_excerpt:
        ra = None if force_excerpt else retry_snippets()
        if ra:
            answer, note, kind = ra, "重试后基于检索片段回答", "generated"
        elif not brief and best < config.WEAK_MATCH_CUTOFF and not force_excerpt:
            ga = try_general()
            if ga:
                answer, note, kind = ga, "检索片段与问题相关性弱，改用通用知识回答", "general"
            else:
                excerpt("生成结果无效（空答案或复述资料），已降级为原文摘录",
                        "知识库中最相关的原文")
        else:
            excerpt("生成答案未落到文档关键事实，已降级为知识库原文"
                    if force_excerpt else
                    "生成结果无效（空答案或复述资料），已降级为原文摘录",
                    "知识库中最相关的原文")
    elif re.search(r"资料中没有|资料里没有|没有相关内容|资料中未提及|"
                   r"资料里没有提到", answer):
        # The model judged the snippets insufficient and answered with the
        # refusal line — but snippets DID match. Retry, then prefer a
        # general-knowledge answer only for a weak/off-topic match.
        ra = retry_snippets()
        if ra:
            answer, note, kind = ra, "重试后基于检索片段回答", "generated"
        elif not brief and best < config.WEAK_MATCH_CUTOFF:
            ga = try_general()
            if ga:
                answer, note, kind = ga, "知识库未直接给出结论，改用通用知识回答", "general"
            else:
                excerpt("检索片段与问题部分相关但未直接给出结论，已降级为原文摘录",
                        "知识库未直接给出结论，以下为最相关的原文节选")
        else:
            excerpt("检索片段与问题部分相关但未直接给出结论，已降级为原文摘录",
                    "知识库未直接给出结论，以下为最相关的原文节选")
    else:
        kind = "generated"
        # A weak / off-topic match (e.g. "恐龙" hitting an unrelated 展馆 Q&A
        # row) can still yield a perfectly good general-knowledge answer on a
        # stronger model, but its [1] marker then points at a misleading
        # source. Strip citations and hide the reference list in that case.
        if best < config.WEAK_MATCH_CUTOFF:
            answer = re.sub(r"\s*\[\d+\]", "", answer).strip()
            used = []
            note = "检索片段相关度弱，答案由通用知识给出，未展示知识库引用"
            kind = "general"
    emit('done', answer=answer, note=note, answer_kind=kind, hits=used)
    return {**base, "hits": used, "answer": answer, "note": note,
            "answer_kind": kind}


# ---------------------------------------------------------------------------
# v2.5.62 - answer-level arithmetic guard, applied at the single funnel every
# caller goes through. The generation paths above may produce a fluent answer
# whose written equation does not match its own result (observed: a contract
# case replied "3800000 x 13.8% x 300/365 = 413698.63" where the expression is
# 431013.70). A 4B model cannot self-check arithmetic reliably, so the check
# lives here in deterministic code, after generation and before delivery.
# ---------------------------------------------------------------------------

def agent_ask(*args, **kwargs) -> dict:
    """agent_ask with an arithmetic self-consistency guard on every answer.

    Wraps :func:`_agent_ask_unverified` so all exit paths (no-hit general,
    weak-match, exact QA, realtime, KB-generated, offline) are covered by one
    check. SSE ``done`` events are guarded too, because the web client treats
    them as authoritative; already-emitted ``delta`` tokens cannot be
    retracted, but ``done`` / ``final`` overwrite the displayed text.
    """
    on_event = kwargs.get("on_event")

    # v2.5.62 - correction loop: a follow-up that challenges the previous
    # answer must not carry that (wrong) answer into the new generation.
    # Strip the last assistant turn and tell the model to recompute.
    query = kwargs.get("query") if "query" in kwargs else (args[0] if args else "")
    if is_correction_request(query):
        original = kwargs.get("history")
        prev_issues, _ = _recent_equation_issues(original)
        if prev_issues:
            # Deterministic meta-answer: the user is asking "where is the
            # error". Code knows the exact arithmetic mismatch, so answer it
            # directly instead of asking a 4B model to introspect (which used
            # to make it repeat the wrong answer as if correct).
            i = prev_issues[0]
            diag = ("上一轮回答有一处算术错误：算式「%s」的正确结果是 %s，"
                    "上一轮写成了 %s。因此上一轮基于该数字的分析不成立。"
                    "错误由本地算式校验直接定位，未经生成模型复述；"
                    "你可以重新提问，本次会用正确数据作答。" % (
                        i["expression"], verify.fmt_number(i["computed"]),
                        verify.fmt_number(i["claimed"])))
            events = kwargs.get("on_event")
            if events is not None:
                events("meta", hits=[], mode="", candidates=0, brief=False,
                       answer_kind="correction")
                events("done", answer=diag, note="由算式自洽校验定位到上一轮错误，"
                       "未调用生成模型", answer_kind="correction", hits=[])
            return {"hits": [], "mode": "", "candidates": 0, "answer": diag,
                    "note": "由算式自洽校验定位到上一轮错误，未调用生成模型",
                    "answer_kind": "correction", "verification_failed": True}
        hist = strip_stale_assistant(original)
        hist.append({"role": "user",
                     "content": "【纠错指令】" + _correction_context(original)})
        kwargs["history"] = hist

    if on_event is not None:
        def guarded_emit(etype: str, data: dict) -> None:
            if etype == "done" and data.get("answer"):
                fixed, vnote = verify.verify_answer(data["answer"])
                if vnote:
                    data = dict(data)
                    data["answer"] = fixed
                    data["note"] = ((data.get("note") or "") + "；" + vnote
                                    ).strip("；")
            on_event(etype, data)
        kwargs["on_event"] = guarded_emit

    res = _agent_ask_unverified(*args, **kwargs)
    if res.get("answer"):
        fixed, vnote = verify.verify_answer(res["answer"])
        if vnote:
            res = dict(res)
            res["answer"] = fixed
            res["note"] = ((res.get("note") or "") + "；" + vnote).strip("；")
            res["verification_failed"] = True
    return res
