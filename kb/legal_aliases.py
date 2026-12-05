"""Chinese legal colloquialisms -> statutory wording for retrieval expansion.

Why: FTS5 trigram matches literal substrings, but ordinary users ask in
colloquial terms ("离婚冷静期") that never appear in the statute text
("自婚姻登记机关收到离婚登记申请之日起三十日内...撤回离婚登记申请").
That makes the FTS channel return nothing, so retrieval falls back to pure
vector search where the English translation chunks (which vastly outnumber
the Chinese ones for civil-code.md) dominate the top-k.

The mapping is deliberately conservative: each alias expands ONLY when the
query contains the exact colloquial term, and the expansion text is copied
verbatim from the corresponding statute article.  Entries are kept in one
place so they are easy to audit and extend.  Adding an entry never changes
behaviour for queries that do not mention it.
"""
from __future__ import annotations

import re

# (colloquial term, verbatim statute wording / canonical tokens)
# Keep the expansion close to the real article text: it must improve BOTH the
# FTS trigram hit and the embedding cosine against the Chinese chunk.
ALIASES: list[tuple[str, str]] = [
    ("离婚冷静期", "自婚姻登记机关收到离婚登记申请之日起三十日内 撤回离婚登记申请 第一千零七十七条"),
    ("冷静期", "自婚姻登记机关收到离婚登记申请之日起三十日内 撤回离婚登记申请 第一千零七十七条"),
    ("试用期", "劳动合同期限 试用期 劳动合同法 第十九条"),
    ("五险一金", "社会保险 住房公积金 用人单位 劳动者"),
    ("双倍工资", "未订立书面劳动合同 每月支付二倍的工资 劳动合同法 第八十二条"),
    ("经济补偿金", "解除劳动合同 经济补偿 按劳动者在本单位工作的年限 劳动合同法 第四十七条"),
    ("正当防卫", "为了使国家公共利益本人或者他人的人身财产和其他权利免受正在进行的不法侵害 刑法 第二十条"),
    ("自首", "犯罪以后自动投案如实供述自己的罪行 刑法 第六十七条"),
    ("立功", "揭发他人犯罪行为查证属实 刑法 第六十八条"),
    ("诉讼时效", "向人民法院请求保护民事权利的诉讼时效期间为三年 民法典 第一百八十八条"),
    # 2026-12-05 audit: these 4 returned ZERO Chinese chunks on the raw query
    # (or off-target hits) and were fixed by the verbatim article wording.
    ("辞职", "劳动者提前三十日以书面形式通知用人单位 可以解除劳动合同 劳动合同法 第三十七条"),
    ("打架斗殴", "故意伤害他人身体 致人重伤 处三年以上十年以下有期徒刑 刑法 第二百三十四条"),
    ("霸王条款", "格式条款 不合理地免除或者减轻其责任 加重对方责任 限制对方主要权利 民法典 第四百九十七条"),
    ("代通知金", "用人单位额外支付劳动者一个月工资 解除劳动合同 劳动合同法 第四十条"),
]


def is_chinese_query(query: str) -> bool:
    """True when the query contains CJK characters (language-consistency gate)."""
    return bool(re.search(r"[\u4e00-\u9fff]", query or ""))


def _is_chinese_dominant(text: str) -> bool:
    """True when a chunk sample is predominantly CJK (vs an English translation)."""
    if not text:
        return False
    sample = text[:600]
    zh = sum(1 for c in sample if "\u4e00" <= c <= "\u9fff")
    # English translations contain almost no CJK; a Chinese chunk has hundreds.
    return zh >= 40


def expand_query(query: str) -> str:
    """Append statutory wording for any colloquial term found in ``query``.

    Returns the original query unchanged when nothing matches, so this is a
    no-op for the overwhelming majority of questions.  Multiple aliases may
    match; each is appended once.
    """
    q = (query or "").strip()
    if not q or not is_chinese_query(q):
        return q
    extras: list[str] = []
    for term, wording in ALIASES:
        if term in q and wording not in extras:
            extras.append(wording)
    if not extras:
        return q
    return q + " " + " ".join(extras)


def expansion_applied(query: str) -> bool:
    return expand_query(query) != (query or "").strip()
