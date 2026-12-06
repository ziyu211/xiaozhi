"""Conservative adult OTC dose reference (v2.5.64).

Facts, not advice. Only two common non-prescription antipyretic/analgesic
drugs are tabulated from mainland-China package-insert values. Everything
outside the table - and every special-population case - is refused rather
than handed to a 4B model to invent a number. Every answer carries a
disclaimer.

Public API
----------
answer(query) -> str | None
    None means "not a dose question I can safely handle"; the RAG pipeline
    then proceeds normally. A returned string is a finished, safe answer.
"""

from __future__ import annotations

# Values follow the mainland-China non-prescription package inserts. The two
# drugs are the most common OTC antipyretics/analgesics; sustained-release
# formulations have different schedules and are explicitly excluded.
_DRUGS = {
    "对乙酰氨基酚": {
        "aliases": ("扑热息痛", "泰诺林", "paracetamol", "acetaminophen"),
        "single": "一次 0.3-0.6 g（普通片/咀嚼片；缓释剂型按说明书）",
        "interval": "间隔 4-6 小时，24 小时内不超过 4 次",
        "daily_max": "2 g/日（国内非处方药说明书常用上限；长期服用不超过 1.5 g/日）",
        "course": "用于解热不超过 3 天，用于止痛不超过 5 天",
        "caution": ("主要风险为肝毒性；不得与含对乙酰氨基酚的复方感冒药同服；"
                    "服药期间不得饮酒"),
    },
    "布洛芬": {
        "aliases": ("芬必得", "ibuprofen"),
        "single": "一次 0.2-0.4 g（普通片/胶囊；缓释剂型按说明书）",
        "interval": "间隔不少于 6 小时",
        "daily_max": "1.2 g/日（非处方用药上限）",
        "course": "用于解热不超过 3 天，用于止痛不超过 5 天",
        "caution": ("胃肠道与肾脏风险；宜餐后服用；活动性消化道溃疡或出血者禁用；"
                    "服药期间不得饮酒"),
    },
}

_SPECIAL = (
    "儿童", "小儿", "婴幼儿", "婴儿", "小孩", "孩子", "孕妇", "妊娠", "哺乳",
    "肝功能", "肾功能", "肝肾", "老年", "老人", "60岁", "溃疡", "出血",
    "哮喘", "过敏", "饮酒", "喝酒", "同服", "合用", "相互作用", "其他药",
)
_STRONG_INTENT = ("剂量", "用量", "用法用量", "一次吃", "一天吃", "每天吃",
                  "吃几片", "吃几粒", "最多吃", "最大剂量", "日剂量",
                  "吃多少", "服用多少", "怎么吃", "怎么服")
_WEAK_INTENT = ("吃", "服", "mg", "毫克", "片", "粒")
# A dose question about another domain is not a drug question.
_OTHER_DOMAIN = ("诉讼费", "受理费", "违约金", "增值税", "所得税", "折旧",
                 "复利", "月供", "等额本息", "天气", "汇率", "股票")

_DISCLAIM = ("（依据国内非处方药说明书公开用法，仅供核对，不构成用药建议；"
             "具体以药品说明书及医师/药师指导为准。）")


def _refuse_special() -> str:
    return ("涉及儿童、孕产妇、肝肾功能异常、老年人、消化道溃疡或合并用药等情形，"
            "本地成人 OTC 参考表不提供个体化剂量。请按药品说明书或咨询医师、药师。"
            + _DISCLAIM)


def _refuse_unknown() -> str:
    return ("该药物未收录在本地成人 OTC 剂量参考表中。为避免给出不可靠的数字，"
            "本助手不提供其剂量；请查阅药品说明书或咨询医师、药师。" + _DISCLAIM)


def _dose_answer(name: str) -> str:
    d = _DRUGS[name]
    return "\n".join([
        "【成人常规剂量参考 · %s】" % name,
        "1. 单次：%s" % d["single"],
        "2. 间隔：%s" % d["interval"],
        "3. 日上限：%s" % d["daily_max"],
        "4. 疗程：%s" % d["course"],
        "5. 注意：%s" % d["caution"],
        _DISCLAIM,
    ])


def answer(query: str) -> str | None:
    """Return a tabulated adult dose, a refusal, or None for unrelated input."""
    q = (query or "").strip()
    if not q or len(q) > 200:
        return None
    lower = q.lower()
    name = None
    for canonical, info in _DRUGS.items():
        if canonical in q or any(a.lower() in lower for a in info["aliases"]):
            name = canonical
            break
    strong = any(w in q for w in _STRONG_INTENT)
    weak = any(w in q for w in _WEAK_INTENT)
    # Only a named drug or an explicit dose question enters this guard. A
    # named drug with no dose wording is left to the normal RAG path.
    if name is None and not strong:
        return None
    if name is None and any(w in q for w in _OTHER_DOMAIN):
        return None
    if not strong and not weak:
        return None
    # Refusals come before the table: a paediatric dose must never be silently
    # replaced by the adult figure, and an unlisted drug never gets a number.
    if any(w in q for w in _SPECIAL):
        return _refuse_special()
    if name is None:
        return _refuse_unknown()
    return _dose_answer(name)


__all__ = ["answer"]
