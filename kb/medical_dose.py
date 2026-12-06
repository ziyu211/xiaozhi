"""Conservative adult OTC dose reference (v2.5.65).

Facts, not advice. A small set of common non-prescription drugs is tabulated
from mainland-China package-insert values. Everything outside the table - and
every special-population case - is refused rather than handed to a 4B model to
invent a number. Every answer carries a disclaimer.

The table is deliberately narrow: adults only, self-care OTC indications only,
values attributable to a mainstream package insert only. Cardiovascular
low-dose aspirin, pediatric dosing, sustained-release schedules, combination
cold remedies and prescription-only regimens are all out of scope and refused.

Public API
----------
answer(query) -> str | None
    None means "not a dose question I can safely handle"; the RAG pipeline
    then proceeds normally. A returned string is a finished, safe answer.
"""

from __future__ import annotations

import re

# Values follow mainland-China non-prescription package inserts. Sustained-
# release formulations have different schedules and are explicitly excluded.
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
    "阿司匹林": {
        "aliases": ("乙酰水杨酸", "aspirin"),
        "single": "解热镇痛：一次 0.3-0.6 g（普通片/泡腾片）",
        "interval": "间隔 4-6 小时，24 小时内不超过 4 次",
        "daily_max": ("2 g/日（OTC 解热镇痛上限）；"
                      "心血管低剂量 75-150 mg/日属处方用途，须遵医嘱"),
        "course": "解热不超过 3 天，止痛不超过 5 天",
        "caution": ("儿童及青少年流感/水痘期禁用（瑞氏综合征风险）；"
                    "活动性消化道溃疡、出血倾向、哮喘、孕妇哺乳期禁用；"
                    "不得与其他解热镇痛药或抗凝药同服；服药期间不得饮酒"),
    },
    "氯雷他定": {
        "aliases": ("开瑞坦", "loratadine"),
        "single": "成人及 12 岁以上：一次 10 mg，一日 1 次",
        "interval": "一日 1 次",
        "daily_max": "10 mg/日；肝肾功能不全者 10 mg 隔日一次须遵医嘱",
        "course": "按说明书使用；症状未缓解及时就医",
        "caution": ("嗜睡作用轻微，但仍建议谨慎驾驶/操作机械；皮试前约 48 小时停用；"
                    "孕妇哺乳期、肝肾功能不全慎用；服药期间避免饮酒"),
    },
    "西替利嗪": {
        "aliases": ("仙特明", "cetirizine", "盐酸西替利嗪"),
        "single": "成人：一次 5-10 mg，一日 1 次（常于晚餐时服）",
        "interval": "一日 1 次；对不良反应敏感者可早晚各 5 mg",
        "daily_max": "10 mg/日",
        "course": "按说明书使用；症状未缓解及时就医",
        "caution": ("可能嗜睡、眩晕，驾驶及危险作业者慎用；严重肾功能损害者禁用；"
                    "孕妇哺乳期禁用；服药期间避免饮酒"),
    },
    "蒙脱石散": {
        "aliases": ("思密达", "diosmectite"),
        "single": "成人：一次 3 g（1 袋），倒入约 50 mL 温水混匀服用",
        "interval": "一日 3 次，两餐之间或睡前服；急性腹泻首剂可加倍",
        "daily_max": "按说明书服用，腹泻得到控制即停，不宜长期服用",
        "course": "成人连续使用一般不超过 5 天",
        "caution": ("与其他药物应间隔 1-2 小时（吸附会影响吸收）；常见不良反应为便秘；"
                    "过敏者禁用；出现脱水或血便及时就医"),
    },
    "铝碳酸镁": {
        "aliases": ("达喜", "hydrotalcite"),
        "single": "咀嚼片：一次 1-2 片（0.5 g/片），咀嚼后咽下；混悬液一次 10 mL",
        "interval": "一日 3 次（混悬液一日 4 次），餐后 1-2 小时、睡前或胃不适时服",
        "daily_max": "按说明书服用，不宜超量",
        "course": "短期对症使用；症状未缓解就医",
        "caution": ("与四环素、喹诺酮、含铁药、地高辛等须间隔 1-2 小时；"
                    "妊娠前 3 个月禁用；严重心肾功能不全、高镁或高钙血症慎用"),
    },
    "萘普生": {
        "aliases": ("naproxen",),
        "single": "成人镇痛：首剂 0.4-0.5 g，之后一次 0.2-0.25 g",
        "interval": "每 6-8 小时 1 次（按说明书）",
        "daily_max": "以说明书为准，不自行加量（不同适应症差异大）",
        "course": "解热不超过 3 天，止痛不超过 5 天",
        "caution": ("NSAID 共通风险：活动性消化道溃疡或出血、严重凝血障碍禁用；"
                    "2 岁以下儿童、孕妇哺乳期禁用；可能增加心血管血栓风险；"
                    "避免与其他 NSAID 同服，服药期间不得饮酒"),
    },
    "维生素C": {
        "aliases": ("维C", "抗坏血酸", "vitamin c", "ascorbic acid"),
        "single": "补充：一日 50-100 mg；泡腾片一日 500-1000 mg",
        "interval": "一日 1 次（缺乏症一次 100-200 mg、一日 3 次）",
        "daily_max": "1000 mg/日（长期大剂量不可骤停，需渐减）",
        "course": "按说明书补充，不宜长期超量",
        "caution": ("痛风、尿酸盐或草酸盐结石、G6PD 缺乏症、糖尿病患者慎用；"
                    "大剂量可致腹泻及结石风险；不宜与含铝抗酸药同服"),
    },
    "维生素D": {
        "aliases": ("维D", "胆钙化醇", "vitamin d", "维生素D3", "cholecalciferol"),
        "single": "预防：成人一日 400-800 IU（滴剂 1-2 粒），或按说明书",
        "interval": "一日 1-2 次",
        "daily_max": "一般不超过 4000 IU/日（须遵医嘱，定期监测血钙）",
        "course": "按说明书或遵医嘱补充",
        "caution": ("高钙血症、高磷血症伴肾性佝偻病、维生素 D 增多症禁用；"
                    "肾功能不全或结石史、动脉硬化、心功能不全者慎用；"
                    "与噻嗪类利尿剂、洋地黄类合用须谨慎"),
    },
}

# Special populations / situations where an adult single-ingredient dose must
# never be handed out. "过敏" is intentionally NOT here: it is the indication
# for two table drugs; only "过敏体质/过敏者/对X过敏" triggers a refusal.
_SPECIAL = (
    "儿童", "小儿", "婴幼儿", "婴儿", "小孩", "孩子", "孕妇", "妊娠", "哺乳",
    "肝功能", "肾功能", "肝肾", "老年", "老人", "60岁", "溃疡", "出血",
    "哮喘", "饮酒", "喝酒", "同服", "合用", "相互作用", "其他药",
    "驾驶", "开车", "高空", "机械操作", "手术", "痛风", "结石", "高钙",
    "糖尿病", "G6PD", "蚕豆病",
)
_ALLERGY_RE = re.compile(r"过敏(?:体质|者)|对[^，。；]{0,10}过敏")
# Combination products contain several actives; a single-ingredient dose would
# be wrong. Refuse instead of matching a substring such as 维C in 维C银翘片.
_COMPOUND = ("复方", "银翘", "感冒灵", "感冒药", "酚麻美敏", "氨麻美敏",
             "美敏伪麻", "氨酚")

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
    return ("该问题涉及儿童、孕产妇、肝肾功能异常、老年人、消化道溃疡或出血、"
            "合并用药、饮酒、驾驶作业，或属于复方制剂/特殊病理状态，"
            "本地成人单方 OTC 参考表不提供个体化剂量。"
            "请按药品说明书或咨询医师、药师。" + _DISCLAIM)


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
    # replaced by the adult figure, an unlisted/combination drug never gets a
    # number, and an anti-allergic indication must not be read as "allergic to".
    if (any(w in q for w in _SPECIAL)
            or _ALLERGY_RE.search(q)
            or any(w in q for w in _COMPOUND)):
        return _refuse_special()
    if name is None:
        return _refuse_unknown()
    return _dose_answer(name)


__all__ = ["answer"]
