"""Deterministic tax/financial definitions and formulas (v2.5.64).

Static statutory values and formulas live here, not in model memory. Anything
time-limited or region-dependent is pinned to an explicit validity window or
refused with a pointer to the current announcement. Parameterised calculations
refuse to guess missing inputs.

Public API
----------
answer(query) -> str | None
"""

from __future__ import annotations

import re

# 《中华人民共和国增值税法》, in force 2026-01-01. Rates unchanged from the
# previous regime; the 3% levy rate is now statutory.
_VAT = """【增值税税率与征收率 · 《中华人民共和国增值税法》（2026-01-01 施行）】
1. 13%：销售货物、加工修理修配服务、有形动产租赁服务、进口货物。
2. 9%：交通运输、邮政、基础电信、建筑、不动产租赁服务，销售不动产、转让土地使用权，
   以及农产品、自来水、暖气、图书报纸杂志、饲料化肥农药农机农膜等特定货物。
3. 6%：销售服务、无形资产（除适用 13%、9% 及零税率的项目外）。
4. 0%：出口货物，以及境内单位和个人跨境销售国务院规定范围内的服务、无形资产。
5. 征收率 3%：适用简易计税方法的纳税人。
6. 小规模纳税人标准：年应征增值税销售额未超过 500 万元。
7. 阶段性优惠：2026-01-01 至 2027-12-31，小规模纳税人发生除销售/出租不动产、
   转让土地使用权之外的应税交易，3% 征收率减按 1% 征收（财政部 税务总局公告2026年第10号）。
（增值税为价外税：不含税价 = 含税价 ÷ (1 + 适用税率)。具体适用以最新公告及主管税务机关口径为准。）"""

_CIT = """【企业所得税基本税率】
1. 居民企业：25%。
2. 国家需要重点扶持的高新技术企业：15%。
3. 小型微利企业：法定税率 20%；阶段性减免优惠每年可能调整，本表不写具体优惠后税负。
（依据《企业所得税法》及其实施条例。适用口径以最新公告和主管税务机关认定为准。）"""

_DEDUCTIONS = {
    "婴幼儿照护": "3 岁以下婴幼儿照护：2000 元/月/每孩；父母可一方 100% 或双方各 50% 扣除。",
    "子女教育": "子女教育：2000 元/月/每孩（学前教育及全日制学历教育）；父母可一方 100% 或双方各 50% 扣除。",
    "继续教育": "继续教育：学历（学位）400 元/月，同一学历最长 48 个月；职业资格 3600 元/年（取证当年）。",
    "大病医疗": "大病医疗：医保目录内个人自付累计超过 15000 元的部分，在 80000 元/年限额内据实扣除（次年汇算清缴）。",
    "住房贷款": "住房贷款利息：首套住房贷款 1000 元/月，最长 240 个月；纳税人一生只能享受一次。",
    "房贷": "住房贷款利息：首套住房贷款 1000 元/月，最长 240 个月；纳税人一生只能享受一次。",
    "住房租金": ("住房租金：直辖市/省会/计划单列市等 1500 元/月；市辖区户籍人口超 100 万的城市 1100 元/月；"
                 "不超过 100 万的城市 800 元/月。与住房贷款利息不可同时享受。"),
    "赡养老人": ("赡养老人：独生子女 3000 元/月；非独生子女分摊 3000 元/月，每人不超过 1500 元/月"
                 "（被赡养人年满 60 周岁）。"),
}

_DEPRECIATION = """【固定资产计算折旧的最低年限 · 《企业所得税法实施条例》第六十条】
1. 房屋、建筑物：20 年。
2. 飞机、火车、轮船、机器、机械和其他生产设备：10 年。
3. 与生产经营活动有关的器具、工具、家具等：5 年。
4. 飞机、火车、轮船以外的运输工具：4 年。
5. 电子设备：3 年。
（这是最低年限；企业可按规定缩短或加速折旧，具体适用以税法及最新公告为准。）"""

_RATIOS = {
    "毛利率": "毛利率 = （营业收入 − 营业成本）÷ 营业收入 × 100%",
    "净利率": "净利率 = 净利润 ÷ 营业收入 × 100%",
    "净资产收益率": "净资产收益率（ROE）= 净利润 ÷ 平均净资产 × 100%（平均净资产 =（期初 + 期末）÷ 2）",
    "roe": "净资产收益率（ROE）= 净利润 ÷ 平均净资产 × 100%（平均净资产 =（期初 + 期末）÷ 2）",
    "roa": "总资产收益率（ROA）= 净利润 ÷ 平均总资产 × 100%",
    "总资产收益率": "总资产收益率（ROA）= 净利润 ÷ 平均总资产 × 100%",
    "流动比率": "流动比率 = 流动资产 ÷ 流动负债",
    "速动比率": "速动比率 =（流动资产 − 存货）÷ 流动负债",
    "资产负债率": "资产负债率 = 负债总额 ÷ 资产总额 × 100%",
    "应收账款周转率": "应收账款周转率 = 营业收入 ÷ 平均应收账款余额",
    "存货周转率": "存货周转率 = 营业成本 ÷ 平均存货余额",
}


def _fmt(value: float) -> str:
    return "{:,.2f}".format(value).rstrip("0").rstrip(".")


def _num(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _deduction(q: str) -> str | None:
    hits = [k for k in _DEDUCTIONS if k in q]
    if not hits and "专项附加扣除" in q:
        hits = list(_DEDUCTIONS.keys())  # broad question -> the full table
    if not hits:
        return None
    lines = ["【个人所得税专项附加扣除标准（2026 年现行口径）】"]
    seen = set()
    for k in hits:
        text = _DEDUCTIONS[k]
        if text in seen:
            continue
        seen.add(text)
        lines.append(text)
    lines.append("（依据现行公开标准，请以个税 APP 与最新公告为准。）")
    return "\n".join(lines)


def _compound(q: str) -> str | None:
    if not any(w in q for w in ("复利", "终值", "现值", "等额本息", "月供", "年金")):
        return None
    principal = _num(q, r"(\d[\d,]*(?:\.\d+)?)\s*万元")
    if principal is None:
        principal = _num(q, r"(\d[\d,]*(?:\.\d+)?)\s*元")
    if principal is not None and "万元" in q:
        principal *= 10000
    rate = _num(q, r"(\d+(?:\.\d+)?)\s*%")
    years = _num(q, r"(\d+(?:\.\d+)?)\s*年")
    if principal is None or rate is None or years is None:
        return ("计算需要本金、年利率和期限（年）三个参数，当前信息不全。"
                "本助手不猜测缺失参数，请补齐后重试。")
    if principal <= 0 or rate < 0 or years <= 0:
        return "本金、年利率、期限必须是正数（年利率可为 0）。"
    if "等额本息" in q or "月供" in q:
        rm = rate / 100.0 / 12.0
        n = years * 12
        if rm == 0:
            pay = principal / n
        else:
            factor = (1 + rm) ** n
            pay = principal * rm * factor / (factor - 1)
        return "\n".join([
            "【等额本息月供 · 确定性公式计算】",
            "1. 贷款本金：%s 元" % _fmt(principal),
            "2. 年利率：%.2f%%，月利率：%.4f%%" % (rate, rate / 12.0),
            "3. 期限：%d 个月" % int(n),
            "4. 月供 = %.2f 元；总还款 = %s 元" % (pay, _fmt(pay * n)),
            "（按月复利、等额本息公式计算，未含手续费/保险费；结果不构成贷款建议。）",
        ])
    fv = principal * (1 + rate / 100.0) ** years
    return "\n".join([
        "【复利终值 · 确定性公式计算】",
        "1. 本金：%s 元" % _fmt(principal),
        "2. 年利率：%.2f%%" % rate,
        "3. 期限：%d 年" % int(years),
        "4. 按年复利终值 = %s 元" % _fmt(fv),
        "5. 利息部分 = %s 元" % _fmt(fv - principal),
        "（按年复利计算，未计税费与通胀；结果不构成投资建议。）",
    ])


def answer(query: str) -> str | None:
    """Return a deterministic finance answer or None to let the RAG path run."""
    q = (query or "").strip()
    if not q or len(q) > 300:
        return None
    r = _compound(q)
    if r is not None:
        return r
    r = _deduction(q)
    if r is not None:
        return r
    if "增值税" in q or "征收率" in q or "小规模纳税人" in q:
        return _VAT
    if "企业所得税" in q or ("所得税" in q and "企业" in q):
        return _CIT
    if "折旧年限" in q or "固定资产折旧" in q:
        return _DEPRECIATION
    lower = q.lower()
    for key, formula in _RATIOS.items():
        if key.lower() in lower:
            return "【财务比率口径】\n" + formula + "\n（口径定义由本地公式表给出，未经生成模型改写。）"
    return None


__all__ = ["answer"]
