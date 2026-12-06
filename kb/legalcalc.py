"""Deterministic legal fee / penalty calculation (v2.5.62).

A 4B local model cannot remember fee brackets or the current LPR. Both are
facts, not judgements, so they belong in code. This module is intentionally
small and dependency-free: standard library only, no web framework, no model.

Public API
----------
court_fee(amount) -> str
    First-instance property-case acceptance fee per 诉讼费用交纳办法 Art.13.
late_penalty(principal, days, lpr=None) -> str
    LPR x 4 penalty over ``days`` days. LPR is fetched live; if the fetch
    fails, the function refuses to state a number instead of using a stale
    value remembered from training data.
"""

from __future__ import annotations

import json
import re
import urllib.request

# 诉讼费用交纳办法 第十三条（财产案件，分段累计）
BRACKETS = (
    (10_000, 50.0, "不超过1万元"),          # flat 50, handled specially
    (100_000, 0.025, "1万-10万"),
    (200_000, 0.02, "10万-20万"),
    (500_000, 0.015, "20万-50万"),
    (1_000_000, 0.01, "50万-100万"),
    (2_000_000, 0.009, "100万-200万"),
    (5_000_000, 0.008, "200万-500万"),
    (10_000_000, 0.007, "500万-1000万"),
    (20_000_000, 0.006, "1000万-2000万"),
    (float("inf"), 0.005, "2000万以上"),
)

_CURL_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) curl/8.0"
# PBOC publishes the monthly LPR announcement. Its index page is only a list
# of links, so fetch the newest announcement URL first, then read the rate
# from the detail page. Keyless, official, no third-party mirror.
_PBOC_INDEX = "https://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125440/3876551/index.html"
_PBOC_HOST = "https://www.pbc.gov.cn"
_LPR_RE = re.compile(r"1\s*年期\s*LPR\s*为\s*(\d\.\d+)\s*%")


def _fmt(value: float) -> str:
    return "{:,.2f}".format(value).rstrip("0").rstrip(".")


def _fetch(url: str, timeout: int) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _CURL_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def court_fee(amount: float) -> str:
    """Return itemised first-instance acceptance fee for a property claim."""
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return "标的额必须是数字"
    if amount <= 0:
        return "标的额必须大于 0"
    if amount <= 10_000:
        return "一审案件受理费：50 元（标的额不超过 1 万元，按件收取）。"

    lines = ["一审案件受理费（财产案件，按《诉讼费用交纳办法》第十三条分段累计）："]
    total = 50.0
    lines.append("1. 不超过 1 万元：50 元")
    lo = 10_000.0
    idx = 2
    for hi, rate, label in BRACKETS[1:]:
        if amount <= lo:
            break
        seg = min(amount, hi) - lo
        if seg > 0:
            fee = seg * rate
            total += fee
            lines.append("%d. %s：%s × %.1f%% = %s 元" % (
                idx, label, _fmt(seg), rate * 100, _fmt(fee)))
            idx += 1
        lo = hi
    lines.append("合计：%s 元" % _fmt(total))
    lines.append("（适用简易程序、调解结案或撤诉的，减半交纳。）")
    return "\n".join(lines)


def fetch_lpr(timeout: int = 8) -> tuple[float, str] | None:
    """Fetch the current 1-year LPR (percent) from the PBOC announcement.

    Two-step: the index page lists announcement URLs, the newest detail page
    carries the actual rate. Returns None on any failure - callers must not
    fall back to a memorised value.
    """
    try:
        index = _fetch(_PBOC_INDEX, timeout)
        links = re.findall(
            r'href="([^"]*(?:20\d{8})[^"]*/index\.html)"', index)
        if not links:
            return None
        detail = links[0] if links[0].startswith("http") else _PBOC_HOST + links[0]
        page = _fetch(detail, timeout)
        m = _LPR_RE.search(page)
        if m:
            d = re.search(r"(20\d{2})年(\d{1,2})月(\d{1,2})日", page)
            asof = ("%s-%02d-%02d" % (d.group(1), int(d.group(2)), int(d.group(3)))
                    if d else "最新公告")
            return float(m.group(1)), "中国人民银行 %s" % asof
        return None
    except Exception:  # noqa: BLE001 - no number beats a stale number
        return None


def late_penalty(principal: float, days: int, lpr: float | None = None) -> str:
    """Penalty at 4x the current 1-year LPR over ``days`` days.

    Refuses to state a figure when no live LPR is available - a stale number
    from model memory is worse than an honest "cannot verify".
    """
    try:
        principal = float(principal)
    except (TypeError, ValueError):
        return "本金必须是数字"
    if principal <= 0:
        return "本金必须大于 0"
    try:
        days = int(days)
    except (TypeError, ValueError):
        return "天数必须是整数"
    if days <= 0:
        return "天数必须大于 0"

    src = "用户提供"
    if lpr is None:
        got = fetch_lpr()
        if got is None:
            return ("无法核实当前一年期 LPR，因此不给出违约金具体金额。"
                    "请提供合同成立时的 LPR 数值，或注明由联网数据源获取后再计算。")
        lpr, src = got
    try:
        lpr = float(lpr)
    except (TypeError, ValueError):
        return "LPR 必须是数字（百分数，如 3.0）"
    if not 0 < lpr < 50:
        return "LPR 数值不合理（应为百分数，如 3.0）"

    annual = lpr * 4 / 100.0
    value = principal * annual * days / 365.0
    return "\n".join([
        "逾期付款违约金（按一年期 LPR 四倍计算）：",
        "1. 一年期 LPR：%.2f%%（来源：%s）" % (lpr, src),
        "2. 四倍年利率：%.2f%% × 4 = %.2f%%" % (lpr, lpr * 4),
        "3. 计息本金：%s 元；天数：%d 天" % (_fmt(principal), days),
        "4. 违约金 = %s × %.2f%% × %d/365 = %s 元" % (
            _fmt(principal), lpr * 4, days, _fmt(value)),
        "（提示：买卖合同逾期付款的法定损失标准通常为 LPR 加计 30%-50%；"
        "LPR 四倍是民间借贷利率上限。具体适用以合同约定及法院认定为准。）",
    ])


def answer(query: str) -> str | None:
    """Return a deterministic answer when the query clearly asks for a legal
    calculation; otherwise None so the normal RAG path proceeds unchanged.
    """
    q = (query or "").strip()
    if not q:
        return None
    fee_q = bool(re.search(r"(诉讼费|受理费|案件受理费)", q))
    pen_q = bool(re.search(r"(违约金|逾期付款|逾期利息|滞纳金)", q))
    if not (fee_q or pen_q):
        return None
    # Need an actual amount - otherwise it's a definition question.
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(万|亿|元|块)", q)
    if not m:
        return None
    raw = m.group(1).replace(",", "")
    try:
        amount = float(raw)
    except ValueError:
        return None
    unit = m.group(2)
    if unit == "万":
        amount *= 10000
    elif unit == "亿":
        amount *= 100000000

    d = re.search(r"(\d+)\s*(天|日)", q)
    days = int(d.group(1)) if d else 0

    parts = []
    if fee_q:
        parts.append(court_fee(amount))
    if pen_q and days:
        parts.append(late_penalty(amount, days))
    return "\n\n".join(parts) if parts else None


__all__ = ["answer", "court_fee", "late_penalty", "fetch_lpr", "BRACKETS"]
