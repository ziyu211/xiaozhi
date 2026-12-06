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

import datetime as dt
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
    if re.search(r"诉讼时效", q):
        lim = limitation(q)
        if lim is not None:
            return lim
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


_DATE_RE = re.compile(
    r"(\d{4})\s*[年\-/.]\s*(\d{1,2})\s*[月\-/.]\s*(\d{1,2})\s*日?")


def _limitation_dates(q: str) -> list[tuple[str, str, "dt.date"]]:
    """Extract dated events as (prefix, suffix, date) around each match.

    The suffix (text right after the date) is the reliable role signal in
    Chinese: 「2023 年 6 月 1 日付款」「11 月 20 日才发现」. A shared ±window
    would leak the previous date's role words into the next match's prefix.
    """
    out = []
    for m in _DATE_RE.finditer(q):
        try:
            d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        prefix = q[max(0, m.start() - 10):m.start()]
        suffix = q[m.end():m.end() + 10]
        out.append((prefix, suffix, d))
    return out


def _plus_years(d: "dt.date", years: int) -> "dt.date":
    """Same calendar day N years later, clamping Feb-29 to Feb-28."""
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # Feb 29 -> non-leap year
        return d.replace(year=d.year + years, day=28)


def limitation(q: str) -> str | None:
    """Statute-of-limitations expiry date, computed by code.

    Civil Code art. 188: three years from when the right holder knew or
    should have known of the harm and the obligor. Art. 201: the starting
    day itself does not count; art. 203: the corresponding day of the expiry
    month is the last day - so expiry = start date + 3 years on the calendar.

    With a contractual payment date, courts routinely hold the creditor
    ``should have known`` at that date, so scenario A starts there. Scenario
    B (the creditor genuinely learned later) needs proof and is shown for
    comparison. Needs at least two dates; otherwise refuses to guess.
    """
    dates = _limitation_dates(q)
    if len(dates) < 2:
        return None
    due = known = now = signed = None
    for prefix, suffix, d in dates:
        if re.search(r"(付款|支付|到期|还款|交货|交付|履行)", suffix) \
                or re.search(r"(约定|应于|限于|前付|前支付)", prefix):
            due = due or d
        elif re.search(r"(发现|才知道|方知|得知)", suffix):
            known = known or d
        if re.search(r"(签订|签署)", suffix):
            signed = signed or d
        if re.search(r"(起诉|现在|如今|截至目前)", suffix) \
                or re.search(r"(现在|如今|截至)", prefix):
            now = now or d
    if due is None:
        # A payment/fulfilment date is what makes "should have known"
        # defensible; without one there is no defensible start date.
        return None
    if now is None:
        now = known or dates[-1][2]
    expire_a = _plus_years(due, 3)
    overdue = (now - expire_a).days

    def _fmt(d: "dt.date") -> str:
        return "%d 年 %d 月 %d 日" % (d.year, d.month, d.day)

    lines = [
        "【诉讼时效届满日（服务端按《民法典》规则计算，未经生成模型改写）】",
        "",
        "依据：《民法典》第 188 条（普通诉讼时效 3 年，自权利人知道或者应当"
        "知道权利受到损害以及义务人之日起计算）；第 201 条（期间的开始当日"
        "不计入）；第 203 条（到期月的对应日为期间的最后一日）。",
        "",
        "情形 A（主流裁判口径）：合同明确约定付款日，到期未收款一般推定"
        "「应当知道」，时效自该日起算。",
        "· 付款日：%s" % _fmt(due),
        "· 届满日：%s（起算日 + 3 年对应日）" % _fmt(expire_a),
    ]
    if now > expire_a:
        lines.append("· 以%s为准：已超过届满日 %d 天（约 %.1f 个月）。"
                     % (_fmt(now), overdue, overdue / 30.44))
    else:
        lines.append("· 以%s为准：尚未届满，剩余 %d 天。"
                     % (_fmt(now), -overdue))
    if known is not None and known > due:
        expire_b = _plus_years(known, 3)
        lines += [
            "",
            "情形 B（主张实际知道）：如能举证到 %s 才知道权利受损"
            "（例如对方隐瞒、从未催告），时效自该日重新起算，届满日为 %s。"
            % (_fmt(known), _fmt(expire_b)),
            "但注意：约定了明确付款日的，「应当知道」是默认推定，"
            "「一直不知道」的举证难度很高。",
        ]
    lines += [
        "",
        "三点实务提示：",
        "1. 超过诉讼时效仍可以起诉，法院应当受理且不得主动援引时效"
        "（第 193 条）；但对方一旦提出时效抗辩，请求权通常无法胜诉。",
        "2. 时效届满后对方同意履行或已自愿履行的，不得以时效届满为由"
        "反悔或要求返还（第 192 条）——先催告试探再起诉是常见策略。",
        "3. 时效可因催告、对方承诺付款、起诉等中断并重新起算 3 年"
        "（第 195 条）；如期间曾催收过，届满日要从最后一次催收重新计算。",
    ]
    return "\n".join(lines)


__all__ = ["answer", "court_fee", "late_penalty", "fetch_lpr", "limitation",
           "BRACKETS"]
