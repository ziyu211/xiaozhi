"""Answer-level numeric verification (v2.5.62).

A small local model routinely writes an equation and a final number that
disagree. Observed real case::

    380万 × 13.8% × (300/365) ≈ 413,698.63元

The expression evaluates to 431,013.70, not 413,698.63. Nothing in the
generation pipeline checked it, so a confidently wrong number reached the
user and then got repeated verbatim on every follow-up turn.

This module extracts ``expression = result`` pairs from a finished answer,
recomputes the expression with a strict numeric-only AST evaluator, and reports
mismatches. It is deliberately independent of the model: correctness here is
arithmetic, not judgement.

Public API
----------
verify_answer(answer, query="") -> (answer, note)
    Attach a clear warning to any answer containing a self-inconsistent
    equation. Never rewrites the numbers silently - the user must see that the
    generated arithmetic failed, otherwise the warning cannot be trusted.
"""

import ast
import re

# ---------------------------------------------------------------------------
# Numeric expression normalisation
# ---------------------------------------------------------------------------

_EQ_SPLIT = re.compile(r"(≈|约等于|等于|=)")
# Find the expression start after the previous equals-sign / punctuation.
_LHS_START = re.compile(r"(?:^|[=≈。；;：:，,])(\s*[^=≈。；;：:，,]+)$")
_NUM_START = re.compile(r"[0-9０-９]")
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd,
)


def _to_halfwidth(s: str) -> str:
    src = "０１２３４５６７８９，．％（）×÷："
    dst = ("0123456789"   # 10 fullwidth digits
           + ","          # fullwidth comma
           + "."          # fullwidth full stop
           + "%"          # fullwidth percent
           + "()"         # fullwidth parens
           + "*/"         # multiplication / division signs
           + ":")         # fullwidth colon
    return s.translate(str.maketrans(src, dst))


def _normalize(expr: str) -> str:
    """Turn a Chinese-flavoured expression into a pure Python one."""
    s = _to_halfwidth(expr)
    s = s.replace(" ", "").replace("\t", "")
    # 万 / 亿 are magnitude suffixes on the number immediately before them.
    s = re.sub(r"([0-9.]+)万", r"(\1*10000)", s)
    s = re.sub(r"([0-9.]+)亿", r"(\1*100000000)", s)
    s = re.sub(r"([0-9.]+)%", r"(\1/100)", s)
    # Currency units inside an expression are labels, not operators. Magnitude
    # was already folded into 万/亿 above; a bare 元 just drops out.
    s = s.replace("元", "").replace("人民币", "")
    s = s.replace("^", "**")
    return s


def _safe_eval_numeric(expr: str) -> float | None:
    """Evaluate a pure-arithmetic expression; return None on anything else."""
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, TypeError):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
        if isinstance(node, ast.Pow):
            # Avoid pathological exponents in model-written text.
            return None
    try:
        value = eval(compile(tree, "<verify>", "eval"), {"__builtins__": {}}, {})
    except Exception:  # noqa: BLE001 - malformed model text, not a crash
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _expression_tail(text: str) -> tuple[str, float] | None:
    """Find the longest arithmetic expression at the end of ``text``.

    Model answers prepend prose ("因此，380万的诉讼费为 ..."), so only a
    trailing numeric tail can be trusted as the expression.
    """
    s = _to_halfwidth(text).strip()
    if not s or not _NUM_START.search(s):
        return None
    for start in range(len(s)):
        cand = s[start:]
        if not _NUM_START.match(cand[0]):
            continue
        norm = _normalize(cand)
        if not re.search(r"[+\-*/]", norm):
            continue
        value = _safe_eval_numeric(norm)
        if value is not None:
            return cand, value
    return None


_RESULT_RE = re.compile(
    r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(万元|亿元|万|亿|元|%)?")


def _parse_result(text: str) -> float | None:
    m = _RESULT_RE.search(_to_halfwidth(text))
    if not m:
        return None
    raw = m.group(1).replace(",", "")
    try:
        value = float(raw)
    except ValueError:
        return None
    unit = m.group(2) or ""
    # "万" and "万元" both mean x10000; the 元 is just a currency label.
    if unit.startswith("万"):
        value *= 10000
    elif unit.startswith("亿"):
        value *= 100000000
    # A result written as "12%" means 12 percent = 0.12, matching the
    # normalised expression (3% -> 0.03 x 4 = 0.12).
    elif unit == "%":
        value /= 100
    return value


# ---------------------------------------------------------------------------
# Public verification
# ---------------------------------------------------------------------------

_WARN_TMPL = ("\n\n【数值校验】算式「%s」的实际结果是 %s，"
              "上面的回答写成了 %s，该金额不应直接采用。"
              "请以官方标准或重新核算的结果为准。")


def check_equations(answer: str, tolerance: float = 0.01) -> list[dict]:
    """Return every self-inconsistent ``expression = result`` in ``answer``.

    A line may chain several equations ("A = B = C"). Each equals sign must
    be paired with the expression *immediately* before it and the result
    *immediately* after it - using the line's last result for every equation
    would invent mismatches that do not exist.
    """
    issues: list[dict] = []
    for line in (answer or "").splitlines():
        if "=" not in line and "≈" not in line and "约等于" not in line:
            continue
        # Locate each separator and pair it with the text on both sides.
        # For "A = B = C" this yields (A,B) and (B,C) independently.
        for sep in _EQ_SPLIT.finditer(line):
            lhs_text = line[:sep.start()]
            rhs_text = line[sep.end():]
            lm = _LHS_START.search(lhs_text)
            lhs = lm.group(1) if lm else lhs_text
            rm = _RESULT_RE.search(_to_halfwidth(rhs_text))
            rhs = rhs_text[:rm.end()] if rm else rhs_text
            tail = _expression_tail(lhs)
            if tail is None:
                continue
            expr_text, expected = tail
            actual = _parse_result(rhs)
            if actual is None or expected == 0:
                continue
            if abs(actual - expected) / max(abs(expected), 1e-9) > tolerance:
                issues.append({"expression": expr_text.strip(),
                               "computed": round(expected, 2),
                               "claimed": round(actual, 2)})
    return issues


def _fmt(value: float) -> str:
    text = ("%.2f" % value).rstrip("0").rstrip(".")
    whole, _, frac = text.partition(".")
    grouped = "{:,}".format(int(whole))
    return grouped + ("." + frac if frac else "")


def verify_answer(answer: str, query: str = "") -> tuple[str, str]:
    """Attach a warning when a generated answer fails arithmetic self-check.

    Returns ``(answer, note)``. ``note`` is empty when nothing was found, so
    callers can append it conditionally without changing existing behaviour.
    """
    if not answer:
        return answer, ""
    issues = check_equations(answer)
    if not issues:
        return answer, ""
    first = issues[0]
    note = ("算式自洽校验未通过：%s 实际为 %s，回答写成了 %s"
            % (first["expression"], first["computed"], first["claimed"]))
    warn = _WARN_TMPL % (first["expression"], _fmt(first["computed"]),
                         _fmt(first["claimed"]))
    return answer.rstrip() + warn, note


__all__ = ["check_equations", "verify_answer", "fmt_number"]


def fmt_number(value: float) -> str:
    """Public number formatter used by the correction path."""
    return _fmt(value)
