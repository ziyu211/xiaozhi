"""Contracts for the reusable answer-guard framework (v2.5.63).

The arithmetic-hallucination fix first lived as three ad-hoc pieces inside
the RAG pipeline: an answer checker, a deterministic fact provider and a
correction-follow-up policy. This module keeps only their interfaces here so
a new domain (medical dosage, finance, regulation) can be plugged in without
editing the RAG code again.

Interfaces are duck-typed Protocols: implement the methods, no inheritance
required. Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypedDict, runtime_checkable


class Issue(TypedDict):
    """A deterministic problem found in a generated answer."""

    kind: str          # "arithmetic", "range", ...
    expression: str    # human-readable culprit
    computed: Any      # value computed by code
    claimed: Any       # value written in the answer
    detail: str        # short explanation


@runtime_checkable
class Checker(Protocol):
    """Inspect a finished answer and report self-inconsistencies."""

    name: str

    def check(self, answer: str, query: str = "") -> list[Issue]: ...

    def warn(self, answer: str, issue: Issue) -> tuple[str, str]:
        """Return (answer_with_warning, note). Empty note means no problem."""


@dataclass
class FactResult:
    """A finished answer produced by code instead of the generation model."""

    answer: str
    note: str
    provider: str
    kind: str = "deterministic"


@runtime_checkable
class FactProvider(Protocol):
    """Resolve a query whose answer is a fact, not a judgement."""

    name: str

    def answer(self, query: str) -> FactResult | None:
        """Return a finished answer, or None to let the next provider try."""


@dataclass
class GuardConfig:
    """Tunables shared by the default guards."""

    tolerance: float = 0.01
    challenge_pattern: str = (
        r"(为什么|为啥|哪里|哪儿|问题出在|错在|不对|算错|写错|搞错|有误|"
        r"不正确|不准确|重新(算|查|答|回答)|再算|重算|再查|确定吗|真的是|"
        r"不是.{0,12}(吧|吗)|你说的是.{0,12}(吧|吗))"
    )
    lookback: int = 4
    correction_hint: str = (
        "用户质疑了上一轮回答。上一轮回答可能有误，不要复述或引用它的任何结论或数字。"
        "请从原始问题出发，优先使用工具/检索重新核算，并明确说明上一轮错在哪里。"
    )
    diagnostic_markers: tuple[str, ...] = (
        "未经生成模型复述", "已检测到上一轮算式错误", "错误由本地算式校验直接定位",
    )
