"""Pluggable post-generation answer checkers.

EquationChecker is the default and delegates the actual arithmetic to
:mod:`kb.verify`. Add another checker by implementing the ``Checker`` protocol
and registering it in ``CheckerRegistry`` - the pipeline picks it up.
"""

from __future__ import annotations

from .. import verify
from .base import Checker, Issue


class EquationChecker:
    """Detect arithmetic that disagrees with its own written equation."""

    name = "equation"

    def __init__(self, tolerance: float = 0.01):
        self.tolerance = tolerance

    def check(self, answer: str, query: str = "") -> list[Issue]:
        found = verify.check_equations(answer, self.tolerance)
        out: list[Issue] = []
        for i in found:
            detail = ("算式「%s」实际为 %s，回答写成了 %s"
                      % (i["expression"], verify.fmt_number(i["computed"]),
                         verify.fmt_number(i["claimed"])))
            out.append(Issue(kind="arithmetic", expression=i["expression"],
                             computed=i["computed"], claimed=i["claimed"],
                             detail=detail))
        return out

    def warn(self, answer: str, issue: Issue) -> tuple[str, str]:
        # Keep a single source of truth for warning text: kb.verify. Re-running
        # the check is cheap and avoids formatting drift between the two APIs.
        return verify.verify_answer(answer)


class CheckerRegistry:
    """Ordered checkers; iterable so late registrations stay visible."""

    def __init__(self, checkers: list[Checker] | None = None):
        self._checkers: list[Checker] = list(checkers or [])

    def register(self, checker: Checker) -> "CheckerRegistry":
        self._checkers.append(checker)
        return self

    def check(self, answer: str, query: str = "") -> list[tuple[Checker, Issue]]:
        out: list[tuple[Checker, Issue]] = []
        for checker in self._checkers:
            for issue in checker.check(answer, query):
                out.append((checker, issue))
        return out

    def __iter__(self):
        return iter(self._checkers)

    @property
    def checkers(self) -> tuple[Checker, ...]:
        return tuple(self._checkers)
