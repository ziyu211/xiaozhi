"""One entry point that runs the three guards in the right order."""

from __future__ import annotations

from dataclasses import dataclass

from .base import GuardConfig
from .checkers import CheckerRegistry, EquationChecker
from .correction import CorrectionPolicy
from .facts import (FactRegistry, FinanceRulesProvider, LegalFeesProvider,
                    MedicalDoseProvider)


@dataclass
class PreResult:
    """Outcome of the guards that run before generation."""

    answer: str | None = None
    note: str = ""
    kind: str = ""
    history: list[dict] | None = None
    shortcut: bool = False
    deterministic: bool = False
    verification_failed: bool = False


class GuardPipeline:
    """Fact externalisation -> correction handling -> post-generation check."""

    def __init__(self, facts: FactRegistry, checkers: CheckerRegistry,
                 correction: CorrectionPolicy):
        self.facts = facts
        self.checkers = checkers
        self.correction = correction

    def pre(self, query: str, history: list[dict] | None = None) -> PreResult:
        # Correction runs first: a "why was that wrong" turn must not be
        # answered by a fresh calculation that hides the diagnosis.
        if self.correction.is_challenge(query):
            diag = self.correction.diagnostic(history)
            if diag is not None:
                return PreResult(
                    answer=diag,
                    note="由算式自洽校验定位到上一轮错误，未调用生成模型",
                    kind="correction", shortcut=True, verification_failed=True)
            hist = self.correction.strip_stale(history)
            hist.append({"role": "user",
                         "content": "【纠错指令】" + self.correction.directive(history)})
            return PreResult(kind="correction", history=hist)

        fact = self.facts.resolve(query)
        if fact is not None:
            return PreResult(answer=fact.answer, note=fact.note,
                             kind=fact.kind, shortcut=True, deterministic=True)
        return PreResult(history=history)

    def post(self, answer: str, query: str = "") -> tuple[str, str]:
        if not answer:
            return answer, ""
        for checker, issue in self.checkers.check(answer, query):
            return checker.warn(answer, issue)
        return answer, ""


def default_pipeline() -> GuardPipeline:
    """Ready-to-use guards: equation check, three fact tables, correction."""
    config = GuardConfig()
    registry = CheckerRegistry([EquationChecker(tolerance=config.tolerance)])
    return GuardPipeline(
        facts=FactRegistry([LegalFeesProvider(), MedicalDoseProvider(),
                            FinanceRulesProvider()]),
        checkers=registry,
        correction=CorrectionPolicy(checkers=registry, config=config),
    )
