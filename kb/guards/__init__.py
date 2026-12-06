"""Reusable answer guards for local-model agents (v2.5.63).

Three guards, one pipeline:

1. ``Checker``       - deterministic post-check of a finished answer.
2. ``FactProvider``  - deterministic answers for facts the model must not guess.
3. ``CorrectionPolicy`` - stops a challenged wrong answer being repeated.

Extend a domain without touching the RAG code::

    class DosageProvider:
        name = "dosage"
        def answer(self, query):
            ...                       # return FactResult(...) or None

    pipeline = default_pipeline()
    pipeline.facts.register(DosageProvider())

    class RangeChecker:
        name = "range"
        def check(self, answer, query=""): ...   # return [Issue(...)]
        def warn(self, answer, issue): ...       # return (answer, note)

    pipeline.checkers.register(RangeChecker())

``CorrectionPolicy`` holds a reference to the registry, so newly registered
checkers automatically join stale-answer detection. Standard library only;
no web framework and no model dependency.
"""

from .base import Checker, FactProvider, FactResult, GuardConfig, Issue
from .checkers import CheckerRegistry, EquationChecker
from .correction import CorrectionPolicy
from .facts import (FactRegistry, FinanceRulesProvider, LegalFeesProvider,
                    MedicalDoseProvider)
from .pipeline import GuardPipeline, PreResult, default_pipeline

__all__ = [
    "Checker", "FactProvider", "FactResult", "GuardConfig", "Issue",
    "CheckerRegistry", "EquationChecker", "CorrectionPolicy",
    "FactRegistry", "LegalFeesProvider", "MedicalDoseProvider",
    "FinanceRulesProvider", "GuardPipeline", "PreResult", "default_pipeline",
]
