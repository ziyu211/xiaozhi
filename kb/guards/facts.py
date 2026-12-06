"""Deterministic fact providers: put facts in code, not model memory."""

from __future__ import annotations

from .. import finance_rules, legalcalc, medical_dose
from .base import FactProvider, FactResult


class LegalFeesProvider:
    """Court acceptance fees and LPR penalties (China), computed by code."""

    name = "legal_fees"
    note = ("诉讼费按法定分段表、违约金按央行现行 LPR 由服务端直接计算，"
            "未经生成模型改写")

    def answer(self, query: str) -> FactResult | None:
        text = legalcalc.answer(query)
        if text is None:
            return None
        return FactResult(answer=text, note=self.note, provider=self.name)


class MedicalDoseProvider:
    """Adult OTC doses from a narrow table; refuses everything else."""

    name = "medical_dose"
    note = ("剂量来自内置成人 OTC 说明书参考表；特殊人群与未收录药物一律拒答，"
            "未经生成模型")

    def answer(self, query: str) -> FactResult | None:
        text = medical_dose.answer(query)
        if text is None:
            return None
        return FactResult(answer=text, note=self.note, provider=self.name)


class FinanceRulesProvider:
    """Statutory tax rates, deduction rules and deterministic formulas."""

    name = "finance_rules"
    note = ("税率/口径/公式由服务端确定性规则给出；时效政策标注适用期限，"
            "未经生成模型")

    def answer(self, query: str) -> FactResult | None:
        text = finance_rules.answer(query)
        if text is None:
            return None
        return FactResult(answer=text, note=self.note, provider=self.name)


class FactRegistry:
    """Try providers in order; the first finished answer wins."""

    def __init__(self, providers: list[FactProvider] | None = None):
        self._providers: list[FactProvider] = list(providers or [])

    def register(self, provider: FactProvider) -> "FactRegistry":
        self._providers.append(provider)
        return self

    def resolve(self, query: str) -> FactResult | None:
        for provider in self._providers:
            result = provider.answer(query)
            if result is not None:
                return result
        return None

    @property
    def providers(self) -> tuple[FactProvider, ...]:
        return tuple(self._providers)
