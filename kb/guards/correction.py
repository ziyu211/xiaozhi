"""Correction-follow-up policy, independent of any answer domain."""

from __future__ import annotations

import re

from .. import verify
from .base import GuardConfig, Issue


class CorrectionPolicy:
    """Stop a challenged wrong answer from anchoring the next generation.

    Depends only on the ``Checker`` interface, so every registered checker
    automatically takes part in detecting a stale answer.
    """

    def __init__(self, checkers=None, config: GuardConfig | None = None):
        self._checkers = checkers if checkers is not None else []
        self.cfg = config or GuardConfig()
        self._challenge_re = re.compile(self.cfg.challenge_pattern)

    def is_challenge(self, query: str) -> bool:
        q = (query or "").strip()
        if not q or len(q) > 120:
            return False
        return bool(self._challenge_re.search(q))

    def _issues_in(self, text: str) -> list[Issue]:
        out: list[Issue] = []
        for checker in self._checkers:
            out.extend(checker.check(text))
        return out

    def _is_diagnostic(self, text: str) -> bool:
        return any(marker in text for marker in self.cfg.diagnostic_markers)

    def recent_issues(self, history: list[dict] | None,
                      lookback: int | None = None) -> tuple[list[Issue], str | None]:
        """Find the newest assistant answer with a verified issue.

        A correction reply quotes the bad number as prose without an equals
        sign, so checking only the last turn loses the error on the next
        follow-up. Returns ``(issues, source_text)``.
        """
        limit = self.cfg.lookback if lookback is None else lookback
        if not history:
            return [], None
        checked = 0
        for m in reversed(history):
            if m.get("role") != "assistant":
                continue
            checked += 1
            text = str(m.get("content") or "")
            issues = self._issues_in(text)
            if issues:
                return issues, text
            if checked >= limit:
                break
        return [], None

    def strip_stale(self, history: list[dict] | None) -> list[dict]:
        """Drop assistant turns carrying or quoting a failed answer."""
        if not history:
            return []
        out: list[dict] = []
        for m in history:
            if m.get("role") == "assistant":
                text = str(m.get("content") or "")
                if self._issues_in(text) or self._is_diagnostic(text):
                    continue
            out.append(m)
        return out

    def directive(self, history: list[dict] | None) -> str:
        """Instruction injected as a user turn before recomputation."""
        issues, _ = self.recent_issues(history)
        if not issues:
            return self.cfg.correction_hint
        first = issues[0]
        return (self.cfg.correction_hint
                + " 已检测到上一轮算式错误：%s 实际应为 %s，上一轮写成了 %s。"
                  "请给出正确结果并说明错误原因。"
                % (first["expression"], verify.fmt_number(first["computed"]),
                   verify.fmt_number(first["claimed"])))

    def diagnostic(self, history: list[dict] | None) -> str | None:
        """Code-level diagnosis when an error can be pinned down exactly."""
        issues, _ = self.recent_issues(history)
        if not issues:
            return None
        i = issues[0]
        return ("上一轮回答有一处错误：算式「%s」的正确结果是 %s，"
                "上一轮写成了 %s。因此上一轮基于该数字的分析不成立。"
                "错误由本地算式校验直接定位，未经生成模型复述；"
                "你可以重新提问，本次会用正确数据作答。"
                % (i["expression"], verify.fmt_number(i["computed"]),
                   verify.fmt_number(i["claimed"])))
