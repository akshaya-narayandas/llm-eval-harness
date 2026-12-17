"""Pluggable scorers.

A scorer compares an expected (reference) string with an actual model
output string and returns a score in ``[0.0, 1.0]``. Scorers are small
objects with a ``name`` attribute and a ``score(expected, actual)`` method,
so callers can supply their own scorer with the same shape without
subclassing anything in this package.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Protocol, runtime_checkable


@runtime_checkable
class Scorer(Protocol):
    """Structural interface every scorer satisfies."""

    name: str

    def score(self, expected: str, actual: str) -> float:
        """Return a score in [0.0, 1.0] for ``actual`` against ``expected``."""
        ...


def _validate_pair(expected: object, actual: object) -> None:
    if not isinstance(expected, str):
        raise ValueError("expected must be a string")
    if not isinstance(actual, str):
        raise ValueError("actual must be a string")


def _normalise(text: str, *, strip: bool, case_insensitive: bool) -> str:
    if strip:
        text = text.strip()
    if case_insensitive:
        text = text.casefold()
    return text


class ExactMatchScorer:
    """1.0 when the output equals the expected answer, else 0.0."""

    name = "exact_match"

    def __init__(self, *, strip: bool = True, case_insensitive: bool = False) -> None:
        self.strip = strip
        self.case_insensitive = case_insensitive

    def score(self, expected: str, actual: str) -> float:
        _validate_pair(expected, actual)
        left = _normalise(expected, strip=self.strip, case_insensitive=self.case_insensitive)
        right = _normalise(actual, strip=self.strip, case_insensitive=self.case_insensitive)
        return 1.0 if left == right else 0.0


class ContainsScorer:
    """1.0 when the expected text appears inside the output, else 0.0.

    An empty expected string is rejected: every string contains ``""``, so
    it would make the check meaningless.
    """

    name = "contains"

    def __init__(self, *, case_insensitive: bool = False) -> None:
        self.case_insensitive = case_insensitive

    def score(self, expected: str, actual: str) -> float:
        _validate_pair(expected, actual)
        if expected == "":
            raise ValueError("contains scorer requires a non-empty expected string")
        needle = expected.casefold() if self.case_insensitive else expected
        haystack = actual.casefold() if self.case_insensitive else actual
        return 1.0 if needle in haystack else 0.0


class RegexScorer:
    """1.0 when the output matches a regular expression, else 0.0.

    By default the expected string itself is treated as the pattern (useful
    when each dataset case carries its own pattern). Pass ``pattern=`` to
    apply one fixed pattern to every case instead. An invalid pattern raises
    ``ValueError`` rather than silently scoring 0.
    """

    name = "regex"

    def __init__(self, pattern: str | None = None, *, flags: int = 0) -> None:
        if pattern is not None:
            if not isinstance(pattern, str) or pattern == "":
                raise ValueError("pattern must be a non-empty string or None")
            # Compile eagerly so a bad fixed pattern fails at construction.
            self._compiled = self._compile(pattern, flags)
        else:
            self._compiled = None
        self.pattern = pattern
        self.flags = flags

    @staticmethod
    def _compile(pattern: str, flags: int) -> re.Pattern[str]:
        try:
            return re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex pattern {pattern!r}: {exc}") from exc

    def score(self, expected: str, actual: str) -> float:
        _validate_pair(expected, actual)
        if self._compiled is not None:
            compiled = self._compiled
        else:
            if expected == "":
                raise ValueError("regex scorer requires a non-empty pattern")
            compiled = self._compile(expected, self.flags)
        return 1.0 if compiled.search(actual) else 0.0


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; punctuation is dropped."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return _TOKEN_RE.findall(text.casefold())


class TokenF1Scorer:
    """Token-level F1 between expected and actual (multiset overlap).

    Both empty -> 1.0 (they agree). Exactly one empty -> 0.0.
    """

    name = "token_f1"

    def score(self, expected: str, actual: str) -> float:
        _validate_pair(expected, actual)
        expected_tokens = tokenize(expected)
        actual_tokens = tokenize(actual)
        if not expected_tokens and not actual_tokens:
            return 1.0
        if not expected_tokens or not actual_tokens:
            return 0.0
        overlap = sum((Counter(expected_tokens) & Counter(actual_tokens)).values())
        if overlap == 0:
            return 0.0
        precision = overlap / len(actual_tokens)
        recall = overlap / len(expected_tokens)
        return 2 * precision * recall / (precision + recall)


_SCORER_FACTORIES = {
    ExactMatchScorer.name: ExactMatchScorer,
    ContainsScorer.name: ContainsScorer,
    RegexScorer.name: RegexScorer,
    TokenF1Scorer.name: TokenF1Scorer,
}


def available_scorers() -> tuple[str, ...]:
    """Names of the built-in scorers, sorted."""
    return tuple(sorted(_SCORER_FACTORIES))


def get_scorer(name: str) -> Scorer:
    """Create a built-in scorer by name, e.g. ``get_scorer("token_f1")``."""
    if not isinstance(name, str) or name not in _SCORER_FACTORIES:
        raise ValueError(
            f"unknown scorer {name!r}; available: {', '.join(available_scorers())}"
        )
    return _SCORER_FACTORIES[name]()
