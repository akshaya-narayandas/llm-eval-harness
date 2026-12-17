"""Core data types for the evaluation harness.

All types are plain dataclasses with validation in ``__post_init__`` so that
invalid inputs fail loudly at construction time instead of producing
silently wrong scores later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _require_non_empty_str(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_non_negative_number(value: Any, field_name: str) -> None:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class EvalCase:
    """One labelled evaluation case.

    ``expected`` is the reference answer the scorer compares against. It may
    be an empty string (a legitimate expectation for some tasks), but it must
    be a string.
    """

    case_id: str
    prompt: str
    expected: str
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.case_id, "case_id")
        _require_non_empty_str(self.prompt, "prompt")
        if not isinstance(self.expected, str):
            raise ValueError("expected must be a string")
        if not isinstance(self.tags, tuple) or not all(
            isinstance(tag, str) for tag in self.tags
        ):
            raise ValueError("tags must be a tuple of strings")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")


@dataclass(frozen=True)
class ModelOutput:
    """One model output for one case.

    ``latency_ms`` and ``cost_usd`` are optional bookkeeping fields carried
    through to results and reports. This package never calls a real model
    API, so in the bundled demo these values are labelled mock/sample values.
    """

    case_id: str
    text: str
    latency_ms: float | None = None
    cost_usd: float | None = None
    model_name: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.case_id, "case_id")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.latency_ms is not None:
            _require_non_negative_number(self.latency_ms, "latency_ms")
        if self.cost_usd is not None:
            _require_non_negative_number(self.cost_usd, "cost_usd")
        if not isinstance(self.model_name, str):
            raise ValueError("model_name must be a string")


@dataclass(frozen=True)
class CaseResult:
    """The scored outcome for a single case in a run."""

    case_id: str
    score: float
    passed: bool
    scorer_name: str
    expected: str
    actual: str
    latency_ms: float | None = None
    cost_usd: float | None = None
    missing_output: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.case_id, "case_id")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise ValueError("score must be a number")
        if not 0.0 <= float(self.score) <= 1.0:
            raise ValueError("score must be between 0.0 and 1.0")
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a bool")


@dataclass(frozen=True)
class RunResult:
    """All case results from evaluating one set of outputs."""

    name: str
    scorer_name: str
    results: tuple[CaseResult, ...]
    pass_threshold: float = 0.5

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "name")
        _require_non_empty_str(self.scorer_name, "scorer_name")
        if not isinstance(self.results, tuple):
            raise ValueError("results must be a tuple of CaseResult")
        if not self.results:
            raise ValueError("a run must contain at least one case result")
        ids = [result.case_id for result in self.results]
        if len(ids) != len(set(ids)):
            raise ValueError("run results contain duplicate case_id values")
        if isinstance(self.pass_threshold, bool) or not isinstance(
            self.pass_threshold, (int, float)
        ):
            raise ValueError("pass_threshold must be a number")
        if not 0.0 <= float(self.pass_threshold) <= 1.0:
            raise ValueError("pass_threshold must be between 0.0 and 1.0")

    @property
    def case_count(self) -> int:
        return len(self.results)

    @property
    def mean_score(self) -> float:
        return sum(result.score for result in self.results) / len(self.results)

    @property
    def pass_count(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def pass_rate(self) -> float:
        return self.pass_count / len(self.results)

    @property
    def total_latency_ms(self) -> float:
        """Sum of known latencies; cases without a value contribute 0."""
        return sum(result.latency_ms or 0.0 for result in self.results)

    @property
    def total_cost_usd(self) -> float:
        """Sum of known costs; cases without a value contribute 0."""
        return sum(result.cost_usd or 0.0 for result in self.results)

    @property
    def mean_latency_ms(self) -> float | None:
        known = [r.latency_ms for r in self.results if r.latency_ms is not None]
        if not known:
            return None
        return sum(known) / len(known)

    def result_for(self, case_id: str) -> CaseResult:
        for result in self.results:
            if result.case_id == case_id:
                return result
        raise KeyError(f"no result for case_id {case_id!r} in run {self.name!r}")

    def scores_by_case(self) -> dict[str, float]:
        return {result.case_id: result.score for result in self.results}
