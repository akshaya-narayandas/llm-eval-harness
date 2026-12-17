"""Run-to-run comparison and regression detection against a baseline."""

from __future__ import annotations

from dataclasses import dataclass

from .models import RunResult

# Scores are floats; deltas smaller than this are treated as "unchanged"
# when counting improved/regressed cases in a comparison.
_EPSILON = 1e-9


@dataclass(frozen=True)
class CaseDelta:
    case_id: str
    baseline_score: float
    candidate_score: float

    @property
    def delta(self) -> float:
        return self.candidate_score - self.baseline_score


@dataclass(frozen=True)
class Comparison:
    """Per-case and aggregate differences between two runs."""

    baseline_name: str
    candidate_name: str
    deltas: tuple[CaseDelta, ...]
    baseline_mean_score: float
    candidate_mean_score: float
    baseline_pass_rate: float
    candidate_pass_rate: float
    baseline_total_latency_ms: float
    candidate_total_latency_ms: float
    baseline_total_cost_usd: float
    candidate_total_cost_usd: float

    @property
    def mean_score_delta(self) -> float:
        return self.candidate_mean_score - self.baseline_mean_score

    @property
    def pass_rate_delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def total_latency_delta_ms(self) -> float:
        return self.candidate_total_latency_ms - self.baseline_total_latency_ms

    @property
    def total_cost_delta_usd(self) -> float:
        return self.candidate_total_cost_usd - self.baseline_total_cost_usd

    @property
    def improved_count(self) -> int:
        return sum(1 for delta in self.deltas if delta.delta > _EPSILON)

    @property
    def regressed_count(self) -> int:
        return sum(1 for delta in self.deltas if delta.delta < -_EPSILON)

    @property
    def unchanged_count(self) -> int:
        return len(self.deltas) - self.improved_count - self.regressed_count


@dataclass(frozen=True)
class Regression:
    """One case whose score dropped beyond the allowed threshold."""

    case_id: str
    baseline_score: float
    candidate_score: float

    @property
    def drop(self) -> float:
        return self.baseline_score - self.candidate_score


@dataclass(frozen=True)
class RegressionReport:
    baseline_name: str
    candidate_name: str
    threshold: float
    regressions: tuple[Regression, ...]
    mean_score_delta: float

    @property
    def has_regression(self) -> bool:
        return bool(self.regressions)

    @property
    def regression_count(self) -> int:
        return len(self.regressions)


def _validate_pair(baseline: RunResult | None, candidate: RunResult | None) -> None:
    if baseline is None:
        raise ValueError("a baseline run is required for comparison")
    if candidate is None:
        raise ValueError("a candidate run is required for comparison")
    if not isinstance(baseline, RunResult) or not isinstance(candidate, RunResult):
        raise ValueError("baseline and candidate must be RunResult instances")
    baseline_ids = set(baseline.scores_by_case())
    candidate_ids = set(candidate.scores_by_case())
    if baseline_ids != candidate_ids:
        only_baseline = sorted(baseline_ids - candidate_ids)
        only_candidate = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            "runs cover different cases; "
            f"only in baseline: {only_baseline}, only in candidate: {only_candidate}"
        )


def compare_runs(baseline: RunResult, candidate: RunResult) -> Comparison:
    """Compare a candidate run against a baseline run, case by case.

    Both runs must cover exactly the same case_ids; a mismatch raises
    ``ValueError`` instead of comparing a silently reduced subset.
    """
    _validate_pair(baseline, candidate)
    candidate_scores = candidate.scores_by_case()
    deltas = tuple(
        CaseDelta(
            case_id=result.case_id,
            baseline_score=result.score,
            candidate_score=candidate_scores[result.case_id],
        )
        for result in baseline.results
    )
    return Comparison(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        deltas=deltas,
        baseline_mean_score=baseline.mean_score,
        candidate_mean_score=candidate.mean_score,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        baseline_total_latency_ms=baseline.total_latency_ms,
        candidate_total_latency_ms=candidate.total_latency_ms,
        baseline_total_cost_usd=baseline.total_cost_usd,
        candidate_total_cost_usd=candidate.total_cost_usd,
    )


def detect_regressions(
    baseline: RunResult,
    candidate: RunResult,
    *,
    threshold: float = 0.1,
) -> RegressionReport:
    """Flag cases whose score dropped by *more than* ``threshold``.

    Boundary rule: a drop exactly equal to the threshold is not flagged —
    only drops strictly beyond it are regressions. ``threshold`` must be in
    [0.0, 1.0]. Regressions are returned sorted by drop, largest first.
    """
    _validate_pair(baseline, candidate)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    candidate_scores = candidate.scores_by_case()
    regressions = [
        Regression(
            case_id=result.case_id,
            baseline_score=result.score,
            candidate_score=candidate_scores[result.case_id],
        )
        for result in baseline.results
        if (result.score - candidate_scores[result.case_id]) > float(threshold)
    ]
    regressions.sort(key=lambda regression: regression.drop, reverse=True)
    return RegressionReport(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        threshold=float(threshold),
        regressions=tuple(regressions),
        mean_score_delta=candidate.mean_score - baseline.mean_score,
    )
