"""Markdown and JSON report generation for runs and comparisons."""

from __future__ import annotations

import json
from typing import Any

from .compare import Comparison, RegressionReport
from .models import RunResult


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def run_to_dict(run: RunResult) -> dict[str, Any]:
    if not isinstance(run, RunResult):
        raise ValueError("run must be a RunResult instance")
    return {
        "name": run.name,
        "scorer": run.scorer_name,
        "pass_threshold": run.pass_threshold,
        "case_count": run.case_count,
        "mean_score": round(run.mean_score, 6),
        "pass_count": run.pass_count,
        "pass_rate": round(run.pass_rate, 6),
        "total_latency_ms": round(run.total_latency_ms, 3),
        "mean_latency_ms": (
            None if run.mean_latency_ms is None else round(run.mean_latency_ms, 3)
        ),
        "total_cost_usd": round(run.total_cost_usd, 6),
        "cases": [
            {
                "case_id": result.case_id,
                "score": round(result.score, 6),
                "passed": result.passed,
                "expected": result.expected,
                "actual": result.actual,
                "latency_ms": result.latency_ms,
                "cost_usd": result.cost_usd,
                "missing_output": result.missing_output,
            }
            for result in run.results
        ],
    }


def comparison_to_dict(comparison: Comparison) -> dict[str, Any]:
    if not isinstance(comparison, Comparison):
        raise ValueError("comparison must be a Comparison instance")
    return {
        "baseline": comparison.baseline_name,
        "candidate": comparison.candidate_name,
        "baseline_mean_score": round(comparison.baseline_mean_score, 6),
        "candidate_mean_score": round(comparison.candidate_mean_score, 6),
        "mean_score_delta": round(comparison.mean_score_delta, 6),
        "baseline_pass_rate": round(comparison.baseline_pass_rate, 6),
        "candidate_pass_rate": round(comparison.candidate_pass_rate, 6),
        "pass_rate_delta": round(comparison.pass_rate_delta, 6),
        "improved_count": comparison.improved_count,
        "regressed_count": comparison.regressed_count,
        "unchanged_count": comparison.unchanged_count,
        "total_latency_delta_ms": round(comparison.total_latency_delta_ms, 3),
        "total_cost_delta_usd": round(comparison.total_cost_delta_usd, 6),
        "case_deltas": [
            {
                "case_id": delta.case_id,
                "baseline_score": round(delta.baseline_score, 6),
                "candidate_score": round(delta.candidate_score, 6),
                "delta": round(delta.delta, 6),
            }
            for delta in comparison.deltas
        ],
    }


def regressions_to_dict(report: RegressionReport) -> dict[str, Any]:
    if not isinstance(report, RegressionReport):
        raise ValueError("report must be a RegressionReport instance")
    return {
        "baseline": report.baseline_name,
        "candidate": report.candidate_name,
        "threshold": report.threshold,
        "has_regression": report.has_regression,
        "regression_count": report.regression_count,
        "mean_score_delta": round(report.mean_score_delta, 6),
        "regressions": [
            {
                "case_id": regression.case_id,
                "baseline_score": round(regression.baseline_score, 6),
                "candidate_score": round(regression.candidate_score, 6),
                "drop": round(regression.drop, 6),
            }
            for regression in report.regressions
        ],
    }


def render_json_report(
    run: RunResult,
    *,
    comparison: Comparison | None = None,
    regressions: RegressionReport | None = None,
    note: str | None = None,
) -> str:
    """Serialise a run (plus optional comparison/regressions) as JSON text."""
    payload: dict[str, Any] = {"run": run_to_dict(run)}
    if note is not None:
        if not isinstance(note, str):
            raise ValueError("note must be a string or None")
        payload["note"] = note
    if comparison is not None:
        payload["comparison"] = comparison_to_dict(comparison)
    if regressions is not None:
        payload["regressions"] = regressions_to_dict(regressions)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_markdown_report(
    run: RunResult,
    *,
    comparison: Comparison | None = None,
    regressions: RegressionReport | None = None,
    note: str | None = None,
) -> str:
    """Render a run (plus optional comparison/regressions) as Markdown."""
    if not isinstance(run, RunResult):
        raise ValueError("run must be a RunResult instance")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be a string or None")

    lines: list[str] = []
    lines.append(f"# Evaluation report: {run.name}")
    lines.append("")
    if note:
        lines.append(f"> {note}")
        lines.append("")
    lines.append(f"- Scorer: `{run.scorer_name}`")
    lines.append(f"- Cases: {run.case_count}")
    lines.append(f"- Mean score: {_fmt(run.mean_score)}")
    lines.append(
        f"- Pass rate: {_fmt(run.pass_rate)} "
        f"({run.pass_count}/{run.case_count} at threshold {_fmt(run.pass_threshold, 2)})"
    )
    lines.append(f"- Total latency (ms): {_fmt(run.total_latency_ms, 1)}")
    lines.append(f"- Mean latency (ms): {_fmt(run.mean_latency_ms, 1)}")
    lines.append(f"- Total cost (USD): {run.total_cost_usd:.6f}")
    lines.append("")
    lines.append("## Per-case results")
    lines.append("")
    lines.append("| Case | Score | Passed | Expected | Actual | Latency (ms) | Cost (USD) |")
    lines.append("| --- | ---: | --- | --- | --- | ---: | ---: |")
    for result in run.results:
        actual = result.actual if not result.missing_output else "(missing output)"
        lines.append(
            "| {case} | {score} | {passed} | {expected} | {actual} | {latency} | {cost} |".format(
                case=_escape_cell(result.case_id),
                score=_fmt(result.score),
                passed="yes" if result.passed else "no",
                expected=_escape_cell(result.expected),
                actual=_escape_cell(actual),
                latency=_fmt(result.latency_ms, 1),
                cost="n/a" if result.cost_usd is None else f"{result.cost_usd:.6f}",
            )
        )
    lines.append("")

    if comparison is not None:
        if not isinstance(comparison, Comparison):
            raise ValueError("comparison must be a Comparison instance")
        lines.append("## Comparison")
        lines.append("")
        lines.append(f"- Baseline: {comparison.baseline_name}")
        lines.append(f"- Candidate: {comparison.candidate_name}")
        lines.append(
            f"- Mean score: {_fmt(comparison.baseline_mean_score)} -> "
            f"{_fmt(comparison.candidate_mean_score)} "
            f"(delta {comparison.mean_score_delta:+.3f})"
        )
        lines.append(
            f"- Pass rate: {_fmt(comparison.baseline_pass_rate)} -> "
            f"{_fmt(comparison.candidate_pass_rate)} "
            f"(delta {comparison.pass_rate_delta:+.3f})"
        )
        lines.append(
            f"- Cases improved / regressed / unchanged: "
            f"{comparison.improved_count} / {comparison.regressed_count} / "
            f"{comparison.unchanged_count}"
        )
        lines.append(
            f"- Total latency delta (ms): {comparison.total_latency_delta_ms:+.1f}"
        )
        lines.append(
            f"- Total cost delta (USD): {comparison.total_cost_delta_usd:+.6f}"
        )
        lines.append("")
        lines.append("| Case | Baseline | Candidate | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        for delta in comparison.deltas:
            lines.append(
                f"| {_escape_cell(delta.case_id)} | {_fmt(delta.baseline_score)} | "
                f"{_fmt(delta.candidate_score)} | {delta.delta:+.3f} |"
            )
        lines.append("")

    if regressions is not None:
        if not isinstance(regressions, RegressionReport):
            raise ValueError("regressions must be a RegressionReport instance")
        lines.append("## Regressions")
        lines.append("")
        lines.append(
            f"Threshold: a drop strictly greater than {_fmt(regressions.threshold, 2)} "
            f"vs baseline `{regressions.baseline_name}` is flagged."
        )
        lines.append("")
        if not regressions.has_regression:
            lines.append("No regressions flagged.")
        else:
            lines.append(
                f"{regressions.regression_count} regression(s) flagged:"
            )
            lines.append("")
            lines.append("| Case | Baseline | Candidate | Drop |")
            lines.append("| --- | ---: | ---: | ---: |")
            for regression in regressions.regressions:
                lines.append(
                    f"| {_escape_cell(regression.case_id)} | "
                    f"{_fmt(regression.baseline_score)} | "
                    f"{_fmt(regression.candidate_score)} | "
                    f"{regression.drop:.3f} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
