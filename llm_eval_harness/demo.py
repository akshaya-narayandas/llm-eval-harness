"""One-command demo on the bundled sample dataset with mock outputs.

Run with::

    python -m llm_eval_harness.demo

Everything shown is sample/mock data: a small hand-written sample dataset
and hand-written mock outputs for two fictional models. No real model API
is called, and the latency/cost figures are sample values.
"""

from __future__ import annotations

from .compare import compare_runs, detect_regressions
from .report import render_json_report, render_markdown_report
from .runner import evaluate
from .sample_data import (
    SAMPLE_DATA_NOTE,
    get_mock_baseline_outputs,
    get_mock_candidate_outputs,
    get_sample_dataset,
)
from .scorers import TokenF1Scorer

REGRESSION_THRESHOLD = 0.1


def run_demo() -> str:
    """Run the sample evaluation and return the full demo text."""
    dataset = get_sample_dataset()
    scorer = TokenF1Scorer()

    baseline = evaluate(
        dataset,
        get_mock_baseline_outputs(),
        scorer,
        run_name="mock-model-a (mock/sample outputs)",
    )
    candidate = evaluate(
        dataset,
        get_mock_candidate_outputs(),
        scorer,
        run_name="mock-model-b (mock/sample outputs)",
    )
    comparison = compare_runs(baseline, candidate)
    regressions = detect_regressions(
        baseline, candidate, threshold=REGRESSION_THRESHOLD
    )

    lines: list[str] = []
    lines.append("LLM evaluation harness - demo")
    lines.append(f"Note: {SAMPLE_DATA_NOTE}")
    lines.append("")
    lines.append(
        f"Dataset: {dataset.name} ({len(dataset)} sample cases), "
        f"scorer: {scorer.name}, pass threshold: {candidate.pass_threshold:.2f}"
    )
    lines.append(
        f"Baseline  {baseline.name}: mean score {baseline.mean_score:.3f}, "
        f"pass rate {baseline.pass_rate:.3f} "
        f"({baseline.pass_count}/{baseline.case_count}), "
        f"total sample latency {baseline.total_latency_ms:.0f} ms, "
        f"total sample cost ${baseline.total_cost_usd:.5f}"
    )
    lines.append(
        f"Candidate {candidate.name}: mean score {candidate.mean_score:.3f}, "
        f"pass rate {candidate.pass_rate:.3f} "
        f"({candidate.pass_count}/{candidate.case_count}), "
        f"total sample latency {candidate.total_latency_ms:.0f} ms, "
        f"total sample cost ${candidate.total_cost_usd:.5f}"
    )
    lines.append(
        f"Comparison (candidate - baseline): mean score delta "
        f"{comparison.mean_score_delta:+.3f}, pass rate delta "
        f"{comparison.pass_rate_delta:+.3f}, cases improved/regressed/unchanged "
        f"{comparison.improved_count}/{comparison.regressed_count}/"
        f"{comparison.unchanged_count}"
    )
    lines.append(
        f"Regressions vs baseline (drop > {REGRESSION_THRESHOLD:.2f}): "
        f"{regressions.regression_count} flagged"
    )
    for regression in regressions.regressions:
        lines.append(
            f"  - {regression.case_id}: {regression.baseline_score:.3f} -> "
            f"{regression.candidate_score:.3f} (drop {regression.drop:.3f})"
        )
    lines.append("")
    lines.append("--- Markdown report (candidate run, sample/mock data) ---")
    lines.append(
        render_markdown_report(
            candidate,
            comparison=comparison,
            regressions=regressions,
            note=SAMPLE_DATA_NOTE,
        ).rstrip()
    )
    lines.append("")
    lines.append("--- JSON report (candidate run, sample/mock data) ---")
    lines.append(
        render_json_report(
            candidate,
            comparison=comparison,
            regressions=regressions,
            note=SAMPLE_DATA_NOTE,
        )
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    print(run_demo(), end="")


if __name__ == "__main__":
    main()
