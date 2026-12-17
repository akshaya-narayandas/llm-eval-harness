import json
import unittest

from llm_eval_harness import (
    Dataset,
    EvalCase,
    ExactMatchScorer,
    TokenF1Scorer,
    compare_runs,
    detect_regressions,
    evaluate,
    get_mock_baseline_outputs,
    get_mock_candidate_outputs,
    get_sample_dataset,
    render_json_report,
    render_markdown_report,
)
from llm_eval_harness.demo import run_demo


def make_runs():
    dataset = Dataset(
        [
            EvalCase("a", "Capital of France?", "Paris"),
            EvalCase("b", "Capital of Japan?", "Tokyo"),
            EvalCase("c", "2 + 2?", "4"),
        ]
    )
    baseline = evaluate(
        dataset,
        {"a": "Paris", "b": "Tokyo", "c": "5"},
        ExactMatchScorer(),
        run_name="baseline",
    )
    candidate = evaluate(
        dataset,
        {"a": "Paris", "b": "Kyoto", "c": "4"},
        ExactMatchScorer(),
        run_name="candidate",
    )
    return baseline, candidate


class TestCompareRuns(unittest.TestCase):
    def test_counts_and_mean_delta(self):
        baseline, candidate = make_runs()
        comparison = compare_runs(baseline, candidate)
        self.assertEqual(comparison.improved_count, 1)
        self.assertEqual(comparison.regressed_count, 1)
        self.assertEqual(comparison.unchanged_count, 1)
        self.assertAlmostEqual(comparison.mean_score_delta, 0.0)

    def test_mismatched_case_sets_raise(self):
        baseline, _ = make_runs()
        other_dataset = Dataset([EvalCase("z", "Q?", "x")])
        other = evaluate(other_dataset, {"z": "x"}, ExactMatchScorer(), run_name="other")
        with self.assertRaises(ValueError):
            compare_runs(baseline, other)

    def test_missing_baseline_or_candidate_raises(self):
        baseline, candidate = make_runs()
        with self.assertRaises(ValueError):
            compare_runs(None, candidate)
        with self.assertRaises(ValueError):
            compare_runs(baseline, None)


class TestDetectRegressions(unittest.TestCase):
    def test_drop_beyond_threshold_is_flagged(self):
        baseline, candidate = make_runs()
        report = detect_regressions(baseline, candidate, threshold=0.1)
        self.assertTrue(report.has_regression)
        self.assertEqual(report.regression_count, 1)
        self.assertEqual(report.regressions[0].case_id, "b")
        self.assertAlmostEqual(report.regressions[0].drop, 1.0)

    def test_drop_exactly_at_threshold_is_not_flagged(self):
        # Baseline F1 = 1.0, candidate F1 = 0.5 (expected "a b", actual "a"
        # gives precision 1, recall 1/2, F1 2/3 -- so use exact scores via a
        # custom scorer-free construction instead: threshold 1.0, drop 1.0).
        baseline, candidate = make_runs()
        report = detect_regressions(baseline, candidate, threshold=1.0)
        self.assertFalse(report.has_regression)

    def test_drop_just_beyond_threshold_is_flagged(self):
        dataset = Dataset([EvalCase("a", "Q?", "one two three four")])
        baseline = evaluate(
            dataset, {"a": "one two three four"}, TokenF1Scorer(), run_name="base"
        )
        candidate = evaluate(
            dataset, {"a": "one two three"}, TokenF1Scorer(), run_name="cand"
        )
        # Candidate F1 = 6/7 ~= 0.857, drop ~= 0.143.
        self.assertTrue(
            detect_regressions(baseline, candidate, threshold=0.14).has_regression
        )
        self.assertFalse(
            detect_regressions(baseline, candidate, threshold=0.15).has_regression
        )

    def test_invalid_threshold_or_missing_baseline_raises(self):
        baseline, candidate = make_runs()
        with self.assertRaises(ValueError):
            detect_regressions(baseline, candidate, threshold=-0.1)
        with self.assertRaises(ValueError):
            detect_regressions(baseline, candidate, threshold=1.1)
        with self.assertRaises(ValueError):
            detect_regressions(None, candidate)

    def test_regressions_sorted_by_largest_drop_first(self):
        dataset = Dataset(
            [
                EvalCase("small", "Q?", "one two three four"),
                EvalCase("big", "Q?", "Paris"),
            ]
        )
        baseline = evaluate(
            dataset,
            {"small": "one two three four", "big": "Paris"},
            TokenF1Scorer(),
            run_name="base",
        )
        candidate = evaluate(
            dataset,
            {"small": "one two three", "big": "London"},
            TokenF1Scorer(),
            run_name="cand",
        )
        report = detect_regressions(baseline, candidate, threshold=0.1)
        self.assertEqual(
            [regression.case_id for regression in report.regressions],
            ["big", "small"],
        )


class TestReports(unittest.TestCase):
    def test_markdown_report_contains_summary_and_table(self):
        baseline, candidate = make_runs()
        comparison = compare_runs(baseline, candidate)
        regressions = detect_regressions(baseline, candidate, threshold=0.1)
        markdown = render_markdown_report(
            candidate, comparison=comparison, regressions=regressions
        )
        self.assertIn("# Evaluation report: candidate", markdown)
        self.assertIn("## Per-case results", markdown)
        self.assertIn("## Comparison", markdown)
        self.assertIn("## Regressions", markdown)
        self.assertIn("| b |", markdown)
        no_regressions = detect_regressions(baseline, baseline, threshold=0.1)
        clean = render_markdown_report(baseline, regressions=no_regressions)
        self.assertIn("No regressions flagged.", clean)

    def test_markdown_report_escapes_pipes_and_newlines(self):
        dataset = Dataset([EvalCase("a", "Q?", "x|y")])
        run = evaluate(dataset, {"a": "line1\nline2"}, ExactMatchScorer(), run_name="r")
        markdown = render_markdown_report(run)
        self.assertIn("x\\|y", markdown)
        self.assertIn("line1 line2", markdown)

    def test_json_report_is_parseable_and_complete(self):
        baseline, candidate = make_runs()
        comparison = compare_runs(baseline, candidate)
        regressions = detect_regressions(baseline, candidate, threshold=0.1)
        payload = json.loads(
            render_json_report(
                candidate,
                comparison=comparison,
                regressions=regressions,
                note="sample note",
            )
        )
        self.assertEqual(payload["note"], "sample note")
        self.assertEqual(payload["run"]["name"], "candidate")
        self.assertEqual(payload["run"]["case_count"], 3)
        self.assertEqual(len(payload["run"]["cases"]), 3)
        self.assertEqual(payload["comparison"]["improved_count"], 1)
        self.assertEqual(payload["regressions"]["regression_count"], 1)

    def test_report_rejects_non_run_input(self):
        with self.assertRaises(ValueError):
            render_markdown_report({"not": "a run"})
        with self.assertRaises(ValueError):
            render_json_report(None)


class TestSampleDataAndDemo(unittest.TestCase):
    def test_sample_dataset_has_twelve_labelled_cases(self):
        dataset = get_sample_dataset()
        self.assertEqual(len(dataset), 12)
        self.assertIn("sample", dataset.name)

    def test_mock_outputs_cover_every_sample_case(self):
        dataset = get_sample_dataset()
        for outputs in (get_mock_baseline_outputs(), get_mock_candidate_outputs()):
            self.assertEqual(
                {output.case_id for output in outputs}, set(dataset.case_ids)
            )
            for output in outputs:
                self.assertIn("mock", output.model_name)

    def test_demo_labels_mock_data_and_flags_known_regressions(self):
        text = run_demo()
        self.assertIn("mock/sample", text)
        self.assertIn("No real model API was called", text)
        self.assertIn("capital-japan", text)
        self.assertIn("largest-planet", text)


if __name__ == "__main__":
    unittest.main()
