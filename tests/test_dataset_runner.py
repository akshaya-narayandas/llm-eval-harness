import unittest

from llm_eval_harness import (
    Dataset,
    EvalCase,
    ExactMatchScorer,
    ModelOutput,
    TokenF1Scorer,
    evaluate,
)


def make_dataset() -> Dataset:
    return Dataset(
        [
            EvalCase("a", "Capital of France?", "Paris", tags=("geo",)),
            EvalCase("b", "Capital of Japan?", "Tokyo", tags=("geo",)),
            EvalCase("c", "2 + 2?", "4", tags=("math",)),
        ],
        name="test-dataset",
    )


class TestDataset(unittest.TestCase):
    def test_empty_dataset_raises(self):
        with self.assertRaises(ValueError):
            Dataset([])

    def test_duplicate_case_ids_raise(self):
        with self.assertRaises(ValueError):
            Dataset(
                [
                    EvalCase("a", "Q1?", "x"),
                    EvalCase("a", "Q2?", "y"),
                ]
            )

    def test_from_records_and_round_trip(self):
        dataset = Dataset.from_records(
            [{"case_id": "a", "prompt": "Q?", "expected": "x", "tags": ["t1"]}]
        )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.cases[0].tags, ("t1",))
        self.assertEqual(dataset.to_records()[0]["expected"], "x")

    def test_from_records_missing_key_raises(self):
        with self.assertRaises(ValueError):
            Dataset.from_records([{"case_id": "a", "prompt": "Q?"}])

    def test_from_json_valid_and_invalid_inputs(self):
        dataset = Dataset.from_json(
            '[{"case_id": "a", "prompt": "Q?", "expected": "x"}]'
        )
        self.assertEqual(dataset.case_ids, ("a",))
        with self.assertRaises(ValueError):
            Dataset.from_json("not json")
        with self.assertRaises(ValueError):
            Dataset.from_json('{"case_id": "a"}')

    def test_filter_by_tag_and_unknown_tag(self):
        filtered = make_dataset().filter_by_tag("geo")
        self.assertEqual(filtered.case_ids, ("a", "b"))
        with self.assertRaises(ValueError):
            make_dataset().filter_by_tag("history")

    def test_case_for_unknown_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            make_dataset().case_for("missing")


class TestModelValidation(unittest.TestCase):
    def test_eval_case_requires_non_empty_id_and_prompt(self):
        with self.assertRaises(ValueError):
            EvalCase("", "Q?", "x")
        with self.assertRaises(ValueError):
            EvalCase("a", "   ", "x")

    def test_model_output_rejects_invalid_fields(self):
        with self.assertRaises(ValueError):
            ModelOutput("a", "x", latency_ms=-1)
        with self.assertRaises(ValueError):
            ModelOutput("a", "x", cost_usd=-0.01)
        with self.assertRaises(ValueError):
            ModelOutput("a", None)


class TestEvaluate(unittest.TestCase):
    def test_happy_path_with_dict_outputs(self):
        run = evaluate(
            make_dataset(),
            {"a": "Paris", "b": "Kyoto", "c": "4"},
            ExactMatchScorer(),
            run_name="run-1",
        )
        self.assertEqual(run.case_count, 3)
        self.assertAlmostEqual(run.mean_score, 2 / 3)
        self.assertEqual(run.pass_count, 2)
        self.assertAlmostEqual(run.pass_rate, 2 / 3)

    def test_list_of_model_outputs_carries_latency_and_cost(self):
        outputs = [
            ModelOutput("a", "Paris", latency_ms=100.0, cost_usd=0.001),
            ModelOutput("b", "Tokyo", latency_ms=200.0, cost_usd=0.002),
            ModelOutput("c", "4", latency_ms=300.0, cost_usd=0.003),
        ]
        run = evaluate(make_dataset(), outputs, ExactMatchScorer(), run_name="run-1")
        self.assertEqual(run.total_latency_ms, 600.0)
        self.assertEqual(run.mean_latency_ms, 200.0)
        self.assertAlmostEqual(run.total_cost_usd, 0.006)

    def test_missing_output_scores_zero_and_is_flagged(self):
        run = evaluate(
            make_dataset(),
            {"a": "Paris"},
            ExactMatchScorer(),
            run_name="partial",
        )
        missing = run.result_for("b")
        self.assertTrue(missing.missing_output)
        self.assertEqual(missing.score, 0.0)
        self.assertFalse(missing.passed)

    def test_unknown_case_id_in_outputs_raises(self):
        with self.assertRaises(ValueError):
            evaluate(
                make_dataset(),
                {"a": "Paris", "typo": "Tokyo"},
                ExactMatchScorer(),
                run_name="run-1",
            )

    def test_duplicate_outputs_raise(self):
        outputs = [ModelOutput("a", "Paris"), ModelOutput("a", "Paris again")]
        with self.assertRaises(ValueError):
            evaluate(make_dataset(), outputs, ExactMatchScorer(), run_name="run-1")

    def test_invalid_pass_threshold_raises(self):
        with self.assertRaises(ValueError):
            evaluate(
                make_dataset(),
                {"a": "Paris"},
                ExactMatchScorer(),
                run_name="run-1",
                pass_threshold=1.5,
            )

    def test_score_equal_to_threshold_passes(self):
        # Token F1 of "Paris" vs "Paris London" is 2/3; use it as threshold.
        dataset = Dataset([EvalCase("a", "Q?", "Paris London")])
        run = evaluate(
            dataset,
            {"a": "Paris"},
            TokenF1Scorer(),
            run_name="boundary",
            pass_threshold=2 / 3,
        )
        self.assertTrue(run.results[0].passed)

    def test_custom_scorer_is_pluggable(self):
        class AlwaysHalf:
            name = "always_half"

            def score(self, expected, actual):
                return 0.5

        run = evaluate(
            make_dataset(),
            {"a": "anything", "b": "anything", "c": "anything"},
            AlwaysHalf(),
            run_name="custom",
        )
        self.assertEqual(run.mean_score, 0.5)
        self.assertEqual(run.scorer_name, "always_half")

    def test_scorer_returning_out_of_range_score_raises(self):
        class BrokenScorer:
            name = "broken"

            def score(self, expected, actual):
                return 1.5

        with self.assertRaises(ValueError):
            evaluate(
                make_dataset(),
                {"a": "x"},
                BrokenScorer(),
                run_name="broken-run",
            )


if __name__ == "__main__":
    unittest.main()
