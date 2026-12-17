import unittest

from llm_eval_harness.scorers import (
    ContainsScorer,
    ExactMatchScorer,
    RegexScorer,
    TokenF1Scorer,
    available_scorers,
    get_scorer,
    tokenize,
)


class TestExactMatchScorer(unittest.TestCase):
    def test_identical_scores_one_and_different_scores_zero(self):
        self.assertEqual(ExactMatchScorer().score("Paris", "Paris"), 1.0)
        self.assertEqual(ExactMatchScorer().score("Paris", "London"), 0.0)

    def test_whitespace_stripped_by_default_and_can_be_disabled(self):
        self.assertEqual(ExactMatchScorer().score("Paris", "  Paris\n"), 1.0)
        self.assertEqual(ExactMatchScorer(strip=False).score("Paris", " Paris"), 0.0)

    def test_case_sensitive_by_default_with_insensitive_option(self):
        self.assertEqual(ExactMatchScorer().score("Paris", "paris"), 0.0)
        scorer = ExactMatchScorer(case_insensitive=True)
        self.assertEqual(scorer.score("Paris", "PARIS"), 1.0)

    def test_non_string_inputs_raise(self):
        with self.assertRaises(ValueError):
            ExactMatchScorer().score("Paris", None)
        with self.assertRaises(ValueError):
            ExactMatchScorer().score(42, "42")


class TestContainsScorer(unittest.TestCase):
    def test_substring_found_scores_one_and_missing_scores_zero(self):
        scorer = ContainsScorer()
        self.assertEqual(scorer.score("Paris", "The capital is Paris."), 1.0)
        self.assertEqual(scorer.score("Paris", "The capital is London."), 0.0)

    def test_case_insensitive_option(self):
        scorer = ContainsScorer(case_insensitive=True)
        self.assertEqual(scorer.score("paris", "PARIS is the capital."), 1.0)

    def test_empty_expected_raises(self):
        with self.assertRaises(ValueError):
            ContainsScorer().score("", "anything")


class TestRegexScorer(unittest.TestCase):
    def test_expected_used_as_pattern_by_default(self):
        scorer = RegexScorer()
        self.assertEqual(scorer.score(r"^\d{3}$", "404"), 1.0)
        self.assertEqual(scorer.score(r"^\d{3}$", "not found"), 0.0)

    def test_fixed_pattern_applies_to_every_case(self):
        scorer = RegexScorer(pattern=r"\b\d+\b")
        self.assertEqual(scorer.score("ignored", "the answer is 42"), 1.0)
        self.assertEqual(scorer.score("ignored", "no digits here"), 0.0)

    def test_bad_fixed_pattern_raises_at_construction(self):
        with self.assertRaises(ValueError):
            RegexScorer(pattern="([unclosed")

    def test_bad_expected_pattern_raises_at_score_time(self):
        with self.assertRaises(ValueError):
            RegexScorer().score("([unclosed", "anything")

    def test_empty_pattern_raises(self):
        with self.assertRaises(ValueError):
            RegexScorer(pattern="")
        with self.assertRaises(ValueError):
            RegexScorer().score("", "anything")


class TestTokenF1Scorer(unittest.TestCase):
    def test_identical_text_scores_one(self):
        self.assertEqual(TokenF1Scorer().score("red blue yellow", "red blue yellow"), 1.0)

    def test_partial_overlap_known_value(self):
        # expected tokens: william, shakespeare; actual: shakespeare.
        # precision = 1/1, recall = 1/2, F1 = 2/3.
        score = TokenF1Scorer().score("William Shakespeare", "Shakespeare")
        self.assertAlmostEqual(score, 2 / 3)

    def test_no_overlap_scores_zero(self):
        self.assertEqual(TokenF1Scorer().score("Paris", "London"), 0.0)

    def test_empty_inputs(self):
        self.assertEqual(TokenF1Scorer().score("", "  "), 1.0)
        self.assertEqual(TokenF1Scorer().score("Paris", ""), 0.0)
        self.assertEqual(TokenF1Scorer().score("", "Paris"), 0.0)

    def test_repeated_tokens_use_multiset_overlap(self):
        # expected: a a b; actual: a b b. Overlap = a + b = 2 of 3 each side.
        score = TokenF1Scorer().score("a a b", "a b b")
        self.assertAlmostEqual(score, 2 / 3)

    def test_case_and_punctuation_ignored(self):
        self.assertEqual(TokenF1Scorer().score("Paris, France!", "paris france"), 1.0)

    def test_tokenize_lowercases_and_splits(self):
        self.assertEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"])


class TestScorerRegistry(unittest.TestCase):
    def test_get_scorer_by_name(self):
        self.assertIsInstance(get_scorer("exact_match"), ExactMatchScorer)
        self.assertIsInstance(get_scorer("token_f1"), TokenF1Scorer)

    def test_unknown_scorer_raises(self):
        with self.assertRaises(ValueError):
            get_scorer("semantic_similarity")

    def test_available_scorers_lists_all_four(self):
        self.assertEqual(
            available_scorers(),
            ("contains", "exact_match", "regex", "token_f1"),
        )


if __name__ == "__main__":
    unittest.main()
