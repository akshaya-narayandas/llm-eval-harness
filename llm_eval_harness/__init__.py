"""llm_eval_harness: a small, dependency-free LLM evaluation harness.

Score model outputs against a labelled dataset with pluggable scorers,
compare two runs, flag regressions against a baseline, and render Markdown
or JSON reports. The bundled dataset and demo outputs are sample/mock data;
this package makes no real model API calls.
"""

from .compare import (
    CaseDelta,
    Comparison,
    Regression,
    RegressionReport,
    compare_runs,
    detect_regressions,
)
from .dataset import Dataset
from .models import CaseResult, EvalCase, ModelOutput, RunResult
from .report import (
    comparison_to_dict,
    regressions_to_dict,
    render_json_report,
    render_markdown_report,
    run_to_dict,
)
from .runner import evaluate
from .sample_data import (
    SAMPLE_DATA_NOTE,
    get_mock_baseline_outputs,
    get_mock_candidate_outputs,
    get_sample_dataset,
)
from .scorers import (
    ContainsScorer,
    ExactMatchScorer,
    RegexScorer,
    Scorer,
    TokenF1Scorer,
    available_scorers,
    get_scorer,
    tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "CaseDelta",
    "CaseResult",
    "Comparison",
    "ContainsScorer",
    "Dataset",
    "EvalCase",
    "ExactMatchScorer",
    "ModelOutput",
    "RegexScorer",
    "Regression",
    "RegressionReport",
    "RunResult",
    "SAMPLE_DATA_NOTE",
    "Scorer",
    "TokenF1Scorer",
    "__version__",
    "available_scorers",
    "compare_runs",
    "comparison_to_dict",
    "detect_regressions",
    "evaluate",
    "get_mock_baseline_outputs",
    "get_mock_candidate_outputs",
    "get_sample_dataset",
    "get_scorer",
    "regressions_to_dict",
    "render_json_report",
    "render_markdown_report",
    "run_to_dict",
    "tokenize",
]
