"""Bundled sample dataset and mock model outputs.

Everything in this module is sample/mock data written for demonstration and
testing. No real model was called to produce these outputs, and the latency
and cost values are invented sample numbers, not measurements.
"""

from __future__ import annotations

from .dataset import Dataset
from .models import EvalCase, ModelOutput

SAMPLE_DATA_NOTE = (
    "Sample/mock data only: the dataset is a small hand-written sample set "
    "and both model outputs are mock outputs written for this demo. "
    "No real model API was called; latency and cost values are sample values."
)

_SAMPLE_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="capital-france",
        prompt="What is the capital of France? Answer with the city name only.",
        expected="Paris",
        tags=("geography", "short-answer"),
    ),
    EvalCase(
        case_id="capital-japan",
        prompt="What is the capital of Japan? Answer with the city name only.",
        expected="Tokyo",
        tags=("geography", "short-answer"),
    ),
    EvalCase(
        case_id="water-formula",
        prompt="What is the chemical formula for water?",
        expected="H2O",
        tags=("science", "short-answer"),
    ),
    EvalCase(
        case_id="sum-17-25",
        prompt="What is 17 + 25? Answer with the number only.",
        expected="42",
        tags=("arithmetic", "short-answer"),
    ),
    EvalCase(
        case_id="product-6-7",
        prompt="What is 6 * 7? Answer with the number only.",
        expected="42",
        tags=("arithmetic", "short-answer"),
    ),
    EvalCase(
        case_id="largest-planet",
        prompt="Which planet is the largest in the Solar System?",
        expected="Jupiter",
        tags=("science", "short-answer"),
    ),
    EvalCase(
        case_id="python-list-method",
        prompt="Which Python list method adds an item to the end of a list?",
        expected="append",
        tags=("code", "short-answer"),
    ),
    EvalCase(
        case_id="http-not-found",
        prompt="Which HTTP status code means Not Found?",
        expected="404",
        tags=("code", "short-answer"),
    ),
    EvalCase(
        case_id="boiling-point",
        prompt="At what temperature in Celsius does water boil at sea level?",
        expected="100 degrees Celsius",
        tags=("science",),
    ),
    EvalCase(
        case_id="author-hamlet",
        prompt="Who wrote the play Hamlet?",
        expected="William Shakespeare",
        tags=("literature",),
    ),
    EvalCase(
        case_id="primary-colours",
        prompt="Name the three primary colours in painting.",
        expected="red blue yellow",
        tags=("general",),
    ),
    EvalCase(
        case_id="days-leap-year",
        prompt="How many days are there in a leap year?",
        expected="366",
        tags=("general", "short-answer"),
    ),
)


def get_sample_dataset() -> Dataset:
    """Return the bundled hand-written sample dataset (12 sample cases)."""
    return Dataset(_SAMPLE_CASES, name="bundled-sample-dataset")


def _mock_outputs(
    model_name: str,
    answers: dict[str, str],
    latencies_ms: dict[str, float],
    cost_per_case_usd: float,
) -> tuple[ModelOutput, ...]:
    return tuple(
        ModelOutput(
            case_id=case_id,
            text=text,
            latency_ms=latencies_ms[case_id],
            cost_usd=cost_per_case_usd,
            model_name=model_name,
        )
        for case_id, text in answers.items()
    )


def get_mock_baseline_outputs() -> tuple[ModelOutput, ...]:
    """Mock/sample outputs for the fictional baseline 'mock-model-a'.

    These strings were written by hand for the demo. They are not output
    from any real model.
    """
    answers = {
        "capital-france": "Paris",
        "capital-japan": "Tokyo",
        "water-formula": "H2O",
        "sum-17-25": "42",
        "product-6-7": "42",
        "largest-planet": "Jupiter",
        "python-list-method": "append",
        "http-not-found": "404",
        "boiling-point": "100 degrees Celsius",
        "author-hamlet": "Shakespeare",
        "primary-colours": "red blue yellow",
        "days-leap-year": "365",
    }
    latencies = {case_id: 420.0 + 15.0 * index for index, case_id in enumerate(answers)}
    return _mock_outputs("mock-model-a (mock/sample)", answers, latencies, 0.00040)


def get_mock_candidate_outputs() -> tuple[ModelOutput, ...]:
    """Mock/sample outputs for the fictional candidate 'mock-model-b'.

    Deliberately mixed: it fixes two baseline mistakes, gets one case
    partially right, and regresses on two cases, so the comparison and
    regression detection in the demo have something real (within the mock
    data) to show. Not output from any real model.
    """
    answers = {
        "capital-france": "Paris",
        "capital-japan": "Kyoto",
        "water-formula": "H2O",
        "sum-17-25": "42",
        "product-6-7": "42",
        "largest-planet": "Saturn",
        "python-list-method": "append",
        "http-not-found": "404",
        "boiling-point": "100 degrees",
        "author-hamlet": "William Shakespeare",
        "primary-colours": "red blue yellow",
        "days-leap-year": "366",
    }
    latencies = {case_id: 310.0 + 10.0 * index for index, case_id in enumerate(answers)}
    return _mock_outputs("mock-model-b (mock/sample)", answers, latencies, 0.00025)
