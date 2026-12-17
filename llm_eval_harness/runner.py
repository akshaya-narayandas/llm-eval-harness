"""Running an evaluation: dataset + outputs + scorer -> RunResult."""

from __future__ import annotations

from typing import Iterable, Mapping, Union

from .dataset import Dataset
from .models import CaseResult, ModelOutput, RunResult
from .scorers import Scorer

OutputsInput = Union[Mapping[str, Union[str, ModelOutput]], Iterable[ModelOutput]]


def _normalise_outputs(outputs: OutputsInput) -> dict[str, ModelOutput]:
    if outputs is None:
        raise ValueError("outputs must not be None")
    normalised: dict[str, ModelOutput] = {}
    if isinstance(outputs, Mapping):
        items = outputs.items()
        for case_id, value in items:
            if isinstance(value, ModelOutput):
                if value.case_id != case_id:
                    raise ValueError(
                        f"output key {case_id!r} does not match its case_id "
                        f"{value.case_id!r}"
                    )
                output = value
            elif isinstance(value, str):
                output = ModelOutput(case_id=case_id, text=value)
            else:
                raise ValueError(
                    f"output for {case_id!r} must be a string or ModelOutput"
                )
            normalised[case_id] = output
        return normalised
    for value in outputs:
        if not isinstance(value, ModelOutput):
            raise ValueError("iterable outputs must contain ModelOutput instances")
        if value.case_id in normalised:
            raise ValueError(f"duplicate output for case_id {value.case_id!r}")
        normalised[value.case_id] = value
    return normalised


def evaluate(
    dataset: Dataset,
    outputs: OutputsInput,
    scorer: Scorer,
    *,
    run_name: str,
    pass_threshold: float = 0.5,
) -> RunResult:
    """Score every case in ``dataset`` against the supplied outputs.

    Behaviour at the edges, by design:

    - A case with no supplied output is scored 0.0 and flagged
      ``missing_output=True`` (a model that returns nothing has failed that
      case, but the run as a whole still completes).
    - An output for a case_id that is not in the dataset raises
      ``ValueError`` — that almost always means a typo or a stale dataset,
      and silently ignoring it would hide the mismatch.
    - ``pass_threshold`` must be in [0.0, 1.0]; a case passes when its
      score is greater than or equal to the threshold.
    """
    if not isinstance(dataset, Dataset):
        raise ValueError("dataset must be a Dataset instance")
    if scorer is None or not hasattr(scorer, "score") or not hasattr(scorer, "name"):
        raise ValueError("scorer must provide a name attribute and score() method")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError("run_name must be a non-empty string")
    if isinstance(pass_threshold, bool) or not isinstance(pass_threshold, (int, float)):
        raise ValueError("pass_threshold must be a number")
    if not 0.0 <= float(pass_threshold) <= 1.0:
        raise ValueError("pass_threshold must be between 0.0 and 1.0")

    outputs_by_case = _normalise_outputs(outputs)
    unknown = sorted(set(outputs_by_case) - set(dataset.case_ids))
    if unknown:
        raise ValueError(f"outputs supplied for unknown case_id values: {unknown}")

    results: list[CaseResult] = []
    for case in dataset.cases:
        output = outputs_by_case.get(case.case_id)
        if output is None:
            results.append(
                CaseResult(
                    case_id=case.case_id,
                    score=0.0,
                    passed=0.0 >= float(pass_threshold),
                    scorer_name=scorer.name,
                    expected=case.expected,
                    actual="",
                    missing_output=True,
                )
            )
            continue
        score = scorer.score(case.expected, output.text)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"scorer {scorer.name!r} returned a non-numeric score for "
                f"case {case.case_id!r}"
            )
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(
                f"scorer {scorer.name!r} returned score {score!r} outside "
                f"[0.0, 1.0] for case {case.case_id!r}"
            )
        results.append(
            CaseResult(
                case_id=case.case_id,
                score=float(score),
                passed=float(score) >= float(pass_threshold),
                scorer_name=scorer.name,
                expected=case.expected,
                actual=output.text,
                latency_ms=output.latency_ms,
                cost_usd=output.cost_usd,
            )
        )
    return RunResult(
        name=run_name,
        scorer_name=scorer.name,
        results=tuple(results),
        pass_threshold=float(pass_threshold),
    )
