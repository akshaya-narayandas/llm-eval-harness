"""Dataset container and loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .models import EvalCase


class Dataset:
    """An ordered, validated collection of :class:`EvalCase` objects."""

    def __init__(self, cases: Iterable[EvalCase], *, name: str = "dataset") -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("dataset name must be a non-empty string")
        materialised = tuple(cases)
        if not materialised:
            raise ValueError("dataset must contain at least one case")
        for case in materialised:
            if not isinstance(case, EvalCase):
                raise ValueError("dataset cases must be EvalCase instances")
        ids = [case.case_id for case in materialised]
        if len(ids) != len(set(ids)):
            duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
            raise ValueError(f"dataset contains duplicate case_id values: {duplicates}")
        self.name = name
        self.cases = materialised

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(case.case_id for case in self.cases)

    def case_for(self, case_id: str) -> EvalCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"no case with case_id {case_id!r} in dataset {self.name!r}")

    def filter_by_tag(self, tag: str) -> "Dataset":
        """Return a new dataset with only cases carrying ``tag``.

        Raises ``ValueError`` if nothing matches, since an empty dataset is
        not a valid dataset in this package.
        """
        if not isinstance(tag, str) or not tag:
            raise ValueError("tag must be a non-empty string")
        matched = [case for case in self.cases if tag in case.tags]
        if not matched:
            raise ValueError(f"no cases with tag {tag!r} in dataset {self.name!r}")
        return Dataset(matched, name=f"{self.name}[tag={tag}]")

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]], *, name: str = "dataset") -> "Dataset":
        """Build a dataset from dicts with case_id/prompt/expected keys."""
        cases: list[EvalCase] = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"record {index} must be a dict")
            missing = {"case_id", "prompt", "expected"} - record.keys()
            if missing:
                raise ValueError(f"record {index} is missing keys: {sorted(missing)}")
            tags = record.get("tags", ())
            if isinstance(tags, list):
                tags = tuple(tags)
            cases.append(
                EvalCase(
                    case_id=record["case_id"],
                    prompt=record["prompt"],
                    expected=record["expected"],
                    tags=tags,
                    metadata=dict(record.get("metadata", {})),
                )
            )
        return cls(cases, name=name)

    @classmethod
    def from_json(cls, text: str, *, name: str = "dataset") -> "Dataset":
        """Build a dataset from a JSON array of case records."""
        if not isinstance(text, str):
            raise ValueError("JSON input must be a string")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON dataset: {exc}") from exc
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset must be an array of case records")
        return cls.from_records(parsed, name=name)

    @classmethod
    def from_json_file(cls, path: str | Path, *, name: str | None = None) -> "Dataset":
        """Load a dataset from a JSON file containing an array of records."""
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        return cls.from_json(text, name=name or file_path.stem)

    def to_records(self) -> list[dict[str, Any]]:
        return [
            {
                "case_id": case.case_id,
                "prompt": case.prompt,
                "expected": case.expected,
                "tags": list(case.tags),
                "metadata": dict(case.metadata),
            }
            for case in self.cases
        ]
