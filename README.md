# llm-eval-harness

A small, dependency-free Python harness for evaluating LLM outputs against a
labelled dataset: pluggable scorers, run-to-run comparison, regression
detection against a baseline, and Markdown/JSON reports.

> **Sample/mock data notice:** the bundled dataset is a hand-written sample
> set of 12 cases, and the demo compares hand-written **mock/sample outputs**
> for two fictional models (`mock-model-a` and `mock-model-b`). No real model
> API is called anywhere in this project, and every latency/cost figure in
> the demo is a sample value, not a measurement. The harness itself is real
> code you can point at your own dataset and outputs.

**Headline result (sample/mock):** on the bundled 12-case sample dataset
scored with token F1, the mock candidate (`mock-model-b`, mock/sample
outputs) scored a mean of **0.817** versus **0.889** for the mock baseline
(`mock-model-a`, mock/sample outputs), with **3 regressions** flagged at a
drop threshold of 0.10. These numbers describe the mock demo data only; they
are not a benchmark of any real model.

## What it does

- **Datasets** — validated collections of labelled cases (`case_id`,
  `prompt`, `expected`, optional `tags`/`metadata`), loadable from Python
  records or JSON. Empty datasets and duplicate `case_id` values are
  rejected.
- **Pluggable scorers** — any object with a `name` attribute and a
  `score(expected, actual) -> float` method returning a value in `[0.0, 1.0]`
  works; out-of-range scores raise instead of silently corrupting results.
  Built in:
  - `exact_match` — equality, with optional whitespace stripping and
    case-insensitivity.
  - `contains` — expected text appears in the output.
  - `regex` — output matches a pattern (the expected string itself, or one
    fixed pattern for all cases). Invalid patterns raise `ValueError`.
  - `token_f1` — token-level F1 with multiset overlap; case and punctuation
    are ignored.
- **Latency/cost bookkeeping** — each `ModelOutput` can carry `latency_ms`
  and `cost_usd`, which flow through to per-case results, run totals, and
  comparisons.
- **Run comparison** — per-case score deltas plus aggregate mean-score,
  pass-rate, latency, and cost deltas between a baseline and a candidate
  run. Runs covering different case sets raise instead of comparing a
  silently reduced subset.
- **Regression detection** — flags cases whose score dropped by strictly
  more than a threshold versus the baseline (a drop exactly at the threshold
  is not flagged), sorted by largest drop first.
- **Reports** — render a run, optionally with its comparison and regression
  report, as Markdown or JSON.

Missing outputs are scored `0.0` and flagged `missing_output` so a model
that returns nothing fails those cases without aborting the run; outputs for
unknown `case_id` values raise, since they usually mean a typo or a stale
dataset.

## Architecture

```mermaid
flowchart LR
    D["Dataset<br/>(labelled cases)"] --> R["evaluate()"]
    O["Model outputs<br/>(text + latency/cost)"] --> R
    S["Scorer<br/>exact_match / contains /<br/>regex / token_f1 / custom"] --> R
    R --> B["Baseline RunResult"]
    R --> C["Candidate RunResult"]
    B --> CMP["compare_runs()"]
    C --> CMP
    B --> REG["detect_regressions()<br/>drop &gt; threshold"]
    C --> REG
    C --> REP["render_markdown_report()<br/>render_json_report()"]
    CMP --> REP
    REG --> REP
```

## How to run

Requires Python 3.11+. There are no dependencies to install.

Run the demo (bundled sample dataset, mock/sample outputs):

```bash
python -m llm_eval_harness.demo
```

Run the tests (55 tests):

```bash
python -m unittest discover -s tests -v
```

## Example usage

```python
from llm_eval_harness import (
    Dataset, EvalCase, ModelOutput, TokenF1Scorer,
    evaluate, compare_runs, detect_regressions, render_markdown_report,
)

dataset = Dataset([
    EvalCase("capital-france", "What is the capital of France?", "Paris"),
    EvalCase("capital-japan", "What is the capital of Japan?", "Tokyo"),
])

baseline = evaluate(
    dataset,
    {"capital-france": "Paris", "capital-japan": "Tokyo"},
    TokenF1Scorer(),
    run_name="baseline",
)
candidate = evaluate(
    dataset,
    [
        ModelOutput("capital-france", "Paris", latency_ms=320.0, cost_usd=0.00025),
        ModelOutput("capital-japan", "Kyoto", latency_ms=300.0, cost_usd=0.00025),
    ],
    TokenF1Scorer(),
    run_name="candidate",
)

print(compare_runs(baseline, candidate).mean_score_delta)        # -0.5
print(detect_regressions(baseline, candidate, threshold=0.1).regression_count)  # 1
print(render_markdown_report(candidate).splitlines()[0])
# # Evaluation report: candidate
```

## Demo output

Real captured output of `python -m llm_eval_harness.demo` (first section;
the command then prints the full Markdown and JSON reports for the candidate
run). All data below is sample/mock data as labelled in the output itself:

```text
LLM evaluation harness - demo
Note: Sample/mock data only: the dataset is a small hand-written sample set and both model outputs are mock outputs written for this demo. No real model API was called; latency and cost values are sample values.

Dataset: bundled-sample-dataset (12 sample cases), scorer: token_f1, pass threshold: 0.50
Baseline  mock-model-a (mock/sample outputs): mean score 0.889, pass rate 0.917 (11/12), total sample latency 6030 ms, total sample cost $0.00480
Candidate mock-model-b (mock/sample outputs): mean score 0.817, pass rate 0.833 (10/12), total sample latency 4380 ms, total sample cost $0.00300
Comparison (candidate - baseline): mean score delta -0.072, pass rate delta -0.083, cases improved/regressed/unchanged 2/3/7
Regressions vs baseline (drop > 0.10): 3 flagged
  - capital-japan: 1.000 -> 0.000 (drop 1.000)
  - largest-planet: 1.000 -> 0.000 (drop 1.000)
  - boiling-point: 1.000 -> 0.800 (drop 0.200)
```

## Project structure

```text
llm_eval_harness/
    __init__.py     public API
    models.py       EvalCase, ModelOutput, CaseResult, RunResult
    dataset.py      Dataset container, JSON/record loading, tag filtering
    scorers.py      exact_match, contains, regex, token_f1, scorer registry
    runner.py       evaluate(): dataset + outputs + scorer -> RunResult
    compare.py      compare_runs(), detect_regressions()
    report.py       Markdown and JSON report rendering
    sample_data.py  bundled 12-case sample dataset + mock/sample outputs
    demo.py         python -m llm_eval_harness.demo
tests/
    test_scorers.py
    test_dataset_runner.py
    test_compare_report.py
```

## Tests

55 unit tests (`python -m unittest discover -s tests -v`), covering scorer
happy paths and edge cases (empty inputs, repeated tokens, invalid regex),
dataset validation (empty, duplicates, malformed JSON), runner behaviour
(missing/unknown/duplicate outputs, custom scorers, out-of-range scores,
pass-threshold boundary), comparison and regression detection (including the
drop-exactly-at-threshold boundary and missing baseline), and Markdown/JSON
report generation. CI runs the suite on Python 3.11 and 3.12.

## Limitations

- **No model calls.** The harness scores outputs you supply; wiring it to a
  real model API (and measuring real latency/cost) is left to the caller.
  The bundled outputs are mock/sample data.
- **String scorers only.** Exact match, contains, regex, and token F1 cannot
  judge semantic equivalence ("NYC" vs "New York City" scores 0 under token
  F1). There is no embedding-based or LLM-as-judge scorer; the pluggable
  scorer interface is where one would slot in.
- **One scorer per run.** A run applies a single scorer to every case;
  per-case scorer selection is not supported.
- **Small sample set.** The bundled 12-case sample dataset exists to exercise
  the code paths, not to measure any model. Scores on it should not be
  quoted as model quality.
- **No persistence or statistics.** Runs live in memory and reports are
  strings; there is no result store, no confidence intervals, and no
  significance testing for small deltas.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Akshaya Narayandas.
