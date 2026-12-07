# TabKDE test results

- **Date:** 2026-12-08
- **Repository:** Katabatic project checkout
- **Branch:** `docs/model-validation-kde-tabkde-arf`
- **Code commit tested:** `e205e2f`
- **Python:** 3.11.18, project `.venv`
- **Pytest:** 9.1.1
- **Scope:** TabKDE integration tests, model promotion contract, and the README's minimal example. No benchmark was run.

## Results

| Check | Command | Result |
|---|---|---|
| TabKDE integration tests | `.venv/bin/python -m pytest tests/test_integration_tabkde.py -q` | **7 passed**, 22 warnings, 5.49 seconds |
| TabKDE promotion contract | `.venv/bin/python -m pytest tests/test_model_registry.py -k tabkde -q` | **2 passed**, 36 deselected, 0.66 seconds |
| README minimal example | `TabKDEModel.fit()` followed by `sample(10, seed=42)` on a small mixed-type dataframe | **Passed**, shape `(10, 3)`, columns `value`, `group`, `target` |

The integration tests cover registry loading, the artifact pipeline and save/reload flow, exact numeric label preservation, seeded reproducibility, fresh successive draws, missing-state handling, and integer class labels.

## Warnings observed

- Pipeline TSTR evaluation warned that XGBoost is not installed and its classifier was skipped.
- Evaluator MLP classifiers emitted convergence warnings.
- Small-data sampler tests emitted scikit-learn warnings when candidate GMM component counts exceeded the number of distinct clusters. Tests still passed.

## Tooling note

The project Make targets call `poetry`, but Poetry was not available on this shell's `PATH`. To avoid changing the environment, the equivalent model-specific test file and promotion-contract selection were run directly with the existing project virtualenv's Python.

## Benchmark status

No benchmark or six-dimension standalone benchmark suite was run. The previous README's scores and runtimes are preserved but labelled historical and unverified because their original command, parameters, environment, code revision, and result artifacts were not available.

## Reproduction

From the repository root:

```bash
.venv/bin/python -m pytest tests/test_integration_tabkde.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k tabkde -q
```
