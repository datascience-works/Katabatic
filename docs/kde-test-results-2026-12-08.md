# KDE test results

- **Date:** 2026-12-08
- **Repository:** Katabatic project checkout
- **Branch:** `docs/model-validation-kde-tabkde-arf`
- **Commit tested:** `e205e2f`
- **Python:** 3.11.18, project `.venv`
- **Pytest:** 9.1.1
- **Scope:** KDE integration test file and KDE model promotion contract. No benchmark was run.

## Results

| Check | Command | Result |
|---|---|---|
| KDE integration tests | `.venv/bin/python -m pytest tests/test_integration_kde.py -q` | **4 passed**, 12 warnings, 4.51 seconds |
| KDE promotion contract | `.venv/bin/python -m pytest tests/test_model_registry.py -k kde -q` | **4 passed**, 34 deselected, 0.75 seconds |

The README's minimal `fit()`/`sample()` example was also executed successfully: 10 rows returned with columns `value` and `label`.

The KDE test file covers registry loading, the artifact pipeline smoke path (including model state persistence/reload and sampling), categorical detection from `info.json`, and independent continuous-feature sampling with repeatability for a fixed seed.

## Warnings observed

- The pipeline evaluation warned that XGBoost is not installed and that its XGBoost classifier would be skipped.
- Scikit-learn emitted convergence warnings from evaluator MLP classifiers that reached their iteration limits. These did not fail either test command and are not KDE fitting failures.

## Tooling note

The documented `make integration MODEL=kde` and `make contract MODEL=kde` targets call `poetry`, but `poetry` was not available on this shell's `PATH`. Rather than install or alter tooling, the equivalent KDE test files were run directly using the project virtual environment's Python. Both commands completed successfully.

## Benchmark status

No KDE benchmark or six-dimension benchmark suite was run in this verification. Scores previously listed in the KDE README remain historical and unverified because their original command, configuration, environment, commit, and result artifacts were not available.

## Reproduction

From the repository root:

```bash
.venv/bin/python -m pytest tests/test_integration_kde.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k kde -q
```
