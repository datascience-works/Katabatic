# ARF test results

- **Date:** 2026-12-08
- **Repository:** Katabatic project checkout
- **Branch:** `docs/model-validation-kde-tabkde-arf`
- **Code commit tested:** `e205e2f`
- **Python:** 3.11.18, project `.venv`
- **Pytest:** 9.1.1
- **Scope:** ARF integration test, model promotion contract, and the README's minimal example. No benchmark was run.

## Results

| Check | Command | Result |
|---|---|---|
| ARF integration test | `.venv/bin/python -m pytest tests/test_integration_arf.py -q` | **1 passed**, 2 warnings, 1.04 seconds |
| ARF promotion contract | `.venv/bin/python -m pytest tests/test_model_registry.py -k arf -q` | **2 passed**, 36 deselected, 0.65 seconds |
| README minimal example | `ARFModel.train()` and `sample(10)` with a five-tree/two-iteration setup | **Passed**, shape `(10, 3)`, columns `value`, `group`, `target` |

The integration test covers the artifact pipeline smoke path, synthetic output files, model state persistence and reload, and post-reload sampling.

## Warnings observed

- The integration evaluation warned that XGBoost is not installed and its optional TSTR classifier was skipped.
- Scikit-learn's evaluator MLP emitted a convergence warning.
- The small five-tree README example emitted an OOB reliability warning. It still completed successfully; use a larger forest for evaluation work.

## Tooling note

The project Make targets call `poetry`, but Poetry was not available on this shell's `PATH`. To avoid changing the environment, the model-specific integration test and promotion-contract selection were run directly with the existing project virtualenv's Python.

## Benchmark status

No benchmark or six-dimension standalone benchmark suite was run. No benchmark numbers are reported as current. ARF benchmark scripts are available under `benchmarks/examples/arf/`; future results should include dataset, parameters, environment, code revision, exact command, and artifacts.

## Reproduction

From the repository root:

```bash
.venv/bin/python -m pytest tests/test_integration_arf.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k arf -q
```
