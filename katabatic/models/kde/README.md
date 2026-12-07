# KDE

> **Status:** Supported
> **Katabatic class:** `KDESynthesizer`
> **Module:** `katabatic.models.kde.models`
> **Last verified:** 2026-12-08 against commit `e205e2f`
> **Owner:** Not recorded
> **Technical reviewer:** Not recorded

## 1. Overview

KDE is a class-conditional, non-parametric synthetic tabular data generator. It fits a one-dimensional Gaussian kernel density estimator for each continuous feature and target class, and an empirical categorical distribution for each categorical feature and class. It preserves the training target-class proportions. It is a supported CPU model with no optimization loop or GPU requirement.

## 2. Source and implementation alignment

- **Paper:** Rosenblatt, M. (1956), *Remarks on Some Nonparametric Estimates of a Density Function*, *Annals of Mathematical Statistics*, 27(3), 832-837. This implementation is not claimed to reproduce a specific paper's complete method.
- **Reference implementation:** Adapted from Rishi Goyal's KDE implementation in the Katabatic mentorship repository, `Rishi_Goyal` branch: https://github.com/katabatic-mentorship/katabatic-mentorship-repo/tree/Rishi_Goyal
- **Katabatic implementation:** `KDEModel` in `utils.py` handles class-conditional KDEs and empirical categorical distributions. `KDESynthesizer` in `models.py` integrates fitting, sampling, metadata, and artifact persistence with Katabatic.
- **Known deviations:** Unlike the referenced implementation's dtype-only categorical inference, Katabatic uses explicit categorical columns when supplied, preferring dataset `info.json` `cat_col_idx` when available. This supports integer-encoded categorical columns.

## 3. Support status and compatibility

| Item | Details |
|---|---|
| Katabatic status | Supported in `ModelRegistry` |
| Python version | Project environment verified with Python 3.11.18; see `pyproject.toml` for the package constraint |
| Optional dependency group | `kde` extra is empty; scikit-learn is a core dependency |
| CPU/GPU | CPU; no GPU requirement. The KDE integration tests passed in the local Python 3.11 environment |
| Supported task/data shape | Tabular data with at least one feature and one target column; target is treated as the final column by `fit()` and `train_full.csv` |
| Artifact persistence | Writes `kde_model.pkl`; `load_from_ref()` restores a fitted synthesizer, verified by the integration smoke test |

## 4. Installation

Install Katabatic with its KDE extra (the extra is currently empty):

```bash
pip install 'katabatic[kde]'
```

The implementation's direct dependency is scikit-learn, which is already a core Katabatic dependency. No separate service, account, model download, or GPU tooling is required.

## 5. Input contract and preprocessing

`train(data_dir, synthetic_dir=None)` reads `train_full.csv` if present. Otherwise it reads `x_train.csv` and `y_train.csv`; `y_train.csv` must contain exactly one column, which is appended as the target. The target is the final column. The direct `fit(df)` method also uses the final dataframe column as the target and requires at least two columns and non-empty input.

Categorical feature detection follows this order:

1. An explicit `categorical_cols` argument, if supplied.
2. The dataset's `info.json` `cat_col_idx` positions, when present.
3. Object/category dtype detection when no explicit metadata is available.

Integer-encoded categories should be identified explicitly or through `info.json`; dtype alone cannot distinguish them from continuous integer features. Continuous integer-valued features are rounded after sampling. Categorical values are sampled from observed values within each target class. Continuous columns are sampled independently conditioned on the target class, so within-class cross-feature correlations are not preserved. No additional preprocessing is performed by the model.

## 6. Constructor and key parameters

| Parameter | Type | Default | Meaning | Practical guidance |
|---|---|---|---|---|
| `kernel` | `str` | `"gaussian"` | Kernel passed to scikit-learn `KernelDensity` | Gaussian is the documented and tested setting |
| `bandwidth` | `float \| None` | `None` | KDE bandwidth; `None` selects the implementation's Scott-style one-dimensional rule per feature/class | Set a positive float to use a fixed bandwidth |
| `seed` | `int` | `42` | Random seed used for class and feature sampling | Set for repeatable runs |

## 7. Minimal verified example

This minimal example uses the public `fit()` and `sample()` methods:

```python
import pandas as pd
from katabatic.models.kde import KDESynthesizer

data = pd.DataFrame({"value": [0.1, 0.2, 0.3, 0.8, 0.9, 1.0], "label": [0, 0, 0, 1, 1, 1]})
model = KDESynthesizer(kernel="gaussian", bandwidth=None, seed=42).fit(data)
synthetic_df = model.sample(n_samples=10)
```

`sample()` returns a pandas DataFrame with feature columns followed by the target. With `n_samples` omitted, it returns the training row count. The KDE integration tests exercised training, sampling, and requested output row counts.

## 8. Pipeline and artifact workflow

The recommended integration is `TrainTestSplitPipeline`, which splits the input, trains and samples the model, persists model/data artifacts, and runs the artifact-oriented TSTR evaluation. This is distinct from `SyntheticEvaluationPipeline`, which provides the in-memory six-dimension evaluation interface.

```python
from katabatic.artifacts import LocalArtifactStore
from katabatic.models.kde import KDESynthesizer
from katabatic.pipeline.train_test_split.pipeline import TrainTestSplitPipeline

store = LocalArtifactStore("artifacts")
pipeline = TrainTestSplitPipeline(model=KDESynthesizer())
results = pipeline.run(
    input_csv="raw_data/car.csv",
    dataset_name="car",
    artifact_store=store,
    model_name="kde",
)
# Restore with KDESynthesizer.load_from_ref(store, results["model_ref"])
```

The integration smoke test verified artifact creation, model reload, and post-reload sampling. Treat artifact pickle files as trusted inputs only.

## 9. Evaluation and benchmark evidence

### Historical results recorded in the previous README

The following figures were already present in the README before this template update. Their original command, configuration, environment, commit, and artifacts were not available for this verification, so they are **historical and unverified**, not current reproduced results.

| Dataset | Composite | Fidelity | Utility | Diversity | Privacy | Consistency | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|
| car | 0.8435 | 0.9827 | 0.8874 | 0.9993 | 0.4612 | 0.6900 | 0.9825 |
| nursery | 0.8642 | 0.9949 | 0.9136 | 0.9988 | 0.4587 | 0.7731 | 0.9950 |
| magic | 0.8837 | 0.9408 | 0.9377 | 0.8644 | 0.8633 | 0.5476 | 0.9925 |
| shuttle | 0.9272 | 0.9666 | 0.9836 | 0.9479 | 0.9816 | 0.4964 | 0.9930 |
| adult | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

No benchmark was run for this README update. Do not use these historical scores as a current performance claim until the benchmark is reproduced with its configuration and artifacts recorded.

## 10. Known limitations and failure modes

- Continuous KDE samples are not clipped to the observed training range and may fall outside it.
- Features are sampled independently given the target class, so conditional feature correlations are not modeled.
- Generation is conditioned on the target class only; arbitrary feature-conditioned generation is not implemented.
- Small categorical domains can closely reproduce training frequencies. The historical README characterized this as a privacy weakness; KDE does not provide a differential-privacy guarantee.
- The implementation rounds continuous features that were integer typed in the training data.

## 11. Tests and verification

- **Primary test file:** `tests/test_integration_kde.py`
- **Integration test:** `tests/test_integration_kde.py`; command below.
- **Promotion contract:** `tests/test_model_registry.py`, filtered to KDE.
- **Benchmark scripts:** `benchmarks/examples/kde/` (inspect individual scripts before running a benchmark).
- **Test evidence:** [`docs/kde-test-results-2026-12-08.md`](../../../docs/kde-test-results-2026-12-08.md)
- **Last verified command:**

```bash
.venv/bin/python -m pytest tests/test_integration_kde.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k kde -q
```

- **Verified result:** KDE integration test file: 4 passed, 12 warnings. KDE promotion contract: 4 passed, 34 deselected.
- **Verification date and commit:** 2026-12-06, `e205e2f`.

## 12. Troubleshooting

### `xgboost is not installed` warning during pipeline evaluation

**Cause:** The core environment does not include XGBoost; TSTR skips that classifier.

**Resolution:** This did not fail the KDE smoke test. Install XGBoost only if the evaluation configuration requires that classifier.

### Scikit-learn convergence warnings during the pipeline smoke test

**Cause:** An evaluator classifier reached its maximum iteration count before convergence.

**Resolution:** The KDE and contract tests still passed. This warning concerns the evaluation classifier, not KDE model fitting. Investigate evaluator configuration if strict convergence is required.

## 13. References

- Rosenblatt, M. (1956). *Remarks on Some Nonparametric Estimates of a Density Function*. *Annals of Mathematical Statistics*, 27(3), 832-837.
- Scott, D. W. (1992). *Multivariate Density Estimation: Theory, Practice, and Visualization*. Wiley.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. *Journal of Machine Learning Research*, 12, 2825-2830.
- Rishi Goyal's source implementation: https://github.com/katabatic-mentorship/katabatic-mentorship-repo/tree/Rishi_Goyal

## Pull request checklist

- [x] Status, class, module, verification date, and commit are recorded.
- [x] Imports, constructor defaults, and input/output contract were checked against source and tests.
- [x] Artifact reload behaviour and evaluation pipeline distinction are documented.
- [x] Existing benchmark scores are explicitly labelled historical and unverified.
- [x] KDE integration and promotion-contract tests were run; evidence is linked above.
- [ ] Owner and technical reviewer to be filled in by the team.
- [ ] Technical reviewer to confirm documentation and historical benchmark provenance.
