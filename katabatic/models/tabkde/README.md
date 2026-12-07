# TabKDE

> **Status:** Supported
> **Katabatic class:** `TabKDEModel`
> **Module:** `katabatic.models.tabkde.models`
> **Last verified:** 2026-12-08 against commit `e205e2f`
> **Owner:** Not recorded
> **Technical reviewer:** Not recorded

## 1. Overview

TabKDE is a statistical tabular-data synthesizer that maps each column through an empirical copula transform, estimates a distance-to-closest-record (DCR) distribution with a Gaussian mixture model, and samples perturbed points in the transformed space. It is a CPU model with no neural-network training loop. Choose it when a lightweight copula and density-based approach fits the data and you need the standard Katabatic train, sample, and artifact workflow.

## 2. Source and implementation alignment

- **Paper:** Meysam Alishahi, Yan Zheng, Junpeng Wang, Chin-Chia Michael Yeh, and Jeff M. Phillips (2026), *TabKDE: Simple and Scalable Tabular Data Generation with Kernel Density Estimates*. https://arxiv.org/abs/2605.17642
- **Reference implementation:** https://github.com/tabkde/tabkde-main
- **Katabatic implementation:** `TabKDEModel` implements an empirical rank/copula transform, estimates the DCR distribution over random splits with a BIC-selected `GaussianMixture`, samples latent points, then inverse-transforms them. The implementation is adapted to Katabatic and does not claim exact reproduction of the paper or its reference code.
- **Known deviations:** The target is treated as a categorical column when passed as `y_train` or read by `train()`, preventing numeric class labels from being interpolated by the inverse transform. The implementation exposes Katabatic artifact persistence and uses the project's `sample()` interface.

## 3. Support status and compatibility

| Item | Details |
|---|---|
| Katabatic status | Supported in `ModelRegistry` |
| Python version | Project environment verified with Python 3.11.18; see `pyproject.toml` for the package constraint |
| Optional dependency group | `tabkde` extra is empty; NumPy, pandas, SciPy, and scikit-learn are core dependencies |
| CPU/GPU | CPU implementation; no GPU requirement. Local integration tests passed in the Python 3.11 environment |
| Supported task/data shape | Tabular features plus a target column. `fit(X, y)` accepts a feature DataFrame and optional target Series; `train()` expects split CSV files |
| Artifact persistence | Writes `tabkde_state.pkl`; `load_from_ref()` restores a fitted model. The saved model state includes transformed training rows and should be treated as sensitive |

## 4. Installation

```bash
pip install 'katabatic[tabkde]'
```

The `tabkde` extra is currently empty because its requirements are included in Katabatic's core dependencies. No external service, model download, or GPU tooling is required.

## 5. Input contract and preprocessing

`fit(x_train, y_train=None)` accepts a pandas DataFrame. If `y_train` is provided, it is appended as the final column and explicitly treated as categorical. If omitted, the supplied DataFrame is modeled as-is, so callers should ensure categorical columns use `object` or `category` dtype.

`train(data_dir, synthetic_dir=None)` requires both `x_train.csv` and `y_train.csv` in `data_dir`; the first column of `y_train.csv` is used as the label. Unlike some Katabatic models, this method does not read `train_full.csv` directly. It writes `x_synth.csv`, `y_synth.csv`, and `synthetic.csv` when it trains.

Object/category columns are encoded as category codes before the empirical copula transform and restored after sampling. Numeric columns are treated as continuous. Numeric-coded categorical features should be converted to categorical dtype before fitting. Inverse empirical interpolation can return non-integer values for continuous numeric columns. The target passed to `fit()` is handled categorically so its observed class values are preserved. No explicit missing-value preprocessing is performed by this wrapper.

## 6. Constructor and key parameters

| Parameter | Type | Default | Meaning | Practical guidance |
|---|---|---:|---|---|
| `n_dcr_splits` | `int` | `10` | Random splits used to estimate the DCR distribution | Increase to obtain more distance samples, at additional fit cost |
| `max_gmm_components` | `int` | `10` | Maximum Gaussian mixture components considered with BIC selection | Reduce for faster fitting; increase only when justified by data and resources |
| `noise_std` | `float` | `0.01` | Gaussian noise scale used during latent-space sampling | Tune with validation; no universal value is established here |
| `random_state` | `int \| None` | `None` | Seed for model fitting and its persistent sampler | Set a seed for repeatable model runs |

`sample(n_samples=None, seed=None)` generates the training row count by default. Providing `seed` makes that draw repeatable; successive unseeded calls use the model's advancing random generator.

## 7. Minimal verified example

This example was executed against the current checkout. It uses a small mixed-type feature table and categorical target:

```python
import numpy as np
import pandas as pd
from katabatic.models.tabkde import TabKDEModel

rng = np.random.default_rng(42)
x_train = pd.DataFrame({
    "value": rng.normal(size=40),
    "group": rng.choice(["a", "b"], size=40),
})
y_train = pd.Series(np.tile([0, 1], 20), name="target", dtype="category")

model = TabKDEModel(
    n_dcr_splits=3,
    max_gmm_components=3,
    random_state=42,
).fit(x_train, y_train)
synthetic = model.sample(10, seed=42)
```

The returned value is a pandas DataFrame in the original feature order followed by the target. The executed example returned 10 rows and columns `value`, `group`, and `target`.

## 8. Pipeline and artifact workflow

Use `TrainTestSplitPipeline` for Katabatic's split, model training, artifact persistence, and artifact-oriented TSTR evaluation. This is distinct from the in-memory `SyntheticEvaluationPipeline` used for six-dimension model evaluation. The integration smoke test verified pipeline artifacts, save/reload, sampling, and the six-dimension evaluation report.

```python
from importlib.resources import files
from katabatic.artifacts import LocalArtifactStore
from katabatic.models.tabkde import TabKDEModel
from katabatic.pipeline.train_test_split.pipeline import TrainTestSplitPipeline

store = LocalArtifactStore("artifacts")
pipeline = TrainTestSplitPipeline(model=TabKDEModel(random_state=42))
result = pipeline.run(
    input_csv=str(files("katabatic.datasets") / "adult.csv"),
    dataset_name="adult",
    artifact_store=store,
    model_name="tabkde",
    test_size=0.2,
    seed=42,
)
model = TabKDEModel.load_from_ref(store, result["model_ref"])
synthetic = model.sample(1000, seed=0)
```

Artifacts are stored through the configured `ArtifactStore`. Loading uses `TabKDEModel.load_from_ref(store, model_ref)`. The pickle state contains the transformed training data used for sampling; only load trusted artifacts and handle them as sensitive.

## 9. Evaluation and benchmark evidence

### Historical values from the previous README

The figures below were already present in the README before this template update. The source command, exact configuration, environment, commit, and output artifacts were not available in this verification, so treat these numbers and runtimes as **historical and unverified**, not reproduced results.

| Dataset | Fidelity | Utility | Diversity | Privacy | Consistency | Stability | Composite | Runtime previously reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Car | 0.9866 | 0.9038 | 0.9994 | 0.4086 | 0.7638 | 0.9895 | 0.8501 | 37 s |
| Nursery | 0.9931 | 0.9356 | 0.9989 | 0.3833 | 0.7639 | 0.9960 | 0.8593 | 3 min |
| Magic | 0.9861 | 0.9883 | 0.9149 | 0.5423 | 0.9369 | 0.9620 | 0.9071 | 6 min |
| Shuttle | 0.9955 | 0.9800 | 0.9528 | 0.6182 | 0.7364 | 0.9785 | 0.9024 | 7 min |
| Adult | 0.9747 | 0.9769 | 0.9415 | 0.7886 | 0.8330 | 0.9710 | 0.9299 | 23 min* |

\* The prior README attributed the Adult runtime to competing CPU jobs and reported about 12 minutes on an otherwise idle machine; this was not independently verified.

No benchmark was run for this update. Benchmark scripts exist under `benchmarks/examples/tabkde/`; reproduce scores with command, configuration, environment, commit, and artifacts recorded before treating them as current. The test run is not benchmark evidence.

## 10. Known limitations and failure modes

- Categorical inference relies on pandas `object`/`category` dtype; numeric-coded categories may be treated as continuous unless converted before fitting.
- The inverse empirical transform interpolates continuous values between observed values; integer-valued continuous columns are not guaranteed to remain integers.
- Fitting can fail when the DCR sample distribution is empty or unsuitable for fitting any candidate GMM. The code suggests checking for empty or constant data and increasing `n_dcr_splits`.
- Small or duplicate-heavy datasets may cause scikit-learn warnings that the number of distinct clusters is below a candidate component count. These warnings appeared in the small-data reproducibility tests but did not fail them.
- Artifact state includes transformed training rows, so artifact files are not privacy-safe by default.
- No differential-privacy guarantee is implemented.

## 11. Tests and verification

- **Primary test file:** `tests/test_integration_tabkde.py`
- **Promotion contract:** `tests/test_model_registry.py`, filtered to TabKDE.
- **Benchmark scripts:** `benchmarks/examples/tabkde/run_tabkde_*.py`
- **Test evidence:** [`docs/tabkde-test-results-2026-12-08.md`](../../../docs/tabkde-test-results-2026-12-08.md)
- **Last verified commands:**

```bash
.venv/bin/python -m pytest tests/test_integration_tabkde.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k tabkde -q
```

- **Verified result:** Integration tests: 7 passed, 22 warnings. Promotion contract: 2 passed, 36 deselected. Minimal example: passed with 10 generated rows.
- **Verification date and code commit:** 2026-12-06, `e205e2f`.

## 12. Troubleshooting

### `TabKDE could not fit the distance-to-closest-record distribution`

**Cause:** No candidate GMM could be fit to the computed DCR samples.

**Resolution:** Check that the training data is non-empty and not constant, and consider increasing `n_dcr_splits`. Do not interpret this as verified for every dataset without reproducing the failure.

### `Number of distinct clusters ... smaller than n_clusters`

**Cause:** A GMM candidate requested more components than there were distinct distance values in a small or duplicate-heavy test dataset.

**Resolution:** The local small-data tests emitted this warning but passed. Consider lowering `max_gmm_components` if this occurs for the real dataset; verify the effect with a rerun.

## 13. References

- Alishahi, M., Zheng, Y., Wang, J., Yeh, C.-C. M., and Phillips, J. M. (2026). *TabKDE: Simple and Scalable Tabular Data Generation with Kernel Density Estimates*. https://arxiv.org/abs/2605.17642
- Reference implementation: https://github.com/tabkde/tabkde-main
- Scikit-learn `GaussianMixture` documentation: https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html

## Pull request checklist

- [x] Status, class, module, verification date, and commit are recorded.
- [x] Constructor, input/output contracts, categorical handling, and persistence were checked against current code.
- [x] Minimal example was executed successfully.
- [x] Prior benchmark figures are labelled historical and unverified.
- [x] Integration and promotion-contract tests were run and linked to their evidence file.
- [ ] Owner and technical reviewer to be filled in by the team.
- [ ] Technical reviewer to check claims and benchmark provenance.
