# ARF (Adversarial Random Forests)

> **Status:** Supported
> **Katabatic class:** `ARFModel`
> **Module:** `katabatic.models.arf.models`
> **Last verified:** 2026-12-08 against commit `e205e2f`
> **Owner:** Not recorded
> **Technical reviewer:** Not recorded

## 1. Overview

ARF is a non-parametric synthesizer that iteratively trains a random-forest discriminator to distinguish real rows from synthetic rows, then refines synthetic features by sampling from rows that match discriminator leaves. In this Katabatic wrapper, features are synthesized separately from the target labels, which are resampled from their observed training distribution. It is a supported, scikit-learn-based CPU model with no external `arfpy` requirement.

## 2. Source and implementation alignment

- **Paper:** David S. Watson, Kristin Blesch, Jan Kapar, and Marvin N. Wright (2023), *Adversarial Random Forests for Density Estimation and Generative Modeling*, AISTATS 2023, PMLR 206, 5357-5375. https://proceedings.mlr.press/v206/watson23a.html
- **Reference implementation:** The paper's associated ARF software is an R package. This Katabatic implementation is self-contained and does not import `arfpy`; see the paper's software link and the Katabatic source.
- **Katabatic implementation:** `_ARFEngine` initializes synthetic features by independently sampling empirical feature marginals, fits a `RandomForestClassifier` discriminator with OOB scoring, and refines rows using majority-vote leaf matches. It stops at the configured OOB threshold, when OOB stops improving, or when `max_iters` is reached.
- **Known deviations:** The Katabatic implementation uses a simplified leaf-matching and sampling routine, including a top-10-percent fallback when no row meets the leaf threshold. It samples target labels separately from the fitted feature generator. This is an adaptation, not a claim of exact reproduction of the paper or the R reference implementation.

## 3. Support status and compatibility

| Item | Details |
|---|---|
| Katabatic status | Supported in `ModelRegistry` |
| Python version | Project environment verified with Python 3.11.18; see `pyproject.toml` for the package constraint |
| Optional dependency group | `arf` extra is empty; NumPy, pandas, and scikit-learn are core dependencies |
| CPU/GPU | CPU implementation based on scikit-learn; no GPU requirement. Local integration test passed in the Python 3.11 environment |
| Supported task/data shape | Tabular features with a target in the final column. Features are generated independently of target labels |
| Artifact persistence | Saves `arf_model.pkl`; `load_from_ref()` restores the pickled fitted wrapper. The artifact contains fitted state and training labels, so treat it as sensitive |

## 4. Installation

```bash
pip install 'katabatic[arf]'
```

The `arf` extra is currently empty because NumPy, pandas, and scikit-learn are core dependencies. No external `arfpy` package, service, model download, or GPU tooling is needed for this Katabatic implementation.

## 5. Input contract and preprocessing

`train(data_dir, synthetic_dir=None, n_synth=None)` reads `train_full.csv` if present, otherwise `x_train.csv` and `y_train.csv`. The target is the final column of `train_full.csv` or the single column in `y_train.csv`. Training separates features from labels before fitting the ARF feature generator.

Numeric columns are passed as numeric values. Non-numeric columns are encoded with `LabelEncoder` and decoded after sampling. Numeric-coded categorical columns are treated as numeric; convert them to a non-numeric/category representation before training if they are categorical. The wrapper does not document or implement a dedicated missing-value imputer.

The target is not generated jointly with the feature values. `sample()` draws labels with replacement from the stored training labels, independently of synthesized features. This can lose feature-target associations, so validate downstream predictive utility before use.

## 6. Constructor and key parameters

| Parameter | Type | Default | Meaning | Practical guidance |
|---|---|---:|---|---|
| `num_trees` | `int` | `30` | Number of random forest trees in the discriminator | More trees can improve leaf matching but cost time and memory |
| `max_iters` | `int` | `10` | Maximum adversarial refinement rounds | Training may stop earlier on the OOB conditions |
| `delta` | `float` | `0.0` | Tolerance in the convergence threshold `OOB <= 0.5 + delta` | Tune only with a documented validation protocol |
| `min_node_size` | `int` | `5` | Random-forest `min_samples_leaf` | Larger leaves produce broader matches |
| `verbose` | `bool` | `True` | Prints iteration and convergence messages | Set false for quiet test/pipeline runs |
| `seed` | `int` | `42` | Seed for model training and sampling | Fixed seed gives deterministic sampling for a given model and request size |
| `leaf_thresh` | `float` | `0.5` | Fraction of trees that must agree for a real row to be a candidate | Adjust only after validating the match rate and synthetic quality |

The pipeline can pass model-specific options through `model_kwargs`, including `n_synth` for training-time artifact generation. `sample(n_samples=None)` defaults to the training row count; `sample()` has no documented per-call seed parameter.

## 7. Minimal verified example

This example writes the split files expected by `train()`, trains a small CPU model, and samples ten complete rows. It was executed against the current checkout.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from katabatic.models.arf.models import ARFModel

rng = np.random.default_rng(42)
with TemporaryDirectory() as temp_dir:
    data_dir = Path(temp_dir) / "data"
    data_dir.mkdir()
    pd.DataFrame({
        "value": rng.normal(size=40),
        "group": rng.choice(["a", "b"], size=40),
    }).to_csv(data_dir / "x_train.csv", index=False)
    pd.DataFrame({"target": np.tile([0, 1], 20)}).to_csv(
        data_dir / "y_train.csv", index=False
    )

    model = ARFModel(num_trees=5, max_iters=2, verbose=False, seed=42)
    model.train(
        data_dir=str(data_dir),
        synthetic_dir=str(Path(temp_dir) / "synthetic"),
        n_synth=10,
    )
    synthetic = model.sample(10)
```

`sample()` returns one pandas DataFrame with feature columns followed by the target. The executed example returned 10 rows and columns `value`, `group`, and `target`. The small forest may emit an OOB reliability warning; the example still completed.

## 8. Pipeline and artifact workflow

The recommended Katabatic path is `TrainTestSplitPipeline`, which handles the split, model training, artifact storage, and artifact-oriented TSTR evaluation. This is distinct from `SyntheticEvaluationPipeline`, the in-memory six-dimension evaluation path. The integration smoke test verified saved synthetic files, model-state persistence and reload, and evaluation artifacts.

```python
from importlib.resources import files
from katabatic.artifacts import LocalArtifactStore
from katabatic.models.arf.models import ARFModel
from katabatic.pipeline.train_test_split.pipeline import TrainTestSplitPipeline

store = LocalArtifactStore("artifacts")
pipeline = TrainTestSplitPipeline(model=ARFModel(seed=42))
result = pipeline.run(
    input_csv=str(files("katabatic.datasets") / "adult.csv"),
    dataset_name="adult",
    artifact_store=store,
    model_name="arf",
    test_size=0.2,
    seed=42,
    model_kwargs={"num_trees": 30, "max_iters": 10, "verbose": False},
)
model = ARFModel.load_from_ref(store, result["model_ref"])
synthetic = model.sample(1000)
```

Restore models with `ARFModel.load_from_ref(store, result["model_ref"])`. The state is pickle-based and includes the stored target series; load only trusted artifacts and handle them as sensitive.

## 9. Evaluation and benchmark evidence

`model.evaluate(...)` is inherited from Katabatic's base model and uses the in-memory six-dimension evaluation interface. `evaluate_ks(X_real=None)` is an additional model method that returns the mean column-wise two-sample Kolmogorov-Smirnov statistic over numeric features; lower is closer on these marginals, and it is not a composite six-dimension score.

No ARF benchmark was run for this README update. Benchmark scripts are present under `benchmarks/examples/arf/`. Record dataset, parameters, metric, environment, commit, exact command, and artifacts before adding current scores. No prior numeric benchmark table is retained in this README.

## 10. Known limitations and failure modes

- Features and labels are generated separately, so feature-target relationships may not be preserved.
- Numeric-coded categorical features are treated as numeric unless converted before training.
- Leaf matching falls back to a top-10-percent candidate set when no real row meets `leaf_thresh`; this is an implementation-specific fallback, not a privacy protection.
- The leaf matching loop compares synthetic rows with real rows at each iteration and can become expensive for large datasets.
- The adversarial loop can stop at `max_iters` without reaching the OOB threshold.
- Sampling uses a fixed seed derived from the model seed and has no per-call seed argument; repeated calls on the same model can replay the same draw for the same requested row count.
- Small forests can produce unreliable out-of-bag estimates; a warning was observed with the intentionally small README example.
- Pickled model state is not safe for untrusted input and includes training-derived data.
- No differential-privacy guarantee is implemented.

## 11. Tests and verification

- **Primary test file:** `tests/test_integration_arf.py`
- **Promotion contract:** `tests/test_model_registry.py`, filtered to ARF.
- **Benchmark scripts:** `benchmarks/examples/arf/run_arf_*.py`
- **Test evidence:** [`docs/arf-test-results-2026-12-08.md`](../../../docs/arf-test-results-2026-12-08.md)
- **Last verified commands:**

```bash
.venv/bin/python -m pytest tests/test_integration_arf.py -q
.venv/bin/python -m pytest tests/test_model_registry.py -k arf -q
```

- **Verified result:** Integration test: 1 passed, 2 warnings. Promotion contract: 2 passed, 36 deselected. Minimal example: passed with 10 generated rows.
- **Verification date and code commit:** 2026-12-06, `e205e2f`.

## 12. Troubleshooting

### `Some inputs do not have OOB scores`

**Cause:** The intentionally small five-tree example may not provide reliable out-of-bag coverage for every row.

**Resolution:** The README example still completed. Use a larger forest for serious evaluation and record the chosen configuration; this warning alone does not establish model quality or failure.

### `xgboost is not installed` during pipeline evaluation

**Cause:** The core environment does not include the optional XGBoost TSTR classifier.

**Resolution:** The integration test warned that this classifier was skipped but passed. Install XGBoost only if the evaluation configuration requires it.

## 13. References

- Watson, D. S., Blesch, K., Kapar, J., and Wright, M. N. (2023). *Adversarial Random Forests for Density Estimation and Generative Modeling*. Proceedings of the 26th International Conference on Artificial Intelligence and Statistics, PMLR 206, 5357-5375. https://proceedings.mlr.press/v206/watson23a.html
- Scikit-learn `RandomForestClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html

## Pull request checklist

- [x] Status, class, module, verification date, and commit are recorded.
- [x] Constructor, input/output contracts, target handling, and persistence were checked against current code.
- [x] Minimal example was executed successfully.
- [x] No benchmark result is presented as current without provenance.
- [x] Integration and promotion-contract tests were run and linked to their evidence file.
- [ ] Owner and technical reviewer to be filled in by the team.
- [ ] Technical reviewer to check the implementation's divergence from the paper and validate future benchmark evidence.
