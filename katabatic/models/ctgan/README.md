# CTGAN Model

## Model Overview
CTGAN is a conditional generative adversarial network for tabular data with mixed numeric and categorical columns. This is Katabatic's own implementation (`katabatic/models/ctgan/models.py`, class `CTGANModel`), written in the style of the original CTGAN. It is not a wrapper around the `ctgan` package.

### Research Paper
Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). *Modeling Tabular Data using Conditional GAN.* NeurIPS 2019. arXiv:1907.00503

---

## Approach
- **Encoding.** Categorical columns are one-hot encoded. Continuous columns are mapped to a normal distribution with a `QuantileTransformer`.
- **Conditional vector.** Each training batch is conditioned on one categorical column and one of its categories, chosen in proportion to how often it occurs. This makes rare categories get trained on, not ignored.
- **Training.** A Wasserstein GAN with gradient penalty (`lambda_gp`) and a Gumbel-Softmax output for categorical blocks. The discriminator is updated `n_critic` times for each generator update.
- **Condition loss.** The generator is penalised when its output does not match the category it was asked for.
- **Backends.** `torch` (default) and a light `numpy` fallback.

---

## Hyperparameters
Defined in `CTGANModel.__init__`:

| Parameter | Default | Meaning |
|---|---|---|
| `epochs` | 100 | Passes over the training table |
| `batch_size` | 512 | Rows per training step |
| `noise_dim` | 128 | Size of the noise vector |
| `generator_hidden` / `discriminator_hidden` | (256, 256) | Hidden layers |
| `lr`, `betas` | 2e-4, (0.5, 0.9) | Optimiser settings |
| `lambda_gp`, `use_gradient_penalty` | 10.0, True | WGAN-GP penalty |
| `n_critic` | 5 | Discriminator updates per generator update |
| `gumbel_tau` | 0.2 | Gumbel-Softmax temperature |
| `min_total_steps` | 0 | Minimum number of generator steps (see below) |
| `seed` | 42 | Random seed |
| `backend` | `"torch"` | `"torch"` or `"numpy"` |

### Training budget
Training counts epochs, so a small table gets very few updates: the car dataset has about 200 steps at 100 epochs and batch size 512. The benchmark protocol (`benchmarks/protocol.py`) therefore sets `MIN_GENERATOR_STEPS = 6000`. The scripts pass it as `min_total_steps`, and the number of steps per epoch is raised until the total reaches that floor. Before this change, CTGAN's utility on car was 0.01. With the floor in place it is 0.57 (see the results below).

Epochs follow the benchmark standard: 100 for car, nursery and magic, and 150 for adult and shuttle.

---

## Input
- `x_train.csv` and `y_train.csv`, or a single `train_full.csv` with the label as the last column
- Pass `categorical_cols` and `continuous_cols` to `train()` so that columns are encoded correctly

---

## Usage

```python
from katabatic.models.ctgan.models import CTGANModel

model = CTGANModel(epochs=100, batch_size=512, seed=42, min_total_steps=6000)

model.train(
    "path_to_split_dir",
    categorical_cols=["1", "2", "3"],
    continuous_cols=[],
    synthetic_dir="path_to_save",
)

synthetic_df = model.sample(1000)
```

The benchmark scripts are in `benchmarks/examples/ctgan/` (one per dataset).

---

## Output
`train()` writes `x_synth.csv` and `y_synth.csv` to `synthetic_dir`. `sample(n)` returns a DataFrame of `n` rows. A fitted model can be stored with `artifact_state_dir` and loaded again with `CTGANModel.load_from_ref()`.

---

## Evaluation
`model.evaluate(real_df, target_col=..., test_data=...)` scores the fitted model on Katabatic's six dimensions (fidelity, utility, diversity, privacy, consistency and stability) and returns an `EvaluationReport`.

---

## T3 2026 Benchmark Results
Seed 42, 80/20 split, epochs and steps as above, baseline-normalised utility.

| Dataset | Fidelity | Utility | Diversity | Privacy | Consistency | Stability | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car | 0.9723 | 0.6714 | 0.9980 | 0.4631 | 0.8687 | 0.9765 | 0.7830 |
| Nursery | 0.9741 | 0.8390 | 0.9978 | 0.4610 | 0.7256 | 0.9930 | 0.8283 |
| Magic | 0.9832 | 0.9221 | 0.8588 | 0.5512 | 0.7693 | 0.9565 | 0.8619 |
| Adult | 0.9489 | 0.3863 | 0.8990 | 0.7935 | 0.6093 | 0.9680 | 0.6907 |
| Shuttle | 0.9915 | 0.8828 | 0.9058 | 0.6600 | 0.6419 | 0.9850 | 0.8599 |

Mean composite over the five datasets: 0.805. These are single runs (a second full run moved individual scores by up to 0.04 on the composite, and car utility by 0.10), so differences of that size are not meaningful.

Reading the table:
- **Adult utility is the weakest score (0.39).** Fidelity and stability are high, so the marginals are close; the link between the features and the label is only partly kept.
- **Car utility (0.67) is lower than on the other small datasets.** Before the step floor it was 0.01, so the floor helped a lot, but car is still the smallest table.
- **Privacy is low on car and nursery** because those tables contain every possible combination of their attributes, so a good generator reproduces real rows. This is a limit of the privacy score on these datasets, not a sign that CTGAN copies its training data.

---

## Strengths
- Handles mixed numeric and categorical columns
- Conditioning on categories keeps rare categories in the output
- Runs on CPU for the benchmark datasets

## Limitations
- Sensitive to the training budget: with too few steps on a small table the generator has not learned the label relationship (see Training budget)
- GAN training can be unstable, so results vary with the seed
- Gradient-penalty training is slower per step than a plain GAN
