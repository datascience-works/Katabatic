# TabSyn

## Model Overview

By training a diffusion model on a latent representation acquired by a Variational Autoencoder, TabSyn creates synthetic tabular data (mixed numerical and categorical columns). The architecture outlined in the original TabSyn paper  (Zhang et al., ICLR 2024) is followed in this implementation: a Transformer-based VAE encoder and decoder that are trained in conjunction with a diffusion model on the resulting latent space.

### Key Idea

Data generation is divided into two phases by TabSyn. Using a Transformer-based encoder that uses self-attention to record associations between columns and a corresponding Transformer decoder that reconstructs the original row, a Variational Autoencoder first learns to compress each row into a latent representation. Second, a diffusion model learns to reverse a noise-adding process in order to create new latent vectors, which are subsequently decoded back into realistic tabular rows.

An earlier, simpler version that used a frozen, randomly initialised encoder (never trained) with no appropriate VAE loss was rebuilt into this implementation. In line with the design of the study, it now incorporates a trainable Transformer-based VAE with the reparameterization technique and a KL-divergence loss weighted by a scheduled beta (Appendix D.1, Section 4.4).

### Research Paper
**Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space**

Hengrui Zhang, Jiani Zhang, Balasubramaniam Srinivasan, Zhengyuan Shen,
Xiao Qin, Christos Faloutsos, Huzefa Rangwala, George Karypis
ICLR 2024 (Oral Presentation)

Code: https://github.com/amazon-science/tabsyn
Paper: https://arxiv.org/abs/2310.09656

**What was kept the same, what was changed:**

This implementation adheres to Appendix D.1 and Section 4.4's architecture, which consists of a 2-layer Transformer VAE encoder and decoder with single-head self-attention, a reparameterization trick for latent sampling, and a KL-divergence loss weighted by a scheduled beta (beta_max=0.01, beta_min=1e-5, decay=0.7). This is a rebuild of an earlier version that used a frozen, untrained encoder with no proper VAE loss.


## Approach

1. **Tokenize**: each column becomes a d-dimensional token, one token per
   column (numeric columns via a linear projection, categorical columns
   via embeddings).

2. **Encode and decode (VAE)**: a Transformer-based encoder produces a
   mean and log-variance for each token, a latent vector is sampled via
   the reparameterization trick, and a matching Transformer decoder
   reconstructs the original columns from that latent.

3. **Diffusion**: a diffusion model is trained on the VAE's latent
   vectors, learning to generate new latents by reversing a noise
   process. New rows are produced by sampling noise, denoising it, and
   decoding the result.

### Training Details

A combined reconstruction loss (MSE for numeric columns, cross-entropy for categorical columns) with a KL-divergence term weighted by a scheduled beta are used to jointly train the tokeniser, encoder, and decoder. The final latents for diffusion training are then calculated using the mean output of the trained encoder.

### Convergence Criteria

Both stages use early stopping via `patience`. Testing found that longer training combined with higher patience, closer to the paper's actual training regime of roughly 10,000 epochs and patience 500, substantially improved results and resolved a mode collapse issue seen under shorter training.

## Hyperparameters

| Parameter | Default | Notes |
|---|---|---|
| `d_token` | 16 | |
| `decoder_epochs` | 50 | VAE training epochs, tokenizer, encoder, decoder trained jointly |
| `decoder_batch_size` | 2048 | Not tuned |
| `diffusion_epochs` | 500 | Ceiling only, testing showed 2000 significantly improves results over the default |
| `diffusion_batch_size` | 4096 | Not tuned |
| `diffusion_hidden_dim` | 512 | |
| `diffusion_steps` | 50 | |
| `lr` | 1e-3 | Not tuned |
| `weight_decay` | 0.0 | Not tuned |
| `patience` | 20 | Testing showed 500 significantly improves results when combined with more diffusion_epochs |
| `seed : int` |  42||

**Default configuration (Car dataset, matches paper's reported hyperparameters):**
```python
TabSyn()
```
Composite score: 0.8172 (fidelity 0.96, utility 0.92, diversity 0.998, consistency 0.87), with healthy label diversity and no mode collapse.

## Input
- `X`: Tabular feature matrix (numeric and/or categorical columns)
- `y`: Target labels

### Expected Files
TabSyn expects NumPy files in `data_dir`, not CSVs directly:
- `X_num_train.npy`, `X_cat_train.npy`, `y_train.npy`
- `X_num_test.npy`, `X_cat_test.npy`, `y_test.npy`
- `info.json` describing task type and column indices

If a dataset's split directory only has CSVs (`x_train.csv`, `y_train.csv`, etc.), use `benchmarks/examples/tabsyn/prepare_npy.py` to generate the required `.npy` files and `info.json` before training.

## Preprocessing
### Numerical Features
Numeric columns are standardized (mean 0, standard deviation 1) before training. The original mean and standard deviation are stored and used to convert generated values back to real-world scale during sampling.

### Categorical Features
Categorical columns are encoded to integer indices using sklearn's `LabelEncoder`, one encoder per column. The fitted encoders are stored and used to decode generated indices back into their original category strings during sampling.

## Label Handling
The target column is treated as a categorical column internally and is placed first among the categorical columns (before the actual feature columns) when building the model's internal data layout. This ordering matters when writing code that renames or reorders TabSyn's synthetic output, since the target must be positioned to match this internal layout, not assumed to be last like in the original real data.

## Output
Generated files (when using `train()`):
- `x_synth.csv`
- `y_synth.csv`

When calling `sample()` directly, output columns are generically named (`num_0`, `num_1`, ..., `cat_0`, `cat_1`, ...) and must be renamed to match the real dataset's column order before use. See `benchmarks/examples/tabsyn/run_tabsyn_car.py` for a working example of this rename logic.

## Evaluation
`model.evaluate(real_df, target_col=..., test_data=...)`, inherited from `Model`, scores the fitted model on Katabatic's six dimensions (fidelity, utility via TSTR, diversity, privacy, consistency and stability) and returns an `EvaluationReport` (`report.dimension_scores`, `report.composite_score`).

`evaluate_loss(data_dir=..., split="test")` returns TabSyn's reconstruction loss (a blend of MSE for
numeric columns and cross entropy for categorical columns), not accuracy or F1; lower is better.

## Strengths
- Handles mixed numeric and categorical columns in one unified pipeline
- Fast to train and sample compared to full diffusion-in-data-space methods
- Once bugs were fixed, produces strong fidelity scores (JSD, Wasserstein)
  on tested datasets

## Limitations

- The model expects .npy files plus info.json, so prepare_npy.py has to be run first and can't be skipped.
- Relationships between columns aren't guaranteed. About 17% of your Adult rows pair an education with the wrong education-num
- There are no domain rules. Combinations like relationship = Husband with sex = Female can still appear, because nothing enforces logical constraints (constraints=None in all the benchmark scripts).
- There's no early stopping or best-weight restore for the VAE stage, only for diffusion.

## Installation
```bash
poetry install --extras tabsyn
```
## Usage
Benchmark scripts for each dataset:
- Car: [benchmarks/examples/tabsyn/run_tabsyn_car.py](../../../benchmarks/examples/tabsyn)
- Adult: [benchmarks/examples/tabsyn/run_tabsyn_adult.py](../../../benchmarks/examples/tabsyn)

```python
from katabatic.models.tabsyn.models import TabSyn

model = TabSyn(diffusion_epochs=2000, patience=500)

model.train(
    data_dir="path_to_data",
    synthetic_dir="path_to_save"
)

X_synth, y_synth = model.sample(1000)
```

## Model Evaluation Benchmarks Results

#### Car Dataset (default configuration, matching paper's hyperparameters)

Composite score: 0.8558

Dimension scores:
- fidelity       0.9459
- utility        0.8930
- diversity      0.9951
- privacy        0.4554
- consistency    0.9052
- stability      0.9700

#### adult Dataset (default configuration, matching paper's hyperparameters)

Composite score: 0.9172

Dimension scores:
- fidelity       0.9695
- utility        0.9803
- diversity      0.9043
- privacy        0.7922
- consistency    0.7559
- stability      0.9565

#### magic Dataset (default configuration, matching paper's hyperparameters)

Composite score: 0.8886

Dimension scores:
- fidelity       0.9769
- utility        0.9733
- diversity      0.8639
- privacy        0.5750
- consistency    0.8200
- stability      0.9815

#### shuttle Dataset (default configuration, matching paper's hyperparameters)

Composite score: 0.8973

Dimension scores:
- fidelity       0.9682
- utility        0.9947
- diversity      0.9488
- privacy        0.6501
- consistency    0.6571
- stability      0.9790

#### Nursery Dataset (default configuration, matching paper's hyperparameters)

Composite score: 0.8507

Dimension scores:
- fidelity       0.9730
- utility        0.9044
- diversity      0.9991
- privacy        0.4647
- consistency    0.7167
- stability      0.9915


Note: previous results using the old, simplified architecture (frozen encoder, tuned hyperparameters) are no longer current and have been removed.

## Model Performance Benchmarks Results
Training and inference timing not yet measured for this model.Diffusion training typically stops early via early stopping, usually well under 500 epochs on the datasets tested so far.
