# GReaT Model

## Model Overview
GReaT (Generation of Realistic Tabular data) fine-tunes a pretrained GPT-2 language model on tabular data written as text. Each row becomes a sentence such as *"Age is 39, Occupation is Adm-clerical, Income is <=50K"*, and the model learns to generate new rows by predicting the next token. Synthetic rows are parsed back from the generated text.

Implementation: `katabatic/models/great/models.py` (class `GReaT`).

### Research Paper
Borisov, V., Seßler, K., Leemann, T., Pawelczyk, M., & Kasneci, G. (2022). *Language Models are Realistic Tabular Data Generators.* ICLR 2023. arXiv:2210.06280

---

## Approach
- Encodes every row as text, with the columns in a random order for each row, so the model can later be started from any column
- Fine-tunes a causal language model (`gpt2` in the benchmark) on those sentences with the Hugging Face `Trainer`
- Samples new text, keeps the rows that parse into valid values for every column, and repeats until it has enough rows
- Optional LoRA fine-tuning (`efficient_finetuning="lora"`) and feature-by-feature guided sampling (`guided_sampling=True`)

No preprocessing of the table is needed, so categorical and numeric columns can be passed as they are.

---

## Requirements
- Extra dependencies: `transformers`, `torch`, `accelerate`, `datasets` (install with `poetry install -E great`)
- A GPU is needed for anything beyond the small datasets (see Runtime)

---

## Hyperparameters
Defined in `GReaT.__init__`:

| Parameter | Default | Meaning |
|---|---|---|
| `llm` | required (the benchmark uses `"gpt2"`) | Hugging Face checkpoint to fine-tune |
| `epochs` | 100 | Fine-tuning epochs |
| `batch_size` | 8 | Per-device training batch size |
| `experiment_dir` | `"trainer_great"` | Folder for the trainer checkpoints |
| `efficient_finetuning` | `""` | `"lora"` for LoRA (needs `peft`) |

Sampling (`GReaT.sample`) takes `temperature` (default 0.7), `k` (rows tried per batch, default 100), `max_length` (tokens per row, default 100), `device`, `guided_sampling`, `random_feature_order` and `drop_nan`.

### Settings used in the benchmark
The benchmark scripts are in `benchmarks/examples/great/`. GReaT is on the *specific* budget policy (`benchmarks/protocol.md`), so it keeps its own settings:

| Dataset | Epochs | Batch size |
|---|---|---|
| car | 10 | 2 |
| nursery, magic, shuttle | 2 | 2 |
| adult | 310 (the paper's setting) | 128 |

---

## Input
- `x_train.csv` and `y_train.csv`, or a single `train_full.csv` with the label as the last column

---

## Usage

```python
from katabatic.models.great.models import GReaT

model = GReaT(llm="gpt2", epochs=2, batch_size=2, experiment_dir="trainer_great_car")
model.fit(train_df)  # train_df holds the features and the label column

synthetic_df = model.sample(len(train_df), temperature=0.7, k=100, max_length=100, device="cuda")
```

For long runs use the helper in `benchmarks/great_sampling.py`. It samples in chunks, prints progress with an estimate of the time left, and stops with a clear error if a time limit (default 1 hour) is reached:

```python
from great_sampling import sample_in_chunks

synthetic_df = sample_in_chunks(model, n_rows=len(train_df), device="cuda", seed=42)
```

---

## Runtime
GReaT is the slowest model in the benchmark. Sampling calls the language model once per batch of `k` rows and repeats until enough rows parse, so the time depends on how often the model writes a valid row.

Measured on the stream's Mac with the settings above (training, sampling and evaluation together):

| Dataset | Time |
|---|---|
| car (10 epochs) | about 43 minutes (2,559 s); about 10 minutes (586 s) at 2 epochs |
| nursery | about 83 minutes (4,974 s) |
| magic | about 152 minutes (9,101 s) |
| adult (310 epochs) | not run; would take weeks on a laptop |
| shuttle | not run; estimated 6 to 8 hours |

Use `benchmarks/great_timing.py` to measure a short training and sampling run on a dataset and scale it to the full table before starting a long run:

```bash
poetry run python benchmarks/great_timing.py --dataset car --epochs 1 --train-rows 500
```

---

## T3 2026 Benchmark Results
Scores are on the baseline-normalised utility. Seed 42, 80/20 split. Adult and shuttle were not run (they need a GPU). Car was rerun with 10 epochs. The nursery and magic reports were made with the earlier raw-delta utility score and were rescored without retraining, using:

```bash
poetry run python benchmarks/rescore_utility.py --models great --apply
```

This keeps a copy of each original report as `*.before_rescore.json`.

| Dataset | Fidelity | Utility | Diversity | Privacy | Consistency | Stability | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car (10 epochs) | 0.957 | 0.663 | 0.991 | 0.466 | 0.842 | 0.978 | 0.773 |
| Nursery | 0.973 | 0.876 | 0.999 | 0.460 | 0.840 | 0.996 | 0.853 |
| Magic | 0.966 | 0.905 | 0.847 | 0.426 | 0.795 | 0.985 | 0.836 |

Mean composite over the three datasets: 0.820.

Reading the table:
- **Car needed more training.** With 2 epochs car utility was 0.07 and its composite 0.52, because the synthetic data kept the feature distributions but not the link to the label. At 10 epochs utility is 0.66 and the composite 0.77. Nursery and magic were not retrained and still use 2 epochs; more epochs may help them too, but this has not been tested.
- **Privacy is low on car, nursery and magic** because of how the evaluator measures it. Car and nursery contain every possible combination of their attributes, so a good generator reproduces real rows. Do not read this as a flaw in GReaT.
- **Adult and shuttle are untested** and are shown as such in `benchmarks/coverage.py`.

The results are not directly comparable with models that were trained for 100 or more epochs, because GReaT uses its own budget (see Hyperparameters).

---

## Strengths
- Works on the raw table: no encoding, scaling or binning
- Uses what the pretrained language model already knows about words in column names and values
- Strong fidelity, diversity and stability in the benchmark runs

## Limitations
- Needs a GPU for the large datasets; adult and shuttle were not completed on CPU
- Training and sampling are slow, and sampling time is hard to predict because invalid rows are thrown away and retried
- Can generate rows with missing or malformed values (`drop_nan=True` removes them)
- A model trained for only a few epochs writes more invalid rows, which makes sampling slower still
