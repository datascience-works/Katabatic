import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from prepare_npy import prepare_npy_for_tabsyn
from protocol import SEED
from runner import (
    RunConfig,
    align_numeric_dtypes,
    evaluate,
    preprocess_and_split,
    save_synthetic,
)

from katabatic.models.tabsyn.models import TabSyn

config = RunConfig(
    dataset_name="adult",
    model_name="tabsyn",
    categorical_cols=[
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ],
    continuous_cols=[
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ],
    target_col_raw="class",
    constraints=None,
)

train_df, test_df, target_col, paths = preprocess_and_split(config)

prepare_npy_for_tabsyn(
    paths["split_dir"], config.categorical_cols, config.continuous_cols
)

print("\n" + "=" * 60)
print("STEP 3 : Train TabSyn")
print("=" * 60)
model = TabSyn(seed=SEED)
model.train(paths["split_dir"], paths["synthetic_dir"])
print("\nTabSyn training complete.")

print("\n" + "=" * 60)
print("STEP 4 : Generate synthetic data")
print("=" * 60)


def sample_dataframe(n, seed=None):
    """Sample and put the columns back into the training layout.

    Stability calls this with different seeds; TabSyn.sample has no seed
    argument, so the global torch and numpy seeds are set here instead.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    sampled = model.sample(n)
    # Target was moved to the first categorical position by _concat_xy in
    # utils.py, so the columns are renamed to match the training layout.
    sampled.columns = config.continuous_cols + [target_col] + config.categorical_cols
    sampled = sampled[train_df.columns.tolist()]
    return align_numeric_dtypes(sampled, train_df, config.categorical_cols)


synthetic_df = sample_dataframe(len(train_df))
print("SYNTH COLUMNS (after rename):", synthetic_df.columns.tolist())

print(synthetic_df.head(10))
print("Synthetic label distribution:")
print(synthetic_df[target_col].value_counts())
print("Real label distribution:")
print(train_df[target_col].value_counts())

synthetic_df = save_synthetic(
    synthetic_df, train_df, paths, categorical_cols=config.categorical_cols
)

# Stability re-samples with different seeds through the same column mapping.
evaluate(
    SimpleNamespace(sample=sample_dataframe),
    config,
    train_df,
    synthetic_df,
    target_col,
    paths,
    test_df,
)
