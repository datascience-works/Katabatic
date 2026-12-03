import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from protocol import MIN_GENERATOR_STEPS, SEED, epochs_for
from runner import RunConfig, evaluate, preprocess_and_split, save_synthetic

from katabatic.models.ctgan.models import CTGANModel

config = RunConfig(
    dataset_name="magic",
    model_name="ctgan",
    categorical_cols=[],
    continuous_cols=[
        "fLength",
        "fWidth",
        "fSize",
        "fConc",
        "fConc1",
        "fAsym",
        "fM3Long",
        "fM3Trans",
        "fAlpha",
        "fDist",
    ],
    target_col_raw="class",
    constraints={},
)

train_df, test_df, target_col, paths = preprocess_and_split(config)

print("\n" + "=" * 60)
print("STEP 3 — Train CTGAN")
print("=" * 60)
model = CTGANModel(
    epochs=epochs_for("magic"),
    batch_size=512,
    seed=SEED,
    min_total_steps=MIN_GENERATOR_STEPS,
)
model.train(
    paths["split_dir"],
    categorical_cols=config.categorical_cols,
    continuous_cols=config.continuous_cols,
)
print("\nCTGAN training complete.")

print("\n" + "=" * 60)
print("STEP 4 — Generate synthetic data")
print("=" * 60)
synthetic_df = model.sample(len(train_df))
synthetic_df = save_synthetic(
    synthetic_df, train_df, paths, categorical_cols=config.categorical_cols
)

evaluate(model, config, train_df, synthetic_df, target_col, paths, test_df)
