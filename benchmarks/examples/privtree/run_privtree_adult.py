import os
import platform
import sys
from time import perf_counter

import psutil

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)

from runner import (  # noqa: E402
    RunConfig,
    evaluate,
    preprocess_and_split,
    save_synthetic,
)

from katabatic.models.privtree import PrivTreeModel  # noqa: E402

start_time = perf_counter()


# Adding system and run duration summary
def get_runtime_summary(
    time_diff,
    start_time,
    end_time,
    model_name,
    dataset_name,
) -> None:
    """
    Print a formatted runtime summary report.

    The report includes the start time, end time, and total duration for a
    given model and a specific dataset.
    """
    print("======================================================================")
    print("Evaluation Runtime Report")
    print("======================================================================")
    print("Start time:", start_time)
    print("End time:", end_time)
    print(
        model_name
        + " has taken "
        + str(time_diff)
        + " seconds to run the "
        + dataset_name
        + " dataset."
    )


def get_system_run_details() -> None:
    """
    Print a summary of the hardware used to run the evaluations.

    This report outlines the OS, CPU, GPU details, and RAM states.
    It is compatible with any device or OS.
    """
    results = platform.uname()
    ram = psutil.virtual_memory()

    gpu_info = "Not used by PrivTree."

    print("======================================================================")
    print("Computation Hardware Summary")
    print("======================================================================")
    print(f"  System:     {results.system}")
    print(f"  Node:       {results.node}")
    print(f"  Release:    {results.release}")
    print(f"  Version:    {results.version}")
    print(f"  Processor:  {results.processor}")
    print(f"  GPU:        {gpu_info}")
    print(f"  Total RAM:  {round(ram.total / 1e9, 4)} GB")
    print(f"  Free RAM:   {round(ram.available / 1e9, 4)} GB")
    print(f"  Used RAM:   {round(ram.used / 1e9, 4)} GB")
    print("======================================================================")


config = RunConfig(
    dataset_name="adult",
    model_name="privtree",
    categorical_cols=[
        "workclass",
        "education",
        "education-num",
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
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ],
    target_col_raw="class",
    constraints={
        "age": (17, 90),
        "fnlwgt": (12285, 1490400),
        "capital-gain": (0, 99999),
        "capital-loss": (0, 4356),
        "hours-per-week": (1, 99),
    },
)

train_df, test_df, target_col, paths = preprocess_and_split(config)

print("\n" + "=" * 60)
print("STEP 3 - Train PrivTree - Adult")
print("=" * 60)

model = PrivTreeModel(
    epsilon=1.0,
    max_depth=5,
    min_count=10,
    random_state=42,
)

model.fit(train_df)

print("\nPrivTree training complete.")

print("\n" + "=" * 60)
print("STEP 4 - Generate synthetic data")
print("=" * 60)

synthetic_df = model.sample(
    len(train_df),
    seed=42,
)

synthetic_df = save_synthetic(
    synthetic_df,
    train_df,
    paths,
    categorical_cols=config.categorical_cols,
)
education_codes = train_df[["education", "education-num"]].drop_duplicates()
expected_code = synthetic_df["education"].map(
    education_codes.set_index("education")["education-num"]
)
mismatch_count = synthetic_df["education-num"].ne(expected_code).sum()

print(
    f"Education code mismatches: {mismatch_count:,} / {len(synthetic_df):,} "
    f"({mismatch_count / len(synthetic_df):.1%})"
)
evaluate(
    model,
    config,
    train_df,
    synthetic_df,
    target_col,
    paths,
    test_df,
)

# Adding system and run duration summary
end_time = perf_counter()
time_diff = end_time - start_time

get_runtime_summary(
    time_diff,
    start_time,
    end_time,
    config.model_name,
    config.dataset_name,
)

get_system_run_details()
