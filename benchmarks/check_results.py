"""Checks benchmark results and flags any that look wrong.

Usage (from the repository root):

    python benchmarks/check_results.py              # list the runs that look wrong
    python benchmarks/check_results.py --verbose    # also say which checks could not run
    python benchmarks/check_results.py --markdown   # flagged runs as a table
    python benchmarks/check_results.py --strict     # exit code 1 if anything is flagged

The check only reads the files written by runs. It never trains a model.

It looks at every folder that has an evaluation report and runs three checks:

1. AUC below 0.5. A classifier trained on the synthetic data performs below
   50% on the real test data.
2. Majority class. A classifier trained on the synthetic data performs similarly
   to guessing the most common class of the real test data.
3. No label dependence. In the synthetic data the label tells you almost
   nothing about the features, although it does in the real data.

A raised flag indicates further investigation rather than a wrong run.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

BENCHMARKS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARKS_DIR / "results"
SYNTHETIC_DIR = BENCHMARKS_DIR / "synthetic"
SPLITS_DIR = BENCHMARKS_DIR / "splits"

AUC_LIMIT = 0.5  # AUC below this is worse than random guessing
MAJORITY_TOLERANCE = 0.01  # to confirm: how close to the majority share counts
LABEL_DEPENDENCE_RATIO = 0.1  # to confirm: synthetic must keep at least 10% of it
N_BINS = 10  # numeric columns are cut into this many groups for the label check

CHECK_AUC = "AUC below 0.5"
CHECK_MAJORITY = "Majority class"
CHECK_LABEL = "No label dependence"


def read_json(path: Path) -> dict | None:
    """Read a JSON file, returning None if it is missing or invalid."""
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    return data if isinstance(data, dict) else None


def get_tstr(report: dict) -> dict:
    """Return the TSTR scores per classifier from an evaluation report.

    The shape is {classifier: {metric: {"mean": ..., "std": ...}}}. An empty
    dict is returned if the report has no utility results.
    """
    full_results = report.get("full_results") or {}
    utility = full_results.get("utility") or {}
    tstr = utility.get("tstr")
    return tstr if isinstance(tstr, dict) else {}


def _mean(metrics: dict, name: str) -> float | None:
    """Return the mean of one metric, or None if it is missing or not a number."""
    value = metrics.get(name)
    if not isinstance(value, dict):
        return None

    mean = value.get("mean")
    if isinstance(mean, bool) or not isinstance(mean, (int, float)):
        return None
    if not math.isfinite(mean):
        return None

    return float(mean)


# Check 1: AUC below 0.5 checks
# Checks each classifier and flags any with AUC below 0.5.
def check_auc(report: dict) -> list[str]:
    """Check 1: flag every classifier whose TSTR AUC is below 0.5."""
    flags = []

    for classifier, metrics in get_tstr(report).items():
        auc = _mean(metrics, "auc")
        if auc is not None and auc < AUC_LIMIT:
            flags.append(
                f"{classifier}: TSTR AUC is {auc:.3f}, below {AUC_LIMIT} "
                "(worse than random guessing)"
            )

    return flags


# Check 2: Majority share checks
# Reads the real test file and finds what share of rows have the most common label.
def majority_share(test_csv: Path) -> float | None:
    """Return the share of the most common class in the real test data.

    The label is the last column, the same rule benchmarks/runner.py uses.
    """
    try:
        data = pd.read_csv(test_csv)
    except (OSError, ValueError):
        return None

    if data.empty or data.shape[1] < 2:
        return None

    return float(data.iloc[:, -1].value_counts(normalize=True).max())


def check_majority(report: dict, share: float | None) -> list[str]:
    """Check 2: flag classifiers that are no better than the majority class."""
    if share is None:
        return []

    flags = []

    for classifier, metrics in get_tstr(report).items():
        accuracy = _mean(metrics, "accuracy")
        if accuracy is not None and accuracy <= share + MAJORITY_TOLERANCE:
            flags.append(
                f"{classifier}: TSTR accuracy is {accuracy:.3f}, no better than "
                f"always guessing the majority class ({share:.3f})"
            )

    return flags


def _to_discrete(column: pd.Series) -> pd.Series:
    """Turn a column into text groups so mutual information can be computed."""
    if pd.api.types.is_numeric_dtype(column) and column.nunique() > N_BINS:
        try:
            column = pd.qcut(column, q=N_BINS, duplicates="drop")
        except ValueError:
            pass

    return column.astype(str).fillna("missing")


# Check 3: Label dependence
# Prepares a column for comparison, scores how much the label reveals about the features,
# then compares that score for real versus synthetic data and flags a drop.
def label_dependence(data: pd.DataFrame, target: str) -> float:
    """Average mutual information between each feature and the label.

    Higher means the label says more about the features. A label that was
    generated independently of the features scores close to 0.
    """
    label = data[target].astype(str).fillna("missing")
    scores = [
        mutual_info_score(label, _to_discrete(data[column]))
        for column in data.columns
        if column != target
    ]

    return float(np.mean(scores)) if scores else 0.0


def check_label_dependence(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[str]:
    """Check 3: flag synthetic data whose label ignores the features."""
    target = real.columns[-1]
    shared = [column for column in real.columns if column in synthetic.columns]

    if target not in shared or len(shared) < 2 or synthetic.empty:
        return []

    real_score = label_dependence(real[shared], target)
    synthetic_score = label_dependence(synthetic[shared], target)

    if real_score <= 0:
        return []  # the real data has nothing to compare against

    ratio = synthetic_score / real_score
    if ratio < LABEL_DEPENDENCE_RATIO:
        return [
            f"synthetic label keeps only {ratio:.0%} of the real label-feature "
            f"dependence ({synthetic_score:.4f} vs {real_score:.4f}), below "
            f"{LABEL_DEPENDENCE_RATIO:.0%}"
        ]

    return []


def find_runs(results_dir: Path = RESULTS_DIR) -> list[tuple[str, str]]:
    """Return (dataset, model) for every folder results/<dataset>/<model>/."""
    if not results_dir.exists():
        return []

    runs = []
    for dataset_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            runs.append((dataset_dir.name, model_dir.name))

    return runs


# Going through the runs:
# Lists every dataset and model folder under results, loads one run’s report at
# a time and runs the checks.
# Loops over every run and collects the flags into a single summary.
def check_run(
    dataset: str,
    model: str,
    results_dir: Path = RESULTS_DIR,
    synthetic_dir: Path = SYNTHETIC_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> dict | None:
    """Run the three checks on one run.

    Returns {"flags": [(check, message)], "skipped": [(check, reason)]}, or None
    if the run has no readable evaluation report (benchmarks/coverage.py already
    reports those).
    """
    report_path = (
        results_dir / dataset / model / f"{model}_{dataset}_evaluation_report.json"
    )
    report = read_json(report_path)
    if report is None:
        return None

    flags = []
    skipped = []

    # Check 1: AUC
    if not get_tstr(report):
        skipped.append((CHECK_AUC, "no TSTR results in the report"))
    else:
        has_auc = any(
            _mean(metrics, "auc") is not None for metrics in get_tstr(report).values()
        )
        if not has_auc:
            skipped.append(
                (CHECK_AUC, "no AUC in the report (target has over 2 classes?)")
            )
        flags += [(CHECK_AUC, message) for message in check_auc(report)]

    # Check 2: majority class
    share = majority_share(splits_dir / dataset / "test_full.csv")
    if share is None:
        skipped.append(
            (CHECK_MAJORITY, f"no test data at splits/{dataset}/test_full.csv")
        )
    else:
        flags += [(CHECK_MAJORITY, m) for m in check_majority(report, share)]

    # Check 3: label dependence
    train_path = splits_dir / dataset / "train_full.csv"
    synthetic_path = synthetic_dir / dataset / model / "synthetic.csv"
    try:
        real = pd.read_csv(train_path)
        synthetic = pd.read_csv(synthetic_path)
    except (OSError, ValueError):
        skipped.append((CHECK_LABEL, "train_full.csv or synthetic.csv not found"))
    else:
        flags += [
            (CHECK_LABEL, message)
            for message in check_label_dependence(real, synthetic)
        ]

    return {"flags": flags, "skipped": skipped}


def check_all(
    results_dir: Path = RESULTS_DIR,
    synthetic_dir: Path = SYNTHETIC_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> dict:
    """Check every run and collect the flags and skipped checks."""
    summary = {"runs_checked": 0, "flags": [], "skipped": []}

    for dataset, model in find_runs(results_dir):
        result = check_run(dataset, model, results_dir, synthetic_dir, splits_dir)
        if result is None:
            continue

        summary["runs_checked"] += 1
        for check, message in result["flags"]:
            summary["flags"].append(
                {"dataset": dataset, "model": model, "check": check, "message": message}
            )
        for check, reason in result["skipped"]:
            summary["skipped"].append(
                {"dataset": dataset, "model": model, "check": check, "reason": reason}
            )

    return summary


# Output:
# markdown prints the flags as a table and summary prints the flags as readable text
def to_markdown(flags: list[dict]) -> str:
    """Return the flagged runs as a markdown table."""
    lines = ["| Dataset | Model | Check | Details |", "| --- | --- | --- | --- |"]
    for flag in flags:
        lines.append(
            f"| {flag['dataset']} | {flag['model']} | {flag['check']} | {flag['message']} |"
        )

    return "\n".join(lines)


def print_summary(summary: dict, verbose: bool = False) -> None:
    """Print the flagged runs, grouped by dataset and model."""
    flags = summary["flags"]
    skipped = summary["skipped"]

    print("SUSPICIOUS RESULTS CHECK")
    print(
        f"Checked {summary['runs_checked']} runs: {len(flags)} flagged, "
        f"{len(skipped)} checks could not run."
    )

    current = None
    for flag in flags:
        run = (flag["dataset"], flag["model"])
        if run != current:
            print(f"\n{flag['dataset']} / {flag['model']}")
            current = run
        print(f"  [{flag['check']}] {flag['message']}")

    if verbose and skipped:
        print("\nCHECKS THAT COULD NOT RUN")
        for item in skipped:
            print(
                f"  {item['dataset']} / {item['model']} [{item['check']}]: {item['reason']}"
            )
    elif skipped:
        print("\nUse --verbose to see why checks could not run.")


def main(argv: list[str] | None = None) -> int:
    """Run the checker from the command line and return the exit code."""
    parser = argparse.ArgumentParser(description="Flag suspicious benchmark results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--synthetic-dir", type=Path, default=SYNTHETIC_DIR)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--verbose", action="store_true", help="show skipped checks")
    parser.add_argument("--markdown", action="store_true", help="print a table")
    parser.add_argument("--strict", action="store_true", help="exit 1 if flagged")
    args = parser.parse_args(argv)

    if not args.results_dir.exists():
        print(f"No results folder at {args.results_dir}. Run a benchmark first.")
        return 0

    summary = check_all(args.results_dir, args.synthetic_dir, args.splits_dir)

    if args.markdown:
        print(to_markdown(summary["flags"]))
    else:
        print_summary(summary, verbose=args.verbose)

    if args.strict and summary["flags"]:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
