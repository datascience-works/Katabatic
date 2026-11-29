"""Tests for the suspicious-results checker."""

import json

import numpy as np
import pandas as pd

from benchmarks.check_results import (
    CHECK_AUC,
    CHECK_LABEL,
    CHECK_MAJORITY,
    check_all,
    check_auc,
    check_label_dependence,
    check_majority,
    check_run,
    find_runs,
    main,
    majority_share,
)


def make_report(auc=0.8, accuracy=0.9):
    """Build a small evaluation report in the same shape the pipeline saves."""
    metrics = {"accuracy": {"mean": accuracy, "std": 0.01}}
    if auc is not None:
        metrics["auc"] = {"mean": auc, "std": 0.01}

    return {
        "composite_score": 0.7,
        "full_results": {"utility": {"tstr": {"random_forest": metrics}}},
    }


def make_tables(n=1000, seed=0):
    """Return a real table where the label depends on the features, and a copy."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    colour = rng.choice(["red", "blue"], n)
    label = np.where(age + rng.normal(0, 5, n) > 44, "high", "low")
    real = pd.DataFrame({"age": age, "colour": colour, "label": label})
    return real, real.copy()


def write_run(tmp_path, report, real, synthetic, test=None, dataset="d", model="m"):
    """Write one run's files into temporary results, synthetic and splits folders."""
    results = tmp_path / "results" / dataset / model
    synth = tmp_path / "synthetic" / dataset / model
    splits = tmp_path / "splits" / dataset
    for folder in (results, synth, splits):
        folder.mkdir(parents=True)

    (results / f"{model}_{dataset}_evaluation_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    real.to_csv(splits / "train_full.csv", index=False)
    (real if test is None else test).to_csv(splits / "test_full.csv", index=False)
    synthetic.to_csv(synth / "synthetic.csv", index=False)

    return tmp_path / "results", tmp_path / "synthetic", tmp_path / "splits"


# Check 1: AUC


def test_auc_below_half_is_flagged():
    flags = check_auc(make_report(auc=0.42))
    assert len(flags) == 1
    assert "0.420" in flags[0]


def test_auc_of_half_or_more_is_not_flagged():
    assert check_auc(make_report(auc=0.5)) == []
    assert check_auc(make_report(auc=0.9)) == []


def test_missing_auc_is_not_flagged():
    assert check_auc(make_report(auc=None)) == []


def test_report_without_utility_results_is_not_flagged():
    assert check_auc({"full_results": {}}) == []
    assert check_auc({}) == []


# Check 2: majority class


def test_accuracy_equal_to_majority_share_is_flagged():
    assert len(check_majority(make_report(accuracy=0.70), share=0.70)) == 1


def test_accuracy_below_majority_share_is_flagged():
    assert len(check_majority(make_report(accuracy=0.60), share=0.70)) == 1


def test_accuracy_well_above_majority_share_is_not_flagged():
    assert check_majority(make_report(accuracy=0.85), share=0.70) == []


def test_majority_check_is_skipped_without_a_share():
    assert check_majority(make_report(accuracy=0.1), share=None) == []


def test_majority_share_reads_the_last_column(tmp_path):
    path = tmp_path / "test_full.csv"
    pd.DataFrame({"x": range(10), "y": ["a"] * 7 + ["b"] * 3}).to_csv(path, index=False)
    assert majority_share(path) == 0.7


def test_majority_share_returns_none_for_a_missing_file(tmp_path):
    assert majority_share(tmp_path / "nope.csv") is None


# Check 3: label dependence


def test_synthetic_copy_of_real_data_is_not_flagged():
    real, synthetic = make_tables()
    assert check_label_dependence(real, synthetic) == []


def test_synthetic_label_shuffled_away_from_features_is_flagged():
    real, synthetic = make_tables()
    synthetic["label"] = np.random.default_rng(1).permutation(synthetic["label"].values)
    assert len(check_label_dependence(real, synthetic)) == 1


def test_synthetic_with_one_label_value_is_flagged():
    real, synthetic = make_tables()
    synthetic["label"] = "low"
    assert len(check_label_dependence(real, synthetic)) == 1


def test_label_check_is_skipped_when_the_label_column_is_missing():
    real, synthetic = make_tables()
    assert check_label_dependence(real, synthetic.drop(columns=["label"])) == []


# Whole runs


def test_healthy_run_has_no_flags(tmp_path):
    real, synthetic = make_tables()
    dirs = write_run(tmp_path, make_report(auc=0.8, accuracy=0.95), real, synthetic)
    result = check_run("d", "m", *dirs)
    assert result["flags"] == []
    assert result["skipped"] == []


def test_suspicious_run_gets_all_three_flags(tmp_path):
    real, synthetic = make_tables()
    synthetic["label"] = np.random.default_rng(1).permutation(synthetic["label"].values)
    dirs = write_run(tmp_path, make_report(auc=0.4, accuracy=0.5), real, synthetic)
    checks = {check for check, _ in check_run("d", "m", *dirs)["flags"]}
    assert checks == {CHECK_AUC, CHECK_MAJORITY, CHECK_LABEL}


def test_missing_files_are_skipped_not_flagged(tmp_path):
    results = tmp_path / "results" / "d" / "m"
    results.mkdir(parents=True)
    (results / "m_d_evaluation_report.json").write_text(
        json.dumps(make_report(auc=0.9, accuracy=0.95)), encoding="utf-8"
    )
    result = check_run(
        "d", "m", tmp_path / "results", tmp_path / "synthetic", tmp_path / "splits"
    )
    assert result["flags"] == []
    skipped = {check for check, _ in result["skipped"]}
    assert skipped == {CHECK_MAJORITY, CHECK_LABEL}


def test_run_without_a_report_returns_none(tmp_path):
    (tmp_path / "results" / "d" / "m").mkdir(parents=True)
    assert check_run("d", "m", tmp_path / "results") is None


def test_find_runs_lists_dataset_and_model_folders(tmp_path):
    (tmp_path / "adult" / "ctgan").mkdir(parents=True)
    (tmp_path / "car" / "kde").mkdir(parents=True)
    assert find_runs(tmp_path) == [("adult", "ctgan"), ("car", "kde")]


def test_find_runs_returns_empty_for_a_missing_folder(tmp_path):
    assert find_runs(tmp_path / "nope") == []


def test_check_all_counts_runs_and_flags(tmp_path):
    real, synthetic = make_tables()
    dirs = write_run(tmp_path, make_report(auc=0.4, accuracy=0.95), real, synthetic)
    summary = check_all(*dirs)
    assert summary["runs_checked"] == 1
    assert [flag["check"] for flag in summary["flags"]] == [CHECK_AUC]


# Command line


def test_strict_exits_1_when_something_is_flagged(tmp_path, capsys):
    real, synthetic = make_tables()
    results, synth, splits = write_run(
        tmp_path, make_report(auc=0.4, accuracy=0.95), real, synthetic
    )
    args = [
        "--results-dir", str(results),
        "--synthetic-dir", str(synth),
        "--splits-dir", str(splits),
    ]  # fmt: skip
    assert main(args) == 0
    assert main([*args, "--strict"]) == 1
    assert CHECK_AUC in capsys.readouterr().out


def test_strict_exits_0_when_nothing_is_flagged(tmp_path):
    real, synthetic = make_tables()
    results, synth, splits = write_run(
        tmp_path, make_report(auc=0.9, accuracy=0.95), real, synthetic
    )
    args = [
        "--results-dir", str(results),
        "--synthetic-dir", str(synth),
        "--splits-dir", str(splits),
        "--strict",
    ]  # fmt: skip
    assert main(args) == 0


def test_missing_results_folder_prints_a_message(tmp_path, capsys):
    assert main(["--results-dir", str(tmp_path / "nope")]) == 0
    assert "Run a benchmark first" in capsys.readouterr().out
