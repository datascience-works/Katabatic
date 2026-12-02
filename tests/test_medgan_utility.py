"""Collapsed MedGAN Magic labels must remain a scored benchmark dimension."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import runner  # noqa: E402


@pytest.mark.parametrize("collapsed_label", ["g", "h"])
def test_magic_label_collapse_keeps_zero_utility_in_saved_benchmark(
    tmp_path, monkeypatch, collapsed_label
):
    # Use the packaged dataset and benchmark evaluation entry point without
    # retraining MedGAN: reproduce the failure by collapsing its decoded labels.
    raw_path = ROOT / "katabatic" / "datasets" / "magic.csv"
    data = pd.read_csv(raw_path)
    real = data.groupby("class", group_keys=False).head(20).reset_index(drop=True)
    test = data.groupby("class", group_keys=False).tail(10).reset_index(drop=True)
    synthetic = real.assign(**{"class": collapsed_label})
    config = runner.RunConfig(
        dataset_name="magic",
        model_name="medgan",
        categorical_cols=real.columns.drop("class").tolist(),
        continuous_cols=[],
        target_col_raw="class",
        dimensions=["fidelity", "utility"],
    )
    monkeypatch.setattr(runner.runtime, "_TIMER", None)

    report = runner.evaluate(
        None,
        config,
        real,
        synthetic,
        "class",
        {"raw_data": str(raw_path), "results_dir": str(tmp_path)},
        test,
    )

    assert report.errors == {}
    assert set(report.successful_dimensions) == {"fidelity", "utility"}
    assert report.dimension_scores["utility"] == 0.0
    assert report.composite_score == pytest.approx(
        round(report.dimension_scores["fidelity"] * 0.25 / 0.60, 4)
    )
    utility = report.dimension_results["utility"]
    assert utility["utility_method"] == "degenerate_synthetic_label"
    assert utility["synthetic_class_counts"] == {collapsed_label: len(synthetic)}

    saved = json.loads((tmp_path / "medgan_magic_evaluation_report.json").read_text())
    # Strict JSON serialization rejects NaN and infinity anywhere in the report.
    json.dumps(saved, allow_nan=False)
    assert saved["dimension_scores"]["utility"] == 0.0
    assert saved["weights_used"]["utility"] == pytest.approx(0.35 / 0.60, abs=1e-4)
    assert saved["full_results"]["utility"] == utility
    assert saved["errors"] == {}

    with (tmp_path / "medgan_magic_evaluation_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    utility_row = next(row for row in rows if row["Dimension"] == "utility")
    assert float(utility_row["Score"]) == 0.0
    assert float(utility_row["Weight"]) > 0.0
    runtime = json.loads((tmp_path / "medgan_magic_runtime.json").read_text())
    assert runtime["status"] == "completed"
    assert (tmp_path / "experiment_metadata.json").exists()
