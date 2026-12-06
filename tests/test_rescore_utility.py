"""benchmarks/rescore_utility.py re-scores stored reports without training."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import rescore_utility  # noqa: E402


def _metric(mean):
    return {"mean": mean, "std": 0.0}


def _report(synthetic_is_majority_only: bool):
    real = {
        "accuracy": _metric(0.83),
        "f1": _metric(0.81),
        "macro_f1": _metric(0.73),
        "auc": _metric(0.86),
    }
    if synthetic_is_majority_only:
        synth = {
            "accuracy": _metric(0.76),
            "f1": _metric(0.76 * 2 * 0.76 / 1.76),
            "macro_f1": _metric(2 * 0.76 / 1.76 / 2),
            "auc": _metric(0.5),
            "per_class_recall": {},
        }
    else:
        synth = real
    synth = {**synth, "per_class_recall": {"a": _metric(1.0), "b": _metric(0.0)}}
    return {
        "full_results": {"utility": {"tstr": {"LR": synth}, "trtr": {"LR": real}}},
        "dimension_scores": {"utility": 0.8, "fidelity": 0.9},
        "weights_used": {"utility": 0.35, "fidelity": 0.25},
        "composite_score": 0.84,
    }


def test_majority_only_synthetic_data_loses_its_utility():
    counts = pd.Series([76, 24]).to_numpy()
    scored = rescore_utility.rescore_report(_report(True), counts)
    assert scored["old_utility"] == 0.8
    assert scored["new_utility"] == pytest.approx(0.0, abs=1e-6)
    # composite follows: only fidelity (weight 0.25 of 0.60) is left
    assert scored["new_composite"] == pytest.approx(0.25 * 0.9 / 0.6)


def test_matching_synthetic_data_keeps_full_utility():
    scored = rescore_utility.rescore_report(_report(False), [76, 24])
    assert scored["new_utility"] == pytest.approx(1.0)


def test_report_without_utility_or_labels_is_skipped():
    assert rescore_utility.rescore_report({"full_results": {}}, [5, 5]) is None
    assert rescore_utility.rescore_report(_report(True), None) is None


def test_collect_reads_reports_and_split_labels(tmp_path):
    results = tmp_path / "results" / "toy" / "m"
    results.mkdir(parents=True)
    (results / "m_toy_evaluation_report.json").write_text(json.dumps(_report(True)))
    split = tmp_path / "splits" / "toy"
    split.mkdir(parents=True)
    pd.DataFrame({"class": ["a"] * 76 + ["b"] * 24}).to_csv(
        split / "y_test.csv", index=False
    )
    table = rescore_utility.collect(tmp_path / "results", tmp_path / "splits")
    assert table[["dataset", "model"]].values.tolist() == [["toy", "m"]]
    assert table.loc[0, "new_utility"] == pytest.approx(0.0, abs=1e-6)


def test_degenerate_reports_rescore_to_zero_utility():
    import rescore_utility as ru

    report = {
        "composite_score": 0.8,
        "dimension_scores": {"fidelity": 0.8, "utility": 0.8},
        "weights_used": {"fidelity": 25, "utility": 35},
        "full_results": {
            "utility": {
                "tstr": {},
                "trtr": {},
                "utility_method": "degenerate_synthetic_label",
            }
        },
    }
    out = ru.rescore_report(report, [60, 40])
    assert out["new_utility"] == 0.0
    assert out["new_composite"] == (25 * 0.8) / 60


def test_apply_rescore_updates_report_once(tmp_path):
    results = tmp_path / "results" / "toy" / "m"
    results.mkdir(parents=True)
    report_path = results / "m_toy_evaluation_report.json"
    report_path.write_text(json.dumps(_report(True)))
    split = tmp_path / "splits" / "toy"
    split.mkdir(parents=True)
    pd.DataFrame({"class": ["a"] * 76 + ["b"] * 24}).to_csv(
        split / "y_test.csv", index=False
    )
    rescore_utility.collect(tmp_path / "results", tmp_path / "splits", apply=True)
    updated = json.loads(report_path.read_text())
    assert updated["dimension_scores"]["utility"] == pytest.approx(0.0, abs=1e-6)
    assert updated["full_results"]["utility"]["utility_method"] == "baseline_normalised"
    assert updated["composite_score"] == pytest.approx(0.25 * 0.9 / 0.6)
    backup = results / "m_toy_evaluation_report.before_rescore.json"
    assert json.loads(backup.read_text())["dimension_scores"]["utility"] == 0.8
    # second run leaves the report (and the backup) untouched
    before = report_path.read_text()
    rescore_utility.collect(tmp_path / "results", tmp_path / "splits", apply=True)
    assert report_path.read_text() == before
    assert json.loads(backup.read_text())["dimension_scores"]["utility"] == 0.8


def test_models_filter_skips_other_models(tmp_path):
    for model in ("m", "other"):
        d = tmp_path / "results" / "toy" / model
        d.mkdir(parents=True)
        (d / f"{model}_toy_evaluation_report.json").write_text(
            json.dumps(_report(True))
        )
    split = tmp_path / "splits" / "toy"
    split.mkdir(parents=True)
    pd.DataFrame({"class": ["a"] * 76 + ["b"] * 24}).to_csv(
        split / "y_test.csv", index=False
    )
    table = rescore_utility.collect(
        tmp_path / "results", tmp_path / "splits", models=["m"]
    )
    assert table["model"].tolist() == ["m"]
