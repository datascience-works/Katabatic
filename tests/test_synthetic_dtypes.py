"""Numeric columns returned as text must not break saving or consistency."""

import sys
from pathlib import Path

import pandas as pd

from katabatic.evaluate.consistency.evaluation import ConsistencyEvaluation

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from runner import align_numeric_dtypes, save_synthetic  # noqa: E402


def _train():
    return pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "colour": ["r", "g", "b", "r"],
            "label": ["a", "b", "a", "b"],
        }
    )


def test_text_numbers_become_numeric():
    synthetic = pd.DataFrame(
        {"age": ["21", "35", "44"], "colour": ["r", "g", "b"], "label": list("aba")}
    )
    out = align_numeric_dtypes(synthetic, _train(), categorical_cols=["colour"])
    assert pd.api.types.is_numeric_dtype(out["age"])
    assert out["age"].tolist() == [21, 35, 44]
    assert out["colour"].tolist() == ["r", "g", "b"]  # categoricals untouched


def test_unparseable_values_become_nan_and_are_reported(capsys):
    synthetic = pd.DataFrame(
        {"age": ["21", "oops"], "colour": ["r", "g"], "label": ["a", "b"]}
    )
    out = align_numeric_dtypes(synthetic, _train(), categorical_cols=["colour"])
    assert out["age"].isna().tolist() == [False, True]
    assert "1 non-numeric values in 'age'" in capsys.readouterr().out


def test_continuous_columns_pass_through_unchanged():
    train = pd.DataFrame({"x": [0.5, 1.5, 2.5], "colour": ["r", "g", "b"]})
    synthetic = pd.DataFrame({"x": [0.25, 9.75], "colour": ["r", "g"]})
    out = align_numeric_dtypes(synthetic, train, categorical_cols=["colour"])
    pd.testing.assert_frame_equal(out, synthetic)


def test_save_synthetic_returns_numeric_age(tmp_path):
    synthetic = pd.DataFrame(
        {"age": ["21", "35"], "colour": ["r", "g"], "label": ["a", "b"]}
    )
    paths = {"synthetic_dir": str(tmp_path)}
    out = save_synthetic(synthetic, _train(), paths, categorical_cols=["colour"])
    assert pd.api.types.is_numeric_dtype(out["age"])


def test_consistency_constraint_check_survives_text_column():
    real = pd.DataFrame({"age": range(20, 60), "label": ["a", "b"] * 20})
    synthetic = pd.DataFrame(
        {"age": ["25", "30", "999", "x"] * 10, "label": ["a", "b"] * 20}
    )
    ev = ConsistencyEvaluation(
        real, synthetic, target_col="label", constraints={"age": (17, 90)}, n_folds=2
    )
    violations = ev._compute_constraint_violations()
    # 999 is out of range and "x" is not a number: half the rows violate.
    assert violations["overall_violation_rate"] == 0.5


def test_integer_columns_are_rounded_and_kept_in_range():
    train = pd.DataFrame({"count": [0, 3, 7, 10], "x": [0.5, 1.5, 2.5, 3.5]})
    synthetic = pd.DataFrame(
        {"count": [-2.4, 3.6, 9.2, 14.8], "x": [0.1, 0.7, 2.2, 9.9]}
    )
    out = align_numeric_dtypes(synthetic, train)
    assert out["count"].tolist() == [0, 4, 9, 10]
    assert out["count"].dtype == train["count"].dtype
    assert out["x"].tolist() == [0.1, 0.7, 2.2, 9.9]  # continuous column untouched


def test_integer_rounding_skips_declared_categoricals():
    train = pd.DataFrame({"code": [1, 2, 3, 4]})
    synthetic = pd.DataFrame({"code": [1.4, 2.6, 3.0, 4.0]})
    out = align_numeric_dtypes(synthetic, train, categorical_cols=["code"])
    assert out["code"].tolist() == [1.4, 2.6, 3.0, 4.0]


def test_integer_rounding_keeps_missing_values():
    train = pd.DataFrame({"n": [1, 2, 3]})
    synthetic = pd.DataFrame({"n": [1.2, None, 2.8]})
    out = align_numeric_dtypes(synthetic, train)
    assert out["n"].isna().tolist() == [False, True, False]
    assert out["n"].dropna().tolist() == [1, 3]
