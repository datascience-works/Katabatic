import pandas as pd
import pytest

from katabatic.models.histogram.models import HistogramModel
from katabatic.models.histogram.utils import get_column_distribution


def test_histogram_samples_only_values_seen_in_training(tmp_path):
    real_data = pd.DataFrame(
        {
            "age": [18, 18, 25, 40, 40, 50],
            "region": ["north", "south", "north", "east", "south", "east"],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    real_data.to_csv(train_dir / "train_full.csv", index=False)

    model = HistogramModel(random_state=42)
    model.train(
        str(train_dir),
        synthetic_dir=str(tmp_path / "synthetic"),
    )
    synthetic = model.sample(n_samples=200, seed=7)

    for column in real_data.columns:
        assert set(synthetic[column]).issubset(set(real_data[column]))

def test_histogram_column_probabilities_match_empirical_frequencies():
    series = pd.Series(["A", "A", "B", "C", "C", "C"])

    values, probabilities = get_column_distribution(series)
    actual = dict(zip(values, probabilities))

    assert actual == pytest.approx(
        {"A": 2 / 6, "B": 1 / 6, "C": 3 / 6}
    )
    assert probabilities.sum() == pytest.approx(1.0)
def test_histogram_can_sample_missing_values(tmp_path):
    real_data = pd.DataFrame(
        {
            "value": [1.0, 1.0, None],
            "target": [0, 0, 1],
        }
    )
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    real_data.to_csv(train_dir / "train_full.csv", index=False)

    model = HistogramModel(random_state=42)
    model.train(str(train_dir), synthetic_dir=str(tmp_path / "synthetic"))
    synthetic = model.sample(n_samples=100, seed=7)

    assert synthetic["value"].isna().any()
    assert set(synthetic["value"].dropna()) == {1.0}


def test_histogram_rejects_empty_training_data(tmp_path):
    train_dir = tmp_path / "empty"
    train_dir.mkdir()
    pd.DataFrame(columns=["feature", "target"]).to_csv(
        train_dir / "train_full.csv", index=False
    )

    model = HistogramModel()
    with pytest.raises(
        ValueError, match="Cannot train HistogramModel on an empty dataset"
    ):
        model.train(str(train_dir), synthetic_dir=str(tmp_path / "synthetic"))