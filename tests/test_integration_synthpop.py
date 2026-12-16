"""Integration smoke tests for SynthPop.

Requires R ('Rscript' on PATH) and the CRAN 'synthpop' package. See
katabatic/models/synthpop/README.md for setup. CI installs both for this
job; skipped locally when Rscript isn't available.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from katabatic.artifacts import LocalArtifactStore
from katabatic.artifacts.refs import ModelRef
from katabatic.models.base_model import EVALUATION_DIMENSIONS
from katabatic.models.synthpop.models import SynthPop
from katabatic.pipeline.train_test_split.pipeline import TrainTestSplitPipeline

pytestmark = pytest.mark.skipif(
    shutil.which("Rscript") is None,
    reason="Rscript is not installed",
)


@pytest.mark.integration
@pytest.mark.synthpop
def test_synthpop_artifact_pipeline_smoke(tmp_path, tiny_binary_csv):
    store = LocalArtifactStore(tmp_path / "artifacts")
    pipe = TrainTestSplitPipeline(model=SynthPop())

    res = pipe.run(
        input_csv=str(tiny_binary_csv),
        dataset_name="smoke",
        artifact_store=store,
        model_name="synthpop",
        model_kwargs={"seed": 42},
        test_size=0.3,
        seed=42,
    )

    mr = res["model_ref"]
    assert re.match(
        r"^models/synthpop_smoke_train-\d{8}-\d{6}$",
        mr.root_relpath,
    ), mr.root_relpath

    x_synth = store.open_path(f"{mr.synthetic_relpath}/x_synth.csv")
    y_synth = store.open_path(f"{mr.synthetic_relpath}/y_synth.csv")
    assert x_synth.is_file()
    assert y_synth.is_file()

    x_synth_df = __import__("pandas").read_csv(x_synth)
    y_synth_df = __import__("pandas").read_csv(y_synth)

    assert len(x_synth_df) == len(y_synth_df)
    assert list(x_synth_df.columns) == ["f0", "f1"]
    assert list(y_synth_df.columns) == ["y"]

    ev = res["evaluation_refs"][0]
    assert ev is not None
    assert Path(store.open_path(ev.metrics_relpath)).is_file()
    assert Path(store.open_path(ev.report_relpath)).is_file()

    state_file = SynthPop.ARTIFACT_STATE_FILES[0]
    state_path = store.open_path(f"{mr.state_relpath}/{state_file}")
    assert state_path.is_file(), f"state file was never written: {state_path}"

    reloaded = SynthPop.load_from_ref(store, mr)
    assert reloaded.is_fitted, "reloaded model is not marked fitted"

    out = reloaded.sample(10)
    assert len(out) == 10
    assert list(out.columns) == ["f0", "f1", "y"]

    train_df = pd.read_csv(
        store.open_path(f"{res['dataset_ref'].train_relpath}/train_full.csv")
    )
    report = reloaded.evaluate(train_df, target_col="y")
    assert set(report.dimension_scores) == set(EVALUATION_DIMENSIONS)
    assert all(0.0 <= v <= 1.0 for v in report.dimension_scores.values())


@pytest.mark.integration
@pytest.mark.synthpop
def test_synthpop_continuous_target_survives_reload(tmp_path):
    train = pd.DataFrame(
        {"feature": range(40), "target": [value / 10 + 0.05 for value in range(40)]}
    )
    data_dir = tmp_path / "training"
    data_dir.mkdir()
    train.to_csv(data_dir / "train_full.csv", index=False)

    store = LocalArtifactStore(tmp_path / "artifacts")
    ref = ModelRef("synthpop", "continuous_target", "v1", "test")
    model = SynthPop(seed=42)
    model.train(
        str(data_dir),
        synthetic_dir=str(tmp_path / "synthetic"),
        artifact_state_dir=str(store.open_path(ref.state_relpath)),
    )

    sample = model.sample(20)
    assert sample.shape == (20, 2)
    assert sample.columns.equals(train.columns)
    assert pd.api.types.is_float_dtype(sample["target"])
    assert sample["target"].notna().all()
    assert sample["target"].mod(1).ne(0).all()

    reloaded = SynthPop.load_from_ref(store, ref)
    pd.testing.assert_frame_equal(reloaded.sample(20), sample)
