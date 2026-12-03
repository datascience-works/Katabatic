from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from tests.conftest import require_backend

torch = require_backend("torch", "save")

from katabatic.artifacts import LocalArtifactStore  # noqa: E402
from katabatic.artifacts.refs import ModelRef  # noqa: E402
from katabatic.models.registry import ModelRegistry  # noqa: E402
from katabatic.models.tabsyn.models import TabSyn  # noqa: E402
from katabatic.models.tabsyn.utils import (  # noqa: E402
    MLPDiffusion,
    _apply_numeric_profile,
    _Decoder,
    _Encoder,
    _fit_numeric_profile,
    _Precond,
    _real_column_mapping,
    _Tokenizer,
)

N_NUM = 2
CAT_SIZES = [2]
TOKEN_DIM = 4
DIM_T = 16
TRAIN_ROWS = 10


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_registry_load():
    cls = ModelRegistry.load_model("tabsyn")
    assert cls.__name__ == "TabSyn"
    for method in ("train", "sample", "load_from_ref"):
        assert hasattr(cls, method)


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_supported_models_list():
    assert "tabsyn" in ModelRegistry.get_supported_models()


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_declares_artifact_state_files():
    assert isinstance(TabSyn.ARTIFACT_STATE_FILES, (tuple, list))
    assert TabSyn.ARTIFACT_STATE_FILES == ("tabsyn_state.pkl",)


def _write_untrained_bundle(state_dir, extra_meta: dict | None = None) -> None:
    """
    Write a structurally valid TabSyn artifact without training.

    Full TabSyn training is a VAE plus a diffusion model, far too slow to run on
    every CI job. This fabricates the same bundle train_tabsyn() writes, using
    freshly initialised modules. The weights are meaningless — the point is that
    load_from_ref() can reconstruct a usable model from the artifact alone.
    """
    tokenizer = _Tokenizer(n_num=N_NUM, cat_sizes=CAT_SIZES, d_token=TOKEN_DIM)
    encoder = _Encoder(d_token=TOKEN_DIM)
    decoder = _Decoder(n_num=N_NUM, cat_sizes=CAT_SIZES, d_token=TOKEN_DIM)

    # Same in_dim formula sample_tabsyn() uses: one token per column, flattened.
    d_in = (N_NUM + len(CAT_SIZES)) * TOKEN_DIM
    precond = _Precond(MLPDiffusion(d_in=d_in, dim_t=DIM_T), sigma_data=0.5)
    precond.num_steps = 2  # keep diffusion sampling fast in CI

    label_encoder = LabelEncoder().fit(np.array(["a", "b"], dtype=object))

    bundle = {
        "denoise_fn": precond.state_dict(),
        "tokenizer": tokenizer.state_dict(),
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "meta": {
            "info": {"task_type": "binclass"},
            "n_num": N_NUM,
            "cat_sizes": CAT_SIZES,
            "cat_encoders": [label_encoder],
            "token_dim": TOKEN_DIM,
            "column_order": list(range(N_NUM + len(CAT_SIZES))),
            "scaler_mean": np.zeros(N_NUM),
            "scaler_std": np.ones(N_NUM),
            "train_rows": TRAIN_ROWS,
            "denoise_dim_t": DIM_T,
            "sigma_data": 0.5,
            "num_steps": 2,
            "device": "cpu",
        },
    }
    bundle["meta"].update(extra_meta or {})
    torch.save(bundle, str(state_dir / "tabsyn_state.pkl"))


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_load_from_ref(tmp_path: Path):
    store = LocalArtifactStore(tmp_path / "artifacts")
    ref = ModelRef(
        model_name="tabsyn",
        dataset_name="testdata",
        dataset_version="v1",
        train_run_id="run1",
    )

    state_dir = store.open_path(ref.state_relpath)
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_untrained_bundle(state_dir)

    loaded = TabSyn.load_from_ref(store, ref)

    assert isinstance(loaded, TabSyn)
    assert loaded.is_fitted is True
    assert loaded.state is not None
    assert loaded.state.n_num == N_NUM
    assert loaded.state.cat_sizes == CAT_SIZES

    out = loaded.sample(n_samples=5)
    assert len(out) == 5
    assert list(out.columns) == ["num_0", "num_1", "cat_0"]
    assert set(out["cat_0"].unique()).issubset({"a", "b"})


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_load_from_ref_missing_state(tmp_path: Path):
    store = LocalArtifactStore(tmp_path / "artifacts")
    ref = ModelRef(
        model_name="tabsyn",
        dataset_name="testdata",
        dataset_version="v1",
        train_run_id="missing",
    )
    with pytest.raises(FileNotFoundError):
        TabSyn.load_from_ref(store, ref)


def _load_fake_model(tmp_path, run_id, extra_meta=None):
    store = LocalArtifactStore(tmp_path / "artifacts")
    ref = ModelRef(
        model_name="tabsyn",
        dataset_name="testdata",
        dataset_version="v1",
        train_run_id=run_id,
    )
    state_dir = store.open_path(ref.state_relpath)
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_untrained_bundle(state_dir, extra_meta)
    return TabSyn.load_from_ref(store, ref)


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_column_mapping_classification_and_regression():
    # Adult-style layout: numeric and categorical columns interleaved in the CSV.
    cls_state = SimpleNamespace(
        feature_names=["age", "workclass", "fnlwgt", "sex"],
        target_name="class",
        info={"task_type": "binclass", "num_col_idx": [2, 0], "cat_col_idx": [3, 1]},
        n_num=2,
        cat_sizes=[2, 3, 2],
    )
    assert _real_column_mapping(cls_state) == {
        "num_0": "age",
        "num_1": "fnlwgt",
        "cat_0": "class",
        "cat_1": "workclass",
        "cat_2": "sex",
    }

    # Regression: target goes FIRST in the numeric block instead.
    reg_state = SimpleNamespace(
        feature_names=["age", "workclass"],
        target_name="price",
        info={"task_type": "regression", "num_col_idx": [0], "cat_col_idx": [1]},
        n_num=2,
        cat_sizes=[3],
    )
    assert _real_column_mapping(reg_state) == {
        "num_0": "price",
        "num_1": "age",
        "cat_0": "workclass",
    }

    # Metadata that doesn't match the model -> no guessing.
    bad_state = SimpleNamespace(**{**vars(cls_state), "n_num": 5})
    assert _real_column_mapping(bad_state) is None


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_sample_returns_real_column_names(tmp_path):
    d_in = (N_NUM + len(CAT_SIZES)) * TOKEN_DIM
    loaded = _load_fake_model(
        tmp_path,
        "named",
        extra_meta={
            "info": {"task_type": "binclass", "num_col_idx": [0, 1], "cat_col_idx": []},
            "feature_names": ["height", "weight"],
            "target_name": "label",
            "latent_mean": np.zeros(d_in, dtype=np.float32),
        },
    )
    out = loaded.sample(n_samples=5)
    assert list(out.columns) == ["height", "weight", "label"]
    assert pd.api.types.is_float_dtype(out["height"])
    assert pd.api.types.is_float_dtype(out["weight"])
    assert set(out["label"].unique()).issubset({"a", "b"})


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_sample_seed_is_reproducible(tmp_path):
    loaded = _load_fake_model(tmp_path, "seeded")
    a = loaded.sample(n_samples=5, seed=123)
    b = loaded.sample(n_samples=5, seed=123)
    c = loaded.sample(n_samples=5, seed=456)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["num_0"].to_numpy(), c["num_0"].to_numpy())


@pytest.mark.integration
@pytest.mark.tabsyn
def test_tabsyn_numeric_profile_makes_values_realistic():
    rng = np.random.default_rng(0)
    real = np.column_stack(
        [
            rng.integers(17, 91, 500),  # age-like whole numbers
            np.where(
                rng.random(500) < 0.9, 0, rng.choice([114, 401, 2174], 500)
            ),  # mostly zeros
            np.round(rng.uniform(0, 10, 500), 2),  # 2-decimal floats, many values
        ]
    ).astype(np.float64)

    profile = _fit_numeric_profile(real)
    assert [p["is_int"] for p in profile] == [True, True, False]
    assert profile[2]["decimals"] == 2
    assert profile[2]["values"] is None  # too many distinct values -> round, don't snap

    raw = np.array(
        [[12.4, 13.5, -3.14159], [95.7, 300.0, 7.77777]]
    )  # unrealistic model output
    out = _apply_numeric_profile(raw, profile)
    assert out[0, 0] == real[:, 0].min()  # below range -> clipped up
    assert out[1, 0] == real[:, 0].max()  # above range -> clipped down
    assert out[0, 1] == 0  # 13.5 snaps to the real value 0
    assert out[1, 1] == 401  # 300 snaps to the nearer real value 401
    assert out[0, 2] == real[:, 2].min()  # negative -> clipped to real min
    assert out[1, 2] == 7.78  # rounded to 2 decimals
