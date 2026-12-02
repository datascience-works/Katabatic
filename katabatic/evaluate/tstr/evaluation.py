import csv
import os
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # optional dependency (see pyproject.toml)
    XGBClassifier = None  # type: ignore[misc, assignment]

from katabatic.artifacts.base import ArtifactStore
from katabatic.artifacts.ids import new_eval_id
from katabatic.artifacts.refs import DatasetRef, EvaluationRef, ModelRef
from katabatic.evaluate.base_evaluation import Evaluation


def load_data(synthetic_dir, real_test_dir):
    def read_csv(directory, filename):
        try:
            return pd.read_csv(os.path.join(directory, filename))
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"TSTR {filename} is empty or has no columns.") from exc

    def read_labels(directory, filename):
        frame = read_csv(directory, filename)
        if frame.shape[1] != 1:
            raise ValueError(
                f"TSTR {filename} must contain exactly one label column; "
                f"found {frame.shape[1]}."
            )
        return frame.iloc[:, 0].to_numpy()

    x_synth = read_csv(synthetic_dir, "x_synth.csv")
    y_synth = read_labels(synthetic_dir, "y_synth.csv")
    x_test = read_csv(real_test_dir, "x_test.csv")
    y_test = read_labels(real_test_dir, "y_test.csv")
    return x_synth, y_synth, x_test, y_test


class TSTREvaluation(Evaluation):
    def __init__(self, synthetic_dir, real_test_dir, **kwargs):
        kwargs.pop("real_train_dir", None)
        self.synthetic_dir = synthetic_dir
        self.real_test_dir = real_test_dir
        self._artifact_store: ArtifactStore | None = kwargs.pop("_artifact_store", None)
        self._evaluation_ref: EvaluationRef | None = kwargs.pop("_evaluation_ref", None)
        self._artifact_report_relpath: str | None = kwargs.pop(
            "_artifact_report_relpath", None
        )

        self.x_train, self.y_train, self.x_test, self.y_test = load_data(
            synthetic_dir, real_test_dir
        )

    @classmethod
    def from_artifact(
        cls,
        store: ArtifactStore,
        model_ref: ModelRef,
        dataset_ref: DatasetRef,
        eval_run_id: str | None = None,
        **kwargs,
    ) -> tuple["TSTREvaluation", EvaluationRef]:
        eval_run_id = eval_run_id or new_eval_id()
        eval_ref = EvaluationRef(
            evaluation_type="tstr",
            eval_run_id=eval_run_id,
            model_name=model_ref.model_name,
            dataset_name=dataset_ref.dataset_name,
            dataset_version=dataset_ref.dataset_version,
            train_run_id=model_ref.train_run_id,
            test_dataset_version=dataset_ref.dataset_version,
        )
        store.open_path(eval_ref.root_relpath).mkdir(parents=True, exist_ok=True)
        # Fetch inputs another machine may have written (no-op for local stores).
        store.pull(model_ref.synthetic_relpath)
        store.pull(dataset_ref.test_relpath)
        synthetic_dir = str(store.open_path(model_ref.synthetic_relpath))
        real_test_dir = str(store.open_path(dataset_ref.test_relpath))
        report_rel = eval_ref.report_relpath
        skip = frozenset(
            {
                "_artifact_store",
                "_evaluation_ref",
                "_artifact_report_relpath",
                "synthetic_dir",
                "real_test_dir",
                "real_train_dir",
            }
        )
        init_kw = {k: v for k, v in kwargs.items() if k not in skip}
        inst = cls(
            synthetic_dir,
            real_test_dir,
            _artifact_store=store,
            _evaluation_ref=eval_ref,
            _artifact_report_relpath=report_rel,
            **init_kw,
        )
        return inst, eval_ref

    def _validate_data(self) -> None:
        """Reject unusable splits before encoding features or fitting classifiers."""
        for name, features, labels in (
            ("synthetic training", self.x_train, self.y_train),
            ("real test", self.x_test, self.y_test),
        ):
            if features.empty:
                raise ValueError(
                    f"TSTR {name} features must contain at least one row and one column."
                )
            if len(features) != len(labels):
                raise ValueError(
                    f"TSTR {name} row-count mismatch: {len(features)} feature rows "
                    f"and {len(labels)} labels."
                )
            if pd.isna(labels).any():
                raise ValueError(f"TSTR {name} labels contain missing values.")
            if pd.api.types.is_numeric_dtype(labels) and not np.isfinite(labels).all():
                raise ValueError(f"TSTR {name} labels contain non-finite values.")

        if self.x_train.shape[1] != self.x_test.shape[1]:
            raise ValueError(
                f"TSTR feature-count mismatch. Synthetic has {self.x_train.shape[1]} columns while real test has {self.x_test.shape[1]}."
            )
        missing = self.x_train.columns.difference(self.x_test.columns).tolist()
        unexpected = self.x_test.columns.difference(self.x_train.columns).tolist()
        if missing or unexpected:
            raise ValueError(
                "TSTR feature-schema mismatch. "
                f"Real test is missing columns {missing} and has unexpected columns {unexpected}."
            )
        if len(pd.unique(self.y_train)) < 2:
            raise ValueError(
                "TSTR synthetic training labels must contain at least two classes; "
                "the generator produced a single class."
            )

    @staticmethod
    def _encode_features(
        x_train: pd.DataFrame, x_test: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        One-hot encode categorical columns, passing numeric columns through unchanged, fitting only on x_train.
        """
        categorical_cols = x_train.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        if not categorical_cols:
            return (
                np.asarray(x_train, dtype=float),
                np.asarray(x_test, dtype=float),
            )

        encoder = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ],
            remainder="passthrough",
        )
        x_train_enc = encoder.fit_transform(x_train)
        x_test_enc = encoder.transform(x_test)
        if hasattr(x_train_enc, "toarray"):
            x_train_enc = x_train_enc.toarray()
        if hasattr(x_test_enc, "toarray"):
            x_test_enc = x_test_enc.toarray()
        return np.asarray(x_train_enc, dtype=float), np.asarray(x_test_enc, dtype=float)

    def evaluate(self):
        results = {}
        self._validate_data()
        # Numeric-only inputs bypass ColumnTransformer, so align by name here as
        # well as for categorical inputs instead of relying on CSV column order.
        x_train, x_test = self._encode_features(
            self.x_train, self.x_test.loc[:, self.x_train.columns]
        )
        for name, features in (("synthetic training", x_train), ("real test", x_test)):
            if not np.isfinite(features).all():
                raise ValueError(
                    f"TSTR {name} encoded features contain missing or non-finite values."
                )

        # Encode labels.
        label_encoder = LabelEncoder().fit(self.y_train)
        y_train_encoded = label_encoder.transform(self.y_train)
        # Keep the same class set for every classifier, including real classes
        # absent from synthetic training data.
        metric_labels = np.unique(np.concatenate([self.y_train, self.y_test]))
        compute_auc = len(metric_labels) == 2 and len(np.unique(self.y_test)) == 2
        # Numeric synthetic labels can round-trip through CSV as floats. Prefer
        # the real test labels' spelling for readable, stable recall keys.
        label_names = {label: str(label) for label in np.unique(self.y_test)}

        models: dict[str, Any] = {
            "LR": LogisticRegression(),
            "MLP": MLPClassifier(),
            "RF": RandomForestClassifier(),
        }
        if XGBClassifier is not None:
            xgb_params = {}
            if len(label_encoder.classes_) == 2:
                num_neg, num_pos = np.bincount(y_train_encoded)
                xgb_params["scale_pos_weight"] = num_neg / num_pos
            models["XGBoost"] = XGBClassifier(**xgb_params)
        else:
            warnings.warn(
                "xgboost is not installed; TSTR will skip the XGBoost classifier. "
                "Install with: pip install xgboost",
                stacklevel=2,
            )
        for name, model in models.items():
            if name in ["LR", "MLP"]:
                scaler = StandardScaler()
                x_train_scaled = scaler.fit_transform(x_train)
                x_test_scaled = scaler.transform(x_test)
                model.fit(x_train_scaled, self.y_train)
                y_pred = model.predict(x_test_scaled)
                x_eval = x_test_scaled
            elif name == "XGBoost":
                model.fit(x_train, y_train_encoded)
                y_pred = label_encoder.inverse_transform(model.predict(x_test))
                x_eval = x_test
            else:
                model.fit(x_train, self.y_train)
                y_pred = model.predict(x_test)
                x_eval = x_test

            metrics = {
                "Accuracy": accuracy_score(self.y_test, y_pred),
                "F1 Score": f1_score(
                    self.y_test, y_pred, average="weighted", zero_division=0
                ),
                "Macro F1 Score": f1_score(
                    self.y_test,
                    y_pred,
                    labels=metric_labels,
                    average="macro",
                    zero_division=0,
                ),
                "Per-Class Recall": {
                    label_names.get(label, str(label)): float(recall)
                    for label, recall in zip(
                        metric_labels,
                        recall_score(
                            self.y_test,
                            y_pred,
                            labels=metric_labels,
                            average=None,
                            zero_division=0,
                        ),
                    )
                },
            }

            # A binary test subset of a multiclass task is not a binary task;
            # its second probability column need not match the positive label.
            if compute_auc:
                y_prob = model.predict_proba(x_eval)[:, 1]
                metrics["AUC"] = roc_auc_score(self.y_test, y_prob)

            results[name] = metrics

        if (
            self._artifact_store is not None
            and self._evaluation_ref is not None
            and self._artifact_report_relpath is not None
        ):
            self._save_results_artifact(results)
        else:
            self.save_results_to_csv(results, self.synthetic_dir)

        print("\nTSTR Evaluation Results:")
        for model_name, metrics in results.items():
            print(f"\n{model_name}:")
            for metric_name, value in self._metric_items(metrics):
                line = f"{metric_name}: {value:.4f}"
                encoding = getattr(sys.stdout, "encoding", None)
                if encoding:
                    line = line.encode(encoding, errors="backslashreplace").decode(
                        encoding
                    )
                print(line)

        return results

    @staticmethod
    def _metric_items(metrics):
        """Flatten class recall into labelled rows for console and CSV output."""
        for metric_name, value in metrics.items():
            if metric_name == "Per-Class Recall":
                for label, recall in value.items():
                    yield f"Recall (class={label})", recall
            else:
                yield metric_name, value

    def _save_results_artifact(self, results: dict[str, dict[str, Any]]) -> None:
        store = self._artifact_store
        ref = self._evaluation_ref
        assert store is not None and ref is not None

        serializable: dict[str, Any] = {
            k: {
                m: (
                    {label: float(recall) for label, recall in v.items()}
                    if isinstance(v, dict)
                    else float(v)
                )
                for m, v in d.items()
            }
            for k, d in results.items()
        }
        store.save_json(ref.metrics_relpath, serializable)

        report_path = self._artifact_report_relpath
        lines = []
        for model_name, metrics in results.items():
            for metric_name, value in self._metric_items(metrics):
                lines.append((model_name, metric_name, round(float(value), 4)))

        p = store.open_path(report_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Model", "Metric", "Value"])
            writer.writerows(lines)
        store.sync(report_path)
        print(f"\nResults saved to: {p}")

    @staticmethod
    def save_results_to_csv(results, synthetic_dir):
        parts = os.path.normpath(synthetic_dir).split(os.sep)
        model_name = parts[-1]
        dataset_name = parts[-2]

        results_dir = os.path.join("Results", dataset_name)
        os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(results_dir, f"{model_name}_tstr.csv")

        with open(output_path, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Model", "Metric", "Value"])
            for model_name, metrics in results.items():
                for metric_name, value in TSTREvaluation._metric_items(metrics):
                    writer.writerow([model_name, metric_name, round(value, 4)])

        print(f"\nResults saved to: {output_path}")
