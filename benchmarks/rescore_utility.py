"""Re-score existing evaluation reports with the baseline-normalised utility.

Reads the TSTR/TRTR results already stored in every evaluation report and
recomputes the utility score and the composite, without training anything.
Reports are not modified unless ``--apply`` is given. Use it to preview what
the new utility formula does to results that were produced with the raw-delta
score.

With ``--apply`` the new utility score and composite are written back into the
reports (for example GReaT, which is too slow to retrain). A copy of each
original report is kept next to it as ``*.before_rescore.json`` and reports
that already use the new score are left alone, so the command is safe to repeat.

Usage (from the repository root):

    poetry run python benchmarks/rescore_utility.py
    poetry run python benchmarks/rescore_utility.py --csv out.csv
    poetry run python benchmarks/rescore_utility.py --models great --apply
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from katabatic.evaluate.utility.evaluation import (  # noqa: E402
    DEGENERATE_METHOD,
    UtilityEvaluation,
)


def class_counts(split_dir: Path):
    """Class counts of the held-out test labels, or None if unavailable."""
    path = split_dir / "y_test.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).iloc[:, 0].value_counts().to_numpy()


def rescore_report(report: dict, counts) -> dict | None:
    """New utility score and composite for one report, or None if not possible."""
    utility = report.get("full_results", {}).get("utility")
    if not utility or "tstr" not in utility or "trtr" not in utility or counts is None:
        return None
    if utility.get("utility_method") == DEGENERATE_METHOD:
        new_utility = 0.0
    else:
        first = next(iter(utility["tstr"].values()), {})
        n_labels = len(first.get("per_class_recall", {})) or len(counts)
        y = pd.Series(range(len(counts))).repeat(counts).to_numpy()
        baselines = UtilityEvaluation._majority_baselines(y, n_labels)
        new_utility = UtilityEvaluation._compute_normalised_score(
            utility["tstr"], utility["trtr"], baselines
        )
    if new_utility is None:
        return None
    scores = dict(report["dimension_scores"])
    old_utility = scores.get("utility")
    scores["utility"] = new_utility
    weights = report.get("weights_used", {})
    active = {d: weights.get(d, 0.0) for d in scores}
    total = sum(active.values())
    composite = sum(active[d] * scores[d] for d in scores) / total if total else None
    return {
        "old_utility": old_utility,
        "new_utility": new_utility,
        "old_composite": report.get("composite_score"),
        "new_composite": composite,
    }


NEW_METHODS = ("baseline_normalised", DEGENERATE_METHOD)


def apply_rescore(report: dict, scored: dict) -> dict | None:
    """Copy of ``report`` carrying the new utility and composite.

    Returns None when the report already uses the new score.
    """
    utility = report["full_results"]["utility"]
    if utility.get("utility_method") in NEW_METHODS:
        return None
    updated = json.loads(json.dumps(report))
    new_utility = updated["full_results"]["utility"]
    new_utility.setdefault("utility_score_raw", new_utility.get("utility_score"))
    new_utility["utility_score"] = round(scored["new_utility"], 4)
    new_utility["utility_method"] = (
        "baseline_normalised"  # rescored from stored TSTR/TRTR results
    )
    updated["dimension_scores"]["utility"] = scored["new_utility"]
    updated["composite_score"] = scored["new_composite"]
    return updated


def collect(
    results_dir: Path,
    splits_dir: Path,
    models: list | None = None,
    apply: bool = False,
) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*/*/*_evaluation_report.json")):
        dataset, model = path.parts[-3], path.parts[-2]
        if models and model not in models:
            continue
        report = json.loads(path.read_text())
        scored = rescore_report(report, class_counts(splits_dir / dataset))
        if scored:
            rows.append({"dataset": dataset, "model": model, **scored})
            if apply:
                updated = apply_rescore(report, scored)
                if updated is not None:
                    backup = path.with_name(path.stem + ".before_rescore.json")
                    if not backup.exists():
                        backup.write_text(path.read_text())
                    path.write_text(json.dumps(updated, indent=2))
                    print(f"updated {path}")
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--splits", default=str(ROOT / "benchmarks" / "splits"))
    parser.add_argument("--csv", help="also write the per-run table to this file")
    parser.add_argument("--models", nargs="+", help="only these models")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the new utility and composite back into the reports",
    )
    args = parser.parse_args(argv)

    table = collect(
        Path(args.results), Path(args.splits), models=args.models, apply=args.apply
    )
    if table.empty:
        print("No reports could be re-scored.")
        return 1
    if args.csv:
        table.to_csv(args.csv, index=False)

    by_model = (
        table.groupby("model")[["old_composite", "new_composite"]]
        .mean()
        .assign(
            old_rank=lambda d: d["old_composite"].rank(ascending=False).astype(int),
            new_rank=lambda d: d["new_composite"].rank(ascending=False).astype(int),
        )
        .sort_values("new_composite", ascending=False)
    )
    print(f"Re-scored {len(table)} runs.\n")
    print("Per model (mean over datasets)")
    print(by_model.round(3).to_string())
    print("\nBiggest drops in utility")
    table["drop"] = table["old_utility"] - table["new_utility"]
    print(
        table.sort_values("drop", ascending=False)
        .head(12)[["dataset", "model", "old_utility", "new_utility"]]
        .round(3)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
