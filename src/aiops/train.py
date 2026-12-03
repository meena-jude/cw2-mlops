"""Train one candidate model, evaluate it, and log it to MLflow.

Used in three places:
  Phase 1 command job (jobs/train.yml): persistence or logreg, scored on val and test
  Phase 2 sweep trial (components/train.yml): hgb with sweep hyperparameters, val only
  locally: python -m aiops.train --data <folder with model_ready_*.csv> --model hgb
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from aiops import evaluate, features, models, threshold

PRIMARY_METRIC = "val_onset_pr_auc"  # the sweep objective (pipelines/train_pipeline.yml)


@dataclass
class Result:
    model: object
    params: dict
    metrics: dict[str, float]
    figures: dict = field(default_factory=dict)
    curve: list = field(default_factory=list)


def load_checked_data(data_dir: str | Path):
    """Load all splits and run the data tests; any failure stops the job."""
    data = {s: features.load_split(data_dir, s) for s in features.SPLITS}
    columns = list(data["train"][0].columns)
    keys = {}
    for split, (X, y) in data.items():
        features.validate_frame(X, y, columns)
        keys[split] = features.load_keys(data_dir, split)
        features.check_alignment(keys[split], X, y)
    features.check_no_leakage(keys)
    return data, keys


def onset_curve(model, X_val, y_val, every: int = 25) -> list[tuple[int, float]]:
    """Validation onset PR-AUC as trees are added (one point for non-tree models).

    Logged step by step so the sweep's bandit policy can stop weak trials early.
    """
    onset = features.onset_mask(X_val)
    X_on, y_on = X_val[onset], np.asarray(y_val)[onset]
    if not hasattr(model, "staged_predict_proba"):
        return [(1, float(average_precision_score(y_on, model.predict_proba(X_on)[:, 1])))]
    curve = []
    for i, proba in enumerate(model.staged_predict_proba(X_on), start=1):
        if i % every == 0 or i == model.n_iter_:
            curve.append((i, float(average_precision_score(y_on, proba[:, 1]))))
    return curve


def score_split(model, X, y, keys, threshold_value: float, split: str):
    """All metrics for one split; returns (metrics, score, pred)."""
    score = model.predict_proba(X)[:, 1]
    pred = (score >= threshold_value).astype(int)
    onset = features.onset_mask(X)
    metrics = evaluate.evaluate_split(y, score, onset, threshold_value, split)
    metrics.update(evaluate.slice_recall(y, pred, keys["project"], split))
    metrics.update(
        evaluate.catch_rate_by_method(y, pred, onset, keys[features.NEXT_DETECTION_COL], split)
    )
    return metrics, score, pred


def train_and_evaluate(
    data_dir: str | Path,
    model_name: str,
    threshold_value: float | str = "auto",
    seed: int = 42,
    hp: dict | None = None,
    splits: tuple[str, ...] = ("val", "test"),
) -> Result:
    data, keys = load_checked_data(data_dir)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    hp = models.hyperparameters(model_name, **(hp or {}))

    model = models.build_model(model_name, seed, **hp)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    metrics = {"train_seconds": time.perf_counter() - start}

    auto = threshold_value == "auto"
    if auto:
        # Persistence outputs only 0/1, so it keeps 0.5 (any value in (0, 1] is the same).
        threshold_value = (
            0.5 if model_name == "persistence" else threshold.select_for_model(model, X_val, y_val)
        )
    threshold_value = float(threshold_value)

    figures = {}
    for split in splits:
        X, y = data[split]
        m, score, pred = score_split(model, X, y, keys[split], threshold_value, split)
        metrics.update(m)
        title = f"iter{models.ITERATION[model_name]} {model_name} ({split})"
        figures[f"{split}_confusion_matrix"] = evaluate.plot_confusion(y, pred, title)
        figures[f"{split}_roc_pr"] = evaluate.plot_roc_pr(y, score, title, model_name)

    params = {
        "model": model_name,
        "iteration": models.ITERATION[model_name],
        "threshold": threshold_value,
        "threshold_rule": "max F1 on val onset hours" if auto else "fixed",
        "seed": seed,
        "n_features": X_train.shape[1],
        **{f"n_{s}": len(data[s][1]) for s in features.SPLITS},
        **hp,
    }
    curve = onset_curve(model, X_val, y_val)
    return Result(model, params, metrics, figures, curve)


def parse_threshold(value: str) -> float | str:
    return value if value == "auto" else float(value)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder containing model_ready_*.csv")
    p.add_argument("--model", choices=models.MODEL_NAMES, required=True)
    p.add_argument(
        "--threshold", type=parse_threshold, default="auto",
        help="'auto' = best F1 on validation onset hours, or a fixed number",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", choices=["val", "val,test"], default="val,test",
                   help="sweep trials use 'val' so test is not looked at during tuning")
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--max_depth", type=int, help="0 = no limit")
    p.add_argument("--max_iter", type=int)
    p.add_argument("--l2_regularization", type=float)
    p.add_argument("--out", default="outputs", help="Azure ML uploads ./outputs automatically")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    import mlflow  # imported here so unit tests and CI do not need MLflow

    hp = {k: getattr(args, k) for k in models.HGB_DEFAULTS}
    splits = tuple(args.splits.split(","))
    result = train_and_evaluate(args.data, args.model, args.threshold, args.seed, hp, splits)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(result.metrics, indent=2))
    (out / "params.json").write_text(json.dumps(result.params, indent=2))

    with mlflow.start_run():
        mlflow.set_tags(
            {"model": args.model, "iteration": result.params["iteration"], "data_checks": "passed"}
        )
        mlflow.log_params(result.params)
        mlflow.log_metrics(
            {k: v for k, v in result.metrics.items() if math.isfinite(v) and k != PRIMARY_METRIC}
        )
        # The last point is the final model, so it equals metrics[PRIMARY_METRIC].
        for step, value in result.curve:
            mlflow.log_metric(PRIMARY_METRIC, value, step=step)
        for name, fig in result.figures.items():
            mlflow.log_figure(fig, f"figures/{name}.png")

    split = splits[-1]
    summary = {k: round(v, 4) for k, v in result.metrics.items() if k.startswith(f"{split}_")}
    print(json.dumps({"threshold": result.params["threshold"], **summary}, indent=2))


if __name__ == "__main__":
    main()
