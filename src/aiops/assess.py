"""Pipeline step 3: assess the best sweep trial and package it for the gate.

Every number is recomputed here from the saved model, so the gate never depends
on what the sweep happened to log. On the same checked data this step:
  - picks the alert threshold on validation onset hours (A1) and scores val + test;
  - adds the evidence the gate needs: deployment-level bootstrap CI, behaviour checks;
  - refits the baselines (persistence, logistic) and a no-incident_now ablation;
  - with --champion, re-scores the production model on the same rows (its threshold
    re-selected on these val onset hours) so the gate compares like with like;
  - saves the MLflow pyfunc, reloads it, checks parity and times single-row calls.
Writes --out/report.json (read by scripts/gate.py) and --out/model (what gets registered).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from aiops import evaluate, features, models, threshold
from aiops.train import load_checked_data, score_split

LATENCY_CALLS = 100
PARITY_ROWS = 500


class WithoutNow:
    """Ablation wrapper: the same model type trained without pass__incident_now."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X.drop(columns=features.NOW_COL), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X.drop(columns=features.NOW_COL))


def score_model(model, data, keys, thr: float) -> tuple[dict, dict, dict]:
    """Val + test metrics for one fitted model; also returns test scores and alerts."""
    metrics, score, pred = {}, {}, {}
    for split in ("val", "test"):
        X, y = data[split]
        m, score[split], pred[split] = score_split(model, X, y, keys[split], thr, split)
        metrics.update(m)
    return metrics, score, pred


def fit_and_score(model, data, keys, thr: float | None = None):
    """Fit on train, choose the threshold on val onset hours unless given, score val + test."""
    model.fit(*data["train"])
    if thr is None:
        thr = threshold.select_for_model(model, *data["val"])
    metrics, score, pred = score_model(model, data, keys, thr)
    return {"threshold": thr, **metrics}, score, pred


def serving_checks(path: Path, model, X_val, seed: int) -> dict:
    """Reload the saved pyfunc: same probabilities as the trained model, and how fast."""
    import mlflow.pyfunc

    loaded = mlflow.pyfunc.load_model(str(path))
    rows = X_val.head(PARITY_ROWS).astype(float)
    served = loaded.predict(rows)["probability"].to_numpy()
    parity = float(np.max(np.abs(served - model.predict_proba(rows)[:, 1])))
    sample = X_val.sample(LATENCY_CALLS, random_state=seed).astype(float)
    times = []
    for i in range(len(sample)):
        start = time.perf_counter()
        loaded.predict(sample.iloc[[i]])
        times.append((time.perf_counter() - start) * 1000)
    return {
        "serving_parity_max_abs_diff": parity,
        "serving_latency_p50_ms": float(np.percentile(times, 50)),
        "serving_latency_p95_ms": float(np.percentile(times, 95)),
    }


def rescore_champion(champion_dir, data, keys, columns) -> tuple[dict, dict, dict]:
    """The production model scored on this run's data, with a fairly chosen threshold.

    Its threshold is re-selected on this run's validation onset hours by the same rule as
    the candidate's, so the gate compares models, not thresholds picked on older data.
    """
    from aiops.pyfunc import load_fitted

    model, deployed_thr, feats = load_fitted(champion_dir)
    if feats != list(columns):
        raise ValueError("champion was trained on different features; cannot compare")
    thr = threshold.select_for_model(model, *data["val"])
    metrics, score, pred = score_model(model, data, keys, thr)
    block = {"threshold": thr, "deployed_threshold": deployed_thr,
             "threshold_rule": "max F1 on this run's val onset hours", "metrics": metrics}
    return block, score, pred


def assess(data_dir, model_dir, seed: int = 42, n_boot: int = 500, champion_dir=None):
    """Return (report, figures, model, threshold, X_val) for the best trial."""
    data, keys = load_checked_data(data_dir)
    checks_file = Path(data_dir) / "checks.json"
    checks = json.loads(checks_file.read_text()) if checks_file.exists() else None
    data_version = checks["data"].rsplit(":", 1)[-1] if checks else "1"
    X_val, y_val = data["val"]
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    trial = json.loads((model_dir / "params.json").read_text())
    name = trial["model"]
    iteration = models.iteration(name, data_version)
    hp = models.hyperparameters(name, **{k: trial.get(k) for k in models.HGB_DEFAULTS})

    thr = threshold.select_for_model(model, X_val, y_val)
    cand, score, pred = score_model(model, data, keys, thr)

    pers, pers_score, pers_pred = fit_and_score(models.build_model("persistence"), data, keys, 0.5)
    if name == "logreg":
        logreg, lr_score, lr_pred = {"threshold": thr, **cand}, score, pred
    else:
        logreg, lr_score, lr_pred = fit_and_score(models.build_model("logreg", seed), data, keys)

    groups = keys["val"]["deployment_id"]
    ci = evaluate.bootstrap_pr_auc_ci(y_val, score["val"], groups, n_boot=n_boot, seed=seed)
    diff = evaluate.bootstrap_pr_auc_ci(
        y_val, score["val"], groups, baseline=lr_score["val"], n_boot=n_boot, seed=seed
    )
    cand.update({
        "val_pr_auc_ci_low": ci[0], "val_pr_auc_ci_high": ci[1],
        "val_pr_auc_gain_vs_logreg_ci_low": diff[0], "val_pr_auc_gain_vs_logreg_ci_high": diff[1],
        "val_deployments": float(groups.nunique()),
    })
    cand.update(evaluate.behaviour_checks(model, X_val, thr, "val", seed))

    champ = None
    if champion_dir:
        champ, ch_score, ch_pred = rescore_champion(champion_dir, data, keys, X_val.columns)
        gain = evaluate.bootstrap_pr_auc_ci(
            y_val, score["val"], groups, baseline=ch_score["val"], n_boot=n_boot, seed=seed
        )
        cand.update({"val_pr_auc_gain_vs_champion_ci_low": gain[0],
                     "val_pr_auc_gain_vs_champion_ci_high": gain[1]})

    ablation = {}
    if name != "persistence":
        abl, _, _ = fit_and_score(WithoutNow(clone(model)), data, keys)
        keep = ("threshold", "val_onset_pr_auc", "val_f1", "test_onset_pr_auc", "test_f1",
                "test_onset_recall_user_report")
        ablation = {k: abl[k] for k in keep}

    X_test, y_test = data["test"]
    onset = features.onset_mask(X_test)
    label = f"iter{iteration} {name}"
    scores = {"iter0 persistence": pers_score["test"], "iter1 logreg": lr_score["test"]}
    preds = {"iter0 persistence": pers_pred["test"], "iter1 logreg": lr_pred["test"]}
    if champ:
        scores["champion (production)"] = ch_score["test"]
        preds["champion (production)"] = ch_pred["test"]
    scores[label] = score["test"]
    preds[label] = pred["test"]
    figures = {
        "test_confusion_matrix": evaluate.plot_confusion(y_test, pred["test"], f"{label} (test)"),
        "test_roc_pr": evaluate.plot_roc_pr(y_test, score["test"], f"{label} (test)", name),
        "compare_test_confusion": evaluate.plot_confusion_grid(
            y_test, preds, "Test hours, each model at its own threshold"
        ),
        "compare_test_roc_pr": evaluate.plot_roc_pr_comparison(y_test, scores, "test, all hours"),
        "compare_test_onset_roc_pr": evaluate.plot_roc_pr_comparison(
            y_test[onset], {k: v[onset] for k, v in scores.items()}, "test, onset hours"
        ),
    }

    report = {
        "candidate": {
            "model": name,
            "iteration": iteration,
            "data": checks["data"] if checks else None,
            "threshold": thr,
            "threshold_rule": "max F1 on val onset hours",
            "hyperparameters": hp,
            "seed": trial.get("seed", seed),
        },
        "metrics": cand,
        "baselines": {"persistence": {"threshold": 0.5, **pers}, "logreg": logreg},
        "ablation_no_incident_now": ablation,
        "data_checks": checks,
    }
    if champ:
        report["champion"] = champ
    return report, figures, model, thr, X_val


def finite(d: dict, prefix: str = "") -> dict:
    return {
        f"{prefix}{k}": float(v) for k, v in d.items()
        if isinstance(v, int | float) and math.isfinite(v)
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="checked data from the validate step")
    p.add_argument("--model_dir", required=True, help="model_output of the best sweep trial")
    p.add_argument("--out", required=True)
    p.add_argument("--champion", help="production model (MLflow pyfunc) to re-score on this data")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    import mlflow

    from aiops import pyfunc

    report, figures, model, thr, X_val = assess(args.data, args.model_dir, args.seed,
                                                champion_dir=args.champion)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pyfunc.save(out / "model", model, thr, list(X_val.columns), X_val.head(5))
    report["metrics"].update(serving_checks(out / "model", model, X_val, args.seed))
    (out / "report.json").write_text(json.dumps(report, indent=2))

    cand = report["candidate"]
    with mlflow.start_run():
        mlflow.set_tags({"model": cand["model"], "iteration": cand["iteration"], "step": "assess"})
        mlflow.log_params({"model": cand["model"], "threshold": thr, **cand["hyperparameters"]})
        mlflow.log_metrics(finite(report["metrics"]))
        for base, values in report["baselines"].items():
            mlflow.log_metrics(finite(values, f"{base}_"))
        mlflow.log_metrics(finite(report["ablation_no_incident_now"], "ablation_"))
        if "champion" in report:
            ch = report["champion"]
            mlflow.log_metrics(finite({"threshold": ch["threshold"], **ch["metrics"]},
                                      "champion_"))
        for fig_name, fig in figures.items():
            mlflow.log_figure(fig, f"figures/{fig_name}.png")
        mlflow.log_dict(report, "report.json")

    m = report["metrics"]
    keys = ("val_onset_pr_auc", "val_pr_auc", "val_pr_auc_gain_vs_logreg_ci_low",
            "test_onset_pr_auc", "test_f1", "test_onset_recall_user_report",
            "serving_latency_p95_ms")
    print(json.dumps({"threshold": thr, **{k: round(m[k], 4) for k in keys}}, indent=2))


if __name__ == "__main__":
    main()
