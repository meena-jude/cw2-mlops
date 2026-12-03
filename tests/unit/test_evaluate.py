import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from aiops import evaluate


def test_perfect_scores_give_perfect_metrics():
    m = evaluate.compute_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["recall"] == m["precision"] == m["roc_auc"] == m["pr_auc"] == 1.0


def test_persistence_cannot_warn_on_onset_rows():
    # Onset rows have incident_now == 0, so persistence scores them all 0.
    y = np.array([1, 0, 1, 0, 1])
    now = np.array([1, 1, 0, 0, 0])
    out = evaluate.evaluate_split(y, now.astype(float), now == 0, threshold=0.5, prefix="test")
    assert out["test_onset_recall"] == 0.0
    assert out["test_onset_roc_auc"] == 0.5


def test_single_class_subset_gives_nan_auc_not_error():
    m = evaluate.compute_metrics([1, 1, 1], [0.2, 0.6, 0.9])
    assert math.isnan(m["roc_auc"])
    assert m["recall"] == 2 / 3


def test_slice_recall_per_project():
    out = evaluate.slice_recall([1, 1, 1, 1], [1, 0, 1, 1], ["a", "a", "b", "b"], "val")
    assert out == {"val_recall_a": 0.5, "val_recall_b": 1.0}


def test_figures_are_built_without_a_display():
    y, score = [0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6]
    assert len(evaluate.plot_confusion(y, [0, 1, 0, 1], "t").axes) == 2  # matrix + colour bar
    assert len(evaluate.plot_roc_pr(y, score, "t").axes) == 2
    preds = {"a": [0, 1, 0, 1], "b": [1, 1, 0, 0], "c": [0, 0, 0, 1]}
    assert len(evaluate.plot_confusion_grid(y, preds, "t").axes) == 3
    curves = evaluate.plot_roc_pr_comparison(y, {"a": score, "b": [0.5, 0.4, 0.3, 0.2]}, "t")
    assert len(curves.axes[1].get_legend().get_texts()) == 2


def test_catch_rate_counts_onset_positives_by_detection_method():
    y = [1, 1, 1, 1, 0]
    pred = [1, 0, 1, 1, 1]
    onset = [True, True, True, False, True]  # row 4 already has an incident: not early warning
    method = ["user_report", "user_report", "alerting", "user_report", "none"]
    out = evaluate.catch_rate_by_method(y, pred, onset, method, "test")
    assert out["test_onset_positives_user_report"] == 2
    assert out["test_onset_recall_user_report"] == 0.5
    assert out["test_onset_recall_alerting"] == 1.0
    assert math.isnan(out["test_onset_recall_dashboard"])


def test_paired_bootstrap_gain_is_zero_against_itself_and_positive_against_noise():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    good = y + rng.normal(0, 0.5, 300)
    groups = np.repeat(np.arange(10), 30)
    same = evaluate.bootstrap_pr_auc_ci(y, good, groups, baseline=good, n_boot=50)
    assert same == (0.0, 0.0)
    low, _ = evaluate.bootstrap_pr_auc_ci(y, good, groups, baseline=rng.random(300), n_boot=50)
    assert low > 0
    low, high = evaluate.bootstrap_pr_auc_ci(y, good, groups, n_boot=50)
    assert low <= average_precision_score(y, good) <= high


class _RiskModel:
    """Risk rises with latency and error rate (what an incident model should learn)."""

    def predict_proba(self, X):
        cols = [c for c in ("log_std__p95_latency_ms", "log_std__error_rate") if c in X]
        p = 1 / (1 + np.exp(-X[cols].sum(axis=1).to_numpy()))
        return np.column_stack([1 - p, p])


def test_behaviour_checks_measure_direction_and_flag_missing_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"log_std__p95_latency_ms": rng.normal(size=200),
                      "log_std__error_rate": rng.normal(size=200)})
    out = evaluate.behaviour_checks(_RiskModel(), X, 0.5, "val")
    assert out["val_behaviour_noise_flip_rate"] < 0.05
    assert out["val_behaviour_latency_up_risk_change"] > 0
    assert out["val_behaviour_error_rate_up_risk_change"] > 0
    missing = evaluate.behaviour_checks(_RiskModel(), X[["log_std__error_rate"]], 0.5, "val")
    assert math.isnan(missing["val_behaviour_noise_flip_rate"])  # the gate fails NaN
