"""Metrics and diagnostic figures shared by training and the regression gate."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from aiops.features import DETECTION_METHODS

LATENCY_COLS = ("log_std__p50_latency_ms", "log_std__p95_latency_ms", "log_std__p99_latency_ms")
ERROR_COLS = ("log_std__error_rate", "log_std__error_requests", "log_std__error_rate_roll3_mean")


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": float(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if both_classes else float("nan"),
        "pr_auc": average_precision_score(y_true, y_score) if both_classes else float("nan"),
        "brier": brier_score_loss(y_true, y_score),
    }


def evaluate_split(y_true, y_score, onset, threshold: float, prefix: str) -> dict[str, float]:
    """All metrics, plus the same metrics on onset rows (no incident right now)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    onset = np.asarray(onset, dtype=bool)
    out = {f"{prefix}_{k}": v for k, v in compute_metrics(y_true, y_score, threshold).items()}
    onset_metrics = compute_metrics(y_true[onset], y_score[onset], threshold)
    out.update({f"{prefix}_onset_{k}": v for k, v in onset_metrics.items()})
    return out


def slice_recall(y_true, y_pred, groups, prefix: str) -> dict[str, float]:
    """Recall per group (for example per project); feeds the 'no silent failure' rule."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[f"{prefix}_recall_{g}"] = recall_score(y_true[m], y_pred[m], zero_division=0)
    return out


def catch_rate_by_method(y_true, y_pred, onset, method, prefix: str) -> dict[str, float]:
    """Early-warning catch rate: share of onset positives flagged, by how the incident
    was detected. The headline is user_report (incidents users had to report)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    onset = np.asarray(onset, dtype=bool)
    method = np.asarray(method, dtype=object)
    out = {}
    for m in DETECTION_METHODS:
        hit = onset & (y_true == 1) & (method == m)
        n = int(hit.sum())
        out[f"{prefix}_onset_positives_{m}"] = float(n)
        out[f"{prefix}_onset_recall_{m}"] = float(y_pred[hit].mean()) if n else float("nan")
    return out


def bootstrap_pr_auc_ci(
    y_true, y_score, groups=None, baseline=None, n_boot: int = 500, seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) CI for PR-AUC, or for PR-AUC(model) - PR-AUC(baseline)
    when baseline scores are given (paired: both are scored on the same resample).

    With groups (deployment ids) whole deployments are resampled, because hours
    of the same deployment are correlated and row resampling would be too optimistic.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    base = None if baseline is None else np.asarray(baseline, dtype=float)
    if groups is None:
        blocks = [np.array([i]) for i in range(len(y_true))]
    else:
        groups = np.asarray(groups)
        blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        if y_true[idx].min() != y_true[idx].max():
            value = average_precision_score(y_true[idx], y_score[idx])
            if base is not None:
                value -= average_precision_score(y_true[idx], base[idx])
            values.append(value)
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def behaviour_checks(model, X, threshold: float, prefix: str, seed: int = 42) -> dict:
    """CheckList-style behaviour tests (Ribeiro et al., 2020) on the given rows.

    invariance: tiny latency noise (0.01 SD) should almost never flip an alert;
    direction: +1 SD latency or error rate should not lower the average risk.
    NaN means the columns are missing, which the gate treats as a failure.
    """
    base = model.predict_proba(X)[:, 1]
    rng = np.random.default_rng(seed)
    out = {}
    lat = [c for c in LATENCY_COLS if c in X.columns]
    err = [c for c in ERROR_COLS if c in X.columns]
    flip = float("nan")
    if lat:
        noisy = X.copy()
        noisy[lat] = noisy[lat] + rng.normal(0, 0.01, (len(X), len(lat)))
        noisy_alert = model.predict_proba(noisy)[:, 1] >= threshold
        flip = float(np.mean(noisy_alert != (base >= threshold)))
    out[f"{prefix}_behaviour_noise_flip_rate"] = flip
    for name, cols in (("latency", lat), ("error_rate", err)):
        change = float("nan")
        if cols:
            worse = X.copy()
            worse[cols] = worse[cols] + 1.0
            change = float(model.predict_proba(worse)[:, 1].mean() - base.mean())
        out[f"{prefix}_behaviour_{name}_up_risk_change"] = change
    return out


def plot_confusion(y_true, y_pred, title: str) -> Figure:
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["no incident", "incident"], ax=ax
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_confusion_grid(y_true, preds: dict, title: str) -> Figure:
    """Confusion matrices of several models side by side (same rows, own thresholds)."""
    fig = Figure(figsize=(4 * len(preds), 3.8))
    axes = np.atleast_1d(fig.subplots(1, len(preds)))
    for ax, (name, pred) in zip(axes, preds.items(), strict=True):
        ConfusionMatrixDisplay.from_predictions(
            y_true, pred, labels=[0, 1], display_labels=["no inc.", "incident"],
            ax=ax, colorbar=False,
        )
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_roc_pr(y_true, y_score, title: str, label: str = "model") -> Figure:
    fig = Figure(figsize=(9, 4))
    ax_roc, ax_pr = fig.subplots(1, 2)
    RocCurveDisplay.from_predictions(y_true, y_score, name=label, ax=ax_roc)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey")
    PrecisionRecallDisplay.from_predictions(y_true, y_score, name=label, ax=ax_pr)
    ax_roc.set_title(f"ROC - {title}")
    ax_pr.set_title(f"PR - {title}")
    fig.tight_layout()
    return fig


def plot_roc_pr_comparison(y_true, scores: dict, title: str) -> Figure:
    """ROC and PR curves of every model on the same rows (iteration-comparison slide)."""
    fig = Figure(figsize=(10, 4.5))
    ax_roc, ax_pr = fig.subplots(1, 2)
    for name, score in scores.items():
        RocCurveDisplay.from_predictions(y_true, score, name=name, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_true, score, name=name, ax=ax_pr)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax_roc.set_title(f"ROC - {title}")
    ax_pr.set_title(f"PR - {title}")
    fig.tight_layout()
    return fig
