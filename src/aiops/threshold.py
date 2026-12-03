"""Choose the alert threshold automatically from validation results (plan 4.4, A1)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

from aiops.features import onset_mask


def select_threshold(y_true, y_score) -> float:
    """Return the score threshold with the best F1 on the rows given.

    The pipeline passes validation onset hours (no incident open now), so the
    threshold is tuned for warning about NEW incidents. Test data is never used.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        raise ValueError("need both classes to choose a threshold")
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # The last precision/recall pair has no threshold, so drop it.
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def select_for_model(model, X_val, y_val) -> float:
    """Best-F1 threshold for a fitted model on the validation onset hours."""
    onset = onset_mask(X_val)
    return select_threshold(np.asarray(y_val)[onset], model.predict_proba(X_val[onset])[:, 1])
