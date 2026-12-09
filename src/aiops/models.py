"""Candidate models for the pipeline iterations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from aiops.features import NOW_COL

MODEL_NAMES = ("persistence", "logreg", "hgb")
ITERATION = {"persistence": 0, "logreg": 1, "hgb": 2}
RETRAIN_ITERATION = 3  # hgb retrained on data v2 after the drift monitor fired (plan 4.4)
# CW1 used HistGradientBoosting with max_iter=200; the sweep varies all four.
HGB_DEFAULTS = {"learning_rate": 0.1, "max_depth": 0, "max_iter": 200, "l2_regularization": 0.0}


class PersistenceModel:
    """Iter 0 floor: predict that the next hour looks like this hour."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistenceModel:
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = X[NOW_COL].astype(float).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[NOW_COL].astype(int).to_numpy()


def iteration(name: str, data_version: str | int = 1) -> int:
    if name == "hgb" and int(data_version) > 1:
        return RETRAIN_ITERATION
    return ITERATION[name]


def hyperparameters(name: str, **hp) -> dict:
    """The hyperparameters a model really uses (persistence and logreg use none)."""
    if name != "hgb":
        return {}
    unknown = set(hp) - set(HGB_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown hyperparameters {sorted(unknown)}")
    return {**HGB_DEFAULTS, **{k: v for k, v in hp.items() if v is not None}}


def build_model(name: str, seed: int = 42, **hp):
    if name == "persistence":
        return PersistenceModel()
    if name == "logreg":
        # CW1 features are already scaled/encoded, so no extra preprocessing here.
        return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "hgb":
        p = hyperparameters(name, **hp)
        return HistGradientBoostingClassifier(
            learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]) or None,  # 0 = no limit (the sweep needs a number)
            max_iter=int(p["max_iter"]),
            l2_regularization=float(p["l2_regularization"]),
            early_stopping=False,  # fixed tree count, so max_iter means what the sweep says
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
