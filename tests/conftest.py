"""Synthetic stand-in for the CW1 data folder (the real data is not in git).

Five deployments, each an hourly sequence running through train -> val -> test, so
deployment-level bootstrap and next-hour detection method behave as on the real data.
"""

import numpy as np
import pandas as pd
import pytest

from aiops.features import DETECTION_COL, NOW_COL, TARGET

SIZES = {"train": 400, "val": 150, "test": 150}
DEPLOYMENTS = 5
METHODS = np.array(["user_report", "alerting", "dashboard"])


def _deployment(rng, hours):
    now = np.zeros(hours, dtype=int)
    y = np.zeros(hours, dtype=int)
    signal = rng.normal(size=hours)
    now[0] = rng.integers(0, 2)
    for t in range(hours):
        # Next-hour incident depends on the current state AND a monitoring signal,
        # so a real model can warn on onset rows where persistence cannot.
        prob = 1 / (1 + np.exp(-(2.5 * now[t] + 2.0 * signal[t] - 1.0)))
        y[t] = rng.random() < prob
        if t + 1 < hours:
            now[t + 1] = y[t]
    method = np.where(now == 1, rng.choice(METHODS, hours), "none")
    return now, y, signal, method


def _frames(rng):
    per_dep = {s: n // DEPLOYMENTS for s, n in SIZES.items()}
    hours = sum(per_dep.values())
    start = pd.Timestamp("2024-01-01")
    model_ready = {s: [] for s in SIZES}
    keys = {s: [] for s in SIZES}
    for d in range(DEPLOYMENTS):
        now, y, signal, method = _deployment(rng, hours)
        offset = 0
        for split, n in per_dep.items():
            sl = slice(offset, offset + n)
            model_ready[split].append(pd.DataFrame({
                NOW_COL: now[sl],
                "log_std__error_rate": signal[sl],
                "log_std__p95_latency_ms": rng.normal(size=n),
                "minmax__cpu": rng.random(n),
                "ohe__project_fraud_detection": rng.integers(0, 2, n).astype(float),
                TARGET: y[sl],
            }))
            keys[split].append(pd.DataFrame({
                "timestamp": pd.date_range(start + pd.Timedelta(hours=offset), periods=n,
                                           freq="h"),
                "project": rng.choice(["fraud_detection", "rag_qa_service"], n),
                "environment": "prod",
                "deployment_id": f"dep-{d}",
                "incident_now": now[sl],
                DETECTION_COL: method[sl],
                TARGET: y[sl].astype(float),
                "split": split,
            }))
            offset += n
    return ({s: pd.concat(v, ignore_index=True) for s, v in model_ready.items()},
            {s: pd.concat(v, ignore_index=True) for s, v in keys.items()})


@pytest.fixture
def data_dir(tmp_path):
    model_ready, keys = _frames(np.random.default_rng(0))
    for split, frame in model_ready.items():
        frame.to_csv(tmp_path / f"model_ready_{split}.csv", index=False)
    abt = pd.concat(keys.values(), ignore_index=True)
    # CW1 dropped rows with a null target; put one inside 'val' to prove we skip it.
    null_row = abt.iloc[[450]].assign(**{TARGET: np.nan})
    abt = pd.concat([abt.iloc[:450], null_row, abt.iloc[450:]], ignore_index=True)
    abt.to_csv(tmp_path / "abt_clean.csv", index=False)
    return tmp_path
