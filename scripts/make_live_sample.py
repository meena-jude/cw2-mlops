"""Build the labelled live sample that cd-deploy sends to every endpoint it tests.

Draws a fixed-seed, stratified set of test rows so the live test covers the cases
that matter for early warning, and records the registered model's own outputs so
the endpoint can be checked for exact parity:

  ur_onset   next-hour incident first reported by a user (the KPI case)
  onset      other next-hour incidents with nothing open now
  ongoing    incident open now and still open next hour
  negative   no incident next hour

    python scripts/make_live_sample.py --data <model-ready folder> --model <model dir>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from aiops.features import NEXT_DETECTION_COL, load_keys, load_split, onset_mask

QUOTAS = {"ur_onset": 50, "onset": 50, "ongoing": 50, "negative": 100}


def strata(X: pd.DataFrame, y: pd.Series, next_method: pd.Series) -> pd.Series:
    onset = onset_mask(X)
    user = (next_method == "user_report").to_numpy()
    pos = (y == 1).to_numpy()
    out = np.select(
        [pos & onset & user, pos & onset, pos],
        ["ur_onset", "onset", "ongoing"],
        default="negative",
    )
    return pd.Series(out, index=X.index)


def pick(labels: pd.Series, quotas: dict[str, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for name, n in quotas.items():
        idx = labels.index[labels == name].to_numpy()
        chosen.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return np.sort(np.concatenate(chosen))


def find_mlmodel(root: str | os.PathLike) -> str:
    for dirpath, _, filenames in os.walk(root):
        if "MLmodel" in filenames:
            return dirpath
    raise FileNotFoundError(f"no MLmodel under {root}")


def build(data_dir, model_dir, seed: int = 774, quotas=QUOTAS) -> dict:
    import mlflow.pyfunc

    X, y = load_split(data_dir, "test")
    keys = load_keys(data_dir, "test")
    labels = strata(X, y, keys[NEXT_DETECTION_COL])
    rows = pick(labels, quotas, seed)

    model = mlflow.pyfunc.load_model(find_mlmodel(model_dir))
    features = list(model.unwrap_python_model().features)
    sample = X.loc[rows, features]
    pred = model.predict(sample)
    return {
        "seed": seed,
        "source": "model_ready_test.csv",
        "columns": features,
        "data": sample.to_numpy(dtype=float).tolist(),
        "row": [int(r) for r in rows],
        "label": [int(v) for v in y.loc[rows]],
        "stratum": labels.loc[rows].tolist(),
        "expected_probability": [float(p) for p in pred["probability"]],
        "expected_alert": [int(a) for a in pred["alert"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=774)
    ap.add_argument("--out", default="live_sample.json")
    args = ap.parse_args()
    sample = build(args.data, args.model, args.seed)
    Path(args.out).write_text(json.dumps(sample))
    counts = pd.Series(sample["stratum"]).value_counts().to_dict()
    print(f"wrote {len(sample['row'])} rows to {args.out}: {counts}")


if __name__ == "__main__":
    main()
