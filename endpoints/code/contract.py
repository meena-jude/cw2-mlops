"""Request/response contract of the online endpoint.

Kept free of Azure imports so CI can unit-test it; score.py wraps it for the
Azure ML inference server.

Request:  {"input_data": {"columns": [...], "data": [[...], ...]}}   (split, as in Studio)
      or  {"input_data": [{"<feature>": value, ...}, ...]}            (records)
Extra columns are ignored, so a row may carry ids or a label. All 87 model-ready
features must be present as finite numbers.
Response: {"model", "version", "threshold", "predictions": [{"probability", "alert"}]}
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

MAX_ROWS = 1000


class BadRequest(ValueError):
    """Client error: the endpoint answers 400 with this message."""


def _is_number(value) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def parse(body: str, features: list[str]) -> pd.DataFrame:
    """Turn a request body into a float DataFrame with exactly `features`, in order."""
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        raise BadRequest("request body must be JSON") from None
    if not isinstance(payload, dict) or "input_data" not in payload:
        raise BadRequest('expected a JSON object with an "input_data" key')
    data = payload["input_data"]

    if isinstance(data, dict):
        columns, rows = data.get("columns"), data.get("data")
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise BadRequest('split input needs "columns" and "data" lists')
        if any(not isinstance(r, list) or len(r) != len(columns) for r in rows):
            raise BadRequest("every row in data must have one value per column")
    elif isinstance(data, list):
        if any(not isinstance(r, dict) for r in data):
            raise BadRequest("records input must be a list of objects")
        rows, columns = data, None
    else:
        raise BadRequest("input_data must be an object (split) or a list (records)")

    if not rows:
        raise BadRequest("input_data has no rows")
    if len(rows) > MAX_ROWS:
        raise BadRequest(f"too many rows: {len(rows)} (max {MAX_ROWS} per request)")

    frame = pd.DataFrame(rows, columns=columns) if columns is not None else pd.DataFrame(rows)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise BadRequest(f"missing {len(missing)} feature column(s), e.g. {missing[:3]}")

    values = frame[features].to_numpy(dtype=object)
    ok = np.vectorize(_is_number, otypes=[bool])(values)
    if not ok.all():
        row, col = np.argwhere(~ok)[0]
        raise BadRequest(f"row {row}, column {features[col]}: value must be a finite number")
    return pd.DataFrame(values.astype(float), columns=features)


def respond(pred: pd.DataFrame, threshold: float, model: str, version: str) -> dict:
    return {
        "model": model,
        "version": version,
        "threshold": threshold,
        "predictions": [
            {"probability": float(p), "alert": int(a)}
            for p, a in zip(pred["probability"], pred["alert"], strict=True)
        ],
    }


def find_model_dir(root: str | os.PathLike) -> str:
    """The registered model may sit in a sub-folder of AZUREML_MODEL_DIR; find its MLmodel."""
    for dirpath, _, filenames in os.walk(root):
        if "MLmodel" in filenames:
            return dirpath
    raise FileNotFoundError(f"no MLmodel file under {root}")


def model_identity(root: str | os.PathLike) -> tuple[str, str]:
    """Name and version from .../azureml-models/<name>/<version>; env vars override (local runs)."""
    path = Path(root)
    name, version = path.parent.name, path.name
    if not version.isdigit():
        name, version = path.name, "local"
    return os.environ.get("MODEL_NAME", name), os.environ.get("MODEL_VERSION", version)
