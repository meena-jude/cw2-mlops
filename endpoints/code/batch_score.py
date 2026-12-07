"""Azure ML batch scoring script: one model-ready CSV per mini-batch.

Writes <file>_scored.csv (row, probability, alert and the label when present) into
AZUREML_BI_OUTPUT_PATH. Other files in the data asset (raw ABT, bundle, logs) are skipped.
"""

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlflow.pyfunc  # noqa: E402
import pandas as pd  # noqa: E402

import contract  # noqa: E402

LABEL = "incident_next_1h"
log = logging.getLogger("aiops-batch")
MODEL = None
FEATURES: list[str] = []
OUTPUT = Path(".")


def init():
    global MODEL, FEATURES, OUTPUT
    MODEL = mlflow.pyfunc.load_model(contract.find_model_dir(os.environ["AZUREML_MODEL_DIR"]))
    FEATURES = list(MODEL.unwrap_python_model().features)
    OUTPUT = Path(os.environ["AZUREML_BI_OUTPUT_PATH"])
    OUTPUT.mkdir(parents=True, exist_ok=True)


def score_file(path: Path) -> str:
    if not (path.name.startswith("model_ready_") and path.suffix == ".csv"):
        return f"{path.name}: skipped"
    start = time.perf_counter()
    df = pd.read_csv(path)
    pred = MODEL.predict(df[FEATURES])
    out = pd.DataFrame({"row": range(len(df))})
    out["probability"] = pred["probability"].to_numpy()
    out["alert"] = pred["alert"].to_numpy()
    if LABEL in df.columns:
        out[LABEL] = df[LABEL].to_numpy()
    # Each executor writes its own file, so parallel mini-batches never collide.
    out.to_csv(OUTPUT / f"{path.stem}_scored.csv", index=False)
    secs = time.perf_counter() - start
    log.info("%s: %d rows in %.2fs", path.name, len(df), secs)
    return f"{path.name}: {len(df)} rows, {int(out['alert'].sum())} alerts, {secs:.2f}s"


def run(mini_batch):
    return [score_file(Path(p)) for p in mini_batch]
