"""The deployable artefact: model + alert threshold + feature order as one MLflow pyfunc.

Input: a DataFrame with the 87 model-ready feature columns (CW1 preprocessing is
applied upstream; the bundle's md5 is in the data manifest and the model tags).
Output: probability of an incident in the next hour and the 0/1 alert.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd
from mlflow.models import infer_signature

# Same pins as environments/conda.yml, so serving loads the model exactly as trained.
PIP_REQUIREMENTS = [
    "mlflow-skinny==2.22.5",
    "numpy==2.2.6",
    "pandas==2.2.2",
    "scipy==1.15.3",
    "scikit-learn==1.6.1",
]


class EarlyWarningModel(mlflow.pyfunc.PythonModel):
    def __getstate__(self):
        # The fitted model is an artifact loaded in load_context; don't pickle a second copy.
        return {}

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])
        meta = json.loads(Path(context.artifacts["meta"]).read_text())
        self.threshold = float(meta["threshold"])
        self.features = list(meta["features"])

    def predict(self, context, model_input, params=None):
        X = model_input[self.features].astype(float)
        p = self.model.predict_proba(X)[:, 1]
        return pd.DataFrame({"probability": p, "alert": (p >= self.threshold).astype(int)})


def load_fitted(root) -> tuple[object, float, list[str]]:
    """(fitted model, threshold, features) from a saved or downloaded pyfunc.

    `az ml model download` nests the model folder, so MLmodel is searched for below root.
    """
    found = sorted(Path(root).rglob("MLmodel"))
    if not found:
        raise FileNotFoundError(f"no MLmodel under {root}")
    artifacts = found[0].parent / "artifacts"
    meta = json.loads((artifacts / "meta.json").read_text())
    return joblib.load(artifacts / "model.joblib"), float(meta["threshold"]), list(meta["features"])


def save(path, model, threshold: float, feature_names: list[str], example: pd.DataFrame) -> None:
    """Write the pyfunc to `path` (replaced if it exists, e.g. on a job retry)."""
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    # All-float signature: clients may send 1 or 1.0 for the same column.
    example = example[feature_names].astype(float)
    proba = model.predict_proba(example)[:, 1]
    output = pd.DataFrame({"probability": proba, "alert": (proba >= threshold).astype(int)})
    meta = {"threshold": threshold, "features": feature_names}
    with tempfile.TemporaryDirectory() as tmp:
        files = {"model": Path(tmp) / "model.joblib", "meta": Path(tmp) / "meta.json"}
        joblib.dump(model, files["model"])
        files["meta"].write_text(json.dumps(meta, indent=2))
        mlflow.pyfunc.save_model(
            path=str(path),
            python_model=EarlyWarningModel(),
            artifacts={k: str(v) for k, v in files.items()},
            code_paths=[str(Path(__file__).parent)],  # ships the aiops package with the model
            signature=infer_signature(example, output),
            input_example=example.head(2),
            pip_requirements=PIP_REQUIREMENTS,
            metadata={"threshold": threshold},
        )
