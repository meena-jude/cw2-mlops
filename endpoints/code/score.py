"""Azure ML online scoring script (also run locally with azmlinfsrv in cd-deploy's dev job).

run() is undecorated, so the server passes the raw body as a string; contract.parse
validates it and any client error is returned as HTTP 400 with a JSON message.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlflow.pyfunc  # noqa: E402
from azureml_inference_server_http.api.aml_response import AMLResponse  # noqa: E402

import contract  # noqa: E402

MODEL = None
INFO = {}


def init():
    global MODEL, INFO
    root = os.environ["AZUREML_MODEL_DIR"]
    MODEL = mlflow.pyfunc.load_model(contract.find_model_dir(root))
    inner = MODEL.unwrap_python_model()
    name, version = contract.model_identity(root)
    INFO = {
        "model": name,
        "version": version,
        "threshold": float(inner.threshold),
        "features": list(inner.features),
    }
    print(f"loaded {name}:{version} threshold={INFO['threshold']:.4f}", flush=True)


def run(raw_data):
    start = time.perf_counter()
    try:
        X = contract.parse(raw_data, INFO["features"])
    except contract.BadRequest as err:
        return AMLResponse({"error": str(err)}, 400, json_str=True)
    pred = MODEL.predict(X)
    body = contract.respond(pred, INFO["threshold"], INFO["model"], INFO["version"])
    # One JSON line per request in the container log (az ml online-deployment get-logs).
    ms = round((time.perf_counter() - start) * 1000, 2)
    print(json.dumps({"rows": len(X), "alerts": int(pred["alert"].sum()), "ms": ms}), flush=True)
    return body
