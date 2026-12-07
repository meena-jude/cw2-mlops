"""Minimal stdlib client for the online endpoint (no extra packages on the runner)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


def post(uri, body, key=None, deployment=None, timeout=15):
    """POST `body` (dict, or str sent as-is). Returns (status, headers, parsed body, ms)."""
    data = body if isinstance(body, str) else json.dumps(body)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if deployment:
        headers["azureml-model-deployment"] = deployment
    req = urllib.request.Request(uri, data=data.encode(), headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, hdrs, raw = resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        status, hdrs, raw = err.code, dict(err.headers), err.read()
    ms = (time.perf_counter() - start) * 1000
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = raw.decode(errors="replace")
    # The server may return the JSON body as a JSON string; unwrap once.
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            pass
    return status, {k.lower(): v for k, v in hdrs.items()}, parsed, ms


def from_env():
    """SCORING_URI (required), SCORING_KEY and DEPLOYMENT (optional) from the environment."""
    return os.environ["SCORING_URI"], os.environ.get("SCORING_KEY"), os.environ.get("DEPLOYMENT")


def payload(columns, rows):
    return {"input_data": {"columns": columns, "data": rows}}
