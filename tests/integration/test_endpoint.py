"""Integration tests against a running endpoint (local azmlinfsrv or an Azure slot).

Skipped unless SCORING_URI is set, so plain `pytest` in CI stays offline.
  SCORING_URI    http://127.0.0.1:5001/score or the endpoint's scoring URI
  SCORING_KEY    endpoint key (Azure only)
  DEPLOYMENT     slot to target with the azureml-model-deployment header (e.g. green at 0 %)
  LIVE_SAMPLE    live_sample.json from scripts/make_live_sample.py
  EXPECT_VERSION model version the slot should report
  AUTH_REQUIRED  1 to also check that missing/wrong keys are refused (401/403)
  LIVE_REPORT    optional path for the markdown results table
"""

import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("SCORING_URI"), reason="SCORING_URI not set")

from endpoint_client import from_env, payload, post  # noqa: E402
from live_checks import confusion, evaluate, markdown  # noqa: E402

BATCH = 100


@pytest.fixture(scope="module")
def target():
    return from_env()


@pytest.fixture(scope="module")
def sample():
    with open(os.environ["LIVE_SAMPLE"]) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def scored(target, sample):
    uri, key, slot = target
    probs, alerts = [], []
    for i in range(0, len(sample["data"]), BATCH):
        status, _, body, _ = post(
            uri, payload(sample["columns"], sample["data"][i : i + BATCH]), key, slot, timeout=60
        )
        assert status == 200, body
        probs += [p["probability"] for p in body["predictions"]]
        alerts += [p["alert"] for p in body["predictions"]]
    return np.array(probs), np.array(alerts)


def test_response_contract(target, sample):
    uri, key, slot = target
    status, _, body, _ = post(uri, payload(sample["columns"], sample["data"][:3]), key, slot)
    assert status == 200, body
    assert set(body) == {"model", "version", "threshold", "predictions"}
    assert body["model"] == "aiops-ew"
    if os.environ.get("EXPECT_VERSION"):
        assert body["version"] == os.environ["EXPECT_VERSION"]
    assert 0 < body["threshold"] < 1
    assert len(body["predictions"]) == 3
    for p in body["predictions"]:
        assert 0.0 <= p["probability"] <= 1.0
        assert p["alert"] == int(p["probability"] >= body["threshold"])


def test_records_input_matches_split(target, sample):
    uri, key, slot = target
    cols, rows = sample["columns"], sample["data"][:2]
    _, _, split, _ = post(uri, payload(cols, rows), key, slot)
    records_body = {"input_data": [dict(zip(cols, r, strict=True)) for r in rows]}
    _, _, records, _ = post(uri, records_body, key, slot)
    assert records["predictions"] == split["predictions"]


def test_parity_with_registered_model(scored, sample):
    probs, alerts = scored
    assert np.max(np.abs(probs - np.array(sample["expected_probability"]))) <= 1e-9
    assert (alerts == np.array(sample["expected_alert"])).all()


def test_labelled_live_sample(scored, sample):
    _, alerts = scored
    results = evaluate(sample, alerts)
    if os.environ.get("LIVE_REPORT"):
        slot = os.environ.get("DEPLOYMENT") or "local"
        title = f"Labelled live test ({len(alerts)} test rows, slot {slot})"
        with open(os.environ["LIVE_REPORT"], "w", encoding="utf-8") as fh:
            fh.write(markdown(results, confusion(sample, alerts), title))
    failed = [r["rule"] for r in results if not r["ok"]]
    assert not failed, f"live labelled rules failed: {failed}"


def _bad_bodies(sample):
    cols, row = sample["columns"], sample["data"][0]
    with_null = list(row)
    with_null[3] = None
    return {
        "not_json": "this is not json",
        "no_input_data": {"data": [row]},
        "missing_columns": payload(cols[:10], [row[:10]]),
        "null_value": payload(cols, [with_null]),
        "text_value": payload(cols, [["x"] * len(cols)]),
        "empty": payload(cols, []),
    }


def _model_status(status, headers):
    """Azure surfaces a non-200 from the scoring container as 424 and puts the
    container's own status in ms-azureml-model-error-statuscode; locally it is direct."""
    if status == 424 and "ms-azureml-model-error-statuscode" in headers:
        return int(headers["ms-azureml-model-error-statuscode"])
    return status


@pytest.mark.parametrize(
    "case", ["not_json", "no_input_data", "missing_columns", "null_value", "text_value", "empty"]
)
def test_bad_request_is_400(target, sample, case):
    uri, key, slot = target
    status, headers, body, _ = post(uri, _bad_bodies(sample)[case], key, slot)
    assert _model_status(status, headers) == 400, (status, headers, body)
    if status == 400:
        assert "error" in body


@pytest.mark.skipif(os.environ.get("AUTH_REQUIRED") != "1", reason="local server has no auth")
@pytest.mark.parametrize("key", [None, "wrong-key"])
def test_missing_or_wrong_key_is_401(target, sample, key):
    uri, _, slot = target
    status, _, _, _ = post(uri, payload(sample["columns"], sample["data"][:1]), key, slot)
    # Azure answers 403 when no key is sent and 401 for a wrong key; both refuse the request.
    assert status in (401, 403)
