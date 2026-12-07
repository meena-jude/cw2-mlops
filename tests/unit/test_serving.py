"""Offline tests for the serving contract and the Phase 3 deploy/test scripts."""

import json

import numpy as np
import pandas as pd
import pytest

from autoscale_from_load import recommend
from batch_check import check
from contract import MAX_ROWS, BadRequest, find_model_dir, model_identity, parse, respond
from live_checks import evaluate
from load_report import summarise
from probe_traffic import verdict

FEATURES = ["a", "b", "pass__incident_now"]


def _split(rows, columns=FEATURES):
    return json.dumps({"input_data": {"columns": columns, "data": rows}})


def test_parse_split_and_records_give_same_frame():
    split = parse(_split([[1, 2.5, 0], [3, 4, 1]]), FEATURES)
    records = parse(
        json.dumps({"input_data": [{"a": 1, "b": 2.5, "pass__incident_now": 0},
                                   {"a": 3, "b": 4, "pass__incident_now": 1}]}),
        FEATURES,
    )
    pd.testing.assert_frame_equal(split, records)
    assert list(split.columns) == FEATURES and (split.dtypes == "float64").all()


def test_parse_reorders_columns_and_ignores_extras():
    body = _split([[0, 9, 2, 1]], ["pass__incident_now", "deployment_id", "b", "a"])
    assert parse(body, FEATURES).iloc[0].tolist() == [1.0, 2.0, 0.0]


@pytest.mark.parametrize(
    "body, message",
    [
        ("{not json", "must be JSON"),
        (json.dumps({"rows": []}), "input_data"),
        (json.dumps({"input_data": 5}), "must be an object"),
        (_split([]), "no rows"),
        (_split([[1, 2]]), "one value per column"),
        (_split([[1, 2]], ["a", "b"]), "missing 1 feature"),
        (_split([[1, None, 0]]), "column b"),
        (_split([[1, "x", 0]]), "column b"),
        (_split([[1, True, 0]]), "column b"),
        (_split([[1, 2, 0]] * (MAX_ROWS + 1)), "too many rows"),
    ],
)
def test_parse_rejects_bad_requests(body, message):
    with pytest.raises(BadRequest, match=message):
        parse(body, FEATURES)


def test_parse_rejects_nan_and_infinity():
    with pytest.raises(BadRequest):
        parse('{"input_data": {"columns": ["a","b","pass__incident_now"], "data": [[1, NaN, 0]]}}',
              FEATURES)


def test_respond_shape():
    pred = pd.DataFrame({"probability": [0.9, 0.1], "alert": [1, 0]})
    body = respond(pred, 0.25, "aiops-ew", "2")
    assert body == {
        "model": "aiops-ew", "version": "2", "threshold": 0.25,
        "predictions": [{"probability": 0.9, "alert": 1}, {"probability": 0.1, "alert": 0}],
    }
    json.dumps(body)


def test_model_dir_and_identity(tmp_path, monkeypatch):
    root = tmp_path / "azureml-models" / "aiops-ew" / "3"
    (root / "model").mkdir(parents=True)
    (root / "model" / "MLmodel").write_text("flavors: {}")
    assert find_model_dir(root) == str(root / "model")
    assert model_identity(root) == ("aiops-ew", "3")
    monkeypatch.setenv("MODEL_VERSION", "9")
    assert model_identity(root) == ("aiops-ew", "9")
    with pytest.raises(FileNotFoundError):
        find_model_dir(tmp_path / "azureml-models" / "aiops-ew" / "missing")


def _live_sample():
    strata = ["ur_onset"] * 10 + ["onset"] * 10 + ["ongoing"] * 10 + ["negative"] * 20
    label = [1] * 30 + [0] * 20
    onset_now = [0] * 20 + [1] * 10 + [0] * 15 + [1] * 5
    return {"stratum": strata, "label": label}, np.array(onset_now)


def test_live_rules_pass_for_a_good_model():
    sample, _ = _live_sample()
    alerts = [1] * 8 + [0] * 2 + [1] * 7 + [0] * 3 + [1] * 10 + [1] * 4 + [0] * 16
    assert all(r["ok"] for r in evaluate(sample, alerts))


def test_live_rules_catch_a_persistence_regression():
    """A model that only alerts when an incident is already open must fail."""
    sample, incident_now = _live_sample()
    failed = {r["rule"] for r in evaluate(sample, incident_now) if not r["ok"]}
    assert {"user-report onset caught", "other onset caught", "overall recall"} <= failed


def _load_csv():
    rows = []
    for users, ms, status in [(1, 40, 200), (5, 60, 200), (50, 900, 429)]:
        for i in range(20):
            rows.append({"elapsed_s": users * 100 + i, "users": users, "ms": ms,
                         "ok": int(status == 200), "status": status})
    return pd.DataFrame(rows)


def test_load_summary_flags_slo_breach():
    s = summarise(_load_csv())
    assert s["users"].tolist() == [1, 5, 50]
    assert s["meets_slo"].tolist() == [True, True, False]
    assert s.loc[2, "http_429"] == 20 and s.loc[2, "error_rate"] == 1.0


def test_autoscale_is_quota_capped_and_says_so():
    report = {"1 instance": summarise(_load_csv()).to_dict(orient="records")}
    report["1 instance"][2]["rps"] = 10 * report["1 instance"][1]["rps"]
    policy = recommend(report, quota_max=2)
    assert policy["min_count"] == 1 and policy["max_count"] == 2
    assert policy["instances_needed"] > 2 and policy["quota_capped"]
    assert "quota" in policy["reason"]
    json.dumps(policy)


def test_batch_check_flags_missing_and_short_files(tmp_path):
    manifest = {"files": {
        "model_ready_val.csv": {"rows": 3},
        "model_ready_test.csv": {"rows": 2},
        "abt_clean.csv": {"rows": 99},
    }}
    pd.DataFrame({"row": [0, 1], "probability": [0.9, 0.1], "alert": [1, 0],
                  "incident_next_1h": [1, 0]}).to_csv(tmp_path / "model_ready_val_scored.csv")
    rows, problems = check(tmp_path, manifest)
    assert rows[0]["recall"] == 1.0 and rows[0]["precision"] == 1.0
    assert any("2 rows, manifest says 3" in p for p in problems)
    assert any("model_ready_test_scored.csv missing" in p for p in problems)


def test_probe_verdict():
    assert verdict({"served": {"v1 (blue)": 180, "v2 (green)": 20}, "errors": {}}, "2")[0]
    assert not verdict({"served": {"v1 (blue)": 200}, "errors": {}}, "2")[0]
    assert not verdict({"served": {"v2": 199}, "errors": {502: 1}}, "2")[0]
