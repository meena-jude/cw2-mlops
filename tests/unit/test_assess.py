"""Pipeline steps 2-3 end to end on synthetic data: trial -> assess -> gate-ready report."""

import json

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

import gate  # noqa: E402
from aiops import assess, train  # noqa: E402
from aiops.features import TARGET  # noqa: E402


def test_assess_builds_a_gate_ready_candidate_and_servable_model(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    trial, cand = tmp_path / "trial", tmp_path / "cand"
    train.main(["--data", str(data_dir), "--model", "hgb", "--splits", "val",
                "--max_iter", "50", "--out", str(trial)])
    assess.main(["--data", str(data_dir), "--model_dir", str(trial), "--out", str(cand)])

    report = json.loads((cand / "report.json").read_text())
    assert report["metrics"]["val_deployments"] == 5
    assert report["metrics"]["serving_parity_max_abs_diff"] <= gate.MAX_PARITY_DIFF
    assert set(report["baselines"]) == {"persistence", "logreg"}
    assert "test_onset_pr_auc" in report["ablation_no_incident_now"]
    assert len(gate.run_gate(report, [])["rules"]) == 12  # every rule finds its evidence

    served = mlflow.pyfunc.load_model(str(cand / "model"))
    X = pd.read_csv(data_dir / "model_ready_test.csv").drop(columns=TARGET).head(3)
    out = served.predict(X)
    assert list(out.columns) == ["probability", "alert"]
    expected = (out["probability"] >= report["candidate"]["threshold"]).tolist()
    assert out["alert"].tolist() == expected
    with pytest.raises(mlflow.exceptions.MlflowException):  # schema: a missing feature is rejected
        served.predict(X.drop(columns="minmax__cpu"))


def test_champion_is_rescored_with_the_same_threshold_rule(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    trial = tmp_path / "trial"
    train.main(["--data", str(data_dir), "--model", "hgb", "--splits", "val",
                "--max_iter", "50", "--out", str(trial)])
    assess.main(["--data", str(data_dir), "--model_dir", str(trial), "--out", str(tmp_path / "a")])
    # The same model as its own champion: identical scores, threshold and zero gain.
    assess.main(["--data", str(data_dir), "--model_dir", str(trial), "--out", str(tmp_path / "b"),
                 "--champion", str(tmp_path / "a")])

    report = json.loads((tmp_path / "b" / "report.json").read_text())
    champ, m = report["champion"], report["metrics"]
    assert champ["threshold"] == report["candidate"]["threshold"]
    assert champ["metrics"]["val_pr_auc"] == m["val_pr_auc"]
    assert m["val_pr_auc_gain_vs_champion_ci_low"] == m["val_pr_auc_gain_vs_champion_ci_high"] == 0
    registry = [{"version": "1", "tags": {"stage": "production"}}]
    assert gate.run_gate(report, registry)["bar_source"] == "re-scored"
