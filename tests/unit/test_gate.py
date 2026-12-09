import json

import pytest

import gate

STRONG = {"val_pr_auc": "0.959", "val_onset_f1": "0.517", "val_brier": "0.083"}
WEAK = {"val_pr_auc": "0.90", "val_onset_f1": "0.30", "val_brier": "0.2"}


def make_report(**overrides):
    metrics = {
        "val_onset_pr_auc": 0.46, "val_pr_auc_gain_vs_logreg_ci_low": 0.02, "val_pr_auc": 0.959,
        "val_f1": 0.87, "val_onset_f1": 0.517, "val_brier": 0.083,
        "val_recall_fraud_detection": 0.95, "val_recall_rag_qa_service": 0.97,
        "serving_parity_max_abs_diff": 0.0, "serving_latency_p95_ms": 10.0,
        "val_behaviour_noise_flip_rate": 0.001, "val_behaviour_latency_up_risk_change": 0.1,
        "val_behaviour_error_rate_up_risk_change": 0.02, "test_pr_auc": 0.96, "test_f1": 0.89,
        "test_onset_recall_user_report": 0.773, "test_onset_positives_user_report": 194.0,
    }
    metrics.update(overrides)
    return {
        "candidate": {"model": "hgb", "iteration": 2, "threshold": 0.22,
                      "threshold_rule": "max F1 on val onset hours",
                      "hyperparameters": {"learning_rate": 0.05, "max_depth": 8}},
        "metrics": metrics,
        "baselines": {"persistence": {"val_onset_pr_auc": 0.145, "val_f1": 0.873},
                      "logreg": {"val_pr_auc": 0.928, "val_onset_f1": 0.377, "val_brier": 0.106}},
    }


def test_first_model_is_judged_against_the_logistic_baseline():
    result = gate.run_gate(make_report(), [])
    assert result["passed"]
    assert result["bar"].startswith("logistic")


def test_regression_against_the_latest_champion_is_blocked():
    registry = [
        {"version": "9", "tags": WEAK},
        {"version": "10", "tags": STRONG},  # latest by number, not by string order
    ]
    result = gate.run_gate(make_report(val_pr_auc=0.94, val_onset_f1=0.48), registry)
    assert result["bar"] == "champion v10"
    assert result["failed"] == ["2b", "3b"]


def test_the_production_champion_rescored_on_this_data_is_the_bar():
    registry = [
        {"version": "2", "tags": {**STRONG, "stage": "production"}},
        {"version": "3", "tags": WEAK},  # newer, registered but never deployed
    ]
    assert gate.run_gate(make_report(), registry)["bar"] == "champion v2"

    report = make_report(val_pr_auc=0.94)
    report["champion"] = {"threshold": 0.2, "deployed_threshold": 0.25,
                          "metrics": {"val_pr_auc": 0.93, "val_onset_f1": 0.5,
                                      "val_brier": 0.09}}
    result = gate.run_gate(report, registry)
    assert result["bar"].startswith("champion v2 re-scored")
    assert result["bar_source"] == "re-scored"
    assert result["passed"]  # 0.94 fails the stored tag (0.959) but beats the re-scored 0.93


def test_missing_evidence_fails_instead_of_passing():
    report = make_report(val_behaviour_noise_flip_rate=float("nan"))
    del report["metrics"]["serving_latency_p95_ms"]
    assert gate.run_gate(report, [])["failed"] == ["6b", "7a"]
    with pytest.raises(ValueError, match="no tags"):
        gate.run_gate(make_report(), [{"version": "1", "tags": {}}])


def test_registered_tags_become_the_next_runs_bar(tmp_path, monkeypatch):
    for var in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT"):
        monkeypatch.delenv(var, raising=False)
    manifest = {"name": "aiops-model-ready", "version": "1",
                "files": {"preprocessing_bundle.joblib": {"md5": "abc"}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "registry.json").write_text("[]")
    (tmp_path / "report.json").write_text(json.dumps(make_report()))
    args = [f"--{n}={tmp_path / f'{n}.json'}" for n in ("report", "registry", "manifest")]
    args.append(f"--out={tmp_path / 'gate'}")
    assert gate.main(args) == 0

    lines = (tmp_path / "gate" / "tags.txt").read_text().splitlines()
    tags = dict(line.split("=", 1) for line in lines)
    assert tags["preprocessing_md5"] == "abc"
    (tmp_path / "registry.json").write_text(json.dumps([{"version": "1", "tags": tags}]))
    (tmp_path / "report.json").write_text(json.dumps(make_report(val_onset_f1=0.4)))
    assert gate.main(args) == 1
    assert "FAILED" in (tmp_path / "gate" / "summary.md").read_text()
