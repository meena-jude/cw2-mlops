import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from aiops import drift

REFERENCE = {"positive_rate": 0.5, "recall": 0.95, "onset_recall": 0.73}


def window(**overrides):
    w = {"cum_rows": 1000, "cum_shift": 0.02, "cum_shift_ci_low": -0.05,
         "cum_shift_ci_high": 0.09, "cum_recall": 0.95, "cum_onset_recall": 0.72}
    return {**w, **overrides}


def test_psi_is_zero_for_the_same_data_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=5000))
    kind, edges = drift.bin_edges(ref)
    assert kind == "continuous"
    assert drift.psi(ref, ref, edges) < 1e-6
    assert drift.psi(ref, ref + 1, edges) > drift.PSI_SHIFT
    assert drift.bin_edges(pd.Series([0.0, 1.0] * 50))[0] == "categorical"


def test_only_significant_or_performance_evidence_triggers_a_retrain():
    assert drift.judge(window(), REFERENCE, None) == []
    # a big but noisy shift (CI crosses 0) is not enough
    assert drift.judge(window(cum_shift=0.08), REFERENCE, None) == []
    significant = window(cum_shift=0.08, cum_shift_ci_low=0.01, cum_shift_ci_high=0.15)
    assert drift.judge(significant, REFERENCE, None)[0].startswith("label shift")
    assert drift.judge(window(cum_recall=0.7), REFERENCE, None) == ["recall 0.700 < 0.75"]
    assert drift.judge(window(cum_onset_recall=0.6), REFERENCE, None)[0].startswith("onset")
    assert drift.judge(window(), REFERENCE, 900)[0].startswith("refresh")
    assert drift.judge(window(cum_rows=100, cum_recall=0.1), REFERENCE, 50) == []


def test_rate_shift_ci_resamples_deployments():
    y = np.r_[np.ones(100), np.zeros(100)]
    groups = np.r_[["a"] * 100, ["b"] * 100]
    shift, lo, hi = drift.rate_shift_ci(y, groups, 0.5)
    assert shift == 0
    assert lo < -0.4 and hi > 0.4  # two deployments: almost nothing is known


def test_monitor_cli_writes_the_evidence(data_dir, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    from aiops import models, pyfunc, threshold, train

    for var in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(drift, "FROZEN_FROM", datetime(2024, 1, 6))
    data, _ = train.load_checked_data(data_dir)
    model = models.build_model("hgb", max_iter=30).fit(*data["train"])
    thr = threshold.select_for_model(model, *data["val"])
    X_val = data["val"][0]
    pyfunc.save(tmp_path / "dl" / "aiops-ew" / "model", model, thr, list(X_val.columns),
                X_val.head(2))
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    out = tmp_path / "drift"
    assert drift.main(["--data", str(data_dir), "--model", str(tmp_path / "dl"),
                       "--out", str(out)]) == 0
    report = json.loads((out / "drift.json").read_text())
    assert report["reference"]["threshold"] == pytest.approx(thr)
    assert report["weeks"] and report["control"]
    assert report["frozen_rows_excluded"] > 0
    assert {"weekly.png", "summary.md", "features.csv", "weekly.csv"} <= {
        p.name for p in out.iterdir()}
    assert output.read_text().startswith(f"retrain={str(report['retrain']).lower()}")
