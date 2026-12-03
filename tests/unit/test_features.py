import numpy as np
import pandas as pd
import pytest

from aiops import features
from aiops.features import DETECTION_COL, NEXT_DETECTION_COL, TARGET


def test_next_detection_method_comes_from_the_next_hour_of_the_same_deployment(tmp_path):
    t, h = pd.Timestamp("2024-01-01"), pd.Timedelta(hours=1)
    pd.DataFrame({
        "timestamp": [t, t + h, t + 2 * h, t + 4 * h, t, t + h],
        "project": "p",
        "environment": "prod",
        "deployment_id": ["a", "a", "a", "a", "b", "b"],
        "incident_now": [0, 1, 1, 1, 0, 1],
        DETECTION_COL: ["none", "user_report", "alerting", "dashboard", "none", "alerting"],
        TARGET: [1, 1, np.nan, 0, 1, 0],  # a@2h has a null target: dropped, but still "next"
        "split": "val",
    }).to_csv(tmp_path / "abt_clean.csv", index=False)
    keys = features.load_keys(tmp_path, "val")
    # a@4h follows a 2-hour gap and b@1h is the last hour: no next hour to report.
    assert keys[NEXT_DETECTION_COL].fillna("-").tolist() == [
        "user_report", "alerting", "-", "alerting", "-"
    ]


def test_load_split_separates_target(data_dir):
    X, y = features.load_split(data_dir, "train")
    assert TARGET not in X.columns
    assert len(X) == len(y) == 400
    assert set(y.unique()) <= {0, 1}


def test_keys_skip_null_target_rows_and_align(data_dir):
    X, y = features.load_split(data_dir, "val")
    keys = features.load_keys(data_dir, "val")
    features.check_alignment(keys, X, y)  # fails if the null-target row were kept


def test_alignment_detects_shifted_rows(data_dir):
    X, y = features.load_split(data_dir, "val")
    keys = features.load_keys(data_dir, "val").iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError):
        features.check_alignment(keys, X.iloc[:-1], y.iloc[:-1])


def test_chronological_splits_pass_leakage_check(data_dir):
    keys = {s: features.load_keys(data_dir, s) for s in features.SPLITS}
    features.check_no_leakage(keys)


def test_overlapping_splits_fail_leakage_check(data_dir):
    keys = {s: features.load_keys(data_dir, s) for s in features.SPLITS}
    keys["test"].loc[0, "timestamp"] = keys["val"]["timestamp"].min()
    with pytest.raises(ValueError, match="leakage"):
        features.check_no_leakage(keys)


def test_validate_frame_rejects_bad_data(data_dir):
    X, y = features.load_split(data_dir, "train")
    cols = list(X.columns)
    features.validate_frame(X, y, cols)
    with_null = X.copy()
    with_null.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="nulls"):
        features.validate_frame(with_null, y, cols)
    with pytest.raises(ValueError, match="0/1"):
        features.validate_frame(X, y.replace(1, 2), cols)
    with pytest.raises(ValueError, match="columns"):
        features.validate_frame(X[cols[::-1]], y, cols)
