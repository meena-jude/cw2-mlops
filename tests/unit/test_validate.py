import pandas as pd
import pytest

from aiops import validate
from make_manifest import build_manifest


def test_validate_accepts_matching_data_and_stops_on_a_changed_file(data_dir):
    manifest = build_manifest(data_dir, "aiops-model-ready", "1")
    report = validate.run_checks(data_dir, manifest)
    assert report["rows"] == {"train": 400, "val": 150, "test": 150}
    with open(data_dir / "model_ready_val.csv", "a", encoding="utf-8") as f:
        f.write("0,0,0,0,0,0\n")
    with pytest.raises(ValueError, match="model_ready_val.csv md5 differs"):
        validate.run_checks(data_dir, manifest)


def test_label_rate_outside_range_is_rejected():
    almost_no_incidents = pd.Series([0] * 99 + [1])
    with pytest.raises(ValueError, match="label rate"):
        validate.check_label_rates({"val": (None, almost_no_incidents)})
