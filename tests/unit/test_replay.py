import json
from datetime import datetime

import pytest

from aiops import replay, train
from aiops.features import SPLITS


@pytest.fixture
def cut(monkeypatch):
    # Synthetic data runs 2024-01-01 00:00 to 2024-01-06 19:00 (140 hours per deployment).
    monkeypatch.setattr(replay, "V2_VAL_FROM", datetime(2024, 1, 4))
    monkeypatch.setattr(replay, "FROZEN_FROM", datetime(2024, 1, 5, 12))


def test_v2_resplits_by_time_and_copies_every_row(data_dir, tmp_path, cut):
    out = tmp_path / "v2"
    counts = replay.build_v2(data_dir, out)
    assert counts == {"train": 360, "val": 180, "test": 160}

    data, keys = train.load_checked_data(out)  # alignment + no time leakage
    assert keys["val"]["timestamp"].min() == datetime(2024, 1, 4)
    assert keys["test"]["timestamp"].min() == datetime(2024, 1, 5, 12)

    def rows(folder):
        return sorted(line for s in SPLITS
                      for line in (folder / f"model_ready_{s}.csv").read_bytes().splitlines()[1:])

    assert rows(out) == rows(data_dir)


def test_cli_checks_the_result_against_a_manifest(data_dir, tmp_path, cut, capsys):
    from make_manifest import build_manifest

    first = tmp_path / "first"
    replay.build_v2(data_dir, first)
    manifest = tmp_path / "v2.json"
    manifest.write_text(json.dumps(build_manifest(first, "aiops-model-ready", "2")))

    replay.main(["--v1", str(data_dir), "--out", str(tmp_path / "again"),
                 "--manifest", str(manifest)])
    assert "files match" in capsys.readouterr().out
