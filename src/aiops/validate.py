"""Pipeline step 1: check the data asset before anything is trained.

1. every file matches the md5 and row count in data/manifests/v1.json (git);
2. schema, row alignment and no time leakage (the same tests CI runs);
3. the label rate of each split is sane.
Only then are the files training needs copied to --out, so later steps can
only read checked data. Any failure stops the pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from aiops import features
from aiops.train import load_checked_data

NEEDED = ("abt_clean.csv", *(f"model_ready_{s}.csv" for s in features.SPLITS))
RATE_RANGE = (0.05, 0.95)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def check_manifest(data_dir: str | Path, manifest: dict) -> int:
    """Raise if any file differs from the manifest; return the number of files checked."""
    data_dir = Path(data_dir)
    problems = []
    for name, entry in manifest["files"].items():
        path = data_dir / name
        if not path.is_file():
            problems.append(f"{name} missing")
            continue
        if md5(path) != entry["md5"]:
            problems.append(f"{name} md5 differs")
        if "rows" in entry and csv_rows(path) != entry["rows"]:
            problems.append(f"{name} row count differs")
    if problems:
        raise ValueError("data asset does not match the manifest: " + "; ".join(problems))
    return len(manifest["files"])


def check_label_rates(data: dict) -> dict[str, float]:
    rates = {split: float(y.mean()) for split, (_, y) in data.items()}
    low, high = RATE_RANGE
    bad = {s: r for s, r in rates.items() if not low <= r <= high}
    if bad:
        raise ValueError(f"label rate outside {RATE_RANGE}: {bad}")
    return rates


def run_checks(data_dir: str | Path, manifest: dict) -> dict:
    n_files = check_manifest(data_dir, manifest)
    data, _ = load_checked_data(data_dir)
    return {
        "status": "passed",
        "data": f"{manifest['name']}:{manifest['version']}",
        "files_md5_checked": n_files,
        "rows": {s: len(y) for s, (_, y) in data.items()},
        "positive_rate": check_label_rates(data),
        "checks": ["md5 + row counts", "schema", "row alignment", "no time leakage", "label rate"],
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import mlflow

    report = run_checks(args.data, json.loads(Path(args.manifest).read_text()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in NEEDED:
        shutil.copy2(Path(args.data) / name, out / name)
    (out / "checks.json").write_text(json.dumps(report, indent=2))

    with mlflow.start_run():
        mlflow.set_tags({"data_checks": "passed", "data": report["data"]})
        mlflow.log_metrics({f"{s}_positive_rate": r for s, r in report["positive_rate"].items()})
        mlflow.log_metrics({f"{s}_rows": n for s, n in report["rows"].items()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
