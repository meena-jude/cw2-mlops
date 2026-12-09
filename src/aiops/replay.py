"""Data v2: replay the test period as weekly "production" slices (plan 4.3).

Timeline, from the timestamps in abt_clean.csv:
  reference  v1 train + val (to 12 Nov 2024)      what the production model learned from
  replay     test-period weeks before FROZEN_FROM  the new data the monitor watches
  frozen     FROZEN_FROM onwards                   final hold-out, never used for drift
                                                   or retraining decisions

Data v2 (Iteration 3 retrain) is cut by time from the same files:
  train = everything before V2_VAL_FROM (v1 train + val + the first replay weeks)
  val   = V2_VAL_FROM up to FROZEN_FROM (latest replay weeks: threshold + gate)
  test  = the frozen hold-out (reported only)

build_v2 only rewrites the split column of abt_clean.csv and regroups the model-ready
rows, copying every row byte for byte, so anyone can rebuild v2 from v1 and check it
against data/manifests/v2.json:
    python -m aiops.replay --v1 <v1 folder> --out <v2 folder> [--manifest data/manifests/v2.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from aiops.features import SPLITS, TARGET

V2_VAL_FROM = datetime(2024, 12, 9)
FROZEN_FROM = datetime(2024, 12, 30)
COPY_AS_IS = ("preprocessing_bundle.joblib", "data_quality_log.csv")


def v2_split(timestamp: str) -> str:
    ts = datetime.fromisoformat(timestamp)
    if ts < V2_VAL_FROM:
        return "train"
    return "val" if ts < FROZEN_FROM else "test"


def _lines(path: Path) -> list[bytes]:
    lines = path.read_bytes().splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        lines[-1] += b"\n"
    return lines


def build_v2(v1_dir: str | Path, out_dir: str | Path) -> dict[str, int]:
    """Write data v2 to out_dir; return the row count of each new split."""
    v1_dir, out_dir = Path(v1_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = {s: _lines(v1_dir / f"model_ready_{s}.csv") for s in SPLITS}
    header = lines["train"][0]
    if any(lines[s][0] != header for s in SPLITS):
        raise ValueError("model-ready files have different headers")

    used = dict.fromkeys(SPLITS, 0)
    rows = {s: [] for s in SPLITS}
    with (v1_dir / "abt_clean.csv").open(newline="", encoding="utf-8") as src, \
            (out_dir / "abt_clean.csv").open("w", newline="", encoding="utf-8") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst, lineterminator="\n")
        head = next(reader)
        writer.writerow(head)
        i_ts, i_split, i_y = (head.index(c) for c in ("timestamp", "split", TARGET))
        for row in reader:
            new = v2_split(row[i_ts])
            if row[i_y].strip():
                # Rows with a target appear in model_ready_<split>.csv in abt order.
                old = row[i_split]
                used[old] += 1
                rows[new].append(lines[old][used[old]])
            row[i_split] = new
            writer.writerow(row)

    for s in SPLITS:
        if used[s] != len(lines[s]) - 1:
            raise ValueError(f"{s}: abt has {used[s]} labelled rows, model-ready has "
                             f"{len(lines[s]) - 1}")
        (out_dir / f"model_ready_{s}.csv").write_bytes(header + b"".join(rows[s]))
    for name in COPY_AS_IS:
        if (v1_dir / name).exists():
            shutil.copy2(v1_dir / name, out_dir / name)
    return {s: len(rows[s]) for s in SPLITS}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v1", required=True, help="folder holding data v1")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", help="check the result against this manifest (md5 + rows)")
    args = p.parse_args(argv)
    counts = build_v2(args.v1, args.out)
    print(json.dumps({"rows": counts}))
    if args.manifest:
        from aiops.validate import check_manifest

        n = check_manifest(args.out, json.loads(Path(args.manifest).read_text()))
        print(f"{n} files match {args.manifest}")


if __name__ == "__main__":
    main()
