"""Check a batch scoring job's output against the data manifest.

    python scripts/batch_check.py --scored <downloaded score folder> \
        --manifest data/manifests/v1.json [--markdown batch.md]

Every model_ready_*.csv in the manifest must have a <name>_scored.csv with the same
row count and valid outputs; precision/recall/F1 are reported from the labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABEL = "incident_next_1h"


def check(scored_dir: Path, manifest: dict) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    expected = {k: v for k, v in manifest["files"].items() if k.startswith("model_ready_")}
    found = {p.name: p for p in scored_dir.rglob("*_scored.csv")}
    for name, info in sorted(expected.items()):
        out_name = f"{Path(name).stem}_scored.csv"
        if out_name not in found:
            problems.append(f"{out_name} missing")
            continue
        df = pd.read_csv(found[out_name])
        if len(df) != info["rows"]:
            problems.append(f"{out_name}: {len(df)} rows, manifest says {info['rows']}")
        if not df["probability"].between(0, 1).all() or not df["alert"].isin([0, 1]).all():
            problems.append(f"{out_name}: invalid probability or alert values")
        row = {"file": name, "rows": len(df), "alerts": int(df["alert"].sum())}
        if LABEL in df.columns:
            tp = int(((df["alert"] == 1) & (df[LABEL] == 1)).sum())
            precision = tp / max(int(df["alert"].sum()), 1)
            recall = tp / max(int(df[LABEL].sum()), 1)
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            row.update(precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4))
        rows.append(row)
    return rows, problems


def to_markdown(rows: list[dict], problems: list[str]) -> str:
    lines = ["| File | Rows | Alerts | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['file']} | {r['rows']} | {r['alerts']} | {r.get('precision', '-')} "
            f"| {r.get('recall', '-')} | {r.get('f1', '-')} |"
        )
    lines.append("")
    ok = "Row counts match the manifest."
    lines.append(ok if not problems else "Problems: " + "; ".join(problems))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--manifest", default="data/manifests/v1.json")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    rows, problems = check(Path(args.scored), json.loads(Path(args.manifest).read_text()))
    text = to_markdown(rows, problems)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
