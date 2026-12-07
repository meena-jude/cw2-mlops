"""Summarise a Locust run (tests/load/locustfile.py) per load stage.

    python scripts/load_report.py --csv load_1x.csv --label "1 instance" \
        [--csv load_2x.csv --label "2 instances"] --out load_report

Writes <out>.md (table per run), <out>.json (for autoscale_from_load.py) and
<out>.png (p95 latency and throughput against users).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

SLO_P95_MS = 500.0
SLO_ERROR_RATE = 0.01


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per stage (user count). Ramp-up rows (users between stages) are folded
    into the stage they lead to because Locust reports the user count at completion."""
    rows = []
    for users, g in df[df["users"] > 0].groupby("users"):
        span = max(g["elapsed_s"].max() - g["elapsed_s"].min(), 1.0)
        ok = g["ok"].astype(bool)
        rows.append(
            {
                "users": int(users),
                "requests": int(len(g)),
                "rps": round(len(g) / span, 2),
                "p50_ms": round(float(np.percentile(g["ms"], 50)), 1),
                "p95_ms": round(float(np.percentile(g["ms"], 95)), 1),
                "p99_ms": round(float(np.percentile(g["ms"], 99)), 1),
                "error_rate": round(float((~ok).mean()), 4),
                "http_429": int((g["status"] == 429).sum()),
                "http_5xx": int((g["status"] >= 500).sum()),
                "timeouts": int((g["status"] == 0).sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values("users").reset_index(drop=True)
    out["meets_slo"] = (out["p95_ms"] <= SLO_P95_MS) & (out["error_rate"] <= SLO_ERROR_RATE)
    return out


def to_markdown(label: str, s: pd.DataFrame) -> str:
    lines = [
        f"#### {label}",
        "",
        "| Users | Requests | RPS | p50 ms | p95 ms | p99 ms | Errors | 429 | 5xx | SLO |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s.itertuples():
        lines.append(
            f"| {r.users} | {r.requests} | {r.rps} | {r.p50_ms} | {r.p95_ms} | {r.p99_ms} "
            f"| {r.error_rate:.1%} | {r.http_429} | {r.http_5xx} "
            f"| {'✅' if r.meets_slo else '❌'} |"
        )
    lines.append("")
    return "\n".join(lines)


def plot(runs: dict[str, pd.DataFrame], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for label, s in runs.items():
        ax1.plot(s["users"], s["p95_ms"], marker="o", label=label)
        ax2.plot(s["users"], s["rps"], marker="o", label=label)
    ax1.axhline(SLO_P95_MS, color="red", linestyle="--", label=f"SLO p95 {SLO_P95_MS:.0f} ms")
    ax1.set(xlabel="Concurrent users", ylabel="p95 latency (ms)", title="Latency under load")
    ax2.set(xlabel="Concurrent users", ylabel="Requests / s", title="Throughput")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--out", default="load_report")
    args = ap.parse_args()
    if len(args.csv) != len(args.label):
        ap.error("give one --label per --csv")

    pairs = zip(args.csv, args.label, strict=True)
    runs = {lab: summarise(pd.read_csv(path)) for path, lab in pairs}
    md = [f"SLO: p95 ≤ {SLO_P95_MS:.0f} ms and errors ≤ {SLO_ERROR_RATE:.0%}.", ""]
    md += [to_markdown(lab, s) for lab, s in runs.items()]
    with open(f"{args.out}.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(f"{args.out}.json", "w") as fh:
        json.dump({lab: s.to_dict(orient="records") for lab, s in runs.items()}, fh, indent=2)
    plot(runs, f"{args.out}.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
