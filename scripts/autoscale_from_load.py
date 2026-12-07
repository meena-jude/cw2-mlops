"""Derive the production autoscale policy from the load-test results.

    python scripts/autoscale_from_load.py --report load_report.json --quota-max 2

Capacity per instance = the highest throughput a single instance sustained while
meeting the SLO. The peak offered load needs ceil(peak / capacity) instances; the
maximum is capped by the subscription's core quota, and the cap is stated, not hidden.
"""

from __future__ import annotations

import argparse
import json
import math


def recommend(report: dict, quota_max: int) -> dict:
    stages_1x = next(iter(report.values()))
    passing = [s for s in stages_1x if s["meets_slo"]]
    capacity = max((s["rps"] for s in passing), default=0.0)
    peak_rps = max(s["rps"] for stages in report.values() for s in stages)
    peak_users = max(s["users"] for s in stages_1x)
    needed = math.ceil(peak_rps / capacity) if capacity else quota_max
    max_count = max(1, min(needed, quota_max))
    capped = needed > quota_max
    reason = (
        f"One instance met the SLO up to {capacity:.1f} req/s; the {peak_users}-user peak "
        f"offered {peak_rps:.1f} req/s, needing {needed} instance(s)."
    )
    if capped:
        reason += f" Max is capped at {quota_max} by the vCPU quota (critical-appraisal point)."
    return {
        "min_count": 1,
        "max_count": max_count,
        "default_count": 1,
        "capacity_rps_per_instance": capacity,
        "peak_rps": peak_rps,
        "instances_needed": needed,
        "quota_capped": capped,
        "rules": [
            {"condition": "CpuUtilizationPercentage > 70 avg 5m", "scale": "out 1"},
            {"condition": "CpuUtilizationPercentage < 30 avg 5m", "scale": "in 1"},
        ],
        "reason": reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--quota-max", type=int, default=2)
    ap.add_argument("--out", default="autoscale.json")
    args = ap.parse_args()
    with open(args.report) as fh:
        policy = recommend(json.load(fh), args.quota_max)
    with open(args.out, "w") as fh:
        json.dump(policy, fh, indent=2)
    print(json.dumps(policy, indent=2))


if __name__ == "__main__":
    main()
