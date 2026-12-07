"""Send N requests through the endpoint's normal routing and count which model served each.

    python scripts/probe_traffic.py --n 200 [--rows 1] [--expect-version 2] [--markdown probe.md]

Used for the canary (90/10) check: the new version must serve some requests and no
request may fail. The shadow step sends --rows 5 so the mirrored copies can be counted
in the idle slot's log ("rows": 5 lines; no other caller sends 5 rows). The serving
version is read from the response body; the slot name from the
azureml-model-deployment header is shown when Azure sends it.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from endpoint_client import payload, post


def probe(uri, key, columns, rows, n, batch=1):
    served, errors, worst_ms = Counter(), Counter(), 0.0
    for i in range(n):
        chunk = [rows[(i * batch + j) % len(rows)] for j in range(batch)]
        status, headers, body, ms = post(uri, payload(columns, chunk), key)
        worst_ms = max(worst_ms, ms)
        if status == 200:
            slot = headers.get("azureml-model-deployment")
            served[f"v{body['version']}" + (f" ({slot})" if slot else "")] += 1
        else:
            errors[status] += 1
    return {"n": n, "served": dict(served), "errors": dict(errors), "max_ms": round(worst_ms, 1)}


def verdict(result: dict, expect_version: str | None) -> tuple[bool, str]:
    if result["errors"]:
        return False, f"{sum(result['errors'].values())} request(s) failed: {result['errors']}"
    if expect_version:
        hits = sum(v for k, v in result["served"].items() if k.split()[0] == f"v{expect_version}")
        if hits == 0:
            return False, f"no requests reached v{expect_version}"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--rows", type=int, default=1, help="rows per request")
    ap.add_argument("--expect-version")
    ap.add_argument("--sample", default=os.environ.get("LIVE_SAMPLE", "live_sample.json"))
    ap.add_argument("--markdown")
    args = ap.parse_args()
    with open(args.sample) as fh:
        sample = json.load(fh)
    result = probe(
        os.environ["SCORING_URI"], os.environ.get("SCORING_KEY"),
        sample["columns"], sample["data"], args.n, args.rows,
    )
    ok, why = verdict(result, args.expect_version)
    share = ", ".join(f"{k}: {v}" for k, v in sorted(result["served"].items()))
    text = f"{result['n']} requests -> {share}; errors {result['errors'] or 0}; {why}"
    print(text)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(f"Traffic probe: {text}\n")
    if not ok:
        raise SystemExit(why)


if __name__ == "__main__":
    main()
