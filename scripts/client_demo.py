"""Client demo: send the three sample rows and show the request and the response.

    python scripts/client_demo.py --uri <scoring uri> --key <key> [--markdown demo.md]
    python scripts/client_demo.py --uri http://localhost:5001/score   (local container, no key)

Uses endpoints/sample-request.json (a caught user-report onset, a clear negative and
an ongoing incident). The key is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from endpoint_client import post

SAMPLE = Path(__file__).resolve().parent.parent / "endpoints" / "sample-request.json"


def render(uri: str, request: dict, status: int, body, ms: float, keyed: bool = True) -> str:
    cols = request["input_data"]["columns"]
    rows = request["input_data"]["data"]
    short = [r[:3] + ["..."] for r in rows]
    preview = {"input_data": {"columns": cols[:3] + ["..."], "data": short}}
    lines = [
        f"POST {uri}",
        *(["Authorization: Bearer ****"] if keyed else []),
        "Content-Type: application/json",
        "",
        json.dumps(preview, indent=2),
        f"({len(rows)} rows x {len(cols)} features)",
        "",
        f"HTTP {status} in {ms:.0f} ms",
        json.dumps(body, indent=2),
    ]
    notes = request.get("notes")
    if notes and isinstance(body, dict) and "predictions" in body:
        lines.append("")
        for note, p in zip(notes, body["predictions"], strict=False):
            verdict = "ALERT" if p["alert"] else "no alert"
            lines.append(f"- {note}: p={p['probability']:.3f} -> {verdict}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=os.environ.get("SCORING_URI"))
    ap.add_argument("--key", default=os.environ.get("SCORING_KEY"))
    ap.add_argument("--deployment", default=os.environ.get("DEPLOYMENT"))
    ap.add_argument("--sample", default=str(SAMPLE))
    ap.add_argument("--markdown")
    args = ap.parse_args()
    if not args.uri:
        ap.error("--uri or SCORING_URI is required")

    request = json.loads(Path(args.sample).read_text())
    body = {"input_data": request["input_data"]}
    status, _, response, ms = post(args.uri, body, args.key, args.deployment)
    text = render(args.uri, request, status, response, ms, keyed=bool(args.key))
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(
            f"### Client demo\n\n```text\n{text}\n```\n", encoding="utf-8"
        )
    if status != 200:
        raise SystemExit(f"endpoint returned HTTP {status}")


if __name__ == "__main__":
    main()
