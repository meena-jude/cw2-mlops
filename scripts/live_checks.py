"""Labelled checks on the live sample, shared by the integration tests and the job summary.

Bars are set below the registered model's test-split performance (user-report catch
0.73, onset 0.66, ongoing 0.99, false-alert rate 0.27) so sampling noise on ~50 rows
does not flake, while a regression such as falling back to persistence
(alert = incident now) fails the user-report and onset rules.
"""

from __future__ import annotations

import numpy as np

RULES = [
    # (name, stratum, metric, op, bar)
    ("user-report onset caught", "ur_onset", "alert_rate", ">=", 0.60),
    ("other onset caught", "onset", "alert_rate", ">=", 0.45),
    ("ongoing incident caught", "ongoing", "alert_rate", ">=", 0.90),
    ("overall recall", "positive", "alert_rate", ">=", 0.70),
    ("false-alert rate", "negative", "alert_rate", "<=", 0.40),
]


def _mask(strata: np.ndarray, label: np.ndarray, group: str) -> np.ndarray:
    return label == 1 if group == "positive" else strata == group


def evaluate(sample: dict, alerts) -> list[dict]:
    strata = np.asarray(sample["stratum"])
    label = np.asarray(sample["label"])
    alerts = np.asarray(alerts, dtype=int)
    results = []
    for name, group, _, op, bar in RULES:
        mask = _mask(strata, label, group)
        value = float(alerts[mask].mean()) if mask.any() else float("nan")
        ok = value >= bar if op == ">=" else value <= bar
        results.append(
            {"rule": name, "n": int(mask.sum()), "value": value, "op": op, "bar": bar, "ok": ok}
        )
    return results


def confusion(sample: dict, alerts) -> dict[str, int]:
    label = np.asarray(sample["label"])
    alerts = np.asarray(alerts, dtype=int)
    return {
        "tp": int(((alerts == 1) & (label == 1)).sum()),
        "fp": int(((alerts == 1) & (label == 0)).sum()),
        "fn": int(((alerts == 0) & (label == 1)).sum()),
        "tn": int(((alerts == 0) & (label == 0)).sum()),
    }


def markdown(results: list[dict], cm: dict[str, int], title: str) -> str:
    lines = [f"### {title}", "", "| Rule | n | Value | Bar | Result |", "|---|---|---|---|---|"]
    for r in results:
        mark = "✅" if r["ok"] else "❌"
        lines.append(
            f"| {r['rule']} | {r['n']} | {r['value']:.3f} | {r['op']} {r['bar']:.2f} | {mark} |"
        )
    lines += [
        "",
        "| | Predicted alert | Predicted no alert |",
        "|---|---|---|",
        f"| **Incident next hour** | TP {cm['tp']} | FN {cm['fn']} |",
        f"| **No incident** | FP {cm['fp']} | TN {cm['tn']} |",
        "",
    ]
    return "\n".join(lines)
