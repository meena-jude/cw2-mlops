"""Regression gate: decide whether the pipeline's candidate may be registered (plan 4.5).

Runs on the GitHub runner after the Azure ML pipeline (stdlib only):
  python3 scripts/gate.py --report report.json --registry registry.json \
      --manifest data/manifests/v1.json --git-sha "$GITHUB_SHA" --pipeline-job "$RUN" --out gate

The bar is the production champion (highest aiops-ew version tagged stage=production,
else the latest). When the evaluate step re-scored it on this run's data (report
"champion"), those numbers are the bar; otherwise the metrics stored in its tags are.
With no champion yet, the bar is the logistic baseline refitted in the same run.
Writes gate.json, summary.md and tags.txt (registration tags, one key=value per line);
exits 1 if any rule fails, so the workflow skips registration and opens an issue.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ONSET_MARGIN = 0.05  # rule 1: clear gain over "next hour = this hour" on new incidents
TOLERANCE = 0.01  # rules 2b-4: no meaningful regression vs the bar
MIN_PROJECT_RECALL = 0.70
MAX_LATENCY_P95_MS = 100.0
MAX_PARITY_DIFF = 1e-9
MAX_FLIP_RATE = 0.01
BAR_KEYS = ("val_pr_auc", "val_onset_f1", "val_brier")


def champion(registry: list[dict]) -> dict | None:
    """The production model: highest version tagged stage=production (cd-deploy sets it),
    else the latest version (before the first deployment)."""
    if not registry:
        return None
    live = [m for m in registry if (m.get("tags") or {}).get("stage") == "production"]
    return max(live or registry, key=lambda m: int(m["version"]))


def bar_from(report: dict, registry: list[dict]) -> tuple[str, dict]:
    champ = champion(registry)
    if champ is None:
        base = report["baselines"]["logreg"]
        return "logistic baseline (no champion yet)", {k: base[k] for k in BAR_KEYS}
    rescored = (report.get("champion") or {}).get("metrics")
    if rescored:
        # Same rows and threshold rule as the candidate: a fair head-to-head.
        return (f"champion v{champ['version']} re-scored on this run's validation data",
                {k: float(rescored[k]) for k in BAR_KEYS})
    tags = champ.get("tags") or {}
    missing = [k for k in BAR_KEYS if k not in tags]
    if missing:
        raise ValueError(f"champion v{champ['version']} has no tags {missing}")
    return f"champion v{champ['version']}", {k: float(tags[k]) for k in BAR_KEYS}


def rule(rule_id: str, name: str, value: float, op: str, limit: float) -> dict:
    ok = math.isfinite(value) and (value >= limit if op == ">=" else
                                   value <= limit if op == "<=" else value > limit)
    return {"id": rule_id, "name": name, "value": value, "op": op, "limit": limit, "passed": ok}


def evaluate_rules(report: dict, bar: dict) -> list[dict]:
    m = report["metrics"]
    pers = report["baselines"]["persistence"]
    project_recall = [v for k, v in m.items() if k.startswith("val_recall_")]
    nan = float("nan")
    return [
        rule("1", "val onset PR-AUC vs persistence + margin",
             m["val_onset_pr_auc"], ">=", pers["val_onset_pr_auc"] + ONSET_MARGIN),
        rule("2a", "val PR-AUC gain vs logistic, 95% CI low (paired, by deployment)",
             m["val_pr_auc_gain_vs_logreg_ci_low"], ">", 0.0),
        rule("2b", "val PR-AUC vs bar", m["val_pr_auc"], ">=", bar["val_pr_auc"] - TOLERANCE),
        rule("3a", "val F1 vs persistence (non-inferior)",
             m["val_f1"], ">=", pers["val_f1"] - TOLERANCE),
        rule("3b", "val onset F1 vs bar", m["val_onset_f1"], ">=", bar["val_onset_f1"] - TOLERANCE),
        rule("4", "val Brier vs bar", m["val_brier"], "<=", bar["val_brier"] + TOLERANCE),
        rule("5", "lowest project recall (val)",
             min(project_recall) if project_recall else nan, ">=", MIN_PROJECT_RECALL),
        rule("6a", "pyfunc reload parity (max abs diff)",
             m.get("serving_parity_max_abs_diff", nan), "<=", MAX_PARITY_DIFF),
        rule("6b", "pyfunc latency p95 ms (single row)",
             m.get("serving_latency_p95_ms", nan), "<=", MAX_LATENCY_P95_MS),
        rule("7a", "behaviour: alert flips under 0.01 SD latency noise",
             m["val_behaviour_noise_flip_rate"], "<=", MAX_FLIP_RATE),
        rule("7b", "behaviour: mean risk change when latency +1 SD",
             m["val_behaviour_latency_up_risk_change"], ">=", 0.0),
        rule("7c", "behaviour: mean risk change when error rate +1 SD",
             m["val_behaviour_error_rate_up_risk_change"], ">=", 0.0),
    ]


def registration_tags(report, manifest, gate, git_sha, pipeline_job) -> dict[str, str]:
    """Lineage + the metrics the next run's gate reads as its bar."""
    m = report["metrics"]
    cand = report["candidate"]
    files = manifest["files"]
    tags = {
        "model_type": cand["model"],
        "iteration": cand["iteration"],
        "threshold": round(cand["threshold"], 6),
        "threshold_rule": cand["threshold_rule"],
        "data_asset": f"azureml:{manifest['name']}:{manifest['version']}",
        "preprocessing_md5": files.get("preprocessing_bundle.joblib", {}).get("md5", "n/a"),
        "git_sha": git_sha,
        "pipeline_job": pipeline_job,
        "gate": f"passed vs {gate['bar']}",
        **{k: round(m[k], 4) for k in (*BAR_KEYS, "val_onset_pr_auc", "test_pr_auc",
                                        "test_f1", "test_onset_recall_user_report")},
        **{f"hp_{k}": v for k, v in cand["hyperparameters"].items()},
    }
    return {k: str(v) for k, v in tags.items()}


def fmt(v: float) -> str:
    return f"{v:.1e}" if v and abs(v) < 1e-3 else f"{v:.4f}"


def summary_markdown(gate: dict, report: dict) -> str:
    cand = report["candidate"]
    m = report["metrics"]
    verdict = "PASSED - register" if gate["passed"] else "FAILED - keep the champion"
    lines = [
        f"## Regression gate: {verdict}",
        "",
        f"Candidate **{cand['model']}** (iteration {cand['iteration']}), "
        f"threshold {cand['threshold']:.3f}; bar = **{gate['bar']}**.",
        "",
        "| Rule | Check | Value | Limit | Result |",
        "|---|---|---|---|---|",
    ]
    for r in gate["rules"]:
        mark = "pass" if r["passed"] else "**FAIL**"
        limit = f"{r['op']} {fmt(r['limit'])}"
        lines.append(f"| {r['id']} | {r['name']} | {fmt(r['value'])} | {limit} | {mark} |")
    caught = m["test_onset_recall_user_report"] * m["test_onset_positives_user_report"]
    champ = report.get("champion")
    if champ:
        cm = champ["metrics"]
        lines += [
            "",
            "| Same rows, same threshold rule | val PR-AUC | val onset F1 | val Brier | "
            "test PR-AUC | test onset recall (user reports) |",
            "|---|---|---|---|---|---|",
        ]
        for who, v, t in (("candidate", m, cand["threshold"]),
                          (f"champion (threshold {champ['deployed_threshold']:.3f} -> "
                           f"{champ['threshold']:.3f})", cm, None)):
            name = who if t is None else f"{who} (threshold {t:.3f})"
            lines.append(f"| {name} | {v['val_pr_auc']:.4f} | {v['val_onset_f1']:.4f} | "
                         f"{v['val_brier']:.4f} | {v['test_pr_auc']:.4f} | "
                         f"{v['test_onset_recall_user_report']:.1%} |")
        if "val_pr_auc_gain_vs_champion_ci_low" in m:
            lines += ["", "Val PR-AUC gain vs champion, 95% CI (paired, by deployment): "
                      f"{m['val_pr_auc_gain_vs_champion_ci_low']:+.4f} to "
                      f"{m['val_pr_auc_gain_vs_champion_ci_high']:+.4f} (reported, not a rule)."]
    lines += [
        "",
        f"Headline (test, reported only): user-reported incidents flagged an hour early = "
        f"{caught:.0f}/{m['test_onset_positives_user_report']:.0f} "
        f"({m['test_onset_recall_user_report']:.1%}); persistence = 0%.",
    ]
    return "\n".join(lines) + "\n"


def run_gate(report: dict, registry: list[dict]) -> dict:
    bar_name, bar = bar_from(report, registry)
    rules = evaluate_rules(report, bar)
    failed = [r["id"] for r in rules if not r["passed"]]
    return {"passed": not failed, "failed": failed, "bar": bar_name, "bar_values": bar,
            "bar_source": "re-scored" if "re-scored" in bar_name else
            "logistic" if bar_name.startswith("logistic") else "registry tags",
            "rules": rules}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--registry", type=Path, required=True, help="az ml model list -o json")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--git-sha", default="local")
    p.add_argument("--pipeline-job", default="local")
    p.add_argument("--out", type=Path, default=Path("gate"))
    args = p.parse_args(argv)

    report = json.loads(args.report.read_text())
    text = args.registry.read_text().strip() if args.registry.exists() else ""
    gate = run_gate(report, json.loads(text) if text else [])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gate.json").write_text(json.dumps(gate, indent=2))
    summary = summary_markdown(gate, report)
    (args.out / "summary.md").write_text(summary)
    tags = registration_tags(report, json.loads(args.manifest.read_text()), gate,
                             args.git_sha, args.pipeline_job)
    (args.out / "tags.txt").write_text("".join(f"{k}={v}\n" for k, v in tags.items()), newline="\n")

    print(summary)
    for env, text in (("GITHUB_STEP_SUMMARY", summary),
                      ("GITHUB_OUTPUT", f"passed={str(gate['passed']).lower()}\n")):
        if os.environ.get(env):
            with open(os.environ[env], "a", encoding="utf-8") as f:
                f.write(text)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
