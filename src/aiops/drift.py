"""Monitoring: drift, performance decay and the retraining trigger (plan 4.4, A4).

    python -m aiops.drift --data <data v1 folder> --model <downloaded aiops-ew model> --out drift

The test period before the frozen hold-out is replayed as weekly "production" slices
(aiops.replay) and compared with the reference the production model learned from
(v1 train + val; its performance reference is v1 val).

Each week (warnings only, shown on the dashboard):
  feature drift  PSI per feature (10 reference-quantile bins for continuous features,
                 one bin per level for binary/categorical ones) and two-sample KS for
                 continuous features; warn if >= 25% of features have PSI >= 0.25;
  label shift    warn if the week's incident rate moves >= 0.05 from the reference.

Retraining decision, on the cumulative window since go-live (evidence accumulates):
  drift    incident-rate shift >= 0.05 whose 95% CI (bootstrap over deployments,
           because incidents cluster by deployment) excludes 0, or recall < 0.75, or
           onset recall more than 0.10 below the reference;
  refresh  new labelled rows >= 10% of the reference (scheduled refresh: the model
           should see recent behaviour even when nothing is significant).

"Control" rows replay the v1 validation weeks against v1 train with the same rules
(refresh excluded) to measure false alarms: the weekly warnings fire in most ordinary
weeks, because a week holds only about ten deployments and many features are constant
per deployment, so they cannot be used on their own to retrain.

Writes drift.json, summary.md, weekly.csv, features.csv and weekly.png to --out and
retrain=true|false to $GITHUB_OUTPUT.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import ks_2samp
from sklearn.metrics import recall_score

from aiops import features
from aiops.replay import FROZEN_FROM

PSI_SHIFT = 0.25  # per feature: "significant shift"
FEATURE_WARN_SHARE = 0.25  # warn when this share of features has PSI >= PSI_SHIFT
LABEL_SHIFT = 0.05  # absolute change in incident rate
MIN_RECALL = 0.75  # plan 3.3 monitoring row
ONSET_RECALL_DROP = 0.10  # below the model's onset recall on the reference validation data
REFRESH_SHARE = 0.10  # new labelled rows, as a share of the reference rows
MIN_ROWS = 500  # cumulative windows smaller than this are not judged
CATEGORICAL_LEVELS = 10
N_BOOT = 2000
EPS = 1e-4


def psi(ref, cur, edges) -> float:
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), EPS, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def bin_edges(ref: pd.Series) -> tuple[str, np.ndarray]:
    """One bin per level for categorical columns, reference deciles for continuous ones."""
    levels = np.sort(ref.unique())
    if len(levels) <= CATEGORICAL_LEVELS:
        mids = (levels[:-1] + levels[1:]) / 2
        return "categorical", np.concatenate([[-np.inf], mids, [np.inf]])
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    return "continuous", edges


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, edges: dict | None = None) -> pd.DataFrame:
    edges = edges or {c: bin_edges(ref[c]) for c in ref.columns}
    rows = []
    for col in ref.columns:
        kind, e = edges[col]
        ks_stat = ks_p = float("nan")
        if kind == "continuous":
            ks = ks_2samp(ref[col], cur[col])
            ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        rows.append({"feature": col, "kind": kind, "psi": psi(ref[col], cur[col], e),
                     "ks_stat": ks_stat, "ks_p": ks_p})
    out = pd.DataFrame(rows)
    out["shifted"] = out["psi"] >= PSI_SHIFT
    return out


def rate_shift_ci(y, groups, ref_rate: float, seed: int = 0) -> tuple[float, float, float]:
    """Incident-rate shift vs ref_rate with a 95% CI from resampling deployments."""
    g = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(groups)}).groupby("g")["y"]
    pos, n = g.sum().to_numpy(float), g.count().to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(n), (N_BOOT, len(n)))
    boots = pos[idx].sum(axis=1) / n[idx].sum(axis=1) - ref_rate
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(pos.sum() / n.sum() - ref_rate), float(lo), float(hi)


def recalls(y, alert, onset) -> dict[str, float]:
    return {"recall": float(recall_score(y, alert, zero_division=0)),
            "onset_recall": float(recall_score(y[onset], alert[onset], zero_division=0))}


def week_start(timestamps: pd.Series) -> pd.Series:
    return timestamps.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")


def judge(window: dict, reference: dict, refresh_rows: int | None) -> list[str]:
    """Reasons to retrain from a cumulative window (empty = keep the model)."""
    if window["cum_rows"] < MIN_ROWS:
        return []
    reasons = []
    shift, lo, hi = window["cum_shift"], window["cum_shift_ci_low"], window["cum_shift_ci_high"]
    if abs(shift) >= LABEL_SHIFT and (lo > 0 or hi < 0):
        reasons.append(f"label shift {shift:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    if window["cum_recall"] < MIN_RECALL:
        reasons.append(f"recall {window['cum_recall']:.3f} < {MIN_RECALL}")
    floor = reference["onset_recall"] - ONSET_RECALL_DROP
    if window["cum_onset_recall"] < floor:
        reasons.append(f"onset recall {window['cum_onset_recall']:.3f} < {floor:.3f}")
    if refresh_rows is not None and window["cum_rows"] >= refresh_rows:
        reasons.append(f"refresh: {window['cum_rows']} new labelled rows >= {refresh_rows}")
    return reasons


def monitor(model, thr, ref_X, ref_rate, reference, X, y, keys, period, refresh_rows=None):
    """One row per week: weekly warnings plus the cumulative retraining decision."""
    edges = {c: bin_edges(ref_X[c]) for c in ref_X.columns}
    y = np.asarray(y).astype(int)
    alert = model.predict_proba(X)[:, 1] >= thr
    onset = features.onset_mask(X)
    deps = keys["deployment_id"].to_numpy()
    labels = week_start(keys["timestamp"]).to_numpy()
    rows, feats = [], []
    for week in sorted(set(labels)):
        m, cum = labels == week, labels <= week
        fd = feature_drift(ref_X, X[m], edges)
        shift, lo, hi = rate_shift_ci(y[cum], deps[cum], ref_rate)
        row = {"period": period, "week": week, "rows": int(m.sum()),
               "deployments": len(set(deps[m])), "positive_rate": float(y[m].mean()),
               **recalls(y[m], alert[m], onset[m]),
               "features_shifted": int(fd["shifted"].sum()),
               "max_psi_feature": fd.loc[fd["psi"].idxmax(), "feature"],
               "max_psi": float(fd["psi"].max())}
        row["feature_warning"] = row["features_shifted"] >= FEATURE_WARN_SHARE * len(fd)
        row["label_warning"] = abs(row["positive_rate"] - ref_rate) >= LABEL_SHIFT
        cum_rec = recalls(y[cum], alert[cum], onset[cum])
        row.update({"cum_rows": int(cum.sum()), "cum_deployments": len(set(deps[cum])),
                    "cum_shift": shift, "cum_shift_ci_low": lo, "cum_shift_ci_high": hi,
                    "cum_recall": cum_rec["recall"], "cum_onset_recall": cum_rec["onset_recall"]})
        row["retrain_reasons"] = judge(row, reference, refresh_rows)
        rows.append(row)
        feats.append(fd.assign(period=period, week=week))
    return rows, feats


def run(data_dir, model, thr: float) -> tuple[dict, pd.DataFrame]:
    data = {s: features.load_split(data_dir, s) for s in features.SPLITS}
    keys = {s: features.load_keys(data_dir, s) for s in features.SPLITS}
    (X_tr, y_tr), (X_val, y_val), (X_test, y_test) = (data[s] for s in features.SPLITS)
    ref_X = pd.concat([X_tr, X_val], ignore_index=True)
    ref_y = pd.concat([y_tr, y_val], ignore_index=True)
    val_alert = model.predict_proba(X_val)[:, 1] >= thr
    reference = {"rows": len(ref_y), "positive_rate": float(ref_y.mean()), "threshold": thr,
                 **recalls(np.asarray(y_val), val_alert, features.onset_mask(X_val)),
                 "features": int(X_tr.shape[1]),
                 "period": "v1 train + val (performance: v1 val)"}
    refresh_rows = int(np.ceil(REFRESH_SHARE * len(ref_y)))

    live = (keys["test"]["timestamp"] < FROZEN_FROM).to_numpy()
    weeks, feats = monitor(model, thr, ref_X, reference["positive_rate"], reference,
                           X_test[live].reset_index(drop=True), y_test[live],
                           keys["test"][live].reset_index(drop=True), "replay", refresh_rows)
    control, cfeats = monitor(model, thr, X_tr, float(y_tr.mean()), reference, X_val, y_val,
                              keys["val"], "control")

    trips = [w for w in weeks if w["retrain_reasons"]]
    drift_trips = [w for w in weeks if any(not r.startswith("refresh")
                                           for r in w["retrain_reasons"])]
    report = {
        "reference": reference,
        "frozen_from": FROZEN_FROM.strftime("%Y-%m-%d"),
        "frozen_rows_excluded": int((~live).sum()),
        "rules": {"psi_shift": PSI_SHIFT, "feature_warn_share": FEATURE_WARN_SHARE,
                  "label_shift": LABEL_SHIFT, "min_recall": MIN_RECALL,
                  "onset_recall_drop": ONSET_RECALL_DROP, "refresh_rows": refresh_rows,
                  "min_rows": MIN_ROWS, "bootstrap": f"{N_BOOT} resamples of deployments"},
        "weeks": weeks,
        "control": control,
        "retrain": bool(trips),
        "first_trigger_week": trips[0]["week"] if trips else None,
        "reasons": trips[0]["retrain_reasons"] if trips else [],
        "drift_retrain": bool(drift_trips),
        "false_alarms": {
            "control_weeks": len(control),
            "weekly_feature_warnings": sum(w["feature_warning"] for w in control),
            "weekly_label_warnings": sum(w["label_warning"] for w in control),
            "retrain_triggers": sum(bool(w["retrain_reasons"]) for w in control),
        },
    }
    return report, pd.concat(feats + cfeats, ignore_index=True)


def summary_markdown(report: dict, model_label: str) -> str:
    ref, fa = report["reference"], report["false_alarms"]
    verdict = (f"RETRAIN (week of {report['first_trigger_week']}: "
               + "; ".join(report["reasons"]) + ")") if report["retrain"] else "keep the model"
    lines = [
        f"## Drift monitor: {verdict}",
        "",
        f"Production model **{model_label}**, threshold {ref['threshold']:.3f}. Reference: "
        f"{ref['rows']} rows, incident rate {ref['positive_rate']:.3f}; on v1 val recall "
        f"{ref['recall']:.3f}, onset recall {ref['onset_recall']:.3f}. Frozen hold-out from "
        f"{report['frozen_from']} ({report['frozen_rows_excluded']} rows) is not monitored.",
        "",
        "| Period | Week | Rows | Deps | Incident rate | Recall | Onset recall | "
        "Features PSI>=0.25 | Cumulative shift (95% CI) | Retrain because |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for w in report["weeks"] + report["control"]:
        warn = " (warn)" if w["feature_warning"] else ""
        lwarn = " (warn)" if w["label_warning"] else ""
        why = "; ".join(w["retrain_reasons"]) or ("too few rows" if w["cum_rows"] < MIN_ROWS
                                                  else "-")
        lines.append(
            f"| {w['period']} | {w['week']} | {w['rows']} | {w['deployments']} | "
            f"{w['positive_rate']:.3f}{lwarn} | {w['recall']:.3f} | {w['onset_recall']:.3f} | "
            f"{w['features_shifted']}{warn} | {w['cum_shift']:+.3f} "
            f"({w['cum_shift_ci_low']:+.3f}, {w['cum_shift_ci_high']:+.3f}) | {why} |")
    lines += [
        "",
        f"False-alarm check on {fa['control_weeks']} control weeks: weekly feature-drift "
        f"warnings {fa['weekly_feature_warnings']}, weekly label-shift warnings "
        f"{fa['weekly_label_warnings']}, retrain triggers {fa['retrain_triggers']}.",
        "",
        f"Rules: weekly warnings at PSI >= {PSI_SHIFT} on >= {FEATURE_WARN_SHARE:.0%} of "
        f"features or incident-rate change >= {LABEL_SHIFT}. Retrain (cumulative since "
        f"go-live) on a significant incident-rate change >= {LABEL_SHIFT}, recall < "
        f"{MIN_RECALL}, onset recall more than {ONSET_RECALL_DROP} below reference, or "
        f">= {report['rules']['refresh_rows']} new labelled rows (refresh).",
    ]
    return "\n".join(lines) + "\n"


def plot_weekly(report: dict) -> Figure:
    w = pd.DataFrame(report["weeks"])
    ref = report["reference"]
    fig = Figure(figsize=(12, 3.8))
    ax_rate, ax_perf, ax_feat = fig.subplots(1, 3)
    x = np.arange(len(w))
    ax_rate.plot(x, w["positive_rate"], marker="o", label="week")
    ax_rate.plot(x, ref["positive_rate"] + w["cum_shift"], marker="s", label="since go-live")
    ax_rate.fill_between(x, ref["positive_rate"] + w["cum_shift_ci_low"],
                         ref["positive_rate"] + w["cum_shift_ci_high"], alpha=0.2,
                         label="95% CI (deployments)")
    ax_rate.axhline(ref["positive_rate"], color="grey", linestyle="--", label="reference")
    ax_rate.set_title("Incident rate (label shift)")
    ax_perf.plot(x, w["recall"], marker="o", label="recall")
    ax_perf.plot(x, w["onset_recall"], marker="o", label="onset recall")
    ax_perf.axhline(MIN_RECALL, color="red", linestyle=":", label="recall floor")
    ax_perf.axhline(ref["onset_recall"] - ONSET_RECALL_DROP, color="orange", linestyle=":",
                    label="onset floor")
    ax_perf.set_title("Production model, each week")
    ax_feat.bar(x, w["features_shifted"])
    ax_feat.axhline(FEATURE_WARN_SHARE * ref["features"], color="orange", linestyle=":")
    ax_feat.set_title(f"Features with PSI >= {PSI_SHIFT}")
    trigger = report["first_trigger_week"]
    for ax in (ax_rate, ax_perf, ax_feat):
        ax.set_xticks(x, w["week"].str[5:], rotation=45)
        if trigger:
            ax.axvline(int(np.flatnonzero(w["week"] == trigger)[0]), color="red", alpha=0.4,
                       linewidth=6, label="retrain trigger")
    ax_rate.legend(fontsize=7)
    ax_perf.legend(fontsize=7)
    fig.tight_layout()
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data v1 folder")
    p.add_argument("--model", required=True, help="downloaded aiops-ew model (any depth)")
    p.add_argument("--model-label", default="aiops-ew")
    p.add_argument("--out", type=Path, default=Path("drift"))
    args = p.parse_args(argv)
    from aiops.pyfunc import load_fitted

    model, thr, _ = load_fitted(args.model)
    report, feats = run(args.data, model, thr)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "drift.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(report["weeks"] + report["control"]).to_csv(args.out / "weekly.csv", index=False)
    feats.to_csv(args.out / "features.csv", index=False)
    plot_weekly(report).savefig(args.out / "weekly.png", dpi=120)
    summary = summary_markdown(report, args.model_label)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    outputs = (f"retrain={str(report['retrain']).lower()}\n"
               f"week={report['first_trigger_week'] or ''}\n")
    for env, text in (("GITHUB_STEP_SUMMARY", summary), ("GITHUB_OUTPUT", outputs)):
        if os.environ.get(env):
            with open(os.environ[env], "a", encoding="utf-8") as f:
                f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
