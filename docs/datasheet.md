# Datasheet: aiops-model-ready

## Motivation
Training data for the incident early-warning model (`aiops-ew`). Built in COM774 CW1
(`Meena_MLOps_CW1.ipynb`) from synthetic AIOps telemetry of ML services in production.

## Composition
- One row per deployment per hour: request volume, errors, latency percentiles, CPU/memory,
  rolling statistics, the project (one-hot) and `incident_now`.
- 87 model-ready features plus the target `incident_next_1h` (an incident starts or
  continues in the next hour). Positive rate is about 0.52 overall.
- `abt_clean.csv` holds the keys used for grouping and slicing: timestamp, project,
  environment, deployment_id, detection method and split. These columns are never model inputs.
- **No personal data.** Identifiers name services and deployments, not people (GDPR does not apply to the content).

## Versions
| Version | Split (by time, no overlap) | Rows train / val / test | Why |
|---|---|---|---|
| v1 | 70 / 15 / 15: train to 2024-09-22, val to 2024-11-12 16:00, test to 2025-01-10 | 32142 / 6884 / 6891 | CW1 export (Phases 1 to 3) |
| v2 | train < 2024-12-09, val 2024-12-09 to 2024-12-29, test >= 2024-12-30 | 41313 / 3471 / 1133 | Drift monitor refresh (Phase 4) |

v2 contains exactly the v1 rows (byte copies; only the `split` label changes). It is
rebuilt by `python -m aiops.replay` and checked against `data/manifests/v2.json`. The
v1 test weeks before 2024-12-30 (5758 rows) are replayed by the monitor as production
weeks; the last 1133 rows (from 2024-12-30) are a frozen hold-out that the monitor and
tuning never see, and they are the v2 test set.

## Collection and preprocessing
Synthetic telemetry generated for CW1. Cleaning, imputation, scaling and encoding were
fitted on the CW1 training period only and saved in `preprocessing_bundle.joblib`.
Rows with a missing target were dropped (`data_quality_log.csv` lists every check).

## Integrity
Each version has a manifest (md5, bytes, rows per file). The pipeline's validate step
refuses data that do not match, that are misaligned with the keys, that overlap in time
or that have an incident rate outside 0.05 to 0.95.

## Uses and limits
- Intended for training and evaluating the early-warning model in this coursework.
- Not representative of any real organisation's estate. Real telemetry would need new
  features, a fresh validation period and a review of the risk classification.
- Weekly slices hold about 10 deployments, so incident rates and feature distributions
  vary a lot from week to week without a real change.

## Storage
Azure ML data asset `aiops-model-ready` (versions 1 and 2) in workspace `mlw-cw2`. The
data are not in git; only the manifests are.
