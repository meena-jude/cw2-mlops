# Model card: aiops-ew (incident early warning)

## Purpose
Warns the on-call team that a production ML deployment is likely to have an incident in the
next hour (`incident_next_1h`), so it can act before users report it. It is a decision aid
for internal operations staff. It does not take automatic action.

## Model
| | |
|---|---|
| Algorithm | scikit-learn HistGradientBoostingClassifier (Iteration 2), retrained in Iteration 3 on data v2 |
| Inputs | 87 CW1 features (scaled telemetry, rolling windows, one-hot project, `incident_now`) |
| Output | `probability` and `alert` (probability >= the tuned threshold) |
| Threshold | Chosen on validation **onset** hours (no incident now) to maximise F1, stored in the model |
| Packaging | MLflow pyfunc with a signature; served by an Azure ML managed online endpoint (blue/green) |
| Registry | `aiops-ew`; the served version is tagged `stage=production` |

## Iterations
| Iter | Model | Why |
|---|---|---|
| 0 | Persistence (`incident_now`) | Floor: any model must beat "the state stays the same" |
| 1 | Logistic regression | Simple, explainable baseline and the gate's minimum bar |
| 2 | HistGradientBoosting, 10-trial sweep on val onset PR-AUC | Non-linear interactions; registered v2, in production |
| 3 | Same pipeline on data v2 (drift-monitor refresh) | Judged against the production model re-scored on the same data |

## Evaluation (Iteration 2, registered v2)
| Metric | Validation | Test |
|---|---|---|
| PR-AUC (95% deployment-bootstrap CI) | 0.959 (0.930 to 0.978) | 0.960 |
| F1 at the threshold | 0.870 | 0.891 |
| Onset PR-AUC (no incident now) | 0.463 | 0.536 |
| Onset F1 | 0.517 | - |
| Brier score | 0.083 | - |

Incidents first found by a **user report** that the model would have flagged an hour
earlier: 141 of 194 (72.7%).

Onset metrics matter most: when an incident is already running, persistence is almost
perfect, so the headline PR-AUC flatters every model. The regression gate
(`scripts/gate.py`, 12 rules) checks the onset gain over persistence, the gain over
logistic regression, no regression against the champion, calibration (Brier), the
lowest per-project recall (>= 0.70), serving parity and latency, and behaviour tests.
The ablation without `incident_now` is reported alongside.

## Limitations
- Data are synthetic telemetry from CW1, not a live estate; performance on real systems is unknown.
- Validation and test cover a few weeks and about 10 deployments per week, so weekly
  metrics are noisy and confidence intervals are resampled by deployment.
- Weekly feature drift (PSI) is high even when performance does not change, so it only warns (see Monitoring).
- The model warns about incidents; it does not explain root cause.

## Monitoring and retraining
`monitor.yml` runs weekly (`python -m aiops.drift`). Feature PSI/KS and the weekly
incident rate only **warn**. A retrain is requested on the cumulative window since
go-live when:
- the incident rate shifts significantly (|shift| >= 0.05 and the deployment-bootstrap
  95% CI excludes 0);
- recall falls below 0.75;
- onset recall falls more than 0.10 below the reference; or
- new labelled rows reach 10% of the training data (refresh).

The retrained model is registered only if it passes the gate against the production
champion, re-scored on the same validation data. On the 9 control weeks before
go-live, weekly warnings fired in every week but the retrain rules fired in none.

## Responsible AI and regulation
- **GDPR:** the features are system telemetry with no personal data. Project and
  deployment identifiers are service names, not people. Endpoint requests carry telemetry only.
- **EU AI Act:** internal IT operations tooling that supports human operators. It is
  not an Annex III high-risk use and does not interact with the public, so it is treated
  as minimal risk. This card's controls are kept as good practice.
- **Human oversight:** alerts go to engineers who decide what to do. False alarms cost
  attention; missed alerts fall back to existing alerting and user reports.
- **Fairness across projects:** the gate requires a minimum recall in every project so
  that no service is left unprotected.

## Owner
Meenalochani Moorthy (B01041672), COM774 CW2, Ulster University.
