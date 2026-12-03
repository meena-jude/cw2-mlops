# cw2-mlops

## Status
- Phase 1: Data Asset v1 with manifest, tracked runs for Iter 0 (persistence) and Iter 1 (logistic regression), CI with ruff and pytest.
- Phase 2: Azure ML pipeline (validate -> sweep -> evaluate) for Iter 2 HistGradientBoosting, alert threshold tuned on validation onset hours, a 12-rule regression gate and automatic registration of `aiops-ew` from GitHub Actions (`cd-train.yml`).
