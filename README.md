# cw2-mlops

## Status
- Phase 1: Data Asset v1 with manifest, tracked runs for Iter 0 (persistence) and Iter 1 (logistic regression), CI with ruff and pytest.
- Phase 2: Azure ML pipeline (validate -> sweep -> evaluate) for Iter 2 HistGradientBoosting, alert threshold tuned on validation onset hours, a 12-rule regression gate and automatic registration of `aiops-ew` from GitHub Actions (`cd-train.yml`).
- Phase 3: `cd-deploy.yml` deploys the registered model to a managed online endpoint (dev on the runner, staging with integration and load tests, production behind a manual approval with blue/green traffic).
- Phase 4: weekly drift monitor (`monitor.yml`, `python -m aiops.drift`) on replayed production weeks; on a retrain trigger it registers data v2 (`python -m aiops.replay`) and starts `cd-train` on it, where the gate compares the new model with the production champion re-scored on the same data. See `docs/model_card.md` and `docs/datasheet.md`.
