# FraudLens Development Log

**Working baseline:** Uploaded `FraudLens.zip`  
**Upgrade date:** 2026-12-04

## Baseline

- Inspected the existing app and all `fraudlens/` modules.
- Existing database contained 3,000 transaction rows and 3,000 investigation rows.
- Original test suite: 8 passed.
- SHAP was installed in the execution environment and one local explanation was verified.
- Streamlit was not installed in the execution environment; browser rendering therefore remains a local verification step.

## Changes made

### Model evaluation
- Replaced the 80/20 split with chronological 60/20/20 train/validation/test partitions.
- The Random Forest is fitted only on the earliest training partition.
- Selects a decision threshold on validation data using maximum fraud-class F1; ties are resolved by proximity to 0.50.
- Final test metrics are reported at the validation-selected threshold.
- Added validation-only threshold exploration in the dashboard.
- Added final test confusion matrix, precision-recall curve, precision, recall, F1, specificity, ROC-AUC and average precision.
- Added JSON evaluation export and automatic local metadata save.
- Recorded dataset fingerprint, split sizes, feature names, model parameters and metrics.

### Explainability
- Hardened SHAP class-output and base-value shape normalization.
- Added local fraud-class SHAP contributions, observed feature values and model probability.
- Added global mean-absolute-SHAP feature importance on a reproducible sample.
- Preserved a clearly labelled global feature-importance fallback; it is not described as local SHAP.

### Network intelligence
- Shared devices now require at least 2 distinct customers and 3 distinct transactions by default.
- Shared high-risk merchants now require at least 2 customers and 3 qualifying high-risk transactions by default.
- Added configurable network thresholds in the dashboard.
- Added customer-device-merchant relationship graph nodes.
- Added dependency-free connected-component summaries.
- Candidate reason text distinguishes investigation leads from confirmed fraud.

### Investigation reporting and persistence
- Consolidated duplicate `investigation_pdf_bytes` definitions into one backwards-compatible function.
- Added transaction/risk details, local explanation contributions, network evidence, analyst notes, analyst conclusion and report timestamp to case PDFs.
- Added `analyst_conclusion` through an additive SQLite schema migration. Existing case statuses and notes are preserved; a migration test confirms the original case rows remain intact.
- Added analyst conclusion input to the investigation form.
- CSV export excludes synthetic ground-truth fields.

### Synthetic data
- Added a fixed demonstration `as_of` date for reproducibility.
- Device IDs are predominantly customer-associated; a small shared-device cohort is explicitly generated for network demonstrations.
- The generator ensures each chronological partition contains both label classes for evaluation.
- Dashboard offers 3,000 and 50,000 transaction sample sizes.

### UI and documentation
- Added dark/light appearance selection and matching Plotly templates.
- Added global explainability, validation threshold, final test metrics and evaluation export to Reports & model.
- Added configurable network threshold controls and connected-component summaries.
- Added dark/light appearance selection with matching Plotly templates.
- Added a sample synthetic investigation PDF.
- Verified there is exactly one `with network_tab:` rendering block in the current app.
- Rewrote README with installation, architecture, evaluation, limitations and synthetic-data disclaimer.
- Added `AUDIT_REPORT.md`.

## Verification results

### Automated tests
- `python -m py_compile app.py` and core modules: passed.
- `python -m pytest -q`: **17 passed, 4 subtests passed**.

### 50,000-row synthetic demonstration run
- Rows: 50,000.
- Fraud-label share: approximately 3.4%.
- Chronological partitions: 30,000 train / 10,000 validation / 10,000 test.
- Training runtime in this environment: approximately 16 seconds.
- Validation-selected threshold: approximately 0.4293.
- Final synthetic test metrics:
  - Precision: 0.7403
  - Recall: 0.3713
  - F1: 0.4946
  - PR-AUC / Average Precision: 0.3588
  - ROC-AUC: 0.7469
- Network candidates in this run: 41 shared-device patterns and 26 shared-high-risk-merchant patterns.
- Shared-device candidate transaction counts ranged from 3 to 11.
- Saved to `reports/model_evaluation_50k.json`.

### 3,000-row synthetic demonstration run
- Rows: 3,000.
- Chronological partitions: 1,800 train / 600 validation / 600 test.
- Validation-selected threshold: approximately 0.3393.
- Final synthetic test metrics:
  - Precision: 0.5500
  - Recall: 0.5500
  - F1: 0.5500
  - PR-AUC / Average Precision: 0.5721
  - ROC-AUC: 0.8378
- Network candidates in this run: 3 shared-device patterns; no merchant candidate met all default thresholds.
- Saved to `reports/model_evaluation_3k.json`.

> All metrics above are generated from synthetic labels. They are reproducible demonstration results, not claims of real-world fraud detection performance.

## Remaining verification / limitations

1. Streamlit is absent in the execution environment; run the app locally and verify all tabs, widgets, dark/light styling and downloads in a browser.
2. Verify the user's local Windows Python environment has compatible Streamlit, Plotly, SHAP and NetworkX versions.
3. Review the generated PDF visually in a PDF viewer on Windows.
4. Capture genuine dashboard screenshots after local browser verification; none are fabricated or bundled.
4. IEEE-CIS cross-dataset validation is not performed because no compatible dataset was supplied.
5. Threshold selection is validation-F1-based; a production threshold would require documented operational costs and calibration.
6. The current model is trained on synthetic labels and is not suitable for real payment decisions.
