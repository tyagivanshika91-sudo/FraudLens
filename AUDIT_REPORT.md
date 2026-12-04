# FraudLens Codebase Audit

**Audit date:** 2026-12-04  
**Scope:** Uploaded FraudLens archive (existing source; no rebuild)

## 1. Repository inventory

- `app.py`: Streamlit dashboard and tab orchestration.
- `fraudlens/data.py`: deterministic synthetic transaction generator.
- `fraudlens/features.py`: model feature allowlist and validation.
- `fraudlens/detection.py`: behavioural signals, Random Forest training, scoring and threshold metrics.
- `fraudlens/explainability.py`: transaction-level SHAP with explicitly labelled feature-importance fallback.
- `fraudlens/analytics.py`: customer/merchant aggregation, shared-device and shared-merchant candidates, relationship graph.
- `fraudlens/database.py`: SQLite schema, transaction persistence and investigation records.
- `fraudlens/reports.py`: CSV, batch PDF and investigation PDF generation.
- `fraudlens/integrations.py`: local evidence summary and optional Gemini/GCS/BigQuery helpers.
- `tests/test_fraudlens.py`: 8 existing tests.
- `data/fraudlens.db`: uploaded SQLite database with 3,000 transaction records and 3,000 investigation records.

## 2. Baseline verification

- `python -m pytest -q`: **8 passed** in the available Python environment.
- SHAP package is available in the audit environment and a transaction-level explanation executed successfully on a generated sample.
- The uploaded database schema was readable; existing transaction and investigation tables were preserved in the working copy.
- Streamlit is not installed in the audit runtime, so browser-level dashboard verification cannot be performed in this environment.

## 3. Findings and risks

### Critical / high priority
1. `fraudlens/reports.py` defines `investigation_pdf_bytes` twice. Python uses the second definition, silently shadowing the earlier transaction-aware implementation. Consolidate into one backwards-compatible function.
2. `train_detector` uses a chronological 80/20 train/test split, but the dashboard's threshold slider evaluates arbitrary thresholds on that test holdout. Threshold selection should use a separate chronological validation partition and reserve the final test partition for unbiased reporting.
3. `shared_device_patterns` filters only on two distinct customers; it does not enforce the requested minimum of three associated transactions.
4. `shared_merchant_patterns` filters high-risk rows and multiple customers, but does not enforce a minimum qualifying transaction count.
5. SHAP currently supports common list and 3-D array outputs, but the implementation does not comprehensively validate class dimensions, contribution count, base-value shape, or expose global SHAP importance.

### Medium priority
6. The network graph currently models customer-to-merchant links only; it does not include device nodes or expose connected-component summaries.
7. Evaluation currently reports ROC-AUC, average precision, fixed-0.5 metrics and confusion counts, but does not expose validation-based threshold selection or precision-recall curve data.
8. The app's current sample size is 3,000 transactions. The generator can generate larger datasets, but the device assignment is independent of customer identity, creating many random shared-device links rather than meaningful customer/device patterns.
9. The README has malformed/incomplete installation and optional-dependency sections and still documents the 3,000-row configuration.
10. Existing tests do not directly cover SHAP output shape variations, network thresholds, validation/test separation, connected components, or investigation PDF contents.

### Low priority / presentation
11. The app uses a dark visual style and has broad dashboard functionality, but light/dark theme consistency and global explainability presentation require review.
12. The app source contains some mojibake characters in captions and labels; these should be corrected during UI cleanup.

## 4. Existing features confirmed in source

- Transaction monitoring and risk scoring.
- Behavioural signal profiles.
- Customer 360 and customer history timeline.
- Entity risk summaries.
- Shared-device and shared-high-risk-merchant tables.
- Customer/merchant relationship graph.
- Transaction-level SHAP with explicit fallback.
- SQLite-backed investigation statuses and notes.
- Evidence summary generation.
- CSV and PDF exports.
- Chronological holdout evaluation.
- Optional integrations isolated from local mode.

## 5. Implementation plan

1. Harden SHAP output handling and add global mean-absolute-SHAP importance.
2. Refactor model evaluation to chronological train/validation/test partitions; select threshold on validation only and report final test metrics.
3. Correct shared-device and shared-merchant thresholds; enrich network graph with device nodes and connected-component analytics.
4. Consolidate the duplicate investigation PDF function and include case-specific evidence.
5. Remove duplicate/unused dashboard code only where confirmed; preserve existing functionality.
6. Improve dashboard explanation, evaluation and network visualizations.
7. Upgrade synthetic data generation to create customer-associated devices and explicit synthetic shared-device cohorts; test 50K feasibility without silently changing data semantics.
8. Expand automated tests.
9. Rewrite README and maintain `DEVELOPMENT_LOG.md`.

## 6. Environment limitation

The audit runtime has pandas, NumPy, scikit-learn, Plotly, ReportLab, NetworkX, SHAP and pytest, but not Streamlit. Unit tests and Python compilation can be run here; actual Streamlit browser rendering must be verified in the user's local environment.


## 7. Upgrade implementation status (2026-12-04)

The first implementation pass has now been applied in the working copy.

- SHAP: local output shape handling hardened; global mean-absolute-SHAP summary added; local SHAP was manually executed successfully.
- Evaluation: chronological 60/20/20 split; threshold selected on validation F1; final metrics calculated on the later test partition.
- Network: minimum 2 customers / 3 transactions; configurable device and merchant thresholds; customer-device-merchant graph and connected-component summary.
- PDF: duplicate function consolidated; report now supports transaction details, explanation, network evidence, analyst notes and analyst conclusion.
- SQLite: additive migration adds `analyst_conclusion` while preserving existing statuses and notes; migration preservation test passed.
- Synthetic data: fixed `as_of` date, customer-associated device IDs and a small shared-device cohort; 50K sample size benchmarked.
- UI: dark/light selector and dynamic Plotly templates; evaluation and global explainability panels added; analyst conclusion input added.
- Documentation: README rewritten; `DEVELOPMENT_LOG.md` added.
- Tests: **17 passed, 4 subtests passed**.
- `app.py` and core modules compile successfully.

## 8. Remaining acceptance checks

- Streamlit browser verification is pending because Streamlit is not installed in the audit runtime.
- Windows PDF visual review is pending.
- Real-world / IEEE-CIS cross-dataset validation is not performed.
- The project remains a synthetic-data portfolio demonstration, not a production fraud decision system.
