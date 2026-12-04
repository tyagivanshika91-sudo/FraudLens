## 🚀 Live Demo

Try the deployed FraudLens application:

**[Open FraudLens Live App](https://fraudlens-vanshika91.streamlit.app/)**

> The live app uses synthetic demonstration data. Do not enter real financial, personal or confidential information.# FraudLens

**AI-Powered Financial Fraud Detection and Investigation Platform**

FraudLens is a local-first Streamlit demonstration platform for screening synthetic financial transactions, explaining model signals, exploring customer/device/merchant relationships, and recording analyst investigations.

## Problem statement

Financial fraud review often requires analysts to combine transaction risk signals, customer behaviour, connected entities and case notes. FraudLens demonstrates how these elements can be brought into one explainable investigation workflow. It is designed to support analyst review, not to make automatic accusations or payment decisions.

> **Data and safety notice:** The included transaction generator creates synthetic demonstration data. Model scores, labels, SHAP explanations, network relationships and investigation reports are not evidence of real-world fraud, collusion or wrongdoing. The project is not a production payment-screening service.

## Key capabilities

### 1. Transaction screening
- Random Forest classifier with a fixed, documented feature allowlist.
- Behavioural indicators for velocity, repeated failures, new devices, unusual amounts, distance and late-night activity.
- Combined model and rule-based risk-priority score.
- Low, Review and High risk bands.

### 2. Explainable AI
- Transaction-level SHAP contributions for the fraud class when SHAP is installed.
- Positive and negative contribution display.
- Global mean-absolute-SHAP feature importance.
- Clearly labelled model feature-importance fallback when SHAP is unavailable.
- Feature values and model fraud probability displayed with local explanations.

### 3. Chronological model evaluation
- 60% earliest observations for training.
- 20% subsequent observations for validation.
- 20% latest observations reserved as final test.
- Classification threshold selected on validation data by maximum F1; ties are resolved by proximity to the 0.50 baseline.
- Final test metrics: fraud precision, fraud recall, fraud F1, specificity, ROC-AUC, average precision (PR-AUC summary) and confusion matrix.
- Precision-recall curve and downloadable JSON evaluation metadata.
- Test results are not used to select the operating threshold.

Precision helps estimate how many alerts are relevant and therefore the potential analyst review burden. Recall estimates how many labelled fraud examples are detected and therefore the potential missed-case burden. The operating threshold is a trade-off and should be chosen according to review capacity and the relative cost of false positives and false negatives.

### 4. Behavioural intelligence
- Transaction velocity and repeated authentication/payment failures.
- New-device activity.
- Unusual amount relative to customer reference amount.
- Geographic distance and late-night activity.
- Explainable behavioural profile and reasons.### Model evaluation results

**Primary evaluation — 3,000 synthetic transactions**

| Metric | Test score |
|---|---:|
| Precision | 84.62% |
| Recall | 55.00% |
| F1-score | 66.67% |
| Average Precision (PR-AUC summary) | 58.36% |
| ROC-AUC | 85.05% |

**Larger-scale experiment — 50,000 synthetic transactions**

| Metric | Test score |
|---|---:|
| Precision | 74.03% |
| Recall | 37.13% |
| F1-score | 49.46% |
| Average Precision (PR-AUC summary) | 35.88% |
| ROC-AUC | 74.69% |

**Note:** These metrics are based on synthetic demonstration labels and do not represent real-world fraud detection performance. The two experiments use separate generated datasets.

### 5. Network intelligence
- Shared-device candidates require at least 2 distinct customers and 3 associated transactions.
- Shared high-risk merchant candidates require at least 2 distinct customers and 3 transactions meeting the configured risk threshold (default 70/100).
- Customer, device and merchant relationship graph.
- Connected-component summaries.
- Candidate reason, linked entities and transaction counts.
- A shared device or merchant is an investigation lead, not a fraud finding.

The synthetic generator assigns most transactions to customer-associated devices and creates a small reproducible shared-device cohort. This avoids making every transaction's device an unrelated random draw.

### 6. Investigation workbench
- SQLite-backed transaction snapshots and case status.
- Analyst notes and investigation workflow.
- Customer 360 and transaction timeline.
- Evidence-based investigation summary.
- Case-specific PDF with transaction, risk, behavioural, network and explanation details when available.

### 7. Reporting and integrations
- CSV transaction export (synthetic ground-truth columns are excluded).
- Batch PDF report.
- Individual investigation PDF.
- Saved evaluation metadata at `reports/model_evaluation.json`.
- Optional Gemini, Google Cloud Storage and BigQuery helper functions. Local mode does not require cloud credentials.

## Technology

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| Dashboard | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn Random Forest |
| Explainability | SHAP (optional) |
| Visualisation | Plotly |
| Network analysis | NetworkX (optional) |
| Persistence | SQLite |
| PDF generation | ReportLab |
| Tests | Pytest |

## Architecture

```mermaid
flowchart TD
    A[Synthetic transaction generator] --> B[Approved feature allowlist]
    B --> C[Random Forest model]
    C --> D[Fraud probability and risk score]
    D --> E[Behavioural intelligence]
    D --> F[SHAP explainability]
    D --> G[Customer-device-merchant network]
    E --> H[Streamlit investigation workspace]
    F --> H
    G --> H
    H --> I[SQLite cases and analyst notes]
    H --> J[PDF / CSV / JSON reports]
```

## Project structure

```text
FraudLens/
├── app.py
├── fraudlens/
│   ├── analytics.py
│   ├── data.py
│   ├── database.py
│   ├── detection.py
│   ├── explainability.py
│   ├── features.py
│   ├── integrations.py
│   └── reports.py
├── tests/
│   └── test_fraudlens.py
├── data/
│   └── fraudlens.db
├── reports/
│   └── model_evaluation.json  # generated at runtime
├── AUDIT_REPORT.md
├── DEVELOPMENT_LOG.md
├── requirements.txt
├── requirements-optional.txt
├── requirements-cloud.txt
└── README.md
```

## Installation

### Windows PowerShell

```powershell
# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Install optional SHAP and NetworkX support
pip install -r requirements-optional.txt

# 4. Start the dashboard
streamlit run app.py
```

The app provides 3,000- and 50,000-transaction synthetic sample-size options. The 50K option requires more model-training time and memory.

### Optional cloud dependencies

Only install these if you intentionally configure the corresponding integrations:

```powershell
pip install -r requirements-cloud.txt
```

Never commit `.env` files, API keys, service-account credentials or private data.

## Running tests

```powershell
python -m py_compile app.py
python -m pytest -q
```

## Sample investigation report

A sample report generated from the synthetic demonstration dataset is included at [`reports/sample_investigation_report.pdf`](reports/sample_investigation_report.pdf). It is an illustrative report, not a real fraud case.

## Screenshots

Actual dashboard screenshots have not been bundled because browser rendering could not be verified in the build environment (Streamlit was unavailable there). Capture the Overview, Investigations, Network view and Reports & model tabs after running the app locally, and add the verified images to a `screenshots/` folder before publishing the repository.
## Screenshots

### Dashboard Overview
![FraudLens Dashboard](screenshots/dashboard.png)

### SHAP Explainability
![SHAP Analysis](screenshots/shap-analysis.png)

### Network Intelligence
![Network Analysis](screenshots/network-analysis.png)

### Investigation Workbench
![Investigation Workbench](screenshots/investigation-workbench.png)
## Model and data methodology

- Synthetic data is generated with a reproducible random seed and a fixed demonstration `as_of` date.
- Model features are selected from `fraudlens/features.py`; identifiers, timestamps, scenario descriptions and synthetic labels are excluded from model inputs.
- The chronological split avoids training on observations that occur after validation or test observations.
- The Random Forest is fitted on the training partition only.
- The decision threshold is selected using validation F1 only.
- The final test partition is evaluated at the selected threshold and is not used for threshold selection.
- Global SHAP importance is calculated on a reproducible sample to keep dashboard work bounded.
- The network thresholds are configurable in the analytics functions and are not interpreted as confirmed fraud.

## Dataset size and evaluation

The dashboard defaults to 3,000 transactions for faster startup and offers a 50,000-transaction option. Evaluation JSON records partition sizes, feature names, model parameters, selected threshold, metrics and a dataset fingerprint.

Any reported metrics are specific to the synthetic data generator and seed. They must not be described as real-world fraud detection accuracy or cross-dataset generalization. IEEE-CIS evaluation is not included unless a compatible external dataset and mapping are separately supplied and evaluated.### Model evaluation results

**Primary evaluation — 3,000 synthetic transactions**

| Metric | Test score |
|---|---:|
| Precision | 84.62% |
| Recall | 55.00% |
| F1-score | 66.67% |
| Average Precision (PR-AUC summary) | 58.36% |
| ROC-AUC | 85.05% |

**Larger-scale experiment — 50,000 synthetic transactions**

| Metric | Test score |
|---|---:|
| Precision | 74.03% |
| Recall | 37.13% |
| F1-score | 49.46% |
| Average Precision (PR-AUC summary) | 35.88% |
| ROC-AUC | 74.69% |

**Note:** These metrics are based on synthetic demonstration labels and do not represent real-world fraud detection performance. The two experiments use separate generated datasets.
### Network intelligence example

Using the default 3,000-transaction synthetic dataset, FraudLens identified:

- **3 shared-device candidates**
- **0 shared high-risk merchant candidates**
- **3 total investigation candidates**
- **Highest network risk score:** 25.1/100

A shared-device candidate is a device associated with at least 2 distinct customers and 3 unique transactions. These connections are investigation leads, not proof of fraud.
## Limitations

- Synthetic labels are generated from synthetic behavioural signals.
- The model and thresholds are demonstration choices, not production-calibrated.
- SHAP explanations explain this trained model's output; they do not prove the transaction is fraudulent.
- Shared devices can be legitimate (for example, shared household devices); network links require human review.
- No live payment gateway, bank feed, KYC provider or production fraud case management system is connected.
- Streamlit UI behaviour should be verified in the local browser after installation.

## Roadmap

- Validate against a compatible, appropriately licensed real-world dataset.
- Add time-aware feature engineering based on historical events only.
- Calibrate probabilities and choose thresholds using documented operational costs.
- Add analyst feedback and audit trails.
- Add access control and deployment security before any real-data use.

## Disclaimer

FraudLens is an educational and portfolio demonstration. It must not be used to automatically block payments, accuse customers or make consequential financial decisions.
