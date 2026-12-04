# FraudLens

**AI-Powered Financial Fraud Detection and Investigation Platform**

FraudLens is a Streamlit-based financial fraud screening and investigation dashboard. It combines machine learning, rule-based risk scoring, behavioural signals, explainability, entity analytics, and investigation workflows in one application.

> **Important:** FraudLens uses synthetic demonstration data. Its scores and alerts are investigation signals, not proof of fraud or wrongdoing.

## Key Features

### 1. Fraud Detection and Risk Scoring
- Reproducible synthetic transaction dataset.
- Random Forest model and rule-based screening.
- Chronological training and holdout evaluation.
- Configurable risk threshold and risk categories.
- Transaction-level risk scores.

### 2. Explainable AI
- Transaction-level SHAP explanations when available.
- Model feature-importance fallback.
- Explicit feature allowlist to prevent target leakage.

### 3. Behavioural Fraud Intelligence
- Transaction velocity monitoring.
- Repeated failed-attempt signals.
- New-device indicators.
- Unusual transaction amounts.
- Geographic distance and late-night activity signals.

### 4. Fraud Ring and Network Analysis
- Shared-device relationship analysis.
- Shared high-risk merchant patterns.
- Potential investigation candidate identification.
- Interactive customer and merchant relationship graph.

Relationships are potential leads for review, not confirmed fraud rings.

### 5. Investigation Workbench
- Transaction investigation records.
- Case status management.
- Analyst notes and review workflow.
- Customer 360 risk profile.
- Customer transaction history and behavioural timeline.
- Evidence-based investigation summaries.
- Individual investigation PDF export.

### 6. Monitoring and Reporting
- Synthetic live transaction monitoring.
- Risk trends and alert summaries.
- Customer and merchant analytics.
- CSV and PDF report exports.

### 7. Optional Integrations
- Gemini-powered investigation summaries.
- Google Cloud Storage upload helper.
- BigQuery JSON insert helper.

The core local dashboard does not require cloud credentials or paid APIs.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python |
| Dashboard | Streamlit |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualisation | Plotly |
| Network analysis | NetworkX |
| Local persistence | SQLite |
| PDF reports | ReportLab |
| Testing | Pytest |

## Project Structure

```text
FraudLens/
|
|-- app.py
|-- fraudlens/
|   |-- analytics.py
|   |-- data.py
|   |-- database.py
|   |-- detection.py
|   |-- explainability.py
|   |-- features.py
|   |-- integrations.py
|   |-- reports.py
|   |-- __init__.py
|
|-- tests/
|   |-- test_fraudlens.py
|
|-- data/
|-- requirements.txt
|-- requirements-optional.txt
|-- requirements-cloud.txt
|-- .env.example
|-- .gitignore
|-- README.md
git clone https://github.com/YOUR-USERNAME/FraudLens.git
cd FraudLens
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install --upgrade pip
pip install -r requirements.txt## Data and Model Design

- The application generates a reproducible synthetic dataset of 3,000 transactions.
- Synthetic labels are demonstration training targets.
- Identifiers and target labels are excluded from model features.
- Model evaluation uses a chronological holdout approach.
- Risk categories prioritise analyst review.
- Investigation records and notes are stored locally using SQLite.

Model metrics on synthetic data are not real-world fraud detection performance.

## Optional Dependencies

For SHAP and NetworkX support:

```powershell
pip install -r requirements-optional.txt
**Sabse last mein, bilkul alag line par ye paste karna:**

```powershell
