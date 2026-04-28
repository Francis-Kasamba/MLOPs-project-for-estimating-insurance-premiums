# ML Premium Predictor

A practical, MLOps-oriented machine learning project for estimating insurance premiums from customer profile data. The repository is structured for three audiences at once:

- Business stakeholders who need trustworthy, explainable outputs.
- Data scientists who need a clean experimentation baseline.
- Engineers who need reproducible training, testable code, and deployable inference workflows.

## Table of Contents

1. Business Context
2. Solution at a Glance
3. Repository Layout
4. Data Contract and Leakage Policy
5. Modeling and Preprocessing Design
6. End-to-End Workflow
7. Installation and Environment Setup
8. Running the Project
9. Notebook Usage and Troubleshooting
10. Streamlit App Walkthrough
11. Testing and Quality Gates
12. Artifacts and Metrics
13. Risks, Assumptions, and Constraints
14. Improvement Roadmap
15. Glossary

## 1) Business Context

### Problem

Insurance pricing teams need fast, consistent premium estimates from customer information. Manual logic and ad hoc spreadsheets are difficult to scale, hard to audit, and can introduce inconsistent pricing outcomes.

### Value Delivered

- Faster quote support for internal and customer-facing channels.
- Consistent model-driven estimation from standardized logic.
- Reproducible metrics for monitoring and governance.
- Modular code ready for integration into APIs or apps.

### Who Benefits

- Product and business teams: faster scenario analysis and pricing insights.
- Operations teams: repeatable training and prediction workflows.
- Data science teams: clean baseline for experiments and iteration.
- Engineering teams: maintainable modules and pipeline boundaries.

## 2) Solution at a Glance

At a high level, the project:

1. Loads historical insurance data.
2. Builds a leakage-safe feature matrix and target.
3. Applies structured preprocessing.
4. Trains a regression model pipeline.
5. Evaluates model quality with standard regression metrics.
6. Persists model and metric artifacts.
7. Serves predictions through a Streamlit app.

### Lifecycle

```text
Raw Data -> Feature Engineering -> Preprocessing -> Model Training
				 -> Evaluation -> Artifact Storage -> Inference UI
```

## 3) Repository Layout

```text
MLOPs/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- data/
|   |-- raw/
|   |   `-- medical_insurance.csv
|   |-- processed/
|   `-- external/
|
|-- models/
|   |-- premium_model.joblib
|   `-- training_metrics.json
|
|-- notebooks/
|   |-- 01_eda.ipynb
|   |-- 02_feature_engineering.ipynb
|   `-- 03_model_experiments.ipynb
|
|-- src/
|   |-- data/
|   |   |-- load_data.py
|   |   `-- split_data.py
|   |-- features/
|   |   |-- build_features.py
|   |   `-- preprocessing.py
|   |-- models/
|   |   |-- train.py
|   |   |-- evaluate.py
|   |   `-- predict.py
|   |-- pipelines/
|   |   |-- train_pipeline.py
|   |   `-- inference_pipeline.py
|   `-- utils/
|       |-- config.py
|       `-- logger.py
|
`-- tests/
		|-- test_data.py
		`-- test_model.py
```

## 4) Data Contract and Leakage Policy

### Dataset

- Source file: `data/raw/medical_insurance.csv`

### Columns

- Core predictors: `age`, `gender`, `bmi`, `children`, `discount_eligibility`, `region`
- Additional raw field: `expenses`
- Target: `premium`

### Leakage Rule (Critical)

`expenses` is excluded from model features by design to reduce target leakage risk.

Why this matters:

- Leakage can inflate offline metrics.
- Inflated metrics usually fail to generalize in production.
- Governance requires avoiding proxy variables that trivially reveal the target.

### Traceability from EDA to Design

1. Finding: premium is highly driven by expenses.
Action: remove expenses from model inputs.
Outcome: more realistic generalization.

2. Finding: numeric fields vary in scale and can be skewed.
Action: impute and scale numeric fields.
Outcome: stable training behavior.

3. Finding: categorical inputs may include unseen labels at inference.
Action: one-hot encode with unknown-safe handling.
Outcome: robust inference with fewer runtime failures.

4. Finding: relationships include nonlinear effects.
Action: compare baseline model families and keep a strong nonlinear baseline.
Outcome: improved fit with manageable complexity.

## 5) Modeling and Preprocessing Design

### Data Layer

- `src/data/load_data.py`
	- Validates file path and reads CSV.
- `src/data/split_data.py`
	- Builds train/test split with sklearn utilities.

### Feature Layer

- `src/features/build_features.py`
	- Validates target availability.
	- Drops excluded columns and target from features.
	- Returns `features` and `target`.
- `src/features/preprocessing.py`
	- Numeric: median imputation + standard scaling.
	- Categorical: frequent-value imputation + one-hot encoding.
	- Combines transformations with `ColumnTransformer`.

### Model Layer

- `src/models/train.py`
	- Builds sklearn `Pipeline` with preprocessing + model.
	- Uses `RandomForestRegressor` baseline.
- `src/models/evaluate.py`
	- Computes MAE, MSE, RMSE, and R2.
- `src/models/predict.py`
	- Loads serialized model and performs inference on tabular inputs.

### Pipeline Layer

- `src/pipelines/train_pipeline.py`
	- Load data -> build features -> split -> train -> evaluate -> save artifacts.
- `src/pipelines/inference_pipeline.py`
	- Load model -> normalize input payload -> predict.

### Utility Layer

- `src/utils/config.py`
	- Shared constants and path configuration.
- `src/utils/logger.py`
	- Standardized logging setup.

## 6) End-to-End Workflow

### Training Workflow

1. Read raw data.
2. Construct feature matrix and target.
3. Split train/test.
4. Fit preprocessing + model pipeline.
5. Evaluate test performance.
6. Save model and metrics.

### Inference Workflow

1. Load persisted model artifact.
2. Convert user input to DataFrame schema.
3. Execute model pipeline prediction.
4. Return premium estimate to app/UI.

## 7) Installation and Environment Setup

### Prerequisites

- Python 3.12.x
- pip
- Git Bash, Command Prompt, or PowerShell

### Recommended Setup (Windows + Git Bash)

```bash
cd "d:/LCT File/MLOPs"
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Register Notebook Kernel (one-time)

```bash
python -m ipykernel install --user --name mlops-venv --display-name "MLOPs (3.12)"
```

### Verify Environment

```bash
python -c "import sys; print(sys.executable)"
python -m pip show ipykernel
python -m jupyter kernelspec list
```

Expected interpreter should point to `.venv/Scripts/python.exe`.

## 8) Running the Project

### Train Model

```bash
python -m src.pipelines.train_pipeline
```

### Run Tests

```bash
python -m pytest -q
```

### Launch Streamlit App

```bash
streamlit run app.py
```

## 9) Notebook Usage and Troubleshooting

### Select the Right Kernel in VS Code

1. Open notebook.
2. Use kernel picker in top-right.
3. Select `MLOPs (3.12)`.

### Common Error: `ModuleNotFoundError: No module named 'src'`

Cause:

- Notebook kernel working directory or python path does not include project root.

Fix options:

- Use the repository root as working folder.
- Ensure notebook cell inserts project root to `sys.path` before importing from `src`.
- Confirm the kernel is using the `.venv` interpreter.

### Common Error: `Mime type rendering requires nbformat>=4.2.0`

Cause:

- `nbformat` missing in active kernel environment or stale kernel state.

Fix:

```bash
source .venv/Scripts/activate
python -m pip install nbformat
```

Then restart notebook kernel and rerun cells in order.

### Kernel Looks Installed But Not Selectable

Try:

- Reload VS Code window.
- Ensure local Jupyter server is selected.
- Re-select interpreter from `.venv/Scripts/python.exe`.

## 10) Streamlit App Walkthrough

The app exposes two main views:

1. Predict Premium
	- Accepts customer profile inputs.
	- Returns monthly and annual premium estimates.

2. Dashboard
	- Displays model metrics and visual analysis.
	- Provides quick quality and distribution insights.

## 11) Testing and Quality Gates

Current tests in `tests/` provide baseline confidence for:

- Data loading and split assumptions.
- Feature/target separation behavior.
- Basic training and prediction validity.

Recommended CI quality gates:

- Run tests on every merge.
- Fail fast on schema contract breakages.
- Add smoke inference test using saved model artifact.

## 12) Artifacts and Metrics

### Output Artifacts

- `models/premium_model.joblib`: trained model pipeline.
- `models/training_metrics.json`: latest regression metrics.

### Baseline Metric Snapshot

From current metrics artifact (example values):

- MAE: 43.25
- MSE: 6802.76
- RMSE: 82.48
- R2: 0.9265

Interpretation:

- The model explains a high portion of variance in historical data.
- Prediction error remains non-zero; outputs should support decision-making, not replace policy/compliance controls.

## 13) Risks, Assumptions, and Constraints

### Risks

- Leakage risk if proxy variables are reintroduced.
- Drift risk when behavior or pricing patterns shift.
- Input data quality risk at inference time.

### Assumptions

- Training and inference schemas remain aligned.
- Historical patterns are reasonably representative.

### Constraints

- Single baseline model family in current implementation.
- No formal experiment tracking platform yet.
- Limited automated checks beyond unit/smoke scope.

## 14) Improvement Roadmap

### Business and Governance

- Define per-product acceptable error thresholds.
- Align decisioning flow with underwriting policy.
- Build stakeholder KPI dashboard (accuracy, adoption, drift).

### Technical and MLOps

- Add input schema validation for inference payloads.
- Introduce experiment tracking and model registry.
- Implement data-quality checks pre-train and pre-infer.
- Add scheduled retraining and drift monitoring.
- Add model explainability outputs for governance reviews.

## 15) Glossary

- Premium: amount charged for insurance coverage.
- Feature: model input variable.
- Target: variable being predicted (`premium`).
- Inference: generating predictions from a trained model.
- Artifact: persisted output such as model file or metrics JSON.
- Leakage: target information exposed to model inputs.

---

### Executive Summary

This repository delivers a clean baseline for insurance premium prediction with reproducible training, test coverage, artifact persistence, and a business-facing application layer. It is designed to be practical now and extensible for future production hardening.
