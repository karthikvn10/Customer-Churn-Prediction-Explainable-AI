# Explainable Customer Churn Prediction and Retention Optimization

An end-to-end machine learning project that predicts customer churn and supports data-driven customer retention decisions using Explainable AI (SHAP).

The project uses the IBM Telco Customer Churn dataset and compares multiple machine learning algorithms to identify customers who are at risk of leaving a service.

## Key Features

- Customer churn prediction using multiple ML algorithms.
- Comparison of Logistic Regression, Random Forest, XGBoost and LightGBM.
- Model explainability using SHAP.
- Customer retention recommendations.
- Cost-benefit analysis of retention campaigns.
- Model evaluation, calibration and threshold optimization.
- Interactive Streamlit dashboard.

## Tech Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM
- **Explainable AI:** SHAP
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Dashboard:** Streamlit

## Dataset

Uses the IBM Telco Customer Churn dataset.

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the dataset source and place it inside `data/raw/`.

Note: The dataset billing values are not INR. INR amounts displayed in the dashboard are independent illustrative business assumptions.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/karthikvn10/Customer-Churn-Prediction-Explainable-AI.git
cd Customer-Churn-Prediction-Explainable-AI
```

Create and activate a virtual environment:

```bash
python -m venv venv
.\venv\Scripts\Activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution Workflow

Run the following commands from the project root in order:

```bash
python notebooks/01_data_exploration.py
python -m src.data_preprocessing
python -m src.model_training
python -m src.model_evaluation
python -m src.calibration
python -m src.threshold_optimization
python -m src.shap_explainer
streamlit run dashboard/app.py
```

## Important Methodological Notes

- `customerID` is excluded from model predictors.
- `gender` and `SeniorCitizen` are reserved for fairness auditing.
- Stratified train, validation and test splitting is used.
- The final test set is kept separate from model training, calibration and threshold selection.
- Preprocessing is integrated into the cross-validation pipeline.
- Model performance is reported only after actual execution.
- SHAP explains the underlying base estimator, not the calibration mapping.
- Retention cost-benefit assumptions are illustrative.
- The cross-sectional dataset does not establish causal reasons for churn or genuine temporal drift.

## Current Implementation Scope

The repository provides a baseline machine learning workflow with extension points for further research and improvement.

Potential improvements include:
- Nested or properly isolated hyperparameter tuning.
- Fold-wise SMOTENC experiments.
- Out-of-fold calibration and threshold selection.
- Paired bootstrap model comparisons.
- Subgroup fairness reporting.
- Detailed per-customer SHAP explanations.

These extensions are not claimed as completed features.

## License and Data

Respect the dataset provider's terms. Do not commit raw customer-level data or serialized model artifacts containing sensitive information.
