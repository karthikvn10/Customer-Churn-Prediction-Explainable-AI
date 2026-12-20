# Explainable Customer Churn Prediction and Retention Optimization

An end-to-end machine-learning project using the IBM Telco Customer Churn dataset. It compares Logistic Regression, Random Forest, XGBoost and LightGBM, provides model explanations with SHAP, and estimates retention campaign economics.

## Dataset

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the IBM Telco Customer Churn dataset source and place it in `data/raw/`. The dataset's billing values are not INR. INR amounts in the dashboard are independent illustrative business assumptions.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```

## Run order

Run commands from the project root:

```powershell
python notebooks/01_data_exploration.py
python -m src.data_preprocessing
python -m src.model_training
python -m src.model_evaluation
python -m src.calibration
python -m src.threshold_optimization
python -m src.shap_explainer
streamlit run dashboard/app.py
```

## Important methodological notes

- `customerID` is excluded from predictors.
- `gender` and `SeniorCitizen` are held out for fairness auditing and are not default model inputs.
- The train/validation/test split is stratified.
- The final test split is not used by model training, calibration or threshold selection.
- Preprocessing is placed inside the cross-validation pipeline.
- Cross-validation results are generated from actual execution; no performance values are claimed in advance.
- SHAP explains the underlying base estimator. If calibration is applied, the explanation is not a direct explanation of the calibration mapping.
- Cost-benefit assumptions are illustrative and should be validated with real campaign outcomes.
- This public cross-sectional dataset cannot establish causal reasons for churn or support genuine temporal drift analysis.

## Current implementation scope

The repository provides a working baseline workflow and extension points. For a rigorous final submission, add nested or properly isolated tuning, fold-wise SMOTENC experiments, out-of-fold calibration/threshold selection, paired bootstrap comparisons, subgroup reporting, and full per-customer SHAP dashboard explanations. These are not claimed as completed by this starter implementation.

## License and data

Respect the dataset provider's terms. Do not commit raw customer-level data or serialized model artifacts containing sensitive information.
