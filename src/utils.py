from pathlib import Path
import pandas as pd
import os
import joblib

from config import MODEL_DIR, REPORT_DIR
REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]

def validate_dataset(df, require_target=True):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("The uploaded dataset is empty or invalid.")
    required = REQUIRED_COLUMNS if require_target else [c for c in REQUIRED_COLUMNS if c != "Churn"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if "customerID" in df and df["customerID"].isna().any():
        raise ValueError("customerID contains missing values.")
    if require_target:
        invalid = set(df["Churn"].dropna().unique()) - {"Yes", "No", 0, 1}
        if invalid:
            raise ValueError(f"Unexpected Churn labels: {invalid}")
    return True

def save_dataframe(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def load_dataframe(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def display_dataset_info(df):
    print("Shape:", df.shape)
    print(df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

def get_numerical_columns(df):
    return df.select_dtypes(include="number").columns.tolist()

def get_categorical_columns(df):
    return df.select_dtypes(include=["object", "category"]).columns.tolist()

def save_model(model, filename):
    path = os.path.join(MODEL_DIR, filename)
    joblib.dump(model, path)
    print(f"Model saved: {path}")


def load_model(filename):
    path = os.path.join(MODEL_DIR, filename)
    return joblib.load(path)


def save_report(data, filename):
    path = os.path.join(REPORT_DIR, filename)
    data.to_csv(path, index=False)
    print(f"Report saved: {path}")
