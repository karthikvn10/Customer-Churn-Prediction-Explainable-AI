"""Run with: python notebooks/01_data_exploration.py"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_RAW, DATASET_NAME

df = pd.read_csv(DATA_RAW / DATASET_NAME)
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe(include="all").T)
print("Missing:\n", df.isna().sum())
print("Duplicates:", df.duplicated().sum())
print("Churn counts:\n", df["Churn"].value_counts(dropna=False))
print("Churn percentage:\n", df["Churn"].value_counts(normalize=True) * 100)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
sns.countplot(data=df, x="Churn")
plt.title("Churn Distribution")
plt.tight_layout()
plt.show()

for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
    sns.histplot(data=df, x=col, kde=True)
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.show()

for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
    if col in df:
        pd.crosstab(df[col], df["Churn"], normalize="index").mul(100).plot(kind="bar")
        plt.title(f"Churn rate by {col}")
        plt.ylabel("Percent")
        plt.tight_layout()
        plt.show()

numeric = df.select_dtypes(include="number")
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.show()
