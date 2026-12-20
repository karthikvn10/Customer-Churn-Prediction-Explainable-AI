
import os

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

# Create directories if they do not exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Dataset
DATASET_PATH = os.path.join(
    DATA_DIR,
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
# Target column
TARGET_COLUMN = "Churn"

# Columns to remove
DROP_COLUMNS = ["customerID"]

# Training settings
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Models
MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "LightGBM"
]

# Retention optimization assumptions (illustrative INR)
CONTACT_COST = 50
OFFER_COST = 500
CUSTOMER_MARGIN = 6000
RETENTION_SUCCESS_RATE = 0.20
