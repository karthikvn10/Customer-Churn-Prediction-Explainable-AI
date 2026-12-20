import pandas as pd
from src.utils import validate_dataset, REQUIRED_COLUMNS

def test_required_schema():
    sample = {c: ["x"] for c in REQUIRED_COLUMNS}
    sample["Churn"] = ["Yes"]
    sample["customerID"] = ["id-1"]
    df = pd.DataFrame(sample)
    assert validate_dataset(df)
