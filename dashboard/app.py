
import os
import sys
import joblib
import streamlit as st
import pandas as pd

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from config import MODEL_DIR
from src.utils import validate_dataset
from src.recommendation_engine import generate_recommendation
from src.cost_benefit import calculate_retention_benefit


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction System")
st.caption("Explainable AI Based Customer Retention Optimization")

# Check saved models
model_path = os.path.join(MODEL_DIR, "best_model.pkl")
preprocessor_path = os.path.join(MODEL_DIR, "preprocessor.pkl")
threshold_path = os.path.join(MODEL_DIR, "threshold.pkl")

if not all(os.path.exists(path) for path in [
    model_path, preprocessor_path, threshold_path
]):
    st.warning("Please run train.py before using the dashboard.")
    st.stop()

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)
threshold = joblib.load(threshold_path)

st.sidebar.header("Customer Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)

budget = st.sidebar.number_input(
    "Retention Budget (₹)",
    min_value=0,
    value=10000,
    step=500
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        validate_dataset(df, require_target=False)

        st.subheader("Uploaded Customer Dataset")
        st.dataframe(df.head(10), use_container_width=True)

        # Prepare features
        X = df.drop(
            columns=["customerID", "gender", "SeniorCitizen"],
            errors="ignore"
        ).copy()

        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"], errors="coerce"
        )

        # Transform data
        X_processed = preprocessor.transform(X)

        # Predict
        probabilities = model.predict_proba(X_processed)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results = df.copy()

        results["Churn_Probability"] = probabilities * 100

        results["Predicted_Churn"] = [
            "Yes" if p == 1 else "No"
            for p in predictions
        ]

        recommendations = [
            generate_recommendation(p)["Recommendation"]
            for p in probabilities
        ]

        results["Risk_Level"] = [
            generate_recommendation(p)["Risk Level"]
            for p in probabilities
        ]

        results["Recommendation"] = recommendations

        # Dashboard metrics
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(results))

        col2.metric(
            "Predicted Churn",
            int(predictions.sum())
        )

        col3.metric(
            "Average Churn Probability",
            f"{probabilities.mean() * 100:.2f}%"
        )

        # Results
        st.subheader("Customer Churn Analysis")

        st.dataframe(
            results,
            use_container_width=True
        )

        # Risk distribution
        st.subheader("Risk Distribution")

        st.bar_chart(
            results["Risk_Level"].value_counts()
        )

        # Retention optimization
        st.subheader("Retention Budget Optimization")

        retention = calculate_retention_benefit(
            probabilities,
            budget
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Customers Selected",
            retention["customers_selected"]
        )

        col2.metric(
            "Campaign Cost",
            f"₹{retention['total_cost']:,.0f}"
        )

        col3.metric(
            "Expected Net Benefit",
            f"₹{retention['net_benefit']:,.2f}"
        )

        # Download
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Report",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv"
        )

        # SHAP explanation
        shap_path = "reports/shap_summary.png"

        if os.path.exists(shap_path):
            st.subheader("Model Explainability - SHAP")
            st.image(shap_path, use_container_width=True)

    except Exception as e:
        st.error(f"Error processing dataset: {e}")

else:
    st.info("Upload a customer CSV file using the sidebar to begin.")
