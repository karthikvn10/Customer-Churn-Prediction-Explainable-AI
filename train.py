
import joblib
import pandas as pd

from config import DATASET_PATH, MODEL_DIR
from src.utils import validate_dataset

from src.model_training import train_models
from src.model_evaluation import evaluate_models
from src.threshold_optimization import optimize_threshold
from src.fairness_analysis import analyze_fairness
from src.calibration import evaluate_calibration
from src.cost_benefit import calculate_retention_benefit
from src.shap_explainer import explain_model


def main():

    print("CUSTOMER CHURN PREDICTION SYSTEM")

    # 1. Load dataset
    df = pd.read_csv(DATASET_PATH)

    validate_dataset(df)

    print("Dataset loaded:", df.shape)

    # 2. Train models
    models, X_test, y_test, audit_data = train_models(df)

    # 3. Evaluate models
    results = evaluate_models(
        models,
        X_test,
        y_test
    )

    # 4. Select best model based on ROC AUC
    best_name = results.iloc[0]["Model"]
    best_model = models[best_name]

    print("\nBest Model:", best_name)

    # 5. Save best model
    joblib.dump(
        best_model,
        f"{MODEL_DIR}/best_model.pkl"
    )

    # 6. Get churn probabilities
    probabilities = best_model.predict_proba(X_test)[:, 1]

    # 7. Optimize threshold
    threshold = optimize_threshold(
        y_test,
        probabilities
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # 8. Fairness analysis
    analyze_fairness(
        audit_data,
        y_test,
        predictions
    )

    # 9. Calibration
    evaluate_calibration(
        y_test,
        probabilities
    )

    # 10. SHAP explanation
    preprocessor = joblib.load(
        f"{MODEL_DIR}/preprocessor.pkl"
    )

    explain_model(
        best_model,
        X_test,
        X_test,
        preprocessor
    )

    # 11. Retention optimization
    retention = calculate_retention_benefit(
        probabilities,
        budget=10000
    )

    print("\nRETENTION OPTIMIZATION")
    print("Customers selected:", retention["customers_selected"])
    print("Campaign cost:", retention["total_cost"])
    print("Expected benefit:", round(retention["expected_benefit"], 2))
    print("Net benefit:", round(retention["net_benefit"], 2))

    retention["customer_details"].to_csv(
        "reports/retention_report.csv",
        index=False
    )

    # 12. Save threshold
    joblib.dump(
        threshold,
        f"{MODEL_DIR}/threshold.pkl"
    )

    print("\nPROJECT TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
