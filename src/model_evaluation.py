
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.utils import save_report


def evaluate_models(models, X_test, y_test):

    results = []

    for name, model in models.items():

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": auc
        })

        print("\n", name)
        print(classification_report(y_test, predictions, zero_division=0))
        print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC AUC", ascending=False
    )

    save_report(results_df, "model_comparison.csv")

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    return results_df
