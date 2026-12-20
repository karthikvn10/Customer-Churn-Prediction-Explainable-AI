
import pandas as pd

from sklearn.metrics import (
    recall_score,
    accuracy_score
)


def analyze_fairness(audit_data, y_test, predictions):

    results = []

    audit = audit_data.copy()

    audit["Actual"] = list(y_test)
    audit["Predicted"] = list(predictions)

    for column in ["gender", "SeniorCitizen"]:

        for group, data in audit.groupby(column):

            results.append({
                "Attribute": column,
                "Group": str(group),
                "Customers": len(data),
                "Accuracy": accuracy_score(
                    data["Actual"], data["Predicted"]
                ),
                "Recall": recall_score(
                    data["Actual"],
                    data["Predicted"],
                    zero_division=0
                )
            })

    result_df = pd.DataFrame(results)

    print("\nFAIRNESS ANALYSIS")
    print(result_df.to_string(index=False))

    result_df.to_csv(
        "reports/fairness_report.csv",
        index=False
    )

    return result_df
