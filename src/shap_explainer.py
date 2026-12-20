
import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from config import REPORT_DIR


def explain_model(model, X_train, X_test, preprocessor):

    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train.toarray() if hasattr(X_train, "toarray") else X_train,
        columns=feature_names
    )

    X_test_df = pd.DataFrame(
        X_test.toarray() if hasattr(X_test, "toarray") else X_test,
        columns=feature_names
    )

    sample = X_test_df.iloc[:100]

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        if len(np.asarray(shap_values).shape) == 3:
            shap_values = shap_values[:, :, 1]

    except Exception:
        explainer = shap.Explainer(model.predict_proba, sample)
        shap_values = explainer(sample).values[:, :, 1]

    plt.figure()
    shap.summary_plot(
        shap_values,
        sample,
        show=False,
        max_display=15
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "shap_summary.png"),
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP explanation saved successfully.")

    return shap_values
