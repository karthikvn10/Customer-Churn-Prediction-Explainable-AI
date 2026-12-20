
import os
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from config import REPORT_DIR


def evaluate_calibration(y_test, probabilities):

    actual, predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    brier = brier_score_loss(
        y_test,
        probabilities
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        predicted,
        actual,
        marker="o",
        label="Model"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Actual Churn Frequency")
    plt.title("Model Calibration Curve")
    plt.legend()
    plt.grid()

    plt.savefig(
        os.path.join(REPORT_DIR, "calibration_curve.png")
    )

    plt.close()

    print("Brier Score:", brier)

    return brier
