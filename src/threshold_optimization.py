
import numpy as np

from sklearn.metrics import f1_score


def optimize_threshold(y_test, probabilities):

    thresholds = np.arange(0.10, 0.91, 0.01)

    best_threshold = 0.5
    best_f1 = 0

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    print("\nBest Threshold:", round(best_threshold, 2))
    print("Best F1 Score:", round(best_f1, 4))

    return best_threshold
