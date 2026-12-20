
import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import MODEL_DIR
from src.data_preprocessing import preprocess_data
from src.utils import save_model


def train_models(df):

    print("\nStarting Customer Churn Model Training...\n")

    # Step 1: Preprocess dataset
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        audit_data
    ) = preprocess_data(df)

    # Step 2: Save preprocessing pipeline
    joblib.dump(
        preprocessor,
        os.path.join(MODEL_DIR, "preprocessor.pkl")
    )

    # Step 3: Define models
    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            verbosity=-1
        )
    }

    trained_models = {}

    # Step 4: Train each model
    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_train, y_train)

        trained_models[name] = model

        # Step 5: Save trained model
        filename = name.lower().replace(" ", "_") + ".pkl"

        save_model(model, filename)

        print(f"{name} training completed.\n")

    print("All models trained successfully!")

    return (
        trained_models,
        X_test,
        y_test,
        audit_data
    )
