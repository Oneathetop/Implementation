from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import (
    FEATURE_DATASET,
    FEATURE_NAMES,
    RANDOM_STATE,
    TEST_SIZE,
)


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "random_forest_model.joblib"
)
OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "processed"
    / "feature_importance.csv"
)


def phishing_roc_auc(model, X, y):
    phishing_index = list(model.classes_).index(0)
    probabilities = model.predict_proba(X)[:, phishing_index]
    return roc_auc_score((y == 0).astype(int), probabilities)


def extract_rf_shap(model, X):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X, check_additivity=False)

    values = np.asarray(values)
    phishing_class_index = list(model.classes_).index(0)

    if values.ndim == 3:
        class_values = values[:, :, phishing_class_index]
    elif values.ndim == 2:
        class_values = values
    elif isinstance(values, list):
        class_values = np.asarray(values[phishing_class_index])
    else:
        raise RuntimeError(f"Unexpected SHAP output shape: {values.shape}")

    return np.abs(class_values).mean(axis=0)


def main():
    df = pd.read_csv(FEATURE_DATASET)
    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    rf_model = joblib.load(MODEL_PATH)

    impurity = rf_model.feature_importances_

    permutation = permutation_importance(
        rf_model,
        X_test,
        y_test,
        scoring=phishing_roc_auc,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    shap_sample = X_test.sample(
        n=min(1000, len(X_test)),
        random_state=RANDOM_STATE,
    )
    shap_values = extract_rf_shap(rf_model, shap_sample)

    logistic_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])
    logistic_model.fit(X_train, y_train)
    standardized_coefficients = logistic_model.named_steps[
        "classifier"
    ].coef_[0]

    # Class 1 is the legitimate class; negate coefficients to express
    # the direction toward phishing (class 0).
    phishing_coefficients = -standardized_coefficients

    analysis = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "rf_impurity_importance": impurity,
        "rf_permutation_mean_auc_drop": permutation.importances_mean,
        "rf_permutation_std_auc_drop": permutation.importances_std,
        "rf_mean_abs_shap": shap_values,
        "logistic_phishing_coefficient": phishing_coefficients,
    })

    analysis["rf_impurity_rank"] = (
        analysis["rf_impurity_importance"].rank(
            ascending=False,
            method="min",
        ).astype(int)
    )
    analysis["rf_permutation_rank"] = (
        analysis["rf_permutation_mean_auc_drop"].rank(
            ascending=False,
            method="min",
        ).astype(int)
    )
    analysis["rf_shap_rank"] = (
        analysis["rf_mean_abs_shap"].rank(
            ascending=False,
            method="min",
        ).astype(int)
    )
    analysis["logistic_malicious_rank"] = (
        analysis["logistic_phishing_coefficient"].rank(
            ascending=False,
            method="min",
        ).astype(int)
    )

    analysis = analysis.sort_values(
        "rf_mean_abs_shap",
        ascending=False,
    )
    analysis.to_csv(OUTPUT_PATH, index=False)

    print(f"Rows analyzed: {len(df)}")
    print(f"SHAP sample: {len(shap_sample)}")
    print(f"Results saved to: {OUTPUT_PATH}")
    print("\nTop 15 by mean absolute SHAP:")
    print(
        analysis[
            [
                "feature",
                "rf_mean_abs_shap",
                "rf_impurity_importance",
                "rf_permutation_mean_auc_drop",
                "logistic_phishing_coefficient",
            ]
        ].head(15).to_string(index=False)
    )


if __name__ == "__main__":
    main()
