"""Train, compare, and save baseline classifiers for the educational project."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data_preprocessing import load_data, clean_data

RANDOM_STATE = 42


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE, min_samples_leaf=5
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1,
            random_state=RANDOM_STATE, class_weight="balanced_subsample"
        ),
        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/cardio_train.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    data = clean_data(load_data(args.data))
    X, y = data.drop(columns=["cardio"]), data["cardio"]

    # Keep the final test set untouched for model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    models = build_models()
    validation_rows = []
    for name, model in models.items():
        print(f"Validation run: {name}...")
        model.fit(X_fit, y_fit)
        validation_rows.append({
            "model": name,
            "validation_accuracy": accuracy_score(y_val, model.predict(X_val)),
        })

    validation = pd.DataFrame(validation_rows).sort_values(
        "validation_accuracy", ascending=False
    ).reset_index(drop=True)
    best_name = str(validation.iloc[0]["model"])
    print("\nValidation-based selection:\n", validation.to_string(index=False))
    print(f"Selected model: {best_name}")

    # Refit all models on the complete training split for final comparison.
    rows, fitted = [], {}
    for name, model in models.items():
        print(f"Final test evaluation: {name}...")
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        score = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(X_test)
        )
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, score),
        })

    results = pd.DataFrame(rows)
    print("\nFinal held-out test comparison:\n",
          results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    root = Path(__file__).resolve().parents[1]
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": fitted[best_name], "model_name": best_name, "features": list(X.columns)},
        root / "models" / "cardiovascular_disease_model.joblib",
    )
    results.to_csv(root / "reports" / "model_comparison_results.csv", index=False)
    validation.to_csv(root / "reports" / "validation_model_selection.csv", index=False)
    print(f"Saved selected model: {root / 'models' / 'cardiovascular_disease_model.joblib'}")
    print(f"Saved reports in: {root / 'reports'}")
    print("Educational use only; not a medical diagnostic tool.")


if __name__ == "__main__":
    main()
