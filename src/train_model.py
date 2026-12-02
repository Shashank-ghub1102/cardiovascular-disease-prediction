"""Train, compare, and save baseline classifiers for the educational project."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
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
    """Return baseline classifiers; scaling is fitted only on training data."""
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
    if not 0.1 <= args.test_size <= 0.4:
        parser.error("--test-size must be between 0.1 and 0.4")

    raw = load_data(args.data)
    data = clean_data(raw)
    print(f"Rows loaded: {len(raw):,}; rows after cleaning: {len(data):,}; removed: {len(raw)-len(data):,}")
    X, y = data.drop(columns=["cardio"]), data["cardio"]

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

    results = pd.DataFrame(rows).sort_values(
        "accuracy", ascending=False
    ).reset_index(drop=True)
    selected = fitted[best_name]
    selected_pred = selected.predict(X_test)
    selected_score = (
        selected.predict_proba(X_test)[:, 1]
        if hasattr(selected, "predict_proba")
        else selected.decision_function(X_test)
    )
    selected_metrics = {
        "selected_model": best_name,
        "accuracy": accuracy_score(y_test, selected_pred),
        "precision": precision_score(y_test, selected_pred, zero_division=0),
        "recall": recall_score(y_test, selected_pred, zero_division=0),
        "f1": f1_score(y_test, selected_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, selected_score),
        "test_records": len(y_test),
        "random_state": RANDOM_STATE,
    }
    report = classification_report(
        y_test, selected_pred,
        target_names=["No recorded CVD", "Recorded CVD"],
        zero_division=0,
    )

    root = Path(__file__).resolve().parents[1]
    models_dir, reports_dir = root / "models", root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": selected, "model_name": best_name, "features": list(X.columns)},
        models_dir / "cardiovascular_disease_model.joblib",
    )
    results.to_csv(reports_dir / "model_comparison_results.csv", index=False)
    validation.to_csv(reports_dir / "validation_model_selection.csv", index=False)
    pd.DataFrame([selected_metrics]).to_csv(
        reports_dir / "selected_model_test_metrics.csv", index=False
    )
    (reports_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(
        confusion_matrix(y_test, selected_pred),
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).to_csv(reports_dir / "confusion_matrix.csv")

    print("\nHeld-out test comparison:\n",
          results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSelected model test metrics:", selected_metrics)
    print("\nClassification report:\n", report)
    print(f"Saved model: {models_dir / 'cardiovascular_disease_model.joblib'}")
    print(f"Saved reports: {reports_dir}")
    print("Educational use only; not a medical diagnostic tool.")


if __name__ == "__main__":
    main()
