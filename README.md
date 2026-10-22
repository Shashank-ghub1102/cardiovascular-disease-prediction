# Cardiovascular Disease Prediction

An educational machine-learning project that explores a cardiovascular disease dataset, cleans invalid records, visualizes feature patterns, and compares five baseline classifiers.

> **Disclaimer:** This is an educational portfolio project, not a medical diagnostic tool. It has not been clinically validated. Do not use predictions for healthcare decisions.

## Project structure

```text
cardiovascular-disease-prediction/
├── cardiovascular_disease_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   └── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

The notebook is currently in the repository root. Generated `models/` and `reports/` folders are created after training; they are not expected to exist in a fresh clone.

## Dataset

Use the cardiovascular disease dataset from a legitimate source and check its terms before redistribution. The CSV is not included in this repository.

The source file should be semicolon-separated and contain `cardio` as the binary target, with columns such as `age`, `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, and `active`.

- **Google Colab:** Upload the file as `cardio.csv` or `cardio_train.csv`. The notebook searches common Colab and local paths.
- **Local run:** Place it at `data/raw/cardio_train.csv`.

## Workflow

1. Inspect the dataset, missing values, and exact duplicate rows.
2. Remove exact duplicates, convert age from days to years, and apply documented project-specific measurement filters.
3. Explore target balance, numerical and categorical distributions, and feature correlations.
4. Split data into training and held-out test sets.
5. Use a validation subset of the training data to select a baseline model.
6. Compare Logistic Regression, KNN, Decision Tree, Random Forest, and Linear SVM on the held-out test set.
7. Report accuracy, precision, recall, F1-score, ROC-AUC, classification report, and confusion matrix.
8. Save the selected fitted model and metric CSV files.

## Run locally

Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies and train:

```bash
pip install -r requirements.txt
python -m src.train_model --data data/raw/cardio_train.csv
```

Or open `cardiovascular_disease_prediction.ipynb` in Jupyter or Google Colab and run all cells from top to bottom.

## Generated outputs

After a successful training run:

- `models/cardiovascular_disease_model.joblib` — selected model pipeline and feature order.
- `reports/model_comparison_results.csv` — held-out test metrics for each classifier.
- `reports/validation_model_selection.csv` — validation accuracy used to select the model.

## Results

A previous Colab export recorded the following **5-fold cross-validation scores on the training partition**. The source export is available in the project conversation; the rounded values are also saved in [reports/cross_validation_results.csv](reports/cross_validation_results.csv).

| Model | CV accuracy | CV precision | CV recall | CV F1 | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7278 | 0.7538 | 0.6679 | 0.7083 | 0.7924 |
| Random Forest | 0.7275 | 0.7383 | 0.6960 | 0.7165 | 0.7904 |
| Linear SVM | 0.7270 | 0.7574 | 0.6593 | 0.7050 | 0.7922 |
| KNN | 0.6946 | 0.6952 | 0.6817 | 0.6884 | 0.7432 |
| Decision Tree | 0.6552 | 0.6569 | 0.6343 | 0.6454 | 0.7117 |

In that recorded run, Logistic Regression had the highest mean CV accuracy and ROC-AUC; Random Forest had the highest mean CV recall and F1. The differences are small, so there is no single universally best model.

**Reproducibility note:** These are archived baseline scores from a prior Colab run using 5-fold cross-validation. The current notebook was subsequently revised to use a separate validation split for model selection, so rerun all notebook cells to generate fresh results that match the current code before presenting these values as the latest run. Do not treat these scores as clinical evidence.

## Limitations

- The comparison uses a single train/validation/test split rather than repeated cross-validation.
- The filtering thresholds are project-specific data-quality rules, not universal clinical cut-offs.
- Correlation and feature patterns do not establish causation.
- The dataset may contain sampling and measurement limitations.
- There has been no independent external validation or clinical evaluation.

This project is for learning and portfolio demonstration only.
