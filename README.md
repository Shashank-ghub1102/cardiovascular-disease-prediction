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

The notebook calculates metrics at runtime. No fixed performance figures are stated here because the exact values depend on the dataset version, cleaning filters, and run. Add a results table after a fresh successful run and report metrics from the generated CSV.

## Limitations

- The comparison uses a single train/validation/test split rather than repeated cross-validation.
- The filtering thresholds are project-specific data-quality rules, not universal clinical cut-offs.
- Correlation and feature patterns do not establish causation.
- The dataset may contain sampling and measurement limitations.
- There has been no independent external validation or clinical evaluation.

This project is for learning and portfolio demonstration only.
