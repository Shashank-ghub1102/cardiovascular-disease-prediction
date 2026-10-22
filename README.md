# Cardiovascular Disease Prediction

Educational machine-learning project for exploratory data analysis, preprocessing, and comparison of classification models on a cardiovascular dataset.

> **Disclaimer:** This is a learning/portfolio project, not a medical diagnostic tool. Do not use predictions for healthcare decisions.

## Project structure

```text
cardiovascular-disease-prediction/
├── data/
│   └── raw/                         # Put cardio_train.csv here (dataset not included)
├── notebooks/
│   └── cardiovascular_disease_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   └── train_model.py
├── .gitignore
├── requirements.txt
└── README.md
```

The `models/` and `reports/` folders are created automatically when training runs successfully. They are intentionally absent from a fresh clone because model binaries and result files are generated outputs, not source files.

## Dataset setup

Place your semicolon-separated `cardio_train.csv` at `data/raw/cardio_train.csv`. The dataset should contain the target column `cardio` and fields such as `age`, `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, and `active`.

The dataset is not included in this repository. Use a legitimate source and check its license before redistributing it.

## Setup and run

Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install requirements and train:

```bash
pip install -r requirements.txt
python -m src.train_model --data data/raw/cardio_train.csv
```

Or open `notebooks/cardiovascular_disease_prediction.ipynb` in Jupyter.

## What it does

- Exploratory data analysis and visualizations
- Correlation matrix
- Basic data validation and cleaning
- Stratified train/test split
- Logistic Regression, KNN, Decision Tree, Random Forest, and Linear SVM comparison
- Accuracy, precision, recall, F1-score, ROC-AUC, and confusion-matrix evaluation in the notebook

After training, generated outputs include:
- `models/cardiovascular_disease_model.joblib`
- `reports/model_comparison_results.csv`

Performance depends on the dataset and preprocessing; use actual run results rather than hard-coded estimates. Correlation does not establish causation, and this project has no external or clinical validation.
