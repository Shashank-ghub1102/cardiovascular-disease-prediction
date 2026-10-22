# Cardiovascular Disease Prediction

An educational machine-learning project for exploratory data analysis, feature correlation, and comparison of classifiers on a cardiovascular dataset.

> **Disclaimer:** This is a student learning project, not a medical diagnostic tool. Never use its predictions for healthcare decisions.

## Repository structure

```text
cardiovascular-disease-prediction/
├── data/
│   ├── raw/                 # Put cardio_train.csv here (not committed)
│   └── processed/           # Generated cleaned data
├── models/                  # Saved trained model artifacts
├── notebooks/
│   └── cardiovascular_disease_prediction.ipynb
├── reports/
│   └── figures/             # Optional exported charts
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   └── train_model.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Project features
- EDA and visualizations
- Correlation matrix
- Data cleaning and age conversion
- Stratified train/test split
- Comparison of Logistic Regression, KNN, Decision Tree, Random Forest, and Linear SVM
- Accuracy, precision, recall, F1-score, ROC-AUC, ROC curves, and confusion matrix

## Dataset setup
The project expects a semicolon-separated CSV named `cardio_train.csv`, with a target column named `cardio`. The common dataset format stores age in days and may include an `id` column.

1. Obtain the dataset from your course or another legitimate source.
2. Place it at `data/raw/cardio_train.csv`.
3. The dataset is intentionally not included in this repository. Do not commit private or licensed data without permission.
4. When running the notebook, set `DATA_PATH` to `../data/raw/cardio_train.csv` if the notebook's working directory is `notebooks/`.

## Run locally
```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m src.train_model --data data/raw/cardio_train.csv
```

To open the notebook:
```bash
jupyter notebook notebooks/cardiovascular_disease_prediction.ipynb
```

Expected columns: `age`, `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, `active`, `cardio`.

## Outputs
- `models/cardiovascular_disease_model.joblib`
- `reports/model_comparison_results.csv`

## Limitations
A single train/test split can vary; cross-validation and external validation are recommended. Correlation does not imply causation, and the dataset's representativeness, label quality, and clinical validity are not established. This project is for education and portfolio demonstration only.
