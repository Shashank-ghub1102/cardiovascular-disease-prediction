# Cardiovascular Disease Prediction

An educational binary-classification project that explores a public cardiovascular dataset, performs data cleaning and exploratory data analysis, compares five baseline classifiers, and evaluates a selected model on held-out data.

> **Medical disclaimer:** This is an educational machine-learning exercise, not a medical diagnostic tool. Its predictions and metrics must not be used for healthcare decisions.

## Project workflow

1. Load and inspect the semicolon-separated dataset.
2. Remove duplicate records, convert age from days to years, and apply documented plausibility filters.
3. Explore target balance, numerical distributions, categorical variables, and feature correlations.
4. Split the data with stratification into training and held-out test sets.
5. Compare Logistic Regression, Linear SVM, K-Nearest Neighbours, Decision Tree, and Random Forest.
6. Select a model using a validation subset of the training data.
7. Evaluate the model comparison on the untouched test set and save reports and a fitted pipeline.

## Dataset

The notebook expects a CSV file named `cardio.csv` or `cardio_train.csv`, separated by semicolons (`;`). The target is `cardio` (0 = no recorded CVD, 1 = recorded CVD). The source `age` field is stored in days and converted to years. The identifier field `id` is excluded from modelling.

The dataset is not bundled in this repository. Obtain it from the original dataset source and confirm its licence/redistribution terms before sharing a copy. Place it at `data/raw/cardio_train.csv` or upload it to the Colab session.

## Data cleaning

The notebook removes exact duplicate records and applies project-specific filters to height, weight, systolic pressure, and diastolic pressure. It also requires systolic pressure to be greater than or equal to diastolic pressure and drops remaining missing values.

These thresholds are explicit project cleaning rules, not universal clinical thresholds. The notebook prints the number of records removed so the impact can be reported transparently.

The checked analysis retained **68,594 records** from 70,000 source rows after the project cleaning rules, removing **1,406 records**.

## Models and evaluation

Five classifiers are compared:

- Logistic Regression
- Linear Support Vector Machine (LinearSVC)
- K-Nearest Neighbours
- Decision Tree
- Random Forest

A stratified 80/20 train/test split is created. Model selection is performed using a separate validation subset carved from the training split. The final test split is kept out of model selection. Scaling is performed inside pipelines for the models that require it.

### Cross-validation metrics from the saved report

The repository's saved cross-validation report contains the following metrics:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7270 | 0.7524 | 0.6681 | 0.7077 | 0.7909 |
| Linear SVM | 0.7257 | 0.7552 | 0.6594 | 0.7040 | 0.7908 |
| Random Forest | 0.7256 | 0.7355 | 0.6956 | 0.7150 | 0.7886 |
| KNN | 0.6919 | 0.6945 | 0.6739 | 0.6840 | 0.7418 |
| Decision Tree | 0.6581 | 0.6595 | 0.6388 | 0.6490 | 0.7103 |

### Saved held-out test metrics

The checked report records Logistic Regression as the selected model and the following test metrics on **13,719 held-out records**:

| Metric | Value |
|---|---:|
| Accuracy | 0.7298 |
| Precision | 0.7537 |
| Recall | 0.6743 |
| F1-score | 0.7118 |
| ROC-AUC | 0.7921 |

**Reproducibility note:** The saved cross-validation and final-test reports are existing project artifacts. The current notebook code in the repository uses a validation split for selection and then evaluates all candidates on the held-out test set. Run the notebook from start to finish to regenerate a fresh set of outputs; results may differ if the dataset or code changes.

Detailed reports:
- [Cross-validation results](reports/cross_validation_results.csv)
- [Final test metrics](reports/final_test_metrics.csv)
- [Classification report](reports/classification_report.txt)

## Run locally

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook cardiovascular_disease_prediction.ipynb
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook cardiovascular_disease_prediction.ipynb
```

Place the semicolon-separated dataset at `data/raw/cardio_train.csv`, or upload it when running in Google Colab. Run the notebook cells in order. For the standalone training script, install dependencies and execute `python -m src.train_model --data data/raw/cardio_train.csv` from the repository root.

## Outputs

The notebook generates:
- Exploratory data analysis plots and a correlation heatmap
- A five-model comparison table
- ROC curves and a confusion matrix
- `cardiovascular_disease_model.joblib`
- `model_comparison_results.csv`
- `validation_model_selection.csv`

Existing checked reports are retained in `reports/`.

## Limitations

- The project uses baseline classifiers without broad hyperparameter optimisation.
- A single train/test partition does not establish robustness across populations or data sources.
- Class labels and coded variables have dataset-specific meanings.
- Measurement quality, sampling, and preprocessing rules can affect results.
- No external validation or clinical validation has been performed.
- Performance metrics do not establish clinical utility, causation, or diagnostic reliability.

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, Jupyter Notebook.

## Author

Shashank — [GitHub](https://github.com/Shashank-ghub1102) · [LinkedIn](https://www.linkedin.com/in/shashank-r-b856b0336/)
