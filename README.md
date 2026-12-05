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

The project removes exact duplicate rows, converts age from days to years, and applies explicit plausibility filters to height, weight, systolic pressure, and diastolic pressure. It requires systolic pressure to be greater than or equal to diastolic pressure and removes rows with missing required values.

These are project-specific data-quality filters, not universal clinical thresholds. The pipeline prints the number of records loaded, retained, and removed on each run. Do not quote a fixed cleaned-row count unless it was generated from the exact dataset version being discussed.

## Models and evaluation

Five baseline classifiers are compared:

- Logistic Regression
- Linear Support Vector Machine (LinearSVC)
- K-Nearest Neighbours
- Decision Tree
- Random Forest

The workflow uses a stratified train/test split. A validation subset carved from the training data selects the model; the held-out test split is reserved for final reporting. Standardisation is placed inside pipelines for models that require it, preventing the scaler from learning from validation or test records.

The pipeline reports accuracy, precision, recall, F1-score, and ROC-AUC. It also exports the selected model's classification report and confusion matrix. The best model is selected by validation accuracy, not by inspecting final test metrics.

**Fresh evaluation (uploaded dataset, reproducible split):** The supplied 70,000-row semicolon-separated dataset was processed with the current `src` pipeline. Cleaning retained 68,618 rows (1,382 removed). With `random_state=42` and a stratified 80/20 train/test split, Logistic Regression was selected using validation accuracy (0.7249). On the held-out test set of 13,724 records, it achieved accuracy **0.7249**, precision **0.7496**, recall **0.6667**, F1 **0.7057**, and ROC-AUC **0.7869**. Random Forest had the highest test accuracy among the five comparison models (**0.7252**), but model selection was based on validation accuracy, not test-set performance. Fresh outputs are stored in `reports/`. These are dataset-specific educational results, not clinical evidence. The earlier archived metrics have been replaced by this run's reports.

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
- `selected_model_test_metrics.csv`
- `classification_report.txt`
- `confusion_matrix.csv` and `confusion_matrix.png`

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
