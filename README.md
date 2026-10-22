# Cardiovascular Disease Prediction

An educational machine-learning project exploring a cardiovascular dataset, cleaning records, visualizing patterns, and comparing five baseline classifiers.

> **Medical disclaimer:** This is for educational purposes only, not a clinical diagnostic tool. Do not use predictions for healthcare decisions.

## Dataset and preprocessing
- Input: 70,000 rows and 13 columns in a semicolon-separated CSV.
- Removed the record identifier, converted age from days to years, and applied plausibility filters to height, weight, and blood pressure.
- Rows after cleaning: **68,594**; rows removed: **1,406**.
- Target: `cardio` (0 = no recorded CVD, 1 = recorded CVD).
- The dataset is not bundled; check its source and redistribution terms.

## Models and methodology
Compared Linear SVM, KNN, Decision Tree, Logistic Regression, and Random Forest. Used a stratified 80/20 train/test split and stratified 5-fold cross-validation on the training split. The final test split was held out. Scaling is performed inside pipelines where required.

## Cross-validation results (training split)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7270 | 0.7524 | 0.6681 | 0.7077 | 0.7909 |
| SVM (LinearSVC) | 0.7257 | 0.7552 | 0.6594 | 0.7040 | 0.7908 |
| Random Forest | 0.7256 | 0.7355 | 0.6956 | 0.7150 | 0.7886 |
| KNN | 0.6919 | 0.6945 | 0.6739 | 0.6840 | 0.7418 |
| Decision Tree | 0.6581 | 0.6595 | 0.6388 | 0.6490 | 0.7103 |

## Final held-out test results

Logistic Regression was selected based on mean cross-validation accuracy, then evaluated on the held-out test set.

| Metric | Value |
|---|---:|
| Accuracy | 0.7298 |
| Precision | 0.7537 |
| Recall | 0.6743 |
| F1-score | 0.7118 |
| ROC-AUC | 0.7921 |

The final test set contains 13,719 records. Detailed metrics are saved in [reports/final_test_metrics.csv](reports/final_test_metrics.csv) and the classification report is in [reports/classification_report.txt](reports/classification_report.txt). Cross-validation metrics are in [reports/cross_validation_results.csv](reports/cross_validation_results.csv).

## Run in Google Colab
1. Open `cardiovascular_disease_prediction.ipynb`.
2. Upload the semicolon-separated `cardio.csv` when prompted.
3. Choose **Runtime → Run all**.
4. Download the generated model and reports from the Colab file pane, or save them to Google Drive.

The notebook creates a model artifact and model-comparison CSV after successful training. The downloadable project bundle also contains a locally trained model artifact and plots.

## Limitations
- Baseline models and a single held-out split; no hyperparameter search or external validation.
- Dataset biases and measurement quality may affect performance.
- The filtering rules are project-specific data-cleaning rules, not clinical thresholds.
- These scores do not establish clinical utility.
