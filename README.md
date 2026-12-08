# Credit Card Fraud Detection with SMOTE, XGBoost & Threshold Tuning

A machine learning classification project detecting fraudulent transactions on a severely imbalanced credit card dataset (`~0.17%` fraud) using **SMOTE**, **XGBoost**, a **Linear SVM** baseline, and decision threshold optimization.

## Key Steps
- **Data Cleaning & Exploration:** Loaded 284,807 transactions (`30` features + `Class`), confirmed 0 missing values, removed 1,081 duplicate rows (leaving 283,253 normal and 473 fraud cases), and visualized the class distribution.
- **Splitting, Scaling & Resampling:** Performed a stratified 60/20/20 train-validation-test split (`170,235` train, `56,745` validation, `56,746` test), standardized features with `StandardScaler`, and applied **SMOTE** strictly to the training set (`169,951` samples per class).
- **Model Training:** Trained a class-balanced `LinearSVC` baseline on a stratified 30,000-sample subset alongside an `XGBClassifier` (`n_estimators=300`, `max_depth=6`, `learning_rate=0.05`) on the SMOTE-balanced training set.
- **Threshold Tuning & Interpretation:** Swept decision thresholds (`0.05–0.95`) on validation probabilities to maximize F1-score (selecting `0.90`), plotted ROC and Precision-Recall curves, analyzed the test confusion matrix (`TN=56,645`, `FP=6`, `FN=20`, `TP=75`), and extracted the top 15 feature importances (`V14` led at `51.36%`, followed by `V10`, `V12`, and `V4`).

## Results
- **SVM Baseline (Validation Set):** Precision: 6.53% | Recall: 80.85% | F1: 12.09% | ROC-AUC: 91.18% | PR-AUC: 57.35%
- **XGBoost + SMOTE (Test Set, default 0.50):** Precision: 70.00% | Recall: 83.00% | F1: 76.00%
- **XGBoost + SMOTE + Threshold (0.90) (Test Set):** Precision: 92.59% | Recall: 78.95% | **F1: 85.23%** | ROC-AUC: **98.02%** | PR-AUC: **83.59%**

## Tech Stack
Python, NumPy, Pandas, Scikit-learn, Imbalanced-learn (SMOTE), XGBoost, Matplotlib

## Run
Place `creditcard.csv` in the project directory, install `xgboost` and `imbalanced-learn`, and run the notebook in Jupyter Notebook or Google Colab.
```[cite: 12]
