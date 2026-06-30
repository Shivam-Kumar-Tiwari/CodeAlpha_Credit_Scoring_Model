# Credit Scoring Machine Learning Project

## Project Description

This project builds a complete machine learning pipeline to predict whether a
loan applicant has good or bad credit risk. It follows a production-style
workflow with data cleaning, feature engineering, exploratory data analysis,
model comparison, cross-validation, hyperparameter tuning, evaluation, and model
serialization with Joblib.

The final trained model is saved in:

```text
models/best_credit_scoring_model.joblib
```

## Dataset

The project uses the public German Credit dataset, originally from the UCI
Machine Learning Repository and available through OpenML as `credit-g`.

- Rows: 1,000 applicants
- Target: `class`
- Target labels: `good`, `bad`
- Problem type: Binary classification
- Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The cached dataset is stored in:

```text
data/raw/german_credit.csv
data/processed/german_credit_engineered.csv
```

## Installation

```bash
cd Credit_Scoring
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

## Usage

Run the full training pipeline:

```bash
python main.py
```

The pipeline performs:

- Data loading from cached CSV or OpenML
- Data cleaning and duplicate checks
- Missing value handling through preprocessing pipelines
- Feature engineering
- EDA plot generation
- Train/test split with stratification
- Cross-validation for Logistic Regression, Decision Tree, Random Forest, and
  Gradient Boosting
- Optional XGBoost support if `xgboost` is installed
- Hyperparameter tuning
- Test-set evaluation
- Best model saving with Joblib

Open the notebook for a step-by-step explanation:

```text
notebook/Notebook.ipynb
```

## Results

Best model from the latest run: Random Forest

| Metric | Score |
|---|---:|
| Accuracy | 0.6900 |
| Precision | 0.8305 |
| Recall | 0.7000 |
| F1 Score | 0.7597 |
| AUC | 0.7821 |

Best cross-validation ROC-AUC: `0.8036`

Best hyperparameters:

```text
max_depth=10
max_features=sqrt
min_samples_leaf=3
n_estimators=100
```

Detailed reports are saved in:

```text
reports/metrics.json
reports/classification_report.csv
reports/cross_validation_results.csv
reports/hyperparameter_tuning_results.csv
reports/feature_importance.csv
```

## Screenshots

### Class Distribution

![Class Distribution](images/class_distribution.png)

### Missing Values

![Missing Values](images/missing_values.png)

### Numeric Distributions

![Numeric Distributions](images/numeric_distributions.png)

### Correlation Heatmap

![Correlation Heatmap](images/correlation_heatmap.png)

### Model Comparison

![Model Comparison](images/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### ROC Curve

![ROC Curve](images/roc_curve.png)

### Feature Importance

![Feature Importance](images/feature_importance.png)

### Learning Curve

![Learning Curve](images/learning_curve.png)

## Future Improvements

- Add cost-sensitive evaluation because approving a bad borrower is usually more
  expensive than rejecting a good borrower.
- Add SHAP explanations for individual applicant predictions.
- Try XGBoost and LightGBM with larger hyperparameter searches.
- Add a Streamlit dashboard for interactive applicant scoring.
- Track experiments with MLflow.
- Add automated tests for data loading, feature engineering, and model outputs.

